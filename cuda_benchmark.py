"""NVIDIA Blackwell CUDA benchmark with block-scaled Triton and cuBLASLt kernels, CUDA Graph decode, and NVML telemetry."""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import platform
import statistics
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    class _MissingTritonLangStub:
        constexpr = Any

    class _MissingTritonStub:
        __version__ = "unavailable"

        @staticmethod
        def jit(fn=None, **_kwargs):
            def _decorate(f):
                def _unavailable(*_a, **_kw):
                    raise RuntimeError("triton is required to launch CUDA kernels in cuda_benchmark.py")

                return _unavailable

            return _decorate(fn) if fn is not None else _decorate

    triton = _MissingTritonStub()
    tl = _MissingTritonLangStub()


def _triton_per_device_alloc(size: int, alignment: int, stream: int | None) -> torch.Tensor:
    return torch.empty((size,), dtype=torch.int8, device=f"cuda:{torch.cuda.current_device()}")


if hasattr(triton, "set_allocator"):
    triton.set_allocator(_triton_per_device_alloc)


KNOWN_PEAK_BW_GBPS: dict[str, float] = {
    "NVIDIA GeForce RTX 5090": 1792.0,
    "NVIDIA GeForce RTX 5080": 960.0,
    "NVIDIA GeForce RTX 4090": 1008.0,
    "NVIDIA H100": 3350.0,
}

DEFAULT_GPT_98M_CFG: dict[str, Any] = {
    "seed": 20261113,
    "token_seed": 1701,
    "layers": 12,
    "width": 768,
    "heads": 12,
    "ffn_width": 3072,
    "vocab": 8192,
    "max_context": 1024,
    "init_std": 0.02,
    "norm_eps": 1e-05,
    "quant_group_size": 32,
    "prompt_lengths": [128, 512],
    "decode_prompt": 128,
    "decode_tokens": 64,
    "train_batches": [4, 1],
    "train_sequence": 128,
    "learning_rate": 0.0001,
    "betas": [0.9, 0.999],
    "adam_eps": 1e-08,
    "weight_decay": 0.01,
    "fp16_loss_scale": 128.0,
    "check_tokens": 16,
    "cache_check_relative_tolerance": 0.02,
}

DEFAULT_QWEN_MEAS_CFG: dict[str, Any] = {
    "seed": 20261113,
    "token_seed": 1701,
    "init_std": 0.02,
    "quant_group_size": 32,
    "prompt_lengths": [128, 512],
    "decode_prompt": 128,
    "decode_tokens": 64,
    "train_batches": [4, 1],
    "train_sequence": 128,
    "learning_rate": 0.0001,
    "betas": [0.9, 0.999],
    "adam_eps": 1e-08,
    "weight_decay": 0.01,
    "fp16_loss_scale": 128.0,
    "check_tokens": 16,
    "reference_tokens": 16,
}

DEFAULT_QWEN_HF: dict[str, dict[str, Any]] = {
    "1.7b": {
        "head_dim": 128,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_hidden_layers": 28,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000,
        "tie_word_embeddings": True,
        "vocab_size": 151936,
    },
    "8b": {
        "head_dim": 128,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000,
        "tie_word_embeddings": False,
        "vocab_size": 151936,
    },
    "14b": {
        "head_dim": 128,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_attention_heads": 40,
        "num_hidden_layers": 40,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000,
        "tie_word_embeddings": False,
        "vocab_size": 151936,
    },
    "32b": {
        "head_dim": 128,
        "hidden_size": 5120,
        "intermediate_size": 25600,
        "num_attention_heads": 64,
        "num_hidden_layers": 64,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000,
        "tie_word_embeddings": False,
        "vocab_size": 151936,
    },
}

LOWBIT_FORMATS = ("mxfp8", "mxfp4", "nvfp4")


def summarize(seconds: list[float], tokens: int) -> dict[str, Any]:
    median = statistics.median(seconds)
    return {
        "samples_s": seconds,
        "n": len(seconds),
        "median_ms": median * 1000.0,
        "tokens_per_second": tokens / median,
        "tokens_per_sample": tokens,
        "p10_ms": float(np.percentile(seconds, 10)) * 1000.0,
        "p90_ms": float(np.percentile(seconds, 90)) * 1000.0,
    }


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def lookup_peak_bw_gbps(device_name: str) -> float | None:
    for key, bw in KNOWN_PEAK_BW_GBPS.items():
        if key in device_name:
            return bw
    return None


def load_json_or_default(rel_path: str, fallback: dict[str, Any]) -> dict[str, Any]:
    for candidate in (Path(rel_path), Path(Path(rel_path).name)):
        if candidate.is_file():
            return json.loads(candidate.read_text())
    return dict(fallback)


@triton.jit
def _encode_e8m0_round_up(needed):
    is_pos = needed > 0.0
    safe = tl.where(is_pos, needed, 1.0)
    le = tl.math.log2(safe)
    n = tl.extra.cuda.libdevice.rint(le).to(tl.int32)
    n = tl.maximum(tl.minimum(n, 127), -127)
    bits = n + 127
    s_u32 = tl.where(bits == 0, 0x00400000, bits << 23)
    s_val = s_u32.to(tl.float32, bitcast=True)
    bump = (bits < 254) & (s_val < safe)
    bits = tl.where(bump, bits + 1, bits)
    s_u32 = tl.where(bits == 0, 0x00400000, bits << 23)
    s_val = s_u32.to(tl.float32, bitcast=True)
    bits_out = tl.where(is_pos, bits, 0).to(tl.uint8)
    scale_dec = tl.where(is_pos, s_val, tl.full(needed.shape, 5.877471754111438e-39, dtype=tl.float32))
    return bits_out, scale_dec


@triton.jit
def _encode_e2m1_rne(u):
    bits_f32 = u.to(tl.int32, bitcast=True)
    sign = ((bits_f32 >> 28) & 0x8).to(tl.uint8)
    ax = tl.abs(u)
    mag = tl.where(
        ax > 5.0,
        7,
        tl.where(
            ax >= 3.5,
            6,
            tl.where(
                ax > 2.5,
                5,
                tl.where(
                    ax >= 1.75,
                    4,
                    tl.where(ax > 1.25, 3, tl.where(ax >= 0.75, 2, tl.where(ax > 0.25, 1, 0))),
                ),
            ),
        ),
    ).to(tl.uint8)
    return mag | sign


@triton.jit
def _decode_e2m1_to_f32(nib_u8):
    u16 = (((nib_u8 & 0x7).to(tl.uint16)) << 9) | (((nib_u8 & 0x8).to(tl.uint16)) << 12)
    return u16.to(tl.int16, bitcast=True).to(tl.float16, bitcast=True).to(tl.float32) * 16384.0


@triton.jit
def _decode_e8m0_to_f32(e8m0_u8):
    u32 = tl.where(e8m0_u8 == 0, 0x00400000, e8m0_u8.to(tl.int32) << 23)
    return u32.to(tl.float32, bitcast=True)


@triton.jit
def _fast_amax_kernel(x_ptr, out_i32_ptr, N_ELEMS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs, mask=offs < N_ELEMS, other=0.0).to(tl.float32)
    bmax = tl.max(tl.abs(v), axis=0)
    tl.atomic_max(out_i32_ptr, bmax.to(tl.int32, bitcast=True))


def fast_amax_f32(x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    out_i32 = torch.zeros((), dtype=torch.int32, device=x.device)
    blk = 2048
    with torch.cuda.device(x.device):
        _fast_amax_kernel[(ceil_div(n, blk),)](x.reshape(-1), out_i32, n, BLOCK=blk, num_warps=4)
    return out_i32.view(torch.float32)


@triton.jit
def _swizzle_32_4_4_offset(rows_idx, cols_idx, num_col_tiles):
    tile_h = rows_idx // 128
    tile_w = cols_idx // 4
    tile_offset = 512 * (tile_h * num_col_tiles + tile_w)
    outer = rows_idx % 128
    inner = cols_idx % 4
    return tile_offset + (outer % 32) * 16 + (outer // 32) * 4 + inner


@triton.jit
def _quantize_mxfp8_kernel(
    x_ptr,
    q_ptr,
    s_unswizzled_ptr,
    s_swizzled_ptr,
    M,
    K: tl.constexpr,
    NUM_COL_TILES: tl.constexpr,
    WRITE_UNSWIZZLED: tl.constexpr,
    WRITE_SWIZZLED: tl.constexpr,
    BM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_blk = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = pid_blk * 32 + tl.arange(0, 32)
    mask_m = rm < M
    x = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)

    gmax = tl.max(tl.abs(x), axis=1)
    s_u8, s_dec = _encode_e8m0_round_up(gmax / 448.0)
    inv_s = 1.0 / s_dec
    q = tl.minimum(tl.maximum(x * inv_s[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + rm[:, None] * K + rk[None, :], q, mask=mask_m[:, None])

    if WRITE_UNSWIZZLED:
        tl.store(s_unswizzled_ptr + rm * (K // 32) + pid_blk, s_u8, mask=mask_m)
    if WRITE_SWIZZLED:
        sw_idx = _swizzle_32_4_4_offset(rm, pid_blk, NUM_COL_TILES)
        tl.store(s_swizzled_ptr + sw_idx, s_u8, mask=mask_m)


@triton.jit
def _quantize_mxfp4_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K: tl.constexpr,
    BM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_blk = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    mask_m = rm < M

    rk32 = pid_blk * 32 + tl.arange(0, 32)
    v = tl.load(x_ptr + rm[:, None] * K + rk32[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    gmax = tl.max(tl.abs(v), axis=1)
    s_u8, s_dec = _encode_e8m0_round_up(gmax / 6.0)
    inv_s = 1.0 / s_dec

    v_pairs = tl.reshape(v * inv_s[:, None], (BM, 16, 2))
    v_even, v_odd = tl.split(v_pairs)
    packed = _encode_e2m1_rne(v_even) | (_encode_e2m1_rne(v_odd) << 4)

    rk16 = pid_blk * 16 + tl.arange(0, 16)
    tl.store(q_ptr + rm[:, None] * (K // 2) + rk16[None, :], packed, mask=mask_m[:, None])
    tl.store(s_ptr + rm * (K // 32) + pid_blk, s_u8, mask=mask_m)


@triton.jit
def _quantize_nvfp4_2stage_kernel(
    x_ptr,
    amax_ptr,
    q_ptr,
    s_unswizzled_ptr,
    s_swizzled_ptr,
    gs_out_ptr,
    M,
    K: tl.constexpr,
    NUM_COL_TILES: tl.constexpr,
    WRITE_UNSWIZZLED: tl.constexpr,
    WRITE_SWIZZLED: tl.constexpr,
    BM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_blk = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    mask_m = rm < M

    amax = tl.load(amax_ptr).to(tl.float32)
    pos = amax > 0.0
    tiny = pos & (amax < 1.262177448e-29)
    pre_lift = tl.where(tiny, 3.2451855365842673e32, 1.0)
    amax_eff = amax * pre_lift

    dec_eff = tl.where(
        tiny,
        tl.maximum(amax_eff / 2688.0, 3.814697265625e-06),
        tl.where(pos, amax_eff / 2688.0, 1.0),
    )
    enc_eff = tl.where(pos, 1.0 / dec_eff, 0.0)
    if pid_m == 0 and pid_blk == 0:
        gs_final = tl.where(tiny, dec_eff * 3.0814879110195774e-33, dec_eff)
        tl.store(gs_out_ptr, gs_final)

    rk16 = pid_blk * 16 + tl.arange(0, 16)
    v = tl.load(x_ptr + rm[:, None] * K + rk16[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32) * pre_lift
    gmax = tl.max(tl.abs(v), axis=1)
    needed = tl.minimum((gmax * enc_eff) / 6.0, 448.0)
    s_f8 = needed.to(tl.float8e4nv)
    s_dec = s_f8.to(tl.float32)
    inv_s = tl.where(s_dec > 0.0, enc_eff / s_dec, 0.0)

    v_pairs = tl.reshape(v * inv_s[:, None], (BM, 8, 2))
    v_even, v_odd = tl.split(v_pairs)
    packed = _encode_e2m1_rne(v_even) | (_encode_e2m1_rne(v_odd) << 4)

    rk8 = pid_blk * 8 + tl.arange(0, 8)
    tl.store(q_ptr + rm[:, None] * (K // 2) + rk8[None, :], packed, mask=mask_m[:, None])
    if WRITE_UNSWIZZLED:
        tl.store(s_unswizzled_ptr + rm * (K // 16) + pid_blk, s_f8, mask=mask_m)
    if WRITE_SWIZZLED:
        sw_idx = _swizzle_32_4_4_offset(rm, pid_blk, NUM_COL_TILES)
        tl.store(s_swizzled_ptr + sw_idx, s_f8, mask=mask_m)


@triton.jit
def _mxfp4_dot_scaled_gemm_kernel(
    a_ptr,
    as_ptr,
    b_ptr,
    bs_ptr,
    c_ptr,
    M,
    N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    GROUP_M: tl.constexpr = 8
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk_pack = tl.arange(0, BK // 2)
    rk_sc = tl.arange(0, BK // 32)
    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kp = (k0 // 2) + rk_pack
        ks = (k0 // 32) + rk_sc
        mask_kp = kp < (K // 2)
        mask_ks = ks < (K // 32)
        a = tl.load(a_ptr + rm[:, None] * (K // 2) + kp[None, :], mask=mask_m[:, None] & mask_kp[None, :], other=0)
        a_s = tl.load(as_ptr + rm[:, None] * (K // 32) + ks[None, :], mask=mask_m[:, None] & mask_ks[None, :], other=127)
        b_rm = tl.load(b_ptr + rn[:, None] * (K // 2) + kp[None, :], mask=mask_n[:, None] & mask_kp[None, :], other=0)
        b_s = tl.load(bs_ptr + rn[:, None] * (K // 32) + ks[None, :], mask=mask_n[:, None] & mask_ks[None, :], other=127)
        acc = tl.dot_scaled(a, a_s, "e2m1", tl.trans(b_rm), b_s, "e2m1", acc)

    c_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(c_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _qmv_mxfp8_splitk_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    y_ptr,
    N,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_n = rn < N
    rk = tl.arange(0, BK)
    rk_sc = tl.arange(0, BK // 32)
    acc = tl.zeros((BN,), dtype=tl.float32)

    k_per_split: tl.constexpr = (K + SPLIT_K - 1) // SPLIT_K
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    for k0 in range(k_start, k_end, BK):
        cols = k0 + rk
        sc_cols = (k0 // 32) + rk_sc
        mask_k = cols < k_end
        mask_sc = sc_cols < (k_end // 32)
        x = tl.load(x_ptr + cols, mask=mask_k, other=0.0).to(tl.float32)
        w_f8 = tl.load(w_ptr + rn[:, None] * K + cols[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(
            tl.float32
        )
        s_u8 = tl.load(ws_ptr + rn[:, None] * (K // 32) + sc_cols[None, :], mask=mask_n[:, None] & mask_sc[None, :], other=127)
        s_f32 = _decode_e8m0_to_f32(s_u8)
        w_grp = tl.reshape(w_f8, (BN, BK // 32, 32)) * s_f32[:, :, None]
        x_grp = tl.reshape(x, (1, BK // 32, 32))
        acc += tl.sum(tl.reshape(w_grp * x_grp, (BN, BK)), axis=1)

    if SPLIT_K == 1:
        tl.store(y_ptr + rn, acc.to(y_ptr.dtype.element_ty), mask=mask_n)
    else:
        tl.atomic_add(y_ptr + rn, acc, mask=mask_n)


@triton.jit
def _qmv_fp4_splitk_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    gs_ptr,
    y_ptr,
    N,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    IS_NVFP4: tl.constexpr,
    HAS_ROW_GS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_n = rn < N
    rk_pack = tl.arange(0, BK // 2)
    G: tl.constexpr = 16 if IS_NVFP4 else 32
    rk_sc = tl.arange(0, BK // G)
    acc = tl.zeros((BN,), dtype=tl.float32)

    k_per_split: tl.constexpr = (K + SPLIT_K - 1) // SPLIT_K
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    rk_even = 2 * rk_pack
    rk_odd = rk_even + 1
    for k0 in range(k_start, k_end, BK):
        kp = (k0 // 2) + rk_pack
        ks = (k0 // G) + rk_sc
        mask_even = (k0 + rk_even) < k_end
        mask_odd = (k0 + rk_odd) < k_end
        mask_kp = kp < (k_end // 2)
        mask_ks = ks < (k_end // G)
        x_even = tl.load(x_ptr + k0 + rk_even, mask=mask_even, other=0.0).to(tl.float32)
        x_odd = tl.load(x_ptr + k0 + rk_odd, mask=mask_odd, other=0.0).to(tl.float32)
        w_pack = tl.load(w_ptr + rn[:, None] * (K // 2) + kp[None, :], mask=mask_n[:, None] & mask_kp[None, :], other=0)
        w_even = _decode_e2m1_to_f32(w_pack & 0xF)
        w_odd = _decode_e2m1_to_f32((w_pack >> 4) & 0xF)
        prod_pair = w_even * x_even[None, :] + w_odd * x_odd[None, :]

        if IS_NVFP4:
            s_f32 = tl.load(
                ws_ptr + rn[:, None] * (K // 16) + ks[None, :], mask=mask_n[:, None] & mask_ks[None, :], other=0.0
            ).to(tl.float32)
            grp_sum = tl.sum(tl.reshape(prod_pair, (BN, BK // 16, 8)), axis=2)
        else:
            s_u8 = tl.load(
                ws_ptr + rn[:, None] * (K // 32) + ks[None, :], mask=mask_n[:, None] & mask_ks[None, :], other=127
            )
            s_f32 = _decode_e8m0_to_f32(s_u8)
            grp_sum = tl.sum(tl.reshape(prod_pair, (BN, BK // 32, 16)), axis=2)
        acc += tl.sum(grp_sum * s_f32, axis=1)

    if IS_NVFP4:
        if HAS_ROW_GS:
            gs = tl.load(gs_ptr + rn, mask=mask_n, other=1.0).to(tl.float32)
        else:
            gs = tl.load(gs_ptr).to(tl.float32)
        acc = acc * gs

    if SPLIT_K == 1:
        tl.store(y_ptr + rn, acc.to(y_ptr.dtype.element_ty), mask=mask_n)
    else:
        tl.atomic_add(y_ptr + rn, acc, mask=mask_n)


@triton.jit
def _gqa_decode_kv_attn_kernel(
    q_ptr,
    k_new_ptr,
    v_new_ptr,
    k_cache_ptr,
    v_cache_ptr,
    offset_ptr,
    out_ptr,
    CAP: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    HD: tl.constexpr,
    SCALE: tl.constexpr,
):
    qh = tl.program_id(0)
    GROUP: tl.constexpr = HQ // HK
    kvh = qh // GROUP
    pos = tl.load(offset_ptr).to(tl.int64)
    rd = tl.arange(0, HD)

    q = tl.load(q_ptr + qh * HD + rd).to(tl.float32) * SCALE
    kn = tl.load(k_new_ptr + kvh * HD + rd)
    vn = tl.load(v_new_ptr + kvh * HD + rd)

    if (qh % GROUP) == 0:
        cache_slot = kvh * (CAP * HD) + pos * HD + rd
        tl.store(k_cache_ptr + cache_slot, kn)
        tl.store(v_cache_ptr + cache_slot, vn)

    rc = tl.arange(0, BLOCK_CAP)
    past_mask = (rc < pos) & (rc < CAP)
    is_cur = rc == pos
    valid = (rc <= pos) & (rc < CAP)
    kv_base = kvh * (CAP * HD) + rc[:, None] * HD + rd[None, :]

    k_past = tl.load(k_cache_ptr + kv_base, mask=past_mask[:, None], other=0.0).to(tl.float32)
    k_all = tl.where(is_cur[:, None], kn[None, :].to(tl.float32), k_past)
    scores = tl.sum(k_all * q[None, :], axis=1)
    scores = tl.where(valid, scores, -1.0e30)
    m_max = tl.max(scores, axis=0)
    probs = tl.exp(scores - m_max)
    probs = probs / tl.sum(probs, axis=0)

    v_past = tl.load(v_cache_ptr + kv_base, mask=past_mask[:, None], other=0.0).to(tl.float32)
    v_all = tl.where(is_cur[:, None], vn[None, :].to(tl.float32), v_past)
    out = tl.sum(probs[:, None] * v_all, axis=0)
    tl.store(out_ptr + qh * HD + rd, out.to(out_ptr.dtype.element_ty))


@triton.jit
def _packed_bwd_dx_mxfp8_kernel(
    dy_ptr,
    w_ptr,
    ws_ptr,
    dx_ptr,
    M,
    N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = pid_k * BK + tl.arange(0, BK)
    rk_sc = (pid_k * BK) // 32 + tl.arange(0, BK // 32)
    mask_m = rm < M
    mask_k = rk < K
    mask_sc = rk_sc < (K // 32)

    acc = tl.zeros((BM, BK), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        mask_n = rn < N
        dy = tl.load(dy_ptr + rm[:, None] * N + rn[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        w_f8 = tl.load(w_ptr + rn[:, None] * K + rk[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(
            tl.float32
        )
        s_u8 = tl.load(ws_ptr + rn[:, None] * (K // 32) + rk_sc[None, :], mask=mask_n[:, None] & mask_sc[None, :], other=127)
        s_f32 = _decode_e8m0_to_f32(s_u8)
        w_dq = tl.reshape(tl.reshape(w_f8, (BN, BK // 32, 32)) * s_f32[:, :, None], (BN, BK)).to(dy.dtype)
        acc = tl.dot(dy, w_dq, acc)

    tl.store(dx_ptr + rm[:, None] * K + rk[None, :], acc.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_k[None, :])


@triton.jit
def _packed_bwd_dx_fp4_kernel(
    dy_ptr,
    w_ptr,
    ws_ptr,
    gs_ptr,
    dx_ptr,
    M,
    N,
    K: tl.constexpr,
    IS_NVFP4: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = pid_k * BK + tl.arange(0, BK)
    rk_pack = (pid_k * BK) // 2 + tl.arange(0, BK // 2)
    G: tl.constexpr = 16 if IS_NVFP4 else 32
    rk_sc = (pid_k * BK) // G + tl.arange(0, BK // G)
    mask_m = rm < M
    mask_k = rk < K
    mask_kp = rk_pack < (K // 2)
    mask_sc = rk_sc < (K // G)

    acc = tl.zeros((BM, BK), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        mask_n = rn < N
        dy = tl.load(dy_ptr + rm[:, None] * N + rn[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        w_pack = tl.load(w_ptr + rn[:, None] * (K // 2) + rk_pack[None, :], mask=mask_n[:, None] & mask_kp[None, :], other=0)
        w_even = _decode_e2m1_to_f32(w_pack & 0xF)
        w_odd = _decode_e2m1_to_f32((w_pack >> 4) & 0xF)
        w_inter = tl.reshape(tl.join(w_even, w_odd), (BN, BK))

        if IS_NVFP4:
            s_f32 = tl.load(
                ws_ptr + rn[:, None] * (K // 16) + rk_sc[None, :], mask=mask_n[:, None] & mask_sc[None, :], other=0.0
            ).to(tl.float32)
            w_dq = tl.reshape(tl.reshape(w_inter, (BN, BK // 16, 16)) * s_f32[:, :, None], (BN, BK)).to(dy.dtype)
        else:
            s_u8 = tl.load(
                ws_ptr + rn[:, None] * (K // 32) + rk_sc[None, :], mask=mask_n[:, None] & mask_sc[None, :], other=127
            )
            s_f32 = _decode_e8m0_to_f32(s_u8)
            w_dq = tl.reshape(tl.reshape(w_inter, (BN, BK // 32, 32)) * s_f32[:, :, None], (BN, BK)).to(dy.dtype)
        acc = tl.dot(dy, w_dq, acc)

    if IS_NVFP4:
        acc = acc * tl.load(gs_ptr).to(tl.float32)

    tl.store(dx_ptr + rm[:, None] * K + rk[None, :], acc.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_k[None, :])


@triton.jit
def _dequant_rows_kernel(
    idx_ptr,
    w_ptr,
    ws_ptr,
    gs_ptr,
    out_ptr,
    B_TOK,
    K: tl.constexpr,
    MODE_ID: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_blk = tl.program_id(1)
    tok = tl.load(idx_ptr + pid_r).to(tl.int64)

    if MODE_ID == 0:
        rk = pid_blk * 32 + tl.arange(0, 32)
        w = tl.load(w_ptr + tok * K + rk).to(tl.float32)
        s = _decode_e8m0_to_f32(tl.load(ws_ptr + tok * (K // 32) + pid_blk))
        val = w * s
        tl.store(out_ptr + pid_r * K + rk, val.to(out_ptr.dtype.element_ty))
    elif MODE_ID == 1:
        rk16 = pid_blk * 16 + tl.arange(0, 16)
        wp = tl.load(w_ptr + tok * (K // 2) + rk16)
        s = _decode_e8m0_to_f32(tl.load(ws_ptr + tok * (K // 32) + pid_blk))
        ve = _decode_e2m1_to_f32(wp & 0xF) * s
        vo = _decode_e2m1_to_f32((wp >> 4) & 0xF) * s
        val = tl.reshape(tl.join(ve, vo), (32,))
        rk32 = pid_blk * 32 + tl.arange(0, 32)
        tl.store(out_ptr + pid_r * K + rk32, val.to(out_ptr.dtype.element_ty))
    else:
        rk8 = pid_blk * 8 + tl.arange(0, 8)
        wp = tl.load(w_ptr + tok * (K // 2) + rk8)
        s = tl.load(ws_ptr + tok * (K // 16) + pid_blk).to(tl.float32) * tl.load(gs_ptr).to(tl.float32)
        ve = _decode_e2m1_to_f32(wp & 0xF) * s
        vo = _decode_e2m1_to_f32((wp >> 4) & 0xF) * s
        val = tl.reshape(tl.join(ve, vo), (16,))
        rk16 = pid_blk * 16 + tl.arange(0, 16)
        tl.store(out_ptr + pid_r * K + rk16, val.to(out_ptr.dtype.element_ty))


class PackedLowBitWeight:
    """Container for packed low-bit weight, unswizzled QMV block scales, and swizzled Tensor Core scales."""

    __slots__ = (
        "mode",
        "n",
        "k",
        "w_q",
        "w_s",
        "w_s_swizzled",
        "global_scale",
        "row_global_scale",
        "num_global_scales",
        "split_parts",
    )

    def __init__(
        self,
        mode: str,
        n: int,
        k: int,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        w_s_swizzled: torch.Tensor | None,
        global_scale: torch.Tensor | None = None,
        row_global_scale: torch.Tensor | None = None,
        num_global_scales: int = 0,
        split_parts: tuple[tuple[int, int, PackedLowBitWeight], ...] | None = None,
    ):
        self.mode = mode
        self.n = n
        self.k = k
        self.w_q = w_q
        self.w_s = w_s
        self.w_s_swizzled = w_s_swizzled
        self.global_scale = global_scale
        self.row_global_scale = row_global_scale
        self.num_global_scales = num_global_scales
        self.split_parts = split_parts

    def logical_stored_bytes(self) -> int:
        """Return the logical stored weight and scale byte count excluding duplicate swizzled buffers."""
        b = self.w_q.numel() * self.w_q.element_size() + self.w_s.numel() * self.w_s.element_size()
        if self.num_global_scales > 0:
            b += 4 * self.num_global_scales
        elif self.global_scale is not None:
            b += self.global_scale.numel() * self.global_scale.element_size()
        return b


def _alloc_swizzled_u8(rows: int, scale_cols: int, device: torch.device) -> tuple[torch.Tensor, int]:
    n_row_tiles = ceil_div(rows, 128)
    n_col_tiles = ceil_div(scale_cols, 4)
    total = 512 * n_row_tiles * n_col_tiles
    if rows % 128 == 0 and scale_cols % 4 == 0:
        buf = torch.empty((total,), dtype=torch.uint8, device=device)
    else:
        buf = torch.zeros((total,), dtype=torch.uint8, device=device)
    return buf, n_col_tiles


def _alloc_swizzled_e4m3(rows: int, scale_cols: int, device: torch.device) -> tuple[torch.Tensor, int]:
    n_row_tiles = ceil_div(rows, 128)
    n_col_tiles = ceil_div(scale_cols, 4)
    total = 512 * n_row_tiles * n_col_tiles
    if rows % 128 == 0 and scale_cols % 4 == 0:
        buf = torch.empty((total,), dtype=torch.float8_e4m3fn, device=device)
    else:
        buf = torch.zeros((total,), dtype=torch.float8_e4m3fn, device=device)
    return buf, n_col_tiles


def quantize_weight_cuda(w: torch.Tensor, mode: str, *, need_swizzled: bool = True) -> PackedLowBitWeight:
    """Quantize a 2D weight matrix `(N, K)` on GPU into MXFP8, MXFP4, or Two-Stage NVFP4."""
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"Expected non-empty 2D weight matrix; got shape {tuple(w.shape)}")
    w = w.contiguous()
    n, k = w.shape
    grp = 16 if mode == "nvfp4" else 32
    if k % grp != 0:
        raise ValueError(f"Expected K divisible by {grp} for mode={mode!r}; got K={k}")
    dev = w.device
    bm = 32 if n >= 32 else 16
    with torch.cuda.device(dev):
        if mode == "mxfp8":
            w_q = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=dev)
            w_s = torch.empty((n, k // 32), dtype=torch.uint8, device=dev)
            if need_swizzled:
                sw_u8, n_ct = _alloc_swizzled_u8(n, k // 32, dev)
                _quantize_mxfp8_kernel[(ceil_div(n, bm), k // 32)](
                    w, w_q, w_s, sw_u8, n, K=k, NUM_COL_TILES=n_ct, WRITE_UNSWIZZLED=True, WRITE_SWIZZLED=True, BM=bm
                )
                return PackedLowBitWeight("mxfp8", n, k, w_q, w_s, sw_u8.view(torch.float8_e8m0fnu))
            _quantize_mxfp8_kernel[(ceil_div(n, bm), k // 32)](
                w, w_q, w_s, w_s, n, K=k, NUM_COL_TILES=1, WRITE_UNSWIZZLED=True, WRITE_SWIZZLED=False, BM=bm
            )
            return PackedLowBitWeight("mxfp8", n, k, w_q, w_s, None)
        if mode == "mxfp4":
            w_q = torch.empty((n, k // 2), dtype=torch.uint8, device=dev)
            w_s = torch.empty((n, k // 32), dtype=torch.uint8, device=dev)
            _quantize_mxfp4_kernel[(ceil_div(n, bm), k // 32)](w, w_q, w_s, n, K=k, BM=bm)
            return PackedLowBitWeight("mxfp4", n, k, w_q, w_s, None)
        if mode == "nvfp4":
            amax = fast_amax_f32(w)
            w_q_u8 = torch.empty((n, k // 2), dtype=torch.uint8, device=dev)
            w_s = torch.empty((n, k // 16), dtype=torch.float8_e4m3fn, device=dev)
            gs = torch.empty((), dtype=torch.float32, device=dev)
            if need_swizzled:
                sw_f8, n_ct = _alloc_swizzled_e4m3(n, k // 16, dev)
                _quantize_nvfp4_2stage_kernel[(ceil_div(n, bm), k // 16)](
                    w, amax, w_q_u8, w_s, sw_f8, gs, n, K=k, NUM_COL_TILES=n_ct, WRITE_UNSWIZZLED=True, WRITE_SWIZZLED=True, BM=bm
                )
                return PackedLowBitWeight(
                    "nvfp4", n, k, w_q_u8.view(torch.float4_e2m1fn_x2), w_s, sw_f8, global_scale=gs, num_global_scales=1
                )
            _quantize_nvfp4_2stage_kernel[(ceil_div(n, bm), k // 16)](
                w, amax, w_q_u8, w_s, w_s, gs, n, K=k, NUM_COL_TILES=1, WRITE_UNSWIZZLED=True, WRITE_SWIZZLED=False, BM=bm
            )
            return PackedLowBitWeight(
                "nvfp4", n, k, w_q_u8.view(torch.float4_e2m1fn_x2), w_s, None, global_scale=gs, num_global_scales=1
            )
    raise ValueError(f"Unsupported mode {mode!r}")


def pack_split_weights_cuda(parts: list[PackedLowBitWeight]) -> PackedLowBitWeight:
    """Concatenate `[Q; K; V]` or `[Gate; Up]` packed weights along axis 0 with zero duplicate `w_q`/`w_s`."""
    mode = parts[0].mode
    k = parts[0].k
    total_n = sum(p.n for p in parts)
    dev = parts[0].w_q.device
    if mode == "mxfp8":
        w_q = torch.cat([p.w_q for p in parts], dim=0).contiguous()
        w_s = torch.cat([p.w_s for p in parts], dim=0).contiguous()
        n_rt, n_ct = ceil_div(total_n, 128), ceil_div(k // 32, 4)
        padded = w_s
        if (total_n, k // 32) != (n_rt * 128, n_ct * 4):
            padded = torch.zeros((n_rt * 128, n_ct * 4), dtype=torch.uint8, device=dev)
            padded[:total_n, : k // 32] = w_s
        sw = (
            padded.view(n_rt, 128, n_ct, 4)
            .permute(0, 2, 1, 3)
            .reshape(-1, 4, 32, 4)
            .transpose(1, 2)
            .reshape(-1, 32, 16)
            .flatten()
            .contiguous()
            .view(torch.float8_e8m0fnu)
        )
        return PackedLowBitWeight("mxfp8", total_n, k, w_q, w_s, sw)
    if mode == "mxfp4":
        w_q = torch.cat([p.w_q for p in parts], dim=0).contiguous()
        w_s = torch.cat([p.w_s for p in parts], dim=0).contiguous()
        return PackedLowBitWeight("mxfp4", total_n, k, w_q, w_s, None)
    if mode == "nvfp4":
        w_q_u8 = torch.cat([p.w_q.view(torch.uint8) for p in parts], dim=0).contiguous()
        w_q = w_q_u8.view(torch.float4_e2m1fn_x2)
        w_s = torch.cat([p.w_s for p in parts], dim=0).contiguous()
        row_gs = torch.cat([p.global_scale.reshape(1).expand(p.n) for p in parts], dim=0).contiguous()
        split_views: list[tuple[int, int, PackedLowBitWeight]] = []
        cursor = 0
        for p in parts:
            nxt = cursor + p.n
            sub = PackedLowBitWeight(
                "nvfp4",
                p.n,
                k,
                w_q_u8[cursor:nxt].view(torch.float4_e2m1fn_x2),
                w_s[cursor:nxt],
                p.w_s_swizzled,
                global_scale=p.global_scale,
                num_global_scales=1,
            )
            split_views.append((cursor, nxt, sub))
            cursor = nxt
        return PackedLowBitWeight(
            "nvfp4",
            total_n,
            k,
            w_q,
            w_s,
            None,
            global_scale=None,
            row_global_scale=row_gs,
            num_global_scales=len(parts),
            split_parts=tuple(split_views),
        )
    raise ValueError(mode)


def dequantize_embedding_rows(pw: PackedLowBitWeight, ids: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    flat = ids.reshape(-1).contiguous()
    b_tok = flat.numel()
    out = torch.empty((b_tok, pw.k), dtype=out_dtype, device=ids.device)
    with torch.cuda.device(ids.device):
        if pw.mode == "mxfp8":
            _dequant_rows_kernel[(b_tok, pw.k // 32)](flat, pw.w_q, pw.w_s, pw.w_q, out, b_tok, K=pw.k, MODE_ID=0)
        elif pw.mode == "mxfp4":
            _dequant_rows_kernel[(b_tok, pw.k // 32)](flat, pw.w_q, pw.w_s, pw.w_q, out, b_tok, K=pw.k, MODE_ID=1)
        else:
            _dequant_rows_kernel[(b_tok, pw.k // 16)](
                flat, pw.w_q.view(torch.uint8), pw.w_s, pw.global_scale, out, b_tok, K=pw.k, MODE_ID=2
            )
    return out.view(*ids.shape, pw.k)


def lowbit_matmul_cuda(x: torch.Tensor, pw: PackedLowBitWeight) -> torch.Tensor:
    """Dispatch M == 1 to fused Triton W8A16/W4A16 QMV and M > 1 to native Blackwell Tensor Cores."""
    with torch.cuda.device(x.device):
        return _lowbit_matmul_cuda_on_current_device(x, pw)


def _lowbit_matmul_cuda_on_current_device(x: torch.Tensor, pw: PackedLowBitWeight) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    if k != pw.k:
        raise ValueError(f"Activation K={k} does not match packed weight K={pw.k}")
    x_2d = x.reshape(-1, k).contiguous()
    m = x_2d.shape[0]
    out_dt = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16

    if m == 1:
        bn = 8
        if pw.n < 32768 and k >= 4096 and (k % 2048 == 0):
            split_k = 8 if (pw.n <= 8192 and k >= 4096) else 4
        elif pw.n < 32768 and k >= 2048 and (k % 1024 == 0):
            split_k = 4
        else:
            split_k = 1
        k_chunk = k // split_k
        bk = 512 if (k_chunk >= 512 and k_chunk % 512 == 0) else (256 if (k_chunk >= 256 and k_chunk % 256 == 0) else 128)
        y_buf = (
            torch.empty((1, pw.n), dtype=x.dtype, device=x.device)
            if split_k == 1
            else torch.zeros((1, pw.n), dtype=torch.float32, device=x.device)
        )
        grid = (ceil_div(pw.n, bn), split_k)
        if pw.mode == "mxfp8":
            _qmv_mxfp8_splitk_kernel[grid](
                x_2d, pw.w_q, pw.w_s, y_buf, pw.n, K=k, SPLIT_K=split_k, BN=bn, BK=bk, num_warps=4
            )
        elif pw.mode == "mxfp4":
            _qmv_fp4_splitk_kernel[grid](
                x_2d,
                pw.w_q,
                pw.w_s,
                pw.w_q,
                y_buf,
                pw.n,
                K=k,
                SPLIT_K=split_k,
                IS_NVFP4=False,
                HAS_ROW_GS=False,
                BN=bn,
                BK=bk,
                num_warps=4,
            )
        else:
            has_row = pw.row_global_scale is not None
            gs_ptr = pw.row_global_scale if has_row else pw.global_scale
            _qmv_fp4_splitk_kernel[grid](
                x_2d,
                pw.w_q.view(torch.uint8),
                pw.w_s,
                gs_ptr,
                y_buf,
                pw.n,
                K=k,
                SPLIT_K=split_k,
                IS_NVFP4=True,
                HAS_ROW_GS=has_row,
                BN=bn,
                BK=bk,
                num_warps=4,
            )
        y = y_buf if y_buf.dtype == x.dtype else y_buf.to(x.dtype)
        return y.view(*orig_shape[:-1], pw.n)

    pad_m = (16 - (m % 16)) % 16
    x_gemm = F.pad(x_2d, (0, 0, 0, pad_m)) if pad_m else x_2d
    mg = x_gemm.shape[0]
    bm = 32 if mg >= 32 else 16

    if pw.mode == "mxfp8":
        xq = torch.empty((mg, k), dtype=torch.float8_e4m3fn, device=x.device)
        xs_sw, n_ct = _alloc_swizzled_u8(mg, k // 32, x.device)
        _quantize_mxfp8_kernel[(ceil_div(mg, bm), k // 32)](
            x_gemm, xq, xs_sw, xs_sw, mg, K=k, NUM_COL_TILES=n_ct, WRITE_UNSWIZZLED=False, WRITE_SWIZZLED=True, BM=bm
        )
        pad_n = (16 - (pw.n % 16)) % 16
        if pad_n:
            w_q_gemm = torch.zeros((pw.n + pad_n, k), dtype=torch.uint8, device=x.device)
            w_q_gemm[: pw.n] = pw.w_q.view(torch.uint8)
            w_q_t = w_q_gemm.view(torch.float8_e4m3fn).t()
        else:
            w_q_t = pw.w_q.t()
        y = F.scaled_mm(
            xq,
            w_q_t,
            xs_sw.view(torch.float8_e8m0fnu),
            F.ScalingType.BlockWise1x32,
            pw.w_s_swizzled,
            F.ScalingType.BlockWise1x32,
            F.SwizzleType.SWIZZLE_32_4_4,
            F.SwizzleType.SWIZZLE_32_4_4,
            output_dtype=out_dt,
        )
        if pad_n:
            y = y[:, : pw.n]
    elif pw.mode == "mxfp4":
        xq = torch.empty((mg, k // 2), dtype=torch.uint8, device=x.device)
        xs = torch.empty((mg, k // 32), dtype=torch.uint8, device=x.device)
        _quantize_mxfp4_kernel[(ceil_div(mg, bm), k // 32)](x_gemm, xq, xs, mg, K=k, BM=bm)
        y = torch.empty((mg, pw.n), dtype=out_dt, device=x.device)
        g_bm = 128 if mg >= 128 else 64
        _mxfp4_dot_scaled_gemm_kernel[(ceil_div(mg, g_bm) * ceil_div(pw.n, 128),)](
            xq, xs, pw.w_q, pw.w_s, y, mg, pw.n, K=k, BM=g_bm, BN=128, BK=128, num_warps=4, num_stages=3
        )
    else:
        pad_k = (32 - (k % 32)) % 32
        k_eff = k + pad_k
        x_nv = F.pad(x_gemm, (0, pad_k)) if pad_k else x_gemm
        amax = fast_amax_f32(x_nv)
        xq_u8 = torch.empty((mg, k_eff // 2), dtype=torch.uint8, device=x.device)
        xs_sw, n_ct = _alloc_swizzled_e4m3(mg, k_eff // 16, x.device)
        x_gs = torch.empty((), dtype=torch.float32, device=x.device)
        _quantize_nvfp4_2stage_kernel[(ceil_div(mg, bm), k_eff // 16)](
            x_nv,
            amax,
            xq_u8,
            xs_sw,
            xs_sw,
            x_gs,
            mg,
            K=k_eff,
            NUM_COL_TILES=n_ct,
            WRITE_UNSWIZZLED=False,
            WRITE_SWIZZLED=True,
            BM=bm,
        )
        xq_fp4 = xq_u8.view(torch.float4_e2m1fn_x2)

        def _nvfp4_gemm_one(part: PackedLowBitWeight) -> torch.Tensor:
            pn = part.n
            pad_n = (16 - (pn % 16)) % 16
            if pad_n or pad_k:
                wq_pad = torch.zeros((pn + pad_n, k_eff // 2), dtype=torch.uint8, device=x.device)
                wq_pad[:pn, : k // 2] = part.w_q.view(torch.uint8)
                wq_t = wq_pad.view(torch.float4_e2m1fn_x2).t()
            else:
                wq_t = part.w_q.t()
            out_part = F.scaled_mm(
                xq_fp4,
                wq_t,
                [xs_sw, x_gs],
                [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                [part.w_s_swizzled, part.global_scale],
                [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                output_dtype=out_dt,
            )
            return out_part[:, :pn] if pad_n else out_part

        if pw.split_parts is not None:
            y = torch.cat([_nvfp4_gemm_one(sub) for _, _, sub in pw.split_parts], dim=-1)
        else:
            y = _nvfp4_gemm_one(pw)

    if pad_m:
        y = y[:m]
    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return y.view(*orig_shape[:-1], pw.n)


def packed_bwd_dx_cuda(dy_2d: torch.Tensor, pw: PackedLowBitWeight) -> torch.Tensor:
    """Compute `dX[M, K] = dY[M, N] @ W_packed[N, K]` via SRAM-dequant Tensor Core Triton kernel."""
    if pw.split_parts is not None:
        acc_dx: torch.Tensor | None = None
        for s0, s1, sub in pw.split_parts:
            part_dx = packed_bwd_dx_cuda(dy_2d[:, s0:s1], sub)
            acc_dx = part_dx if acc_dx is None else acc_dx.add_(part_dx)
        assert acc_dx is not None
        return acc_dx
    dy_c = dy_2d.contiguous()
    if dy_c.dtype not in (torch.float16, torch.bfloat16):
        dy_c = dy_c.to(torch.float16)
    m, n = dy_c.shape
    k = pw.k
    dx = torch.empty((m, k), dtype=dy_2d.dtype, device=dy_2d.device)
    bm = 64 if m >= 64 else 32
    bn = 64
    bk = 128
    grid = (ceil_div(m, bm), ceil_div(k, bk))
    with torch.cuda.device(dy_2d.device):
        if pw.mode == "mxfp8":
            _packed_bwd_dx_mxfp8_kernel[grid](dy_c, pw.w_q, pw.w_s, dx, m, n, K=k, BM=bm, BN=bn, BK=bk, num_warps=4)
        elif pw.mode == "mxfp4":
            _packed_bwd_dx_fp4_kernel[grid](
                dy_c, pw.w_q, pw.w_s, pw.w_q, dx, m, n, K=k, IS_NVFP4=False, BM=bm, BN=bn, BK=bk, num_warps=4
            )
        else:
            _packed_bwd_dx_fp4_kernel[grid](
                dy_c,
                pw.w_q.view(torch.uint8),
                pw.w_s,
                pw.global_scale,
                dx,
                m,
                n,
                K=k,
                IS_NVFP4=True,
                BM=bm,
                BN=bn,
                BK=bk,
                num_warps=4,
            )
    return dx


def _accumulate_dw_inplace(master_w: torch.Tensor, dy_2d: torch.Tensor, x_2d: torch.Tensor) -> None:
    dy_h = dy_2d if dy_2d.dtype == torch.float16 else dy_2d.to(torch.float16)
    x_h = x_2d if x_2d.dtype == torch.float16 else x_2d.to(torch.float16)
    if master_w.grad is None:
        master_w.grad = torch.zeros_like(master_w)
    n = master_w.shape[0]
    chunk = 16384
    if n <= chunk:
        master_w.grad.add_(torch.matmul(dy_h.t(), x_h))
    else:
        for s0 in range(0, n, chunk):
            s1 = min(s0 + chunk, n)
            master_w.grad[s0:s1].add_(torch.matmul(dy_h[:, s0:s1].t(), x_h))


class _CudaMasterEmbedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids: torch.Tensor, master_emb: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        ctx.save_for_backward(ids.reshape(-1))
        ctx.master_emb = master_emb
        return F.embedding(ids, master_emb).to(out_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (ids_flat,) = ctx.saved_tensors
        master_emb: torch.Tensor = ctx.master_emb
        if master_emb.grad is None:
            master_emb.grad = torch.zeros_like(master_emb)
        master_emb.grad.index_add_(0, ids_flat, grad_out.reshape(-1, master_emb.shape[1]).to(torch.float32))
        return None, None, None


class _CudaFp16MasterLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, master_w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x.reshape(-1, x.shape[-1]))
        ctx.master_w = master_w
        return F.linear(x, master_w.to(x.dtype))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x_2d,) = ctx.saved_tensors
        master_w: torch.Tensor = ctx.master_w
        dy_2d = grad_out.reshape(-1, master_w.shape[0]).contiguous()
        dx = torch.matmul(dy_2d, master_w.to(dy_2d.dtype)).view(*grad_out.shape[:-1], master_w.shape[1])
        _accumulate_dw_inplace(master_w, dy_2d, x_2d)
        return dx, None


class _CudaSteLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, master_w: torch.Tensor, mode: str) -> torch.Tensor:
        pw = quantize_weight_cuda(master_w, mode)
        y = lowbit_matmul_cuda(x, pw)
        ctx.mode = mode
        ctx.master_w = master_w
        if master_w.numel() >= 4_000_000:
            ctx.pw = None
        else:
            pw.w_s_swizzled = None
            ctx.pw = pw
        ctx.save_for_backward(x.reshape(-1, x.shape[-1]))
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x_2d,) = ctx.saved_tensors
        master_w: torch.Tensor = ctx.master_w
        pw: PackedLowBitWeight = (
            ctx.pw if ctx.pw is not None else quantize_weight_cuda(master_w, ctx.mode, need_swizzled=False)
        )
        dy_2d = grad_out.reshape(-1, pw.n).contiguous()
        dx = packed_bwd_dx_cuda(dy_2d, pw).view(*grad_out.shape[:-1], pw.k)
        del pw
        _accumulate_dw_inplace(master_w, dy_2d, x_2d)
        return dx, None, None


class _CudaFrozenPackedLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, pw: PackedLowBitWeight) -> torch.Tensor:
        ctx.pw = pw
        ctx.orig_shape = x.shape
        return lowbit_matmul_cuda(x, pw)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        pw: PackedLowBitWeight = ctx.pw
        dy_2d = grad_out.reshape(-1, pw.n)
        dx = packed_bwd_dx_cuda(dy_2d, pw).view(*ctx.orig_shape)
        return dx, None


def cuda_ste_linear(x: torch.Tensor, master_w: torch.Tensor, mode: str) -> torch.Tensor:
    return _CudaSteLinearFn.apply(x, master_w, mode)


def cuda_frozen_packed_linear(x: torch.Tensor, pw: PackedLowBitWeight) -> torch.Tensor:
    return _CudaFrozenPackedLinearFn.apply(x, pw)


def initial_gpt_98m_weights(c: dict[str, Any]) -> tuple[dict[str, np.ndarray], str]:
    rng = np.random.default_rng(c["seed"])
    d, v = c["width"], c["vocab"]
    p: dict[str, np.ndarray] = {}

    def weight(name: str, shape: tuple[int, ...], std: float | None = None):
        p[name] = rng.standard_normal(shape, dtype=np.float32) * (c["init_std"] if std is None else std)

    weight("embedding", (v, d))
    weight("position", (c["max_context"], d))
    for i in range(c["layers"]):
        for name in ("norm1", "norm2"):
            p[f"{i}.{name}"] = np.ones(d, dtype=np.float32)
        weight(f"{i}.qkv", (3 * d, d))
        weight(f"{i}.proj", (d, d), c["init_std"] / math.sqrt(2 * c["layers"]))
        weight(f"{i}.up", (c["ffn_width"], d))
        weight(f"{i}.down", (d, c["ffn_width"]), c["init_std"] / math.sqrt(2 * c["layers"]))
    p["norm"] = np.ones(d, dtype=np.float32)
    weight("head", (v, d))
    checksum = hashlib.sha256()
    for name, a in p.items():
        checksum.update(name.encode())
        checksum.update(a.tobytes())
    return p, checksum.hexdigest()


def fused_gqa_decode_kv_attn(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    offset_buf: torch.Tensor,
) -> torch.Tensor:
    """Fused 1-launch M=1 KV-cache scatter + GQA Flash-Decode attention for B=1, S=1."""
    hq, hd = q.shape[1], q.shape[3]
    hk, cap = k_cache.shape[1], k_cache.shape[2]
    block_cap = triton.next_power_of_2(cap)
    out = torch.empty((1, 1, hq * hd), dtype=q.dtype, device=q.device)
    with torch.cuda.device(q.device):
        _gqa_decode_kv_attn_kernel[(hq,)](
            q,
            k_new,
            v_new,
            k_cache,
            v_cache,
            offset_buf,
            out,
            CAP=cap,
            BLOCK_CAP=block_cap,
            HQ=hq,
            HK=hk,
            HD=hd,
            SCALE=hd**-0.5,
            num_warps=4 if block_cap >= 128 else 2,
        )
    return out


def _rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), gamma, eps)


def spinup_gpu_clocks(device: torch.device) -> None:
    """Run ~120 ms of dense Tensor Core GEMM so Windows WDDM transitions P8 -> P0 boost clocks."""
    a = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    for _ in range(75):
        _ = torch.matmul(a, a)
    torch.cuda.synchronize(device)
    del a


def _approx_gelu(h: torch.Tensor) -> torch.Tensor:
    return F.gelu(h, approximate="tanh")


class CudaGPT:
    """98.3M GPT inference engine on Blackwell CUDA with static KV cache and CUDA Graph decode."""

    def __init__(self, source: dict[str, np.ndarray], cfg: dict[str, Any], case: str, device: torch.device):
        self.c = cfg
        self.case = case
        self.mode = case if case in LOWBIT_FORMATS else None
        self.device = device
        self.act_dtype = torch.float32 if case == "fp32" else torch.float16
        self.p: dict[str, Any] = {}
        for name, arr in source.items():
            t = torch.from_numpy(arr).to(device=device, dtype=self.act_dtype)
            if self.mode and t.ndim == 2:
                self.p[name] = quantize_weight_cuda(t, self.mode)
                del t
            else:
                self.p[name] = t

    def stored_weight_bytes(self) -> int:
        tot = 0
        for v in self.p.values():
            if isinstance(v, PackedLowBitWeight):
                tot += v.logical_stored_bytes()
            else:
                tot += v.numel() * v.element_size()
        return tot

    def _embed(self, name: str, idx: torch.Tensor) -> torch.Tensor:
        w = self.p[name]
        if isinstance(w, PackedLowBitWeight):
            return dequantize_embedding_rows(w, idx, self.act_dtype)
        return w[idx]

    def _linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self.p[name]
        if isinstance(w, PackedLowBitWeight):
            return lowbit_matmul_cuda(x, w)
        return F.linear(x, w)

    @torch.no_grad()
    def prefill(
        self, ids: torch.Tensor, *, capacity: int | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        c = self.c
        b, s = ids.shape
        cap = s if capacity is None else capacity
        d, h_cnt = c["width"], c["heads"]
        hd = d // h_cnt
        pos_idx = torch.arange(s, device=self.device, dtype=torch.int64)
        x = self._embed("embedding", ids) + self._embed("position", pos_idx)
        kv = []
        for i in range(c["layers"]):
            qkv = self._linear(_rms_norm(x, self.p[f"{i}.norm1"], c["norm_eps"]), f"{i}.qkv")
            qkv = qkv.view(b, s, 3, h_cnt, hd)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            k_buf = torch.zeros((b, h_cnt, cap, hd), dtype=self.act_dtype, device=self.device)
            v_buf = torch.zeros((b, h_cnt, cap, hd), dtype=self.act_dtype, device=self.device)
            k_buf[:, :, :s, :] = k
            v_buf[:, :, :s, :] = v
            kv.append((k_buf, v_buf))
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self._linear(attn.transpose(1, 2).reshape(b, s, d), f"{i}.proj")
            up = _approx_gelu(self._linear(_rms_norm(x, self.p[f"{i}.norm2"], c["norm_eps"]), f"{i}.up"))
            x = x + self._linear(up, f"{i}.down")
        logits = self._linear(_rms_norm(x[:, -1:, :], self.p["norm"], c["norm_eps"]), "head")
        return logits, {"kv": kv, "offset": s, "capacity": cap}

    @torch.no_grad()
    def _decode_one_static(
        self,
        token_buf: torch.Tensor,
        offset_buf: torch.Tensor,
        kv: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        c = self.c
        d, h_cnt = c["width"], c["heads"]
        hd = d // h_cnt
        x = self._embed("embedding", token_buf) + self._embed("position", offset_buf)
        for i in range(c["layers"]):
            qkv = self._linear(_rms_norm(x, self.p[f"{i}.norm1"], c["norm_eps"]), f"{i}.qkv")
            qkv = qkv.view(1, 1, 3, h_cnt, hd)
            q = qkv[:, :, 0].transpose(1, 2).contiguous()
            k_new = qkv[:, :, 1].transpose(1, 2).contiguous()
            v_new = qkv[:, :, 2].transpose(1, 2).contiguous()
            k_cache, v_cache = kv[i]
            attn_flat = fused_gqa_decode_kv_attn(q, k_new, v_new, k_cache, v_cache, offset_buf)
            x = x + self._linear(attn_flat, f"{i}.proj")
            up = _approx_gelu(self._linear(_rms_norm(x, self.p[f"{i}.norm2"], c["norm_eps"]), f"{i}.up"))
            x = x + self._linear(up, f"{i}.down")
        logits = self._linear(_rms_norm(x, self.p["norm"], c["norm_eps"]), "head")
        return logits[:, -1, :].argmax(dim=-1, keepdim=True)

    @torch.no_grad()
    def build_decode_cudagraph(self, capacity: int, max_decode_steps: int = 256) -> Any:
        """Capture a 1-step static-KV + fused GQA Flash-Decode + argmax CUDA Graph with zero Python ops in loop."""
        h_cnt = self.c["heads"]
        hd = self.c["width"] // h_cnt
        kv = [
            (
                torch.zeros((1, h_cnt, capacity, hd), dtype=self.act_dtype, device=self.device),
                torch.zeros((1, h_cnt, capacity, hd), dtype=self.act_dtype, device=self.device),
            )
            for _ in range(self.c["layers"])
        ]
        tok_buf = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        off_buf = torch.zeros((1,), dtype=torch.int64, device=self.device)
        step_buf = torch.zeros((1,), dtype=torch.int64, device=self.device)
        out_tokens = torch.zeros((max_decode_steps,), dtype=torch.int64, device=self.device)

        def graph_body():
            next_tok = self._decode_one_static(tok_buf, off_buf, kv)
            tok_buf.copy_(next_tok)
            out_tokens.scatter_(0, step_buf, next_tok.view(1))
            off_buf.add_(1)
            step_buf.add_(1)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                off_buf.fill_(8)
                step_buf.zero_()
                graph_body()
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        off_buf.fill_(8)
        step_buf.zero_()
        with torch.cuda.graph(g, stream=s):
            graph_body()

        def run_decode(first_token: torch.Tensor, prefill_state: dict[str, Any], num_tokens: int) -> torch.Tensor:
            for (dst_k, dst_v), (src_k, src_v) in zip(kv, prefill_state["kv"]):
                dst_k.copy_(src_k)
                dst_v.copy_(src_v)
            tok_buf.copy_(first_token)
            off_buf.fill_(int(prefill_state["offset"]))
            step_buf.zero_()
            for _ in range(num_tokens):
                g.replay()
            return out_tokens[:num_tokens]

        return run_decode


class CudaGPTTrainer:
    """Full-parameter FP32-master STE AdamW trainer for 98.3M GPT across all five formats."""

    def __init__(
        self,
        source: dict[str, np.ndarray],
        tokens_np: np.ndarray,
        cfg: dict[str, Any],
        case: str,
        device: torch.device,
        batch: int = 4,
    ):
        self.c = cfg
        self.case = case
        self.mode = case if case in LOWBIT_FORMATS else None
        self.device = device
        self.compute_dtype = torch.float32 if case == "fp32" else torch.float16
        self.loss_scale = float(cfg["fp16_loss_scale"]) if self.compute_dtype == torch.float16 else 1.0

        seq = cfg["train_sequence"]
        self.ids = torch.from_numpy(tokens_np[:batch, :seq].astype(np.int64)).to(device)
        self.targets = torch.from_numpy(tokens_np[:batch, 1 : seq + 1].astype(np.int64)).to(device)
        self.pos_idx = torch.arange(seq, device=device, dtype=torch.int64)

        self.params: dict[str, nn.Parameter] = {
            name: nn.Parameter(torch.from_numpy(arr).to(device=device, dtype=torch.float32))
            for name, arr in source.items()
        }
        for p in self.params.values():
            p.grad = torch.zeros_like(p)
        self.optimizer = torch.optim.AdamW(
            list(self.params.values()),
            lr=cfg["learning_rate"],
            betas=tuple(cfg["betas"]),
            eps=cfg["adam_eps"],
            weight_decay=cfg["weight_decay"],
            fused=True,
        )

    def assert_gradients_finite(self) -> None:
        grads = [p.grad for p in self.params.values() if p.grad is not None]
        assert len(grads) == len(self.params), "Missing parameter gradients"
        norms = torch._foreach_norm(grads)
        stacked = torch.stack(norms)
        assert bool(torch.isfinite(stacked).all().item()), "Non-finite parameter gradient detected"

    def step(self) -> float:
        c = self.c
        b, s = self.ids.shape
        d, h_cnt = c["width"], c["heads"]
        hd = d // h_cnt
        dt = self.compute_dtype

        def proj(x_in: torch.Tensor, name: str) -> torch.Tensor:
            w = self.params[name]
            if self.mode:
                return cuda_ste_linear(x_in, w, self.mode)
            if dt == torch.float16:
                return _CudaFp16MasterLinearFn.apply(x_in, w)
            return F.linear(x_in, w)

        self.optimizer.zero_grad(set_to_none=False)
        x = _CudaMasterEmbedFn.apply(self.ids, self.params["embedding"], dt) + _CudaMasterEmbedFn.apply(
            self.pos_idx, self.params["position"], dt
        )
        for i in range(c["layers"]):
            n1 = _rms_norm(x, self.params[f"{i}.norm1"].to(dt), c["norm_eps"])
            qkv = proj(n1, f"{i}.qkv").view(b, s, 3, h_cnt, hd)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + proj(attn.transpose(1, 2).reshape(b, s, d), f"{i}.proj")
            n2 = _rms_norm(x, self.params[f"{i}.norm2"].to(dt), c["norm_eps"])
            up = _approx_gelu(proj(n2, f"{i}.up"))
            x = x + proj(up, f"{i}.down")
        logits = proj(_rms_norm(x, self.params["norm"].to(dt), c["norm_eps"]), "head")
        loss = F.cross_entropy(logits.float().view(-1, c["vocab"]), self.targets.reshape(-1), reduction="mean")
        (loss * self.loss_scale).backward()
        if self.loss_scale != 1.0:
            inv = 1.0 / self.loss_scale
            with torch.no_grad():
                for p in self.params.values():
                    if p.grad is not None:
                        p.grad.mul_(inv)
        self.optimizer.step()
        torch.cuda.synchronize(self.device)
        return float(loss.detach().item())


def init_qwen_cuda(
    hf: dict[str, Any], seed: int, init_std: float, case: str, device: torch.device
) -> tuple[dict[str, Any], int, str]:
    """Stream-initialize Qwen3 parameter tensors on CUDA with deterministic RNG and SHA-256 checksum."""
    rng = np.random.default_rng(seed)
    checksum = hashlib.sha256()
    params: dict[str, Any] = {}
    mode = case if case in LOWBIT_FORMATS else None
    dtype = torch.float32 if case == "fp32" else torch.float16

    v = hf["vocab_size"]
    d = hf["hidden_size"]
    inter = hf["intermediate_size"]
    hq = hf["num_attention_heads"]
    hk = hf["num_key_value_heads"]
    hd = hf["head_dim"]

    shapes: list[tuple[str, tuple[int, ...]]] = [("model.embed_tokens.weight", (v, d))]
    for i in range(hf["num_hidden_layers"]):
        r = f"model.layers.{i}"
        shapes.extend([
            (f"{r}.self_attn.q_proj.weight", (hq * hd, d)),
            (f"{r}.self_attn.k_proj.weight", (hk * hd, d)),
            (f"{r}.self_attn.v_proj.weight", (hk * hd, d)),
            (f"{r}.self_attn.o_proj.weight", (d, hq * hd)),
            (f"{r}.self_attn.q_norm.weight", (hd,)),
            (f"{r}.self_attn.k_norm.weight", (hd,)),
            (f"{r}.mlp.gate_proj.weight", (inter, d)),
            (f"{r}.mlp.down_proj.weight", (d, inter)),
            (f"{r}.mlp.up_proj.weight", (inter, d)),
            (f"{r}.input_layernorm.weight", (d,)),
            (f"{r}.post_attention_layernorm.weight", (d,)),
        ])
    shapes.append(("model.norm.weight", (d,)))
    if not hf["tie_word_embeddings"]:
        shapes.append(("lm_head.weight", (v, d)))

    total_params = 0
    for name, shape in shapes:
        total_params += math.prod(shape)
        if len(shape) == 1:
            a = np.ones(shape, dtype=np.float32)
        else:
            a = rng.standard_normal(shape, dtype=np.float32) * init_std
        checksum.update(name.encode())
        checksum.update(memoryview(a))
        t = torch.from_numpy(a).to(device=device, dtype=dtype)
        del a
        if mode and len(shape) == 2:
            params[name] = quantize_weight_cuda(t, mode)
            del t
        else:
            params[name] = t
    gc.collect()
    torch.cuda.empty_cache()
    return params, total_params, checksum.hexdigest()


class CudaQwen3:
    """Packed QKV and Gate/Up Qwen3 inference engine on Blackwell CUDA with CUDA Graph decode."""

    def __init__(
        self,
        params: dict[str, Any],
        hf: dict[str, Any],
        case: str,
        device: torch.device,
        *,
        consume_params: bool = False,
    ):
        self.hf = hf
        self.case = case
        self.mode = case if case in LOWBIT_FORMATS else None
        self.device = device
        self.act_dtype = torch.float32 if case == "fp32" else torch.float16
        self.p = params if consume_params else dict(params)

        half = hf["head_dim"] // 2
        self.inv_freq = (
            float(hf["rope_theta"]) ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
        )

        for i in range(hf["num_hidden_layers"]):
            ap = f"model.layers.{i}.self_attn."
            qkv_parts = [self.p.pop(f"{ap}{k}.weight") for k in ("q_proj", "k_proj", "v_proj")]
            if self.mode:
                self.p[f"{ap}qkv_proj.weight"] = pack_split_weights_cuda(qkv_parts)
            else:
                self.p[f"{ap}qkv_proj.weight"] = torch.cat(qkv_parts, dim=0).contiguous()
            del qkv_parts

            mp = f"model.layers.{i}.mlp."
            gu_parts = [self.p.pop(f"{mp}{k}.weight") for k in ("gate_proj", "up_proj")]
            if self.mode:
                self.p[f"{mp}gate_up_proj.weight"] = pack_split_weights_cuda(gu_parts)
            else:
                self.p[f"{mp}gate_up_proj.weight"] = torch.cat(gu_parts, dim=0).contiguous()
            del gu_parts

        gc.collect()
        torch.cuda.empty_cache()

    def stored_weight_bytes(self) -> int:
        tot = 0
        for v in self.p.values():
            if isinstance(v, PackedLowBitWeight):
                tot += v.logical_stored_bytes()
            else:
                tot += v.numel() * v.element_size()
        return tot

    def _linear(self, x: torch.Tensor, key: str) -> torch.Tensor:
        w = self.p[key]
        if isinstance(w, PackedLowBitWeight):
            return lowbit_matmul_cuda(x, w)
        return F.linear(x, w)

    def _apply_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        angles = positions.to(torch.float32)[:, None] * self.inv_freq[None, :]
        cos = torch.cos(angles).to(x.dtype)[None, None, :, :]
        sin = torch.sin(angles).to(x.dtype)[None, None, :, :]
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

    @torch.no_grad()
    def prefill(
        self, ids: torch.Tensor, *, capacity: int | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        hf = self.hf
        b, s = ids.shape
        cap = s if capacity is None else capacity
        hq, hk, hd = hf["num_attention_heads"], hf["num_key_value_heads"], hf["head_dim"]
        q_dim, k_dim = hq * hd, hk * hd
        inter = hf["intermediate_size"]
        eps = hf["rms_norm_eps"]

        emb_w = self.p["model.embed_tokens.weight"]
        if isinstance(emb_w, PackedLowBitWeight):
            x = dequantize_embedding_rows(emb_w, ids, self.act_dtype)
        else:
            x = emb_w[ids]

        pos = torch.arange(s, device=self.device, dtype=torch.float32)
        kv = []
        for i in range(hf["num_hidden_layers"]):
            r = f"model.layers.{i}"
            h = _rms_norm(x, self.p[f"{r}.input_layernorm.weight"], eps)
            qkv = self._linear(h, f"{r}.self_attn.qkv_proj.weight")
            q, k, v = qkv[..., :q_dim], qkv[..., q_dim : q_dim + k_dim], qkv[..., q_dim + k_dim :]

            q = _rms_norm(q.view(b, s, hq, hd), self.p[f"{r}.self_attn.q_norm.weight"], eps).transpose(1, 2)
            k = _rms_norm(k.view(b, s, hk, hd), self.p[f"{r}.self_attn.k_norm.weight"], eps).transpose(1, 2)
            v = v.view(b, s, hk, hd).transpose(1, 2)
            q = self._apply_rope(q, pos)
            k = self._apply_rope(k, pos)

            k_buf = torch.zeros((b, hk, cap, hd), dtype=self.act_dtype, device=self.device)
            v_buf = torch.zeros((b, hk, cap, hd), dtype=self.act_dtype, device=self.device)
            k_buf[:, :, :s, :] = k
            v_buf[:, :, :s, :] = v
            kv.append((k_buf, v_buf))

            attn = F.scaled_dot_product_attention(q, k, v, is_causal=(s > 1), enable_gqa=True)
            x = x + self._linear(attn.transpose(1, 2).reshape(b, s, q_dim), f"{r}.self_attn.o_proj.weight")

            h_mlp = _rms_norm(x, self.p[f"{r}.post_attention_layernorm.weight"], eps)
            gu = self._linear(h_mlp, f"{r}.mlp.gate_up_proj.weight")
            gate, up = gu[..., :inter], gu[..., inter:]
            act = F.silu(gate) * up
            x = x + self._linear(act, f"{r}.mlp.down_proj.weight")

        last = _rms_norm(x[:, -1:, :], self.p["model.norm.weight"], eps)
        head_key = "model.embed_tokens.weight" if hf["tie_word_embeddings"] else "lm_head.weight"
        return self._linear(last, head_key), {"kv": kv, "offset": s, "capacity": cap}

    @torch.no_grad()
    def _decode_one_static(
        self,
        token_buf: torch.Tensor,
        offset_buf: torch.Tensor,
        kv: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        hf = self.hf
        hq, hk, hd = hf["num_attention_heads"], hf["num_key_value_heads"], hf["head_dim"]
        q_dim, k_dim = hq * hd, hk * hd
        inter = hf["intermediate_size"]
        eps = hf["rms_norm_eps"]

        emb_w = self.p["model.embed_tokens.weight"]
        if isinstance(emb_w, PackedLowBitWeight):
            x = dequantize_embedding_rows(emb_w, token_buf, self.act_dtype)
        else:
            x = emb_w[token_buf]

        for i in range(hf["num_hidden_layers"]):
            r = f"model.layers.{i}"
            h = _rms_norm(x, self.p[f"{r}.input_layernorm.weight"], eps)
            qkv = self._linear(h, f"{r}.self_attn.qkv_proj.weight")
            q, k_new, v_new = qkv[..., :q_dim], qkv[..., q_dim : q_dim + k_dim], qkv[..., q_dim + k_dim :]

            q = _rms_norm(q.view(1, 1, hq, hd), self.p[f"{r}.self_attn.q_norm.weight"], eps).transpose(1, 2)
            k_new = _rms_norm(k_new.view(1, 1, hk, hd), self.p[f"{r}.self_attn.k_norm.weight"], eps).transpose(1, 2)
            v_new = v_new.view(1, 1, hk, hd).transpose(1, 2).contiguous()
            q = self._apply_rope(q, offset_buf).contiguous()
            k_new = self._apply_rope(k_new, offset_buf).contiguous()

            k_cache, v_cache = kv[i]
            attn_flat = fused_gqa_decode_kv_attn(q, k_new, v_new, k_cache, v_cache, offset_buf)
            x = x + self._linear(attn_flat, f"{r}.self_attn.o_proj.weight")

            h_mlp = _rms_norm(x, self.p[f"{r}.post_attention_layernorm.weight"], eps)
            gu = self._linear(h_mlp, f"{r}.mlp.gate_up_proj.weight")
            act = F.silu(gu[..., :inter]) * gu[..., inter:]
            x = x + self._linear(act, f"{r}.mlp.down_proj.weight")

        last = _rms_norm(x, self.p["model.norm.weight"], eps)
        head_key = "model.embed_tokens.weight" if hf["tie_word_embeddings"] else "lm_head.weight"
        logits = self._linear(last, head_key)
        return logits[:, -1, :].argmax(dim=-1, keepdim=True)

    @torch.no_grad()
    def build_decode_cudagraph(self, capacity: int, max_decode_steps: int = 256) -> Any:
        hk = self.hf["num_key_value_heads"]
        hd = self.hf["head_dim"]
        kv = [
            (
                torch.zeros((1, hk, capacity, hd), dtype=self.act_dtype, device=self.device),
                torch.zeros((1, hk, capacity, hd), dtype=self.act_dtype, device=self.device),
            )
            for _ in range(self.hf["num_hidden_layers"])
        ]
        tok_buf = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        off_buf = torch.zeros((1,), dtype=torch.int64, device=self.device)
        step_buf = torch.zeros((1,), dtype=torch.int64, device=self.device)
        out_tokens = torch.zeros((max_decode_steps,), dtype=torch.int64, device=self.device)

        def graph_body():
            next_tok = self._decode_one_static(tok_buf, off_buf, kv)
            tok_buf.copy_(next_tok)
            out_tokens.scatter_(0, step_buf, next_tok.view(1))
            off_buf.add_(1)
            step_buf.add_(1)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                off_buf.fill_(8)
                step_buf.zero_()
                graph_body()
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        off_buf.fill_(8)
        step_buf.zero_()
        with torch.cuda.graph(g, stream=s):
            graph_body()

        def run_decode(first_token: torch.Tensor, prefill_state: dict[str, Any], num_tokens: int) -> torch.Tensor:
            for (dst_k, dst_v), (src_k, src_v) in zip(kv, prefill_state["kv"]):
                dst_k.copy_(src_k)
                dst_v.copy_(src_v)
            tok_buf.copy_(first_token)
            off_buf.fill_(int(prefill_state["offset"]))
            step_buf.zero_()
            for _ in range(num_tokens):
                g.replay()
            return out_tokens[:num_tokens]

        return run_decode


class CudaQwen3Trainer:
    """Full-parameter FP32-master STE and packed-base QLoRA trainer for Qwen3 on CUDA."""

    def __init__(
        self,
        hf: dict[str, Any],
        cfg: dict[str, Any],
        tokens_np: np.ndarray,
        *,
        case: str,
        device: torch.device,
        batch: int = 4,
        train_mode: str = "full",
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        preloaded_base: tuple[dict[str, Any], int, str] | None = None,
    ):
        self.hf = hf
        self.c = cfg
        self.case = case
        self.mode = case if case in LOWBIT_FORMATS else None
        self.device = device
        self.train_mode = train_mode
        self.compute_dtype = torch.float32 if case == "fp32" else torch.float16
        self.loss_scale = float(cfg["fp16_loss_scale"]) if self.compute_dtype == torch.float16 else 1.0

        seq = cfg["train_sequence"]
        self.ids = torch.from_numpy(tokens_np[:batch, :seq].astype(np.int64)).to(device)
        self.targets = torch.from_numpy(tokens_np[:batch, 1 : seq + 1].astype(np.int64)).to(device)

        half = hf["head_dim"] // 2
        inv_freq = float(hf["rope_theta"]) ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
        angles = torch.arange(seq, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
        self.rope_cos = torch.cos(angles).to(self.compute_dtype)[None, None, :, :]
        self.rope_sin = torch.sin(angles).to(self.compute_dtype)[None, None, :, :]

        self.frozen: dict[str, PackedLowBitWeight] = {}
        self.master: dict[str, nn.Parameter] = {}

        if train_mode == "full":
            raw_params, self.param_count, self.weights_sha256 = init_qwen_cuda(
                hf, cfg["seed"], cfg["init_std"], "fp32", device
            )
            for k, t in raw_params.items():
                self.master[k] = nn.Parameter(t)
            del raw_params
        else:
            assert self.mode is not None, "qlora requires mxfp8, mxfp4, or nvfp4"
            if preloaded_base is not None:
                base_params, self.param_count, self.weights_sha256 = preloaded_base
            else:
                base_params, self.param_count, self.weights_sha256 = init_qwen_cuda(
                    hf, cfg["seed"], cfg["init_std"], case, device
                )
            self._lora_scale = lora_alpha / lora_rank
            gen = torch.Generator(device=device)
            gen.manual_seed(100)
            for k, v in base_params.items():
                if isinstance(v, PackedLowBitWeight):
                    self.frozen[k] = v
                else:
                    self.master[k] = nn.Parameter(v.detach().clone().to(torch.float32))
            if preloaded_base is None:
                del base_params
            for i in range(hf["num_hidden_layers"]):
                r = f"model.layers.{i}"
                for proj in (
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ):
                    pw = self.frozen[f"{r}.{proj}.weight"]
                    la = torch.randn((lora_rank, pw.k), generator=gen, device=device, dtype=torch.float32) * (
                        1.0 / math.sqrt(pw.k)
                    )
                    lb = torch.zeros((pw.n, lora_rank), device=device, dtype=torch.float32)
                    self.master[f"{r}.{proj}.lora_a"] = nn.Parameter(la)
                    self.master[f"{r}.{proj}.lora_b"] = nn.Parameter(lb)

        self.trainable_param_count = sum(p.numel() for p in self.master.values())
        self.optimizer = torch.optim.AdamW(
            list(self.master.values()),
            lr=cfg["learning_rate"],
            betas=tuple(cfg["betas"]),
            eps=cfg["adam_eps"],
            weight_decay=cfg["weight_decay"],
            fused=True,
        )
        for p in self.master.values():
            p.grad = torch.zeros_like(p)
            self.optimizer.state[p] = {
                "step": torch.tensor(0.0, dtype=torch.float32, device=device),
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
            }

    def _apply_rope_train(self, x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * self.rope_cos - x2 * self.rope_sin, x1 * self.rope_sin + x2 * self.rope_cos), dim=-1)

    def assert_gradients_finite(self) -> None:
        grads = [p.grad for p in self.master.values() if p.grad is not None]
        assert len(grads) == len(self.master), "Missing parameter gradients"
        norms = torch._foreach_norm(grads)
        stacked = torch.stack(norms)
        assert bool(torch.isfinite(stacked).all().item()), "Non-finite parameter gradient detected"

    def step(self) -> float:
        hf = self.hf
        b, s = self.ids.shape
        hq, hk, hd = hf["num_attention_heads"], hf["num_key_value_heads"], hf["head_dim"]
        eps = hf["rms_norm_eps"]
        dt = self.compute_dtype

        def proj(x_in: torch.Tensor, prefix: str) -> torch.Tensor:
            if self.train_mode == "full":
                w = self.master[f"{prefix}.weight"]
                if self.mode:
                    return cuda_ste_linear(x_in, w, self.mode)
                if dt == torch.float16:
                    return _CudaFp16MasterLinearFn.apply(x_in, w)
                return F.linear(x_in, w)
            base = cuda_frozen_packed_linear(x_in, self.frozen[f"{prefix}.weight"])
            la = self.master[f"{prefix}.lora_a"].to(dt)
            lb = self.master[f"{prefix}.lora_b"].to(dt)
            return base + F.linear(F.linear(x_in, la), lb) * self._lora_scale

        self.optimizer.zero_grad(set_to_none=False)
        if self.train_mode == "full":
            x = _CudaMasterEmbedFn.apply(self.ids, self.master["model.embed_tokens.weight"], dt)
        else:
            x = dequantize_embedding_rows(self.frozen["model.embed_tokens.weight"], self.ids, dt)

        for i in range(hf["num_hidden_layers"]):
            r = f"model.layers.{i}"
            h = _rms_norm(x, self.master[f"{r}.input_layernorm.weight"].to(dt), eps)
            q = _rms_norm(proj(h, f"{r}.self_attn.q_proj").view(b, s, hq, hd), self.master[f"{r}.self_attn.q_norm.weight"].to(dt), eps).transpose(1, 2)
            k = _rms_norm(proj(h, f"{r}.self_attn.k_proj").view(b, s, hk, hd), self.master[f"{r}.self_attn.k_norm.weight"].to(dt), eps).transpose(1, 2)
            v = proj(h, f"{r}.self_attn.v_proj").view(b, s, hk, hd).transpose(1, 2)
            q = self._apply_rope_train(q)
            k = self._apply_rope_train(k)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            x = x + proj(attn.transpose(1, 2).reshape(b, s, hq * hd), f"{r}.self_attn.o_proj")
            h_mlp = _rms_norm(x, self.master[f"{r}.post_attention_layernorm.weight"].to(dt), eps)
            act = F.silu(proj(h_mlp, f"{r}.mlp.gate_proj")) * proj(h_mlp, f"{r}.mlp.up_proj")
            x = x + proj(act, f"{r}.mlp.down_proj")

        x = _rms_norm(x, self.master["model.norm.weight"].to(dt), eps)
        head_prefix = "model.embed_tokens" if hf["tie_word_embeddings"] else "lm_head"
        if self.train_mode == "full":
            logits = proj(x, head_prefix)
        else:
            logits = cuda_frozen_packed_linear(x, self.frozen[f"{head_prefix}.weight"])

        loss = F.cross_entropy(logits.view(-1, hf["vocab_size"]), self.targets.reshape(-1), reduction="mean").float()
        (loss * self.loss_scale).backward()
        if self.loss_scale != 1.0:
            inv = 1.0 / self.loss_scale
            with torch.no_grad():
                for p in self.master.values():
                    if p.grad is not None:
                        p.grad.mul_(inv)
        self.optimizer.step()
        torch.cuda.synchronize(self.device)
        return float(loss.detach().item())


def run_self_test(device: torch.device) -> dict[str, Any]:
    """Verify every Triton and cuBLASLt kernel numerically against an FP32 reference."""
    torch.manual_seed(42)
    results: dict[str, Any] = {}
    x_gemm = (torch.randn((64, 512), device=device, dtype=torch.float32) * 0.2).to(torch.float16)
    x_qmv = x_gemm[:1].clone()
    w_src = (torch.randn((384, 512), device=device, dtype=torch.float32) * 0.05).to(torch.float16)
    y_ref_gemm = F.linear(x_gemm.float(), w_src.float())
    y_ref_qmv = F.linear(x_qmv.float(), w_src.float())

    max_expected = {"mxfp8": 0.05, "mxfp4": 0.22, "nvfp4": 0.16}
    for mode in LOWBIT_FORMATS:
        pw = quantize_weight_cuda(w_src, mode)
        y_gemm = lowbit_matmul_cuda(x_gemm, pw).float()
        y_qmv = lowbit_matmul_cuda(x_qmv, pw).float()
        err_gemm = float(torch.linalg.norm(y_gemm - y_ref_gemm) / torch.linalg.norm(y_ref_gemm))
        err_qmv = float(torch.linalg.norm(y_qmv - y_ref_qmv) / torch.linalg.norm(y_ref_qmv))

        dy = (torch.randn((64, 384), device=device, dtype=torch.float32) * 0.1).to(torch.float16)
        dx_ref = torch.matmul(dy.float(), w_src.float())
        dx_triton = packed_bwd_dx_cuda(dy, pw).float()
        err_dx = float(torch.linalg.norm(dx_triton - dx_ref) / torch.linalg.norm(dx_ref))

        assert err_gemm < max_expected[mode], f"{mode} GEMM err too high: {err_gemm}"
        assert err_qmv < max_expected[mode], f"{mode} QMV err too high: {err_qmv}"
        assert err_dx < max_expected[mode], f"{mode} BWD dX err too high: {err_dx}"

        w_k64 = (torch.randn((100, 64), device=device, dtype=torch.float32) * 0.1).to(torch.float16)
        pw_k64 = quantize_weight_cuda(w_k64, mode)
        x_m1_k64 = (torch.randn((1, 64), device=device, dtype=torch.float32) * 0.2).to(torch.float16)
        x_m13_k64 = (torch.randn((13, 64), device=device, dtype=torch.float32) * 0.2).to(torch.float16)
        dy_m13_k64 = (torch.randn((13, 100), device=device, dtype=torch.float32) * 0.1).to(torch.float16)
        e_qmv_k64 = float(
            torch.linalg.norm(lowbit_matmul_cuda(x_m1_k64, pw_k64).float() - F.linear(x_m1_k64.float(), w_k64.float()))
            / torch.linalg.norm(F.linear(x_m1_k64.float(), w_k64.float()))
        )
        e_gemm_k64 = float(
            torch.linalg.norm(lowbit_matmul_cuda(x_m13_k64, pw_k64).float() - F.linear(x_m13_k64.float(), w_k64.float()))
            / torch.linalg.norm(F.linear(x_m13_k64.float(), w_k64.float()))
        )
        e_dx_k64 = float(
            torch.linalg.norm(packed_bwd_dx_cuda(dy_m13_k64, pw_k64).float() - (dy_m13_k64.float() @ w_k64.float()))
            / torch.linalg.norm(dy_m13_k64.float() @ w_k64.float())
        )
        assert e_qmv_k64 < max_expected[mode], f"{mode} K=64 N=100 QMV err too high: {e_qmv_k64}"
        assert e_gemm_k64 < max_expected[mode], f"{mode} M=13 N=100 K=64 GEMM err too high: {e_gemm_k64}"
        assert e_dx_k64 < max_expected[mode], f"{mode} M=13 N=100 K=64 BWD dX err too high: {e_dx_k64}"

        results[mode] = {
            "gemm_rel_err": round(err_gemm, 5),
            "qmv_rel_err": round(err_qmv, 5),
            "bwd_dx_rel_err": round(err_dx, 5),
            "edge_m13_n100_k64_gemm_err": round(e_gemm_k64, 5),
        }

    w_nv48 = (torch.randn((36, 48), device=device, dtype=torch.float32) * 0.1).to(torch.float16)
    pw_nv48 = quantize_weight_cuda(w_nv48, "nvfp4")
    ids_48 = torch.tensor([0, 5, 19], device=device, dtype=torch.int64)
    dq_48 = dequantize_embedding_rows(pw_nv48, ids_48, torch.float16).float()
    assert float(torch.linalg.norm(dq_48 - w_nv48[ids_48].float()) / torch.linalg.norm(w_nv48[ids_48].float())) < 0.16
    x_48 = (torch.randn((17, 48), device=device, dtype=torch.float32) * 0.2).to(torch.float16)
    assert (
        float(
            torch.linalg.norm(lowbit_matmul_cuda(x_48, pw_nv48).float() - F.linear(x_48.float(), w_nv48.float()))
            / torch.linalg.norm(F.linear(x_48.float(), w_nv48.float()))
        )
        < 0.16
    )
    g_part = quantize_weight_cuda((torch.randn((64, 64), device=device) * 0.05).half(), "nvfp4")
    u_part = quantize_weight_cuda((torch.randn((64, 64), device=device) * 1.50).half(), "nvfp4")
    gu_pack = pack_split_weights_cuda([g_part, u_part])
    assert gu_pack.logical_stored_bytes() == g_part.logical_stored_bytes() + u_part.logical_stored_bytes()
    x_gu = torch.randn((17, 64), device=device, dtype=torch.float16)
    y_gu_cat = torch.cat([lowbit_matmul_cuda(x_gu, g_part), lowbit_matmul_cuda(x_gu, u_part)], dim=-1)
    assert torch.allclose(lowbit_matmul_cuda(x_gu, gu_pack), y_gu_cat, atol=1e-3, rtol=1e-3)
    assert torch.allclose(
        lowbit_matmul_cuda(x_gu[:1], gu_pack),
        torch.cat([lowbit_matmul_cuda(x_gu[:1], g_part), lowbit_matmul_cuda(x_gu[:1], u_part)], dim=-1),
        atol=1e-3,
        rtol=1e-3,
    )

    q_t = torch.randn((1, 32, 1, 128), device=device, dtype=torch.float16)
    kc_t = torch.randn((1, 8, 192, 128), device=device, dtype=torch.float16)
    vc_t = torch.randn((1, 8, 192, 128), device=device, dtype=torch.float16)
    kn_t = torch.randn((1, 8, 1, 128), device=device, dtype=torch.float16)
    vn_t = torch.randn((1, 8, 1, 128), device=device, dtype=torch.float16)
    off_t = torch.tensor([135], dtype=torch.int64, device=device)

    kc_ref = kc_t.clone()
    vc_ref = vc_t.clone()
    kc_ref[:, :, 135:136, :] = kn_t
    vc_ref[:, :, 135:136, :] = vn_t
    att_ref = F.scaled_dot_product_attention(
        q_t.float(), kc_ref[:, :, :136, :].float(), vc_ref[:, :, :136, :].float(), enable_gqa=True
    ).transpose(1, 2).reshape(1, 1, 4096)
    att_fused = fused_gqa_decode_kv_attn(q_t, kn_t, vn_t, kc_t, vc_t, off_t).float()
    gqa_err = float(torch.linalg.norm(att_fused - att_ref) / torch.linalg.norm(att_ref))
    assert gqa_err < 1e-3, f"Fused GQA decode error too high: {gqa_err}"
    assert torch.equal(kc_t[:, :, 135:136, :], kn_t) and torch.equal(vc_t[:, :, 135:136, :], vn_t)
    results["fused_gqa_decode_rel_err"] = round(gqa_err, 6)

    spinup_gpu_clocks(device)
    x_bw = torch.randn((1, 4096), device=device, dtype=torch.float16)
    w_bw = (torch.randn((24576, 4096), device=device, dtype=torch.float32) * 0.02).to(torch.float16)
    qmv_bw: dict[str, float] = {}
    for mode in LOWBIT_FORMATS:
        pw_bw = quantize_weight_cuda(w_bw, mode)
        for _ in range(8):
            _ = lowbit_matmul_cuda(x_bw, pw_bw)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(40):
            _ = lowbit_matmul_cuda(x_bw, pw_bw)
        torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) / 40
        qmv_bw[f"{mode}_gbps"] = round(pw_bw.logical_stored_bytes() / dt / 1e9, 1)
        del pw_bw
    del x_bw, w_bw
    torch.cuda.empty_cache()
    results["qmv_24576x4096_bw"] = qmv_bw
    print(f"[Self-Test {device}] PASS: {json.dumps(results)}", flush=True)
    return results


def benchmark_98m_cuda(
    device: torch.device,
    cases: list[str],
    warmup: int,
    repeats: int,
    decode_repeats: int,
    train_repeats: int,
    peak_bw_gbps: float | None,
) -> dict[str, Any]:
    cfg = load_json_or_default("config.json", DEFAULT_GPT_98M_CFG)
    source, weights_sha = initial_gpt_98m_weights(cfg)
    tokens = np.random.default_rng(cfg["token_seed"]).integers(
        0, cfg["vocab"], size=(max(cfg["train_batches"]), cfg["max_context"]), dtype=np.int32
    )
    tok_gpu = torch.from_numpy(tokens.astype(np.int64)).to(device)

    ref_model = CudaGPT(source, cfg, case="fp32", device=device)
    ref_logits, _ = ref_model.prefill(tok_gpu[:1, : cfg["check_tokens"]])
    torch.cuda.synchronize(device)
    ref_np = ref_logits.float().cpu().numpy().astype(np.float64)
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    out_cases: dict[str, Any] = {}
    for case in cases:
        torch.cuda.reset_peak_memory_stats(device)
        model = CudaGPT(source, cfg, case=case, device=device)
        wb = model.stored_weight_bytes()
        chk_logits, _ = model.prefill(tok_gpu[:1, : cfg["check_tokens"]])
        torch.cuda.synchronize(device)
        chk_np = chk_logits.float().cpu().numpy().astype(np.float64)
        rel_err = float(np.linalg.norm(chk_np - ref_np) / np.linalg.norm(ref_np))

        _, st_chk = model.prefill(tok_gpu[:1, : cfg["check_tokens"] - 1], capacity=cfg["check_tokens"])
        off_chk = torch.tensor([cfg["check_tokens"] - 1], dtype=torch.int64, device=device)
        _ = model._decode_one_static(tok_gpu[:1, cfg["check_tokens"] - 1 : cfg["check_tokens"]], off_chk, st_chk["kv"])
        del st_chk

        spinup_gpu_clocks(device)
        p_ids = tok_gpu[:1, :512]
        for _ in range(warmup):
            l, st = model.prefill(p_ids, capacity=512)
            del l, st
        torch.cuda.synchronize(device)
        p_samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            l, st = model.prefill(p_ids, capacity=512)
            torch.cuda.synchronize(device)
            p_samples.append(time.perf_counter() - t0)
            del l, st

        d_ids = tok_gpu[:1, : cfg["decode_prompt"]]
        cap = cfg["decode_prompt"] + cfg["decode_tokens"]
        decode_runner = model.build_decode_cudagraph(cap)
        d_samples = []
        for rep in range(2 + decode_repeats):
            l, st = model.prefill(d_ids, capacity=cap)
            first = l[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = decode_runner(first, st, cfg["decode_tokens"])
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            if rep >= 2:
                d_samples.append(dt)
            del l, st, first

        inf_peak_mib = torch.cuda.max_memory_allocated(device) / (2**20)
        del decode_runner, model
        gc.collect()
        torch.cuda.empty_cache()

        entry: dict[str, Any] = {
            "weights_sha256": weights_sha,
            "stored_weight_mib": round(wb / (2**20), 2),
            "inference_peak_cuda_mib": round(inf_peak_mib, 1),
            "relative_rms_logit_error_vs_fp32": round(rel_err, 6),
            "prefill_512": summarize(p_samples, 512),
            "decode_64_cudagraph": summarize(d_samples, cfg["decode_tokens"]),
            "decode_effective_gbps": round((wb * cfg["decode_tokens"]) / float(np.median(d_samples)) / 1e9, 1),
        }
        if peak_bw_gbps:
            entry["decode_peak_bw_efficiency_pct"] = round(
                100.0 * entry["decode_effective_gbps"] / peak_bw_gbps, 1
            )

        if train_repeats > 0:
            spinup_gpu_clocks(device)
            torch.cuda.reset_peak_memory_stats(device)
            trainer = CudaGPTTrainer(source, tokens, cfg, case=case, device=device, batch=4)
            t_samples = []
            losses = []
            for i in range(warmup + train_repeats):
                checked = i in (0, warmup + train_repeats - 1)
                t0 = time.perf_counter()
                loss_val = trainer.step()
                dt = time.perf_counter() - t0
                if checked:
                    trainer.assert_gradients_finite()
                losses.append(loss_val)
                if i >= warmup:
                    t_samples.append(dt)
            peak_train_mib = torch.cuda.max_memory_allocated(device) / (2**20)
            entry["training_b4_seq128"] = {
                **summarize(t_samples, 4 * cfg["train_sequence"]),
                "loss_first": round(losses[0], 4),
                "loss_last": round(losses[-1], 4),
                "peak_cuda_mib": round(peak_train_mib, 1),
            }
            del trainer
            gc.collect()
            torch.cuda.empty_cache()

        out_cases[case] = entry
        tr_str = (
            f" | train={entry['training_b4_seq128']['tokens_per_second']:7.0f} tok/s "
            f"(loss {entry['training_b4_seq128']['loss_first']:.3f}->{entry['training_b4_seq128']['loss_last']:.3f})"
            if "training_b4_seq128" in entry
            else ""
        )
        print(
            f"[{device} 98M {case:5s}] weights={entry['stored_weight_mib']:5.1f} MiB | "
            f"err={rel_err*100:5.2f}% | prefill={entry['prefill_512']['tokens_per_second']:7.0f} tok/s | "
            f"decode={entry['decode_64_cudagraph']['tokens_per_second']:6.0f} tok/s{tr_str}",
            flush=True,
        )
    return {c: out_cases[c] for c in cases if c in out_cases}


@torch.no_grad()
def compute_qwen_fp32_reference_streaming(
    hf: dict[str, Any], seed: int, init_std: float, ids_16: torch.Tensor, device: torch.device
) -> np.ndarray:
    """Stream FP32 Qwen3 reference logits one layer at a time on CUDA."""
    rng = np.random.default_rng(seed)
    v, d, inter = hf["vocab_size"], hf["hidden_size"], hf["intermediate_size"]
    hq, hk, hd = hf["num_attention_heads"], hf["num_key_value_heads"], hf["head_dim"]
    eps = hf["rms_norm_eps"]
    b, s = ids_16.shape
    half = hd // 2
    inv_freq = float(hf["rope_theta"]) ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
    angles = torch.arange(s, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]

    def next_2d(shape: tuple[int, int]) -> np.ndarray:
        return rng.standard_normal(shape, dtype=np.float32) * init_std

    emb_np = next_2d((v, d))
    ids_cpu = ids_16.cpu().numpy()
    x = torch.from_numpy(emb_np[ids_cpu]).to(device=device, dtype=torch.float32)
    if not hf["tie_word_embeddings"]:
        del emb_np

    for _ in range(hf["num_hidden_layers"]):
        wq = torch.from_numpy(next_2d((hq * hd, d))).to(device)
        wk = torch.from_numpy(next_2d((hk * hd, d))).to(device)
        wv = torch.from_numpy(next_2d((hk * hd, d))).to(device)
        wo = torch.from_numpy(next_2d((d, hq * hd))).to(device)
        qn = torch.ones((hd,), dtype=torch.float32, device=device)
        kn = torch.ones((hd,), dtype=torch.float32, device=device)
        wg = torch.from_numpy(next_2d((inter, d))).to(device)
        wd = torch.from_numpy(next_2d((d, inter))).to(device)
        wu = torch.from_numpy(next_2d((inter, d))).to(device)
        iln = torch.ones((d,), dtype=torch.float32, device=device)
        pln = torch.ones((d,), dtype=torch.float32, device=device)

        h = _rms_norm(x, iln, eps)
        q = _rms_norm(F.linear(h, wq).view(b, s, hq, hd), qn, eps).transpose(1, 2)
        k = _rms_norm(F.linear(h, wk).view(b, s, hk, hd), kn, eps).transpose(1, 2)
        vt = F.linear(h, wv).view(b, s, hk, hd).transpose(1, 2)
        q = torch.cat((q[..., :half] * cos - q[..., half:] * sin, q[..., :half] * sin + q[..., half:] * cos), dim=-1)
        k = torch.cat((k[..., :half] * cos - k[..., half:] * sin, k[..., :half] * sin + k[..., half:] * cos), dim=-1)
        attn = F.scaled_dot_product_attention(q, k, vt, is_causal=True, enable_gqa=True)
        x = x + F.linear(attn.transpose(1, 2).reshape(b, s, hq * hd), wo)
        hm = _rms_norm(x, pln, eps)
        x = x + F.linear(F.silu(F.linear(hm, wg)) * F.linear(hm, wu), wd)
        del wq, wk, wv, wo, qn, kn, wg, wd, wu, iln, pln

    last = _rms_norm(x[:, -1:, :], torch.ones((d,), dtype=torch.float32, device=device), eps)
    head_np = emb_np if hf["tie_word_embeddings"] else next_2d((v, d))
    chunks = []
    for start in range(0, v, 16384):
        w_c = torch.from_numpy(head_np[start : min(start + 16384, v)]).to(device)
        chunks.append(F.linear(last, w_c))
        del w_c
    out = torch.cat(chunks, dim=-1).cpu().numpy().astype(np.float64)
    del head_np, chunks, last, x
    gc.collect()
    torch.cuda.empty_cache()
    return out


def benchmark_qwen_cuda(
    device: torch.device,
    model_size: str,
    cases: list[str],
    train_mode: str,
    warmup: int,
    repeats: int,
    decode_repeats: int,
    train_repeats: int,
    peak_bw_gbps: float | None,
) -> dict[str, Any]:
    cfg = load_json_or_default("qwen/configs/measurement.json", DEFAULT_QWEN_MEAS_CFG)
    hf = load_json_or_default(f"qwen/configs/qwen3-{model_size}.json", DEFAULT_QWEN_HF[model_size])

    max_len = max(max(cfg["prompt_lengths"]), cfg["decode_prompt"] + cfg["decode_tokens"], cfg["train_sequence"] + 1)
    tokens = np.random.default_rng(cfg["token_seed"]).integers(
        0, hf["vocab_size"], size=(max(cfg["train_batches"]), max_len), dtype=np.int32
    )
    tok_gpu = torch.from_numpy(tokens.astype(np.int64)).to(device)
    ref_np = compute_qwen_fp32_reference_streaming(
        hf, cfg["seed"], cfg["init_std"], tok_gpu[:1, : cfg["reference_tokens"]], device
    )

    total_vram_bytes = torch.cuda.get_device_properties(device).total_memory
    out_cases: dict[str, Any] = {}
    _case_rank = {"mxfp4": 0, "nvfp4": 1, "mxfp8": 2, "fp16": 3, "fp32": 4}
    exec_cases = sorted(cases, key=lambda c: _case_rank.get(c, 99))

    for case in exec_cases:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        run_qlora_first = (train_mode == "qlora") and (case in LOWBIT_FORMATS) and (train_repeats > 0)
        qlora_result: dict[str, Any] | None = None

        try:
            params, param_count, sha = init_qwen_cuda(hf, cfg["seed"], cfg["init_std"], case, device)
            if run_qlora_first:
                batch_sz = 2 if model_size == "8b" else 4
                torch.cuda.reset_peak_memory_stats(device)
                try:
                    trainer = CudaQwen3Trainer(
                        hf,
                        cfg,
                        tokens,
                        case=case,
                        device=device,
                        batch=batch_sz,
                        train_mode="qlora",
                        lora_rank=16,
                        preloaded_base=(params, param_count, sha),
                    )
                    gc.collect()
                    torch.cuda.empty_cache()
                    spinup_gpu_clocks(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    t_samples = []
                    losses = []
                    for i in range(warmup + train_repeats):
                        checked = i in (0, warmup + train_repeats - 1)
                        t0 = time.perf_counter()
                        loss_val = trainer.step()
                        dt = time.perf_counter() - t0
                        if checked:
                            trainer.assert_gradients_finite()
                        losses.append(loss_val)
                        if i >= warmup:
                            t_samples.append(dt)
                    train_peak_gib = torch.cuda.max_memory_allocated(device) / (2**30)
                    qlora_result = {
                        "status": "ok",
                        "mode": "qlora",
                        "batch": batch_sz,
                        "sequence": cfg["train_sequence"],
                        "trainable_parameters": trainer.trainable_param_count,
                        **summarize(t_samples, batch_sz * cfg["train_sequence"]),
                        "loss_first": round(losses[0], 4),
                        "loss_last": round(losses[-1], 4),
                        "peak_cuda_gib": round(train_peak_gib, 3),
                    }
                    del trainer
                except torch.cuda.OutOfMemoryError as oom:
                    qlora_result = {
                        "status": "oom_exceeded_vram",
                        "mode": "qlora",
                        "batch": batch_sz,
                        "sequence": cfg["train_sequence"],
                        "device_vram_gib": round(total_vram_bytes / (2**30), 2),
                        "error": str(oom).splitlines()[0],
                    }
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            model = CudaQwen3(params, hf, case=case, device=device)
            del params
            gc.collect()
            torch.cuda.empty_cache()

            wb = model.stored_weight_bytes()
            rel_err = None
            if ref_np is not None:
                chk, _ = model.prefill(tok_gpu[:1, : cfg["reference_tokens"]])
                torch.cuda.synchronize(device)
                c_np = chk.float().cpu().numpy().astype(np.float64)
                rel_err = float(np.linalg.norm(c_np - ref_np) / np.linalg.norm(ref_np))
                del chk

            spinup_gpu_clocks(device)
            p_ids = tok_gpu[:1, :512]
            for _ in range(warmup):
                l, st = model.prefill(p_ids, capacity=512)
                del l, st
            torch.cuda.synchronize(device)
            p_samples = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                l, st = model.prefill(p_ids, capacity=512)
                torch.cuda.synchronize(device)
                p_samples.append(time.perf_counter() - t0)
                del l, st

            d_ids = tok_gpu[:1, : cfg["decode_prompt"]]
            cap = cfg["decode_prompt"] + cfg["decode_tokens"]
            decode_runner = model.build_decode_cudagraph(cap)
            d_samples = []
            for rep in range(1 + decode_repeats):
                l, st = model.prefill(d_ids, capacity=cap)
                first = l[:, -1, :].argmax(dim=-1, keepdim=True)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                _ = decode_runner(first, st, cfg["decode_tokens"])
                torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                if rep >= 1:
                    d_samples.append(dt)
                del l, st, first

            inf_peak_gib = torch.cuda.max_memory_allocated(device) / (2**30)
            del decode_runner, model
            gc.collect()
            torch.cuda.empty_cache()

            med_d = float(np.median(d_samples))
            bw_gbps = (wb * cfg["decode_tokens"]) / med_d / 1e9
            entry: dict[str, Any] = {
                "status": "ok",
                "parameters": param_count,
                "weights_sha256": sha,
                "stored_weight_gib": round(wb / (2**30), 3),
                "inference_peak_cuda_gib": round(inf_peak_gib, 3),
                "relative_rms_logit_error_vs_fp32": round(rel_err, 6) if rel_err is not None else None,
                "prefill_512": summarize(p_samples, 512),
                "decode_64_cudagraph": summarize(d_samples, cfg["decode_tokens"]),
                "decode_effective_weight_bw_gbps": round(bw_gbps, 1),
            }
            if peak_bw_gbps:
                entry["decode_peak_bw_efficiency_pct"] = round(100.0 * bw_gbps / peak_bw_gbps, 1)
        except torch.cuda.OutOfMemoryError as oom:
            gc.collect()
            torch.cuda.empty_cache()
            entry = {
                "status": "oom_exceeded_vram",
                "device_vram_gib": round(total_vram_bytes / (2**30), 2),
                "error": str(oom).splitlines()[0],
            }
            out_cases[case] = entry
            print(f"[{device} Qwen-{model_size} {case:5s}] INFERENCE OOM on {entry['device_vram_gib']} GiB VRAM", flush=True)
            continue

        if qlora_result is not None:
            entry["training"] = qlora_result
        out_cases[case] = entry
        if not (train_mode == "full" and model_size == "1.7b" and train_repeats > 0):
            tr_info = entry.get("training")
            if tr_info and tr_info.get("status") == "ok":
                tr_msg = f" | train({train_mode})={tr_info['tokens_per_second']:.1f} tok/s [{tr_info['peak_cuda_gib']:.2f} GiB]"
            elif tr_info:
                tr_msg = f" | train({train_mode})=OOM (>{tr_info['device_vram_gib']:.1f} GiB)"
            else:
                tr_msg = ""
            err_msg = f"err={entry['relative_rms_logit_error_vs_fp32']*100:5.2f}% | " if entry["relative_rms_logit_error_vs_fp32"] is not None else ""
            eff_msg = f", {entry.get('decode_peak_bw_efficiency_pct', 0):.1f}% peak BW" if peak_bw_gbps else ""
            print(
                f"[{device} Qwen-{model_size} {case:5s}] {entry['stored_weight_gib']:5.2f} GiB | {err_msg}"
                f"prefill={entry['prefill_512']['tokens_per_second']:7.1f} tok/s | "
                f"decode={entry['decode_64_cudagraph']['tokens_per_second']:5.1f} tok/s "
                f"({entry['decode_effective_weight_bw_gbps']:.0f} GB/s{eff_msg}){tr_msg}",
                flush=True,
            )

    if train_mode == "full" and model_size == "1.7b" and train_repeats > 0:
        for case in exec_cases:
            entry = out_cases.get(case)
            if not entry or entry.get("status") != "ok":
                continue
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            batch_sz = 4
            try:
                trainer = CudaQwen3Trainer(
                    hf, cfg, tokens, case=case, device=device, batch=batch_sz, train_mode=train_mode, lora_rank=16
                )
                gc.collect()
                torch.cuda.empty_cache()
                spinup_gpu_clocks(device)
                torch.cuda.reset_peak_memory_stats(device)
                t_samples = []
                losses = []
                for i in range(warmup + train_repeats):
                    checked = i in (0, warmup + train_repeats - 1)
                    t0 = time.perf_counter()
                    loss_val = trainer.step()
                    dt = time.perf_counter() - t0
                    if checked:
                        trainer.assert_gradients_finite()
                    losses.append(loss_val)
                    if i >= warmup:
                        t_samples.append(dt)
                train_peak_gib = torch.cuda.max_memory_allocated(device) / (2**30)
                entry["training"] = {
                    "status": "ok",
                    "mode": train_mode,
                    "batch": batch_sz,
                    "sequence": cfg["train_sequence"],
                    "trainable_parameters": trainer.trainable_param_count,
                    **summarize(t_samples, batch_sz * cfg["train_sequence"]),
                    "loss_first": round(losses[0], 4),
                    "loss_last": round(losses[-1], 4),
                    "peak_cuda_gib": round(train_peak_gib, 3),
                }
                del trainer
            except torch.cuda.OutOfMemoryError as oom:
                entry["training"] = {
                    "status": "oom_exceeded_vram",
                    "mode": train_mode,
                    "batch": batch_sz,
                    "sequence": cfg["train_sequence"],
                    "device_vram_gib": round(total_vram_bytes / (2**30), 2),
                    "error": str(oom).splitlines()[0],
                }
            gc.collect()
            torch.cuda.empty_cache()

            tr_info = entry.get("training")
            if tr_info and tr_info.get("status") == "ok":
                tr_msg = f" | train({train_mode})={tr_info['tokens_per_second']:.1f} tok/s [{tr_info['peak_cuda_gib']:.2f} GiB]"
            elif tr_info:
                tr_msg = f" | train({train_mode})=OOM (>{tr_info['device_vram_gib']:.1f} GiB)"
            else:
                tr_msg = ""
            err_msg = f"err={entry['relative_rms_logit_error_vs_fp32']*100:5.2f}% | " if entry["relative_rms_logit_error_vs_fp32"] is not None else ""
            eff_msg = f", {entry.get('decode_peak_bw_efficiency_pct', 0):.1f}% peak BW" if peak_bw_gbps else ""
            print(
                f"[{device} Qwen-{model_size} {case:5s}] {entry['stored_weight_gib']:5.2f} GiB | {err_msg}"
                f"prefill={entry['prefill_512']['tokens_per_second']:7.1f} tok/s | "
                f"decode={entry['decode_64_cudagraph']['tokens_per_second']:5.1f} tok/s "
                f"({entry['decode_effective_weight_bw_gbps']:.0f} GB/s{eff_msg}){tr_msg}",
                flush=True,
            )
    return {c: out_cases[c] for c in cases if c in out_cases}


class NVMLPowerSampler:
    """NVML ctypes sampler for GPU board power, cumulative energy, and SM clock frequency."""

    _NVML_CLOCK_SM = 0

    def __init__(
        self,
        device: torch.device,
        physical_gpu_index: int | None = None,
        *,
        nvml_lib: Any = None,
        device_uuid_override: str | None = None,
    ) -> None:
        self._device = device
        self._nvml: Any = None
        self._nvml_initialized = False
        self._handle = ctypes.c_void_p()
        self._avail = False
        self.device_uuid: str | None = None
        self.power_limit_w: float | None = None

        if device_uuid_override is not None:
            raw_u = device_uuid_override.strip()
            if raw_u:
                self.device_uuid = raw_u if raw_u.startswith(("GPU-", "MIG-")) else f"GPU-{raw_u}"
        elif device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            if hasattr(props, "uuid") and props.uuid is not None:
                raw_u = str(props.uuid).strip()
                if raw_u:
                    self.device_uuid = raw_u if raw_u.startswith(("GPU-", "MIG-")) else f"GPU-{raw_u}"

        if nvml_lib is not None:
            if nvml_lib.nvmlInit_v2() == 0:
                self._nvml = nvml_lib
                self._nvml_initialized = True
        else:
            for lib_name in ("nvml.dll", "libnvidia-ml.so.1", "libnvidia-ml.so"):
                try:
                    lib = ctypes.CDLL(lib_name)
                    if lib.nvmlInit_v2() == 0:
                        self._nvml = lib
                        self._nvml_initialized = True
                        break
                except OSError:
                    continue

        if self._nvml is None:
            return

        self._bind_signatures()

        got_handle = False
        if self.device_uuid is not None and hasattr(self._nvml, "nvmlDeviceGetHandleByUUID"):
            rc = self._nvml.nvmlDeviceGetHandleByUUID(
                self.device_uuid.encode("ascii", errors="replace"), ctypes.byref(self._handle)
            )
            got_handle = (rc == 0) and bool(self._handle.value)
        if not got_handle and hasattr(self._nvml, "nvmlDeviceGetHandleByIndex_v2"):
            idx = physical_gpu_index if physical_gpu_index is not None else (device.index or 0)
            self._handle = ctypes.c_void_p()
            rc = self._nvml.nvmlDeviceGetHandleByIndex_v2(int(idx), ctypes.byref(self._handle))
            got_handle = (rc == 0) and bool(self._handle.value)

        if got_handle and self._handle.value:
            self._avail = True
            lim_mw = ctypes.c_uint32()
            if (
                hasattr(self._nvml, "nvmlDeviceGetPowerManagementLimit")
                and self._nvml.nvmlDeviceGetPowerManagementLimit(self._handle, ctypes.byref(lim_mw)) == 0
            ):
                self.power_limit_w = round(lim_mw.value / 1000.0, 2)

    def _bind_signatures(self) -> None:
        lib = self._nvml
        if not isinstance(lib, ctypes.CDLL):
            return
        if hasattr(lib, "nvmlDeviceGetHandleByUUID"):
            lib.nvmlDeviceGetHandleByUUID.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByUUID.restype = ctypes.c_int
        if hasattr(lib, "nvmlDeviceGetHandleByIndex_v2"):
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        if hasattr(lib, "nvmlDeviceGetPowerManagementLimit"):
            lib.nvmlDeviceGetPowerManagementLimit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            lib.nvmlDeviceGetPowerManagementLimit.restype = ctypes.c_int
        if hasattr(lib, "nvmlDeviceGetPowerUsage"):
            lib.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
        if hasattr(lib, "nvmlDeviceGetTotalEnergyConsumption"):
            lib.nvmlDeviceGetTotalEnergyConsumption.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
            lib.nvmlDeviceGetTotalEnergyConsumption.restype = ctypes.c_int
        if hasattr(lib, "nvmlDeviceGetClockInfo"):
            lib.nvmlDeviceGetClockInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.nvmlDeviceGetClockInfo.restype = ctypes.c_int
        if hasattr(lib, "nvmlShutdown"):
            lib.nvmlShutdown.argtypes = []
            lib.nvmlShutdown.restype = ctypes.c_int

    def read_power_w(self) -> float | None:
        if self._avail and hasattr(self._nvml, "nvmlDeviceGetPowerUsage"):
            mw = ctypes.c_uint32()
            if self._nvml.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(mw)) == 0:
                return mw.value / 1000.0
        if self._device.type == "cuda" and hasattr(torch.cuda, "power_draw"):
            try:
                return float(torch.cuda.power_draw(self._device)) / 1000.0
            except Exception:
                return None
        return None

    def read_total_energy_mj(self) -> int | None:
        if self._avail and hasattr(self._nvml, "nvmlDeviceGetTotalEnergyConsumption"):
            mj = ctypes.c_ulonglong()
            if self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle, ctypes.byref(mj)) == 0:
                return int(mj.value)
        return None

    def read_sm_clock_mhz(self) -> int | None:
        if self._avail and hasattr(self._nvml, "nvmlDeviceGetClockInfo"):
            clk = ctypes.c_uint32()
            if self._nvml.nvmlDeviceGetClockInfo(self._handle, self._NVML_CLOCK_SM, ctypes.byref(clk)) == 0:
                return int(clk.value)
        return None

    def close(self) -> None:
        if getattr(self, "_nvml_initialized", False) and self._nvml is not None:
            if hasattr(self._nvml, "nvmlShutdown"):
                self._nvml.nvmlShutdown()
            self._nvml_initialized = False
            self._avail = False
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def measure_sustained_nvml_window(
    step_fn,
    *,
    tokens_per_step: int,
    sampler: NVMLPowerSampler,
    device: torch.device,
    min_duration_s: float = 2.8,
    min_steps: int = 4,
) -> dict[str, Any]:
    """Run `step_fn` continuously for `>= min_duration_s` while integrating NVML energy (`mJ`) & polling `mW`/`MHz`."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize(device)
    stop_evt = threading.Event()
    polled_tw: list[tuple[float, float]] = []
    polled_clk: list[int] = []

    def _poller() -> None:
        while not stop_evt.is_set():
            ts = time.perf_counter()
            pw = sampler.read_power_w()
            ck = sampler.read_sm_clock_mhz()
            if pw is not None:
                polled_tw.append((ts, pw))
            if ck is not None:
                polled_clk.append(ck)
            stop_evt.wait(0.02)

    poll_thread = threading.Thread(target=_poller, daemon=True)
    e0_mj = sampler.read_total_energy_mj()
    t_begin = time.perf_counter()
    poll_thread.start()

    step_times: list[float] = []
    try:
        while (len(step_times) < min_steps) or ((time.perf_counter() - t_begin) < min_duration_s):
            t0 = time.perf_counter()
            step_fn()
            if is_cuda:
                torch.cuda.synchronize(device)
            step_times.append(time.perf_counter() - t0)
    finally:
        stop_evt.set()
        poll_thread.join(timeout=1.0)

    t_end = time.perf_counter()
    elapsed_s = t_end - t_begin
    e1_mj = sampler.read_total_energy_mj()

    energy_w = None
    energy_j = None
    if e0_mj is not None and e1_mj is not None and e1_mj > e0_mj and elapsed_s > 0:
        energy_j = (e1_mj - e0_mj) / 1000.0
        energy_w = energy_j / elapsed_s

    polled_w = [pw for _, pw in polled_tw]
    trapezoidal_j: float | None = None
    if polled_tw and elapsed_s > 0:
        pts = [(t_begin, polled_tw[0][1]), *polled_tw, (t_end, polled_tw[-1][1])]
        trap_acc = 0.0
        for (ta, pa), (tb, pb) in zip(pts, pts[1:]):
            if tb > ta:
                trap_acc += 0.5 * (pa + pb) * (tb - ta)
        trapezoidal_j = trap_acc

    polled_mean_w = (
        (trapezoidal_j / elapsed_s)
        if (trapezoidal_j is not None and elapsed_s > 0)
        else (statistics.mean(polled_w) if polled_w else None)
    )
    polled_peak_w = max(polled_w) if polled_w else None
    board_w = energy_w if (energy_w is not None and energy_w > 1.0) else polled_mean_w
    effective_energy_j = energy_j if (energy_j is not None and energy_j > 0.0) else trapezoidal_j

    steady_clk = polled_clk[max(0, len(polled_clk) // 6) :] if polled_clk else []
    med_clk = round(float(statistics.median(steady_clk)), 1) if steady_clk else None

    timing = summarize(step_times, tokens_per_step)
    tok_s = float(timing["tokens_per_second"])
    return {
        **timing,
        "sustained_window_s": round(elapsed_s, 3),
        "nvml_energy_j": round(effective_energy_j, 3) if effective_energy_j is not None else None,
        "nvml_energy_source": (
            "nvmlDeviceGetTotalEnergyConsumption"
            if (energy_j is not None and energy_j > 0.0)
            else ("nvmlDeviceGetPowerUsage_trapezoidal" if trapezoidal_j is not None else None)
        ),
        "nvml_energy_avg_power_w": round(energy_w, 2) if energy_w is not None else None,
        "nvml_polled_avg_power_w": round(polled_mean_w, 2) if polled_mean_w is not None else None,
        "nvml_polled_peak_power_w": round(polled_peak_w, 2) if polled_peak_w is not None else None,
        "board_power_w": round(board_w, 2) if board_w is not None else None,
        "active_sm_clock_mhz": med_clk,
        "tok_per_s_per_watt": round(tok_s / board_w, 3) if (board_w and board_w > 0) else None,
        "mj_per_token": round(1000.0 * board_w / tok_s, 2) if (board_w and board_w > 0) else None,
    }


@torch.no_grad()
def init_qwen_gpu_seeded_cuda(
    hf: dict[str, Any], seed: int, init_std: float, case: str, device: torch.device
) -> tuple[dict[str, Any], int, str]:
    """Fast GPU-seeded Qwen3 parameter stream initializer (initializes 8B/32B directly on GPU in ~1-2s)."""
    mode = case if case in LOWBIT_FORMATS else None
    dtype = torch.float32 if case == "fp32" else torch.float16
    v, d, inter = hf["vocab_size"], hf["hidden_size"], hf["intermediate_size"]
    hq, hk, hd = hf["num_attention_heads"], hf["num_key_value_heads"], hf["head_dim"]

    shapes: list[tuple[str, tuple[int, ...]]] = [("model.embed_tokens.weight", (v, d))]
    for i in range(hf["num_hidden_layers"]):
        r = f"model.layers.{i}"
        shapes.extend([
            (f"{r}.self_attn.q_proj.weight", (hq * hd, d)),
            (f"{r}.self_attn.k_proj.weight", (hk * hd, d)),
            (f"{r}.self_attn.v_proj.weight", (hk * hd, d)),
            (f"{r}.self_attn.o_proj.weight", (d, hq * hd)),
            (f"{r}.self_attn.q_norm.weight", (hd,)),
            (f"{r}.self_attn.k_norm.weight", (hd,)),
            (f"{r}.mlp.gate_proj.weight", (inter, d)),
            (f"{r}.mlp.down_proj.weight", (d, inter)),
            (f"{r}.mlp.up_proj.weight", (inter, d)),
            (f"{r}.input_layernorm.weight", (d,)),
            (f"{r}.post_attention_layernorm.weight", (d,)),
        ])
    shapes.append(("model.norm.weight", (d,)))
    if not hf["tie_word_embeddings"]:
        shapes.append(("lm_head.weight", (v, d)))

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    params: dict[str, Any] = {}
    total_params = 0
    for name, shape in shapes:
        total_params += math.prod(shape)
        if len(shape) == 1:
            params[name] = torch.ones(shape, dtype=dtype, device=device)
            continue
        arr = torch.empty(shape, dtype=torch.float16, device=device)
        arr.normal_(mean=0.0, std=init_std, generator=gen)
        if mode is not None:
            need_swiz = name != "model.embed_tokens.weight" or bool(hf["tie_word_embeddings"])
            params[name] = quantize_weight_cuda(arr, mode, need_swizzled=need_swiz)
            del arr
        elif dtype == torch.float32:
            params[name] = arr.float()
            del arr
        else:
            params[name] = arr
    tag = hashlib.sha256(f"gpu_seeded:{seed}:{init_std}:{total_params}".encode()).hexdigest()
    return params, total_params, tag


@torch.no_grad()
def measure_cuda_stream_bandwidth(device: torch.device) -> dict[str, Any]:
    """Measure out-of-L2 (`512 MiB` >> `96 MB` RTX 5090 L2) GDDR7 device-to-device copy & pure-read GB/s."""
    spinup_gpu_clocks(device)
    n_elems = (512 * 1024 * 1024) // 4
    srcs = [torch.randn((n_elems,), dtype=torch.float32, device=device) for _ in range(2)]
    dsts = [torch.empty_like(s) for s in srcs]
    torch.cuda.synchronize(device)

    for _ in range(4):
        for d_buf, s_buf in zip(dsts, srcs):
            d_buf.copy_(s_buf)
    torch.cuda.synchronize(device)

    copy_ts = []
    for _ in range(12):
        t0 = time.perf_counter()
        for d_buf, s_buf in zip(dsts, srcs):
            d_buf.copy_(s_buf)
        torch.cuda.synchronize(device)
        copy_ts.append((time.perf_counter() - t0) / len(srcs))

    for _ in range(4):
        _ = [torch.sum(s_buf) for s_buf in srcs]
    torch.cuda.synchronize(device)
    read_ts = []
    for _ in range(12):
        t0 = time.perf_counter()
        _ = [torch.sum(s_buf) for s_buf in srcs]
        torch.cuda.synchronize(device)
        read_ts.append((time.perf_counter() - t0) / len(srcs))

    nbytes = srcs[0].numel() * srcs[0].element_size()
    del srcs, dsts
    torch.cuda.empty_cache()

    med_copy = statistics.median(copy_ts)
    med_read = statistics.median(read_ts)
    return {
        "buffer_mib": round(nbytes / (2**20), 1),
        "buffer_bytes": nbytes,
        "stream_copy_read_plus_write_gbps": round((2.0 * nbytes) / med_copy / 1e9, 1),
        "stream_copy_median_ms": round(med_copy * 1e3, 3),
        "stream_pure_read_gbps": round(float(nbytes) / med_read / 1e9, 1),
        "stream_pure_read_median_ms": round(med_read * 1e3, 3),
    }


@torch.no_grad()
def measure_cuda_chained_gemm_ceilings(device: torch.device, sampler: NVMLPowerSampler) -> dict[str, Any]:
    """Measure 8-batched Qwen3-8B layer GEMM ceilings at M=512 and M=2048 on Blackwell Tensor Cores."""
    spinup_gpu_clocks(device)
    shapes = [
        ("qkv_6144x4096", 6144, 4096),
        ("o_4096x4096", 4096, 4096),
        ("gate_up_24576x4096", 24576, 4096),
        ("down_4096x12288", 4096, 12288),
    ]
    batch_ops = 8
    results: dict[str, Any] = {"batch_ops_per_sync": batch_ops, "by_m": {}}

    for m_val in (512, 2048):
        m_key = f"M_{m_val}"
        results["by_m"][m_key] = {}
        for mode in ("fp16", "mxfp8", "mxfp4", "nvfp4"):
            per_shape: dict[str, Any] = {}
            layer_flops = 0.0
            layer_dyn_s = 0.0
            layer_tc_s = 0.0
            clocks_seen: list[int] = []

            for sname, n, k in shapes:
                ws: list[Any] = []
                for _ in range(batch_ops):
                    w16 = (torch.randn((n, k), device=device, dtype=torch.float16) * 0.02).contiguous()
                    if mode == "fp16":
                        ws.append(w16)
                    elif mode == "nvfp4" and sname == "qkv_6144x4096":
                        ws.append(
                            pack_split_weights_cuda([
                                quantize_weight_cuda(w16[:4096], "nvfp4"),
                                quantize_weight_cuda(w16[4096:5120], "nvfp4"),
                                quantize_weight_cuda(w16[5120:], "nvfp4"),
                            ])
                        )
                        del w16
                    elif mode == "nvfp4" and sname == "gate_up_24576x4096":
                        ws.append(
                            pack_split_weights_cuda([
                                quantize_weight_cuda(w16[:12288], "nvfp4"),
                                quantize_weight_cuda(w16[12288:], "nvfp4"),
                            ])
                        )
                        del w16
                    else:
                        ws.append(quantize_weight_cuda(w16, mode))
                        del w16

                x16 = (torch.randn((m_val, k), device=device, dtype=torch.float16) * 0.1).contiguous()
                torch.cuda.synchronize(device)

                def _run_dyn() -> None:
                    for wt in ws:
                        if mode == "fp16":
                            _ = F.linear(x16, wt)
                        else:
                            _ = lowbit_matmul_cuda(x16, wt)

                for _ in range(3):
                    _run_dyn()
                torch.cuda.synchronize(device)
                iters = 10 if m_val == 512 else 6
                dyn_ts = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    _run_dyn()
                    torch.cuda.synchronize(device)
                    dyn_ts.append((time.perf_counter() - t0) / batch_ops)
                ck = sampler.read_sm_clock_mhz()
                if ck is not None:
                    clocks_seen.append(ck)

                if mode == "fp16":
                    tc_ts = dyn_ts
                else:
                    with torch.cuda.device(device):
                        if mode == "mxfp8":
                            xq = torch.empty((m_val, k), dtype=torch.float8_e4m3fn, device=device)
                            xs_sw, n_ct = _alloc_swizzled_u8(m_val, k // 32, device)
                            _quantize_mxfp8_kernel[(ceil_div(m_val, 32), k // 32)](
                                x16, xq, xs_sw, xs_sw, m_val, K=k, NUM_COL_TILES=n_ct,
                                WRITE_UNSWIZZLED=False, WRITE_SWIZZLED=True, BM=32,
                            )
                            xs_view = xs_sw.view(torch.float8_e8m0fnu)

                            def _run_tc() -> None:
                                for wt in ws:
                                    _ = F.scaled_mm(
                                        xq, wt.w_q.t(), xs_view, F.ScalingType.BlockWise1x32,
                                        wt.w_s_swizzled, F.ScalingType.BlockWise1x32,
                                        F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.SWIZZLE_32_4_4,
                                        output_dtype=torch.float16,
                                    )
                        elif mode == "mxfp4":
                            xq = torch.empty((m_val, k // 2), dtype=torch.uint8, device=device)
                            xs = torch.empty((m_val, k // 32), dtype=torch.uint8, device=device)
                            _quantize_mxfp4_kernel[(ceil_div(m_val, 32), k // 32)](x16, xq, xs, m_val, K=k, BM=32)
                            y_out = torch.empty((m_val, n), dtype=torch.float16, device=device)

                            def _run_tc() -> None:
                                for wt in ws:
                                    _mxfp4_dot_scaled_gemm_kernel[(ceil_div(m_val, 128) * ceil_div(n, 128),)](
                                        xq, xs, wt.w_q, wt.w_s, y_out, m_val, n, K=k,
                                        BM=128, BN=128, BK=128, num_warps=4, num_stages=3,
                                    )
                        else:
                            amax = fast_amax_f32(x16)
                            xq_u8 = torch.empty((m_val, k // 2), dtype=torch.uint8, device=device)
                            xs_sw, n_ct = _alloc_swizzled_e4m3(m_val, k // 16, device)
                            x_gs = torch.empty((), dtype=torch.float32, device=device)
                            _quantize_nvfp4_2stage_kernel[(ceil_div(m_val, 32), k // 16)](
                                x16, amax, xq_u8, xs_sw, xs_sw, x_gs, m_val, K=k, NUM_COL_TILES=n_ct,
                                WRITE_UNSWIZZLED=False, WRITE_SWIZZLED=True, BM=32,
                            )
                            xq_fp4 = xq_u8.view(torch.float4_e2m1fn_x2)

                            def _run_tc() -> None:
                                for wt in ws:
                                    parts_iter = [sub for _, _, sub in wt.split_parts] if wt.split_parts else [wt]
                                    for sub in parts_iter:
                                        _ = F.scaled_mm(
                                            xq_fp4, sub.w_q.t(), [xs_sw, x_gs],
                                            [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                                            [sub.w_s_swizzled, sub.global_scale],
                                            [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                                            [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                                            [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                                            output_dtype=torch.float16,
                                        )

                        for _ in range(3):
                            _run_tc()
                        torch.cuda.synchronize(device)
                        tc_ts = []
                        for _ in range(iters):
                            t0 = time.perf_counter()
                            _run_tc()
                            torch.cuda.synchronize(device)
                            tc_ts.append((time.perf_counter() - t0) / batch_ops)

                med_dyn = statistics.median(dyn_ts)
                med_tc = statistics.median(tc_ts)
                op_flops = 2.0 * m_val * n * k
                per_shape[sname] = {
                    "dynamic_linear_median_ms": round(med_dyn * 1e3, 3),
                    "dynamic_linear_tflops": round(op_flops / med_dyn / 1e12, 2),
                    "pure_tensor_core_median_ms": round(med_tc * 1e3, 3),
                    "pure_tensor_core_tflops": round(op_flops / med_tc / 1e12, 2),
                }
                layer_flops += op_flops
                layer_dyn_s += med_dyn
                layer_tc_s += med_tc
                del ws, x16
                gc.collect()
                torch.cuda.empty_cache()

            results["by_m"][m_key][mode] = {
                "shapes": per_shape,
                "active_sm_clock_mhz": round(float(statistics.median(clocks_seen)), 1) if clocks_seen else None,
                "qwen8b_layer_dynamic_ms": round(layer_dyn_s * 1e3, 3),
                "qwen8b_36layer_dynamic_linear_tflops": round(layer_flops / layer_dyn_s / 1e12, 2),
                "qwen8b_layer_pure_tensor_core_ms": round(layer_tc_s * 1e3, 3),
                "qwen8b_36layer_pure_tensor_core_tflops": round(layer_flops / layer_tc_s / 1e12, 2),
            }
    return results


def run_roofline_and_power_cuda(
    device: torch.device, physical_gpu_index: int | None, min_duration_s: float = 2.8
) -> dict[str, Any]:
    """Run GDDR7 STREAM, 8-batched Blackwell GEMM ceilings, and sustained Qwen3-8B NVML power telemetry."""
    sampler = NVMLPowerSampler(device, physical_gpu_index=physical_gpu_index)
    try:
        return _run_roofline_and_power_cuda_inner(device, sampler, min_duration_s)
    finally:
        sampler.close()


def _run_roofline_and_power_cuda_inner(
    device: torch.device, sampler: NVMLPowerSampler, min_duration_s: float
) -> dict[str, Any]:
    idle_w = sampler.read_power_w()
    idle_clk = sampler.read_sm_clock_mhz()

    print(
        f"[{device} Roofline+Power] NVML uuid={sampler.device_uuid} limit={sampler.power_limit_w}W "
        f"idle={idle_w:.2f}W @ {idle_clk} MHz" if idle_w is not None else f"[{device} Roofline+Power] NVML init",
        flush=True,
    )
    stream_bw = measure_cuda_stream_bandwidth(device)
    print(f"  STREAM: {json.dumps(stream_bw)}", flush=True)

    chained_gemm = measure_cuda_chained_gemm_ceilings(device, sampler)
    for mk, mv in chained_gemm["by_m"].items():
        s_dyn = {fmt: d["qwen8b_36layer_dynamic_linear_tflops"] for fmt, d in mv.items()}
        s_tc = {fmt: d["qwen8b_36layer_pure_tensor_core_tflops"] for fmt, d in mv.items()}
        print(f"  Chained GEMM {mk}: dynamic_linear={s_dyn} | pure_tc={s_tc}", flush=True)

    cfg = load_json_or_default("qwen/configs/measurement.json", DEFAULT_QWEN_MEAS_CFG)
    hf = load_json_or_default("qwen/configs/qwen3-8b.json", DEFAULT_QWEN_HF["8b"])
    max_len = max(512, cfg["decode_prompt"] + cfg["decode_tokens"], cfg["train_sequence"] + 1)
    tokens_np = np.random.default_rng(cfg["token_seed"]).integers(
        0, hf["vocab_size"], size=(4, max_len), dtype=np.int32
    )
    tok_gpu = torch.from_numpy(tokens_np.astype(np.int64)).to(device)
    total_vram_gib = round(torch.cuda.get_device_properties(device).total_memory / (2**30), 2)

    live_q8: dict[str, Any] = {}
    for case in ("mxfp4", "nvfp4", "mxfp8", "fp16"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            params, pcnt, sha = init_qwen_gpu_seeded_cuda(hf, cfg["seed"], cfg["init_std"], case, device)

            qlora_entry: dict[str, Any] | None = None
            if case in LOWBIT_FORMATS:
                trainer = CudaQwen3Trainer(
                    hf, cfg, tokens_np, case=case, device=device, batch=2,
                    train_mode="qlora", lora_rank=16, preloaded_base=(params, pcnt, sha),
                )
                gc.collect()
                torch.cuda.empty_cache()
                spinup_gpu_clocks(device)
                for _ in range(2):
                    _ = trainer.step()
                qlora_entry = measure_sustained_nvml_window(
                    trainer.step,
                    tokens_per_step=2 * cfg["train_sequence"],
                    sampler=sampler,
                    device=device,
                    min_duration_s=min_duration_s,
                    min_steps=5,
                )
                qlora_entry["status"] = "ok"
                qlora_entry["peak_cuda_gib"] = round(torch.cuda.max_memory_allocated(device) / (2**30), 3)
                del trainer
                gc.collect()
                torch.cuda.empty_cache()

            model = CudaQwen3(params, hf, case=case, device=device, consume_params=True)
            del params
            gc.collect()
            torch.cuda.empty_cache()
            wb = model.stored_weight_bytes()

            spinup_gpu_clocks(device)
            p_ids = tok_gpu[:1, :512]
            for _ in range(2):
                l, st = model.prefill(p_ids, capacity=512)
                del l, st
            torch.cuda.synchronize(device)

            def _pf_step() -> None:
                l_p, st_p = model.prefill(p_ids, capacity=512)
                del l_p, st_p

            pf_entry = measure_sustained_nvml_window(
                _pf_step, tokens_per_step=512, sampler=sampler, device=device,
                min_duration_s=min_duration_s, min_steps=8,
            )

            d_ids = tok_gpu[:1, : cfg["decode_prompt"]]
            cap = cfg["decode_prompt"] + cfg["decode_tokens"]
            decode_runner = model.build_decode_cudagraph(cap)
            l_d, st_base = model.prefill(d_ids, capacity=cap)
            first_tok = l_d[:, -1, :].argmax(dim=-1, keepdim=True)
            _ = decode_runner(first_tok, st_base, cfg["decode_tokens"])
            torch.cuda.synchronize(device)

            def _dec_step() -> None:
                _ = decode_runner(first_tok, st_base, cfg["decode_tokens"])

            dec_entry = measure_sustained_nvml_window(
                _dec_step, tokens_per_step=cfg["decode_tokens"], sampler=sampler, device=device,
                min_duration_s=min_duration_s, min_steps=6,
            )

            inf_peak_gib = round(torch.cuda.max_memory_allocated(device) / (2**30), 3)
            del l_d, st_base, first_tok, decode_runner, model
            gc.collect()
            torch.cuda.empty_cache()

            c_out: dict[str, Any] = {
                "status": "ok",
                "parameters": pcnt,
                "stored_weight_bytes": wb,
                "stored_weight_gib": round(wb / (2**30), 3),
                "inference_peak_cuda_gib": inf_peak_gib,
                "prefill_512": pf_entry,
                "decode_64_cudagraph": dec_entry,
                "decode_effective_weight_bw_gbps": round(
                    (float(dec_entry["tokens_per_second"]) * wb) / 1e9, 1
                ),
            }
            if qlora_entry is not None:
                c_out["qlora_b2_seq128_r16"] = qlora_entry
            live_q8[case] = c_out
            ql_msg = (
                f" | qlora={qlora_entry['tokens_per_second']:.1f} tok/s ({qlora_entry['board_power_w']}W)"
                if qlora_entry is not None
                else ""
            )
            print(
                f"  [LivePower 8B {case:5s}] prefill={pf_entry['tokens_per_second']:7.1f} tok/s "
                f"({pf_entry['board_power_w']}W, {pf_entry['mj_per_token']} mJ/tok, {pf_entry['active_sm_clock_mhz']} MHz) | "
                f"decode={dec_entry['tokens_per_second']:5.1f} tok/s "
                f"({dec_entry['board_power_w']}W, {dec_entry['mj_per_token']} mJ/tok){ql_msg}",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as oom:
            err_line = str(oom).splitlines()[0]
            oom.__traceback__ = None
            gc.collect()
            torch.cuda.empty_cache()
            live_q8[case] = {
                "status": "oom_exceeded_vram",
                "device_vram_gib": total_vram_gib,
                "error": err_line,
            }
            print(f"  [LivePower 8B {case:5s}] OOM on {total_vram_gib} GiB VRAM", flush=True)

    ordered_q8 = {c: live_q8[c] for c in ("fp16", "mxfp8", "mxfp4", "nvfp4") if c in live_q8}
    return {
        "nvml_device_uuid": sampler.device_uuid,
        "nvml_power_limit_w": sampler.power_limit_w,
        "idle_power_w": round(idle_w, 2) if idle_w is not None else None,
        "idle_sm_clock_mhz": idle_clk,
        "stream_bandwidth": stream_bw,
        "chained_gemm_ceilings": chained_gemm,
        "qwen8b_live_power": ordered_q8,
    }


def run_capacity_frontier_cuda(device: torch.device) -> dict[str, Any]:
    """Evaluate Qwen3-32B unified-memory vs discrete-VRAM capacity tiers on CUDA."""
    hf = DEFAULT_QWEN_HF["32b"]
    cfg = load_json_or_default("qwen/configs/measurement.json", DEFAULT_QWEN_MEAS_CFG)
    total_vram_bytes = torch.cuda.get_device_properties(device).total_memory
    total_vram_gib = round(total_vram_bytes / (2**30), 2)
    usable_cap_gib = round(0.95 * total_vram_bytes / (2**30), 2)
    tokens_np = np.random.default_rng(1701).integers(0, hf["vocab_size"], size=(4, 513), dtype=np.int32)
    tok_gpu = torch.from_numpy(tokens_np.astype(np.int64)).to(device)

    tiers: dict[str, Any] = {}

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        params4, pcnt4, _ = init_qwen_gpu_seeded_cuda(hf, 20261113, 0.02, "mxfp4", device)
        model4 = CudaQwen3(params4, hf, case="mxfp4", device=device, consume_params=True)
        del params4
        gc.collect()
        torch.cuda.empty_cache()
        wb4 = model4.stored_weight_bytes()
        spinup_gpu_clocks(device)
        p1_ids = tok_gpu[:1, :512]
        l0, st0 = model4.prefill(p1_ids, capacity=512)
        del l0, st0
        torch.cuda.synchronize(device)
        pf_ts = []
        for _ in range(4):
            t0 = time.perf_counter()
            l_p, st_p = model4.prefill(p1_ids, capacity=512)
            torch.cuda.synchronize(device)
            pf_ts.append(time.perf_counter() - t0)
            del l_p, st_p

        d_ids = tok_gpu[:1, :128]
        dec_runner = model4.build_decode_cudagraph(160)
        dec_ts = []
        for rep in range(1 + 3):
            l_d, st_d = model4.prefill(d_ids, capacity=160)
            first = l_d[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = dec_runner(first, st_d, 32)
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            if rep >= 1:
                dec_ts.append(dt)
            del l_d, st_d, first

        peak4_gib = round(torch.cuda.max_memory_allocated(device) / (2**30), 3)
        del dec_runner, model4
        gc.collect()
        torch.cuda.empty_cache()
        pf4 = summarize(pf_ts, 512)
        dc4 = summarize(dec_ts, 32)
        tiers["tier1_qwen3_32b_mxfp4_b1x512"] = {
            "status": "ok",
            "parameters": pcnt4,
            "stored_weight_gib": round(wb4 / (2**30), 3),
            "peak_cuda_gib": peak4_gib,
            "prefill_b1_512": pf4,
            "decode_b1_32_cudagraph": dc4,
            "decode_effective_weight_bw_gbps": round((float(dc4["tokens_per_second"]) * wb4) / 1e9, 1),
        }
        print(
            f"  [Capacity Tier1 32B MXFP4] OK peak={peak4_gib} GiB | "
            f"prefill={pf4['tokens_per_second']:.1f} tok/s | decode={dc4['tokens_per_second']:.1f} tok/s",
            flush=True,
        )
    except torch.cuda.OutOfMemoryError as oom:
        err_line = str(oom).splitlines()[0]
        oom.__traceback__ = None
        gc.collect()
        torch.cuda.empty_cache()
        tiers["tier1_qwen3_32b_mxfp4_b1x512"] = {
            "status": "oom_exceeded_vram",
            "required_stored_weight_gib": 16.20,
            "device_vram_gib": total_vram_gib,
            "wddm_95pct_cap_gib": usable_cap_gib,
            "error": err_line,
        }
        print(f"  [Capacity Tier1 32B MXFP4] OOM on {total_vram_gib} GiB VRAM: {err_line}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    ws_bufs: list[torch.Tensor] = []
    try:
        t_ws0 = time.perf_counter()
        num_chunks = 68
        chunk_elems = 128 * 1024 * 1024
        for _ in range(num_chunks):
            ws_bufs.append(torch.full((chunk_elems,), 0.5, dtype=torch.float32, device=device))
        acc = torch.zeros((), dtype=torch.float32, device=device)
        for b_arr in ws_bufs:
            acc = acc + b_arr[0] + b_arr[-1]
        torch.cuda.synchronize(device)
        ws_sum = float(acc.item())
        ws_elapsed_s = time.perf_counter() - t_ws0
        peak_ws_gib = round(torch.cuda.max_memory_allocated(device) / (2**30), 3)
        del acc, ws_bufs
        tiers["tier2a_34gib_gpu_working_set"] = {
            "status": "ok",
            "num_buffers": num_chunks,
            "active_cuda_gib": 34.0,
            "peak_cuda_gib": peak_ws_gib,
            "verification_sum": ws_sum,
            "elapsed_s": round(ws_elapsed_s, 3),
        }
    except torch.cuda.OutOfMemoryError as oom:
        allocated_before_oom = round(len(ws_bufs) * 0.5, 2)
        err_line = str(oom).splitlines()[0]
        oom.__traceback__ = None
        ws_bufs.clear()
        gc.collect()
        torch.cuda.empty_cache()
        tiers["tier2a_34gib_gpu_working_set"] = {
            "status": "oom_exceeded_vram",
            "required_active_gpu_gib": 34.0,
            "allocated_before_oom_gib": allocated_before_oom,
            "device_vram_gib": total_vram_gib,
            "wddm_95pct_cap_gib": usable_cap_gib,
            "error": err_line,
        }
        print(
            f"  [Capacity Tier2a 34.00 GiB GPU Working Set] OOM at {allocated_before_oom} GiB "
            f"on {total_vram_gib} GiB VRAM: {err_line}",
            flush=True,
        )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        params8, pcnt8, _ = init_qwen_gpu_seeded_cuda(hf, 20261113, 0.02, "mxfp8", device)
        model8 = CudaQwen3(params8, hf, case="mxfp8", device=device, consume_params=True)
        del params8
        p1_ids_8 = tok_gpu[:1, :512]
        l_p, st_p = model8.prefill(p1_ids_8, capacity=512)
        torch.cuda.synchronize(device)
        peak8_gib = round(torch.cuda.max_memory_allocated(device) / (2**30), 3)
        del l_p, st_p, model8
        tiers["tier2b_qwen3_32b_mxfp8_b1x512"] = {
            "status": "ok",
            "parameters": pcnt8,
            "peak_cuda_gib": peak8_gib,
        }
    except torch.cuda.OutOfMemoryError as oom:
        err_line = str(oom).splitlines()[0]
        oom.__traceback__ = None
        gc.collect()
        torch.cuda.empty_cache()
        tiers["tier2b_qwen3_32b_mxfp8_b1x512"] = {
            "status": "oom_exceeded_vram",
            "required_stored_weight_gib": 31.466,
            "required_min_active_gib": 32.38,
            "device_vram_gib": total_vram_gib,
            "wddm_95pct_cap_gib": usable_cap_gib,
            "error": err_line,
        }
        print(
            f"  [Capacity Tier2b 32B MXFP8 B=1x512] OOM on {total_vram_gib} GiB VRAM: {err_line}",
            flush=True,
        )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        base_p, pcnt_q, sha_q = init_qwen_gpu_seeded_cuda(hf, 20261113, 0.02, "mxfp8", device)
        trainer = CudaQwen3Trainer(
            hf, cfg, tokens_np, case="mxfp8", device=device, batch=1,
            train_mode="qlora", lora_rank=32, lora_alpha=64.0,
            preloaded_base=(base_p, pcnt_q, sha_q),
        )
        _ = trainer.step()
        tiers["tier3_qwen3_32b_mxfp8_qlora_r32_b1x128"] = {"status": "ok"}
        del trainer, base_p
    except torch.cuda.OutOfMemoryError as oom:
        err_line = str(oom).splitlines()[0]
        oom.__traceback__ = None
        gc.collect()
        torch.cuda.empty_cache()
        tiers["tier3_qwen3_32b_mxfp8_qlora_r32_b1x128"] = {
            "status": "oom_exceeded_vram",
            "required_static_persistent_gib_before_activations": 34.474,
            "device_vram_gib": total_vram_gib,
            "wddm_95pct_cap_gib": usable_cap_gib,
            "error": err_line,
        }
        print(
            f"  [Capacity Tier3 32B MXFP8 QLoRA r=32] OOM on {total_vram_gib} GiB VRAM: {err_line}",
            flush=True,
        )

    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": "Qwen3-32B",
        "total_parameters": 32762123264,
        "device_total_vram_gib": total_vram_gib,
        "wddm_95pct_cap_gib": usable_cap_gib,
        "tiers": tiers,
    }


def benchmark_single_gpu(gpu_index: int, args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(0.95, device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    props = torch.cuda.get_device_properties(device)
    peak_bw = lookup_peak_bw_gbps(props.name)
    started = time.perf_counter()

    gpu_report: dict[str, Any] = {
        "device_index": gpu_index,
        "device_name": props.name,
        "compute_capability": f"sm_{props.major}{props.minor}",
        "sm_count": props.multi_processor_count,
        "total_vram_gib": round(props.total_memory / (2**30), 2),
        "theoretical_peak_bw_gbps": peak_bw,
        "self_test": run_self_test(device),
    }
    if args.self_test_only:
        gpu_report["wall_s"] = round(time.perf_counter() - started, 2)
        return gpu_report

    if args.roofline_power:
        print(f"=== [{props.name}] Running Roofline Ceilings & Live NVML Power Telemetry ===", flush=True)
        gpu_report["roofline_power"] = run_roofline_and_power_cuda(
            device, args._isolated_physical_gpu, min_duration_s=args.power_duration_s
        )

    if args.capacity_test:
        print(f"=== [{props.name}] Running >32 GiB Capacity Frontier (Qwen3-32B) ===", flush=True)
        gpu_report["capacity_frontier_qwen3_32b"] = run_capacity_frontier_cuda(device)

    t_reps = 0 if args.train_mode == "none" else args.train_repeats

    if args.model in ("98m", "all"):
        print(f"=== [{props.name}] Running 98.3M GPT CUDA Benchmark ===", flush=True)
        gpu_report["gpt_98m"] = benchmark_98m_cuda(
            device, args.cases, args.warmup, args.repeats, args.decode_repeats, t_reps, peak_bw
        )

    if args.model in ("qwen-1.7b", "all"):
        print(f"=== [{props.name}] Running Qwen3-1.7B CUDA Benchmark ===", flush=True)
        q17_cases = [c for c in args.cases if c != "fp32"] if args.model == "all" else args.cases
        tm = "full" if args.train_mode == "full" else args.train_mode
        gpu_report["qwen_1_7b"] = benchmark_qwen_cuda(
            device, "1.7b", q17_cases, tm, args.warmup, args.repeats, args.decode_repeats, t_reps, peak_bw
        )

    if args.model in ("qwen-8b", "all"):
        print(f"=== [{props.name}] Running Qwen3-8B CUDA Benchmark ===", flush=True)
        q8_cases = [c for c in args.cases if c != "fp32"] if args.model == "all" else args.cases
        tm = "qlora" if args.train_mode in ("full", "qlora") else "none"
        gpu_report["qwen_8b"] = benchmark_qwen_cuda(
            device, "8b", q8_cases, tm, args.warmup, args.repeats, args.decode_repeats, min(t_reps, 5), peak_bw
        )

    gpu_report["wall_s"] = round(time.perf_counter() - started, 2)
    return gpu_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--model", choices=["98m", "qwen-1.7b", "qwen-8b", "all", "none"], default="all")
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["fp32", "fp16", "mxfp8", "mxfp4", "nvfp4"],
        choices=["fp32", "fp16", "mxfp8", "mxfp4", "nvfp4"],
    )
    parser.add_argument("--train-mode", choices=["full", "qlora", "none"], default="full")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--decode-repeats", type=int, default=5)
    parser.add_argument("--train-repeats", type=int, default=10)
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--roofline-power", action="store_true")
    parser.add_argument("--capacity-test", action="store_true")
    parser.add_argument("--power-duration-s", type=float, default=2.8)
    parser.add_argument("--_isolated-physical-gpu", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    if args._isolated_physical_gpu is None and (
        len(args.gpus) > 1
        or args.gpus != [0]
        or (args.model == "all" and not args.self_test_only)
        or (args.roofline_power and args.capacity_test)
    ):
        import os
        import subprocess
        import sys
        import tempfile

        report: dict[str, Any] = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "versions": {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "triton": triton.__version__,
                "numpy": np.__version__,
            },
            "workload_spec": {
                "prefill": {"batch": 1, "sequence": 512, "outputs": "last_token_logits_plus_static_kv_cache"},
                "decode": {"batch": 1, "prompt": 128, "generated_tokens": 64, "engine": "static_kv_cudagraph"},
                "train_98m_and_1_7b": {"mode": "full_fp32_master_ste_adamw", "batch": 4, "sequence": 128},
                "train_8b": {"mode": "packed_base_qlora_adamw_r16_alpha32", "batch": 2, "sequence": 128},
            },
            "gpus": {},
        }
        sub_tasks: list[tuple[str, bool, bool]] = []
        if args.self_test_only:
            sub_tasks.append((args.model, False, False))
        else:
            if args.roofline_power:
                sub_tasks.append(("none", True, False))
            if args.model == "all":
                for sm in ("98m", "qwen-1.7b", "qwen-8b"):
                    sub_tasks.append((sm, False, False))
            elif args.model != "none":
                sub_tasks.append((args.model, False, False))
            if args.capacity_test:
                sub_tasks.append(("none", False, True))

        with tempfile.TemporaryDirectory() as tmpd:
            for phys_gpu in args.gpus:
                merged_entry: dict[str, Any] | None = None
                gpu_wall_s = 0.0
                for sub_idx, (sub_m, run_rp, run_cap) in enumerate(sub_tasks):
                    sub_cases = (
                        [c for c in args.cases if c != "fp32"]
                        if (args.model == "all" and sub_m in ("qwen-1.7b", "qwen-8b"))
                        else args.cases
                    )
                    if not sub_cases and sub_m != "none" and not args.self_test_only:
                        continue
                    sub_out = Path(tmpd) / f"gpu_{phys_gpu}_{sub_idx}.json"
                    env = dict(os.environ)
                    env["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--gpus",
                        "0",
                        "--_isolated-physical-gpu",
                        str(phys_gpu),
                        "--model",
                        sub_m,
                        "--cases",
                        *(sub_cases if sub_cases else args.cases),
                        "--train-mode",
                        args.train_mode,
                        "--warmup",
                        str(args.warmup),
                        "--repeats",
                        str(args.repeats),
                        "--decode-repeats",
                        str(args.decode_repeats),
                        "--train-repeats",
                        str(args.train_repeats),
                        "--power-duration-s",
                        str(args.power_duration_s),
                        *(["--self-test-only"] if args.self_test_only else []),
                        *(["--roofline-power"] if run_rp else []),
                        *(["--capacity-test"] if run_cap else []),
                        "--output",
                        str(sub_out),
                    ]
                    subprocess.run(cmd, env=env, check=True)
                    sub_data = json.loads(sub_out.read_text())
                    for _, g_entry in sub_data["gpus"].items():
                        gpu_wall_s += float(g_entry.get("wall_s", 0.0))
                        if merged_entry is None:
                            g_entry["device_index"] = phys_gpu
                            merged_entry = g_entry
                        else:
                            for m_key in (
                                "gpt_98m",
                                "qwen_1_7b",
                                "qwen_8b",
                                "roofline_power",
                                "capacity_frontier_qwen3_32b",
                            ):
                                if m_key in g_entry:
                                    merged_entry[m_key] = g_entry[m_key]
                if merged_entry is not None:
                    merged_entry["wall_s"] = round(gpu_wall_s, 2)
                    key = f"cuda_{phys_gpu}_{merged_entry['device_name'].lower().replace(' ', '_')}"
                    report["gpus"][key] = merged_entry
        report["total_wall_s"] = round(time.perf_counter() - t0, 2)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved CUDA Blackwell benchmark report to {args.output} in {report['total_wall_s']}s", flush=True)
        return
    report: dict[str, Any] = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": triton.__version__,
            "numpy": np.__version__,
        },
        "workload_spec": {
            "prefill": {"batch": 1, "sequence": 512, "outputs": "last_token_logits_plus_static_kv_cache"},
            "decode": {"batch": 1, "prompt": 128, "generated_tokens": 64, "engine": "static_kv_cudagraph"},
            "train_98m_and_1_7b": {"mode": "full_fp32_master_ste_adamw", "batch": 4, "sequence": 128},
            "train_8b": {"mode": "packed_base_qlora_adamw_r16_alpha32", "batch": 2, "sequence": 128},
        },
        "gpus": {},
    }

    avail = torch.cuda.device_count()
    for g in args.gpus:
        if g >= avail:
            raise RuntimeError(f"Requested cuda:{g} but only {avail} CUDA devices detected")
        key = f"cuda_{g}_{torch.cuda.get_device_name(g).lower().replace(' ', '_')}"
        report["gpus"][key] = benchmark_single_gpu(g, args)

    report["total_wall_s"] = round(time.perf_counter() - t0, 2)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved CUDA Blackwell benchmark report to {args.output} in {report['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
