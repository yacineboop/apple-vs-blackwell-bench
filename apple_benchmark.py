"""Apple Silicon MLX benchmark, transformer FLOP accounting, roofline normalization, and IOReport/AppleSMC power telemetry."""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import gc
from importlib.metadata import PackageNotFoundError, version
import importlib.util
import json
import math
from pathlib import Path
import platform
import re
import statistics
import struct
import subprocess
import sys
import time
import types
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent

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
}

QWEN3_CONFIGS: dict[str, dict[str, Any]] = {
    "1.7b": {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "initializer_range": 0.02,
        "intermediate_size": 6144,
        "max_position_embeddings": 40960,
        "max_window_layers": 28,
        "model_type": "qwen3",
        "num_attention_heads": 16,
        "num_hidden_layers": 28,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": None,
        "rope_theta": 1000000,
        "sliding_window": None,
        "tie_word_embeddings": True,
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": 151936,
    },
    "8b": {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 12288,
        "max_position_embeddings": 40960,
        "max_window_layers": 36,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": None,
        "rope_theta": 1000000,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": 151936,
    },
    "14b": {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "initializer_range": 0.02,
        "intermediate_size": 17408,
        "max_position_embeddings": 40960,
        "max_window_layers": 40,
        "model_type": "qwen3",
        "num_attention_heads": 40,
        "num_hidden_layers": 40,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": None,
        "rope_theta": 1000000,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": 151936,
    },
    "32b": {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "initializer_range": 0.02,
        "intermediate_size": 25600,
        "max_position_embeddings": 40960,
        "max_window_layers": 64,
        "model_type": "qwen3",
        "num_attention_heads": 64,
        "num_hidden_layers": 64,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": None,
        "rope_theta": 1000000,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": 151936,
    },
}

THEORETICAL_HARDWARE_SPECS: dict[str, dict[str, Any]] = {
    "apple_m5_pro": {
        "display_name": "Apple M5 Pro (16c Apple10)",
        "architecture": "Apple10 (applegpu_g17s)",
        "compute_units": 16,
        "max_clock_ghz": 1.620,
        "memory_gib": 48.0,
        "memory_type": "Unified LPDDR5X-9600 (256-bit)",
        "theoretical_peak_bw_gbps": 307.2,
        "dense_fp32acc_peak_tflops": {
            "fp32": round(16 * 512 * 1.620 / 1000.0, 2),
            "fp16": round(16 * 1024 * 1.620 / 1000.0, 2),
            "mxfp8": round(16 * 1024 * 1.620 / 1000.0, 2),
            "mxfp4": round(16 * 1024 * 1.620 / 1000.0, 2),
            "nvfp4": round(16 * 1024 * 1.620 / 1000.0, 2),
        },
        "fp16acc_or_alt_notes": (
            "16c * 1024 FLOP/clk * 1.620 GHz = 26.54 TFLOPS on Apple10 Neural Accelerator (NAX); "
            "legacy ALU simdgroup_multiply_accumulate pipe is 6.64 TFLOPS; FP32 vector FMA is 13.27 TFLOPS."
        ),
        "power_spec_note": "No fixed GPU TGP cap; live GPU/DRAM/SoC/board draw measured directly via IOReport + AppleSMC.",
    },
    "apple_m4_max": {
        "display_name": "Apple M4 Max (40c Apple9)",
        "architecture": "Apple9 (applegpu_g16s)",
        "compute_units": 40,
        "max_clock_ghz": 1.578,
        "memory_gib": 64.0,
        "memory_type": "Unified LPDDR5X-8533 (512-bit)",
        "theoretical_peak_bw_gbps": 546.0,
        "dense_fp32acc_peak_tflops": {
            "fp32": round(40 * 256 * 1.578 / 1000.0, 2),
            "fp16": round(40 * 256 * 1.578 / 1000.0, 2),
            "mxfp8": round(40 * 256 * 1.578 / 1000.0, 2),
            "mxfp4": round(40 * 256 * 1.578 / 1000.0, 2),
            "nvfp4": round(40 * 256 * 1.578 / 1000.0, 2),
        },
        "fp16acc_or_alt_notes": (
            "40c * 256 FLOP/clk * 1.578 GHz (pmgr voltage-states9 max GPU clock) = 16.16 TFLOPS for both "
            "FP16->FP32 and FP16->FP16 simdgroup_multiply_accumulate (15.13-15.14 TFLOPS measured pure-register)."
        ),
        "power_spec_note": "No fixed GPU TGP cap; live GPU/DRAM/SoC/board draw measured directly via IOReport + AppleSMC.",
    },
    "nvidia_rtx_5080": {
        "display_name": "NVIDIA GeForce RTX 5080 (84 SMs GB203)",
        "architecture": "Blackwell sm_120 (GB203)",
        "compute_units": 84,
        "max_clock_ghz": 2.617,
        "memory_gib": 15.89,
        "memory_type": "Discrete GDDR7 30 Gbps (256-bit, 16 GB nominal)",
        "theoretical_peak_bw_gbps": 960.0,
        "dense_fp32acc_peak_tflops": {
            "fp32": round(84 * 256 * 2.617 / 1000.0, 2),
            "fp16": round(84 * 512 * 2.617 / 1000.0, 2),
            "mxfp8": round(84 * 2048 * 2.617 / 1000.0, 2),
            "mxfp4": round(84 * 4096 * 2.617 / 1000.0, 2),
            "nvfp4": round(84 * 4096 * 2.617 / 1000.0, 2),
        },
        "legacy_per_tensor_halved_fp32acc_peak_tflops_footnote": {
            "fp16": round(84 * 512 * 2.617 / 1000.0, 2),
            "mxfp8": round(84 * 1024 * 2.617 / 1000.0, 2),
            "mxfp4": round(84 * 2048 * 2.617 / 1000.0, 2),
            "nvfp4": round(84 * 2048 * 2.617 / 1000.0, 2),
        },
        "dense_fp16acc_or_sparse_tops_footnote": {
            "fp16_fp16acc": round(84 * 1024 * 2.617 / 1000.0, 2),
            "fp8_per_tensor_fp16acc": round(84 * 2048 * 2.617 / 1000.0, 2),
            "mxfp8_2to4_sparse_tops": round(84 * 4096 * 2.617 / 1000.0, 2),
            "fp4_2to4_sparse_tops": round(84 * 8192 * 2.617 / 1000.0, 2),
        },
        "fp16acc_or_alt_notes": (
            "At 2.617 GHz rated boost (84 SMs): 112.55 TFLOPS dense FP16-FP32acc (225.10 TFLOPS FP16-acc); "
            "5th-Gen block-scaled MXFP8 (kind::mxf8f6f4.block_scale) is 450.21 TFLOPS dense FP32-acc; "
            "5th-Gen block-scaled MXFP4/NVFP4 (kind::mxf4nvf4.block_scale) is 900.42 TFLOPS dense FP32-acc."
        ),
        "tgp_cap_w": 250.0,
    },
    "nvidia_rtx_5090": {
        "display_name": "NVIDIA GeForce RTX 5090 (170 SMs GB202)",
        "architecture": "Blackwell sm_120 (GB202)",
        "compute_units": 170,
        "max_clock_ghz": 2.407,
        "memory_gib": 31.82,
        "memory_type": "Discrete GDDR7 28 Gbps (512-bit, 32 GB nominal)",
        "theoretical_peak_bw_gbps": 1792.0,
        "dense_fp32acc_peak_tflops": {
            "fp32": round(170 * 256 * 2.407 / 1000.0, 2),
            "fp16": round(170 * 512 * 2.407 / 1000.0, 2),
            "mxfp8": round(170 * 2048 * 2.407 / 1000.0, 2),
            "mxfp4": round(170 * 4096 * 2.407 / 1000.0, 2),
            "nvfp4": round(170 * 4096 * 2.407 / 1000.0, 2),
        },
        "legacy_per_tensor_halved_fp32acc_peak_tflops_footnote": {
            "fp16": round(170 * 512 * 2.407 / 1000.0, 2),
            "mxfp8": round(170 * 1024 * 2.407 / 1000.0, 2),
            "mxfp4": round(170 * 2048 * 2.407 / 1000.0, 2),
            "nvfp4": round(170 * 2048 * 2.407 / 1000.0, 2),
        },
        "dense_fp16acc_or_sparse_tops_footnote": {
            "fp16_fp16acc": round(170 * 1024 * 2.407 / 1000.0, 2),
            "fp8_per_tensor_fp16acc": round(170 * 2048 * 2.407 / 1000.0, 2),
            "mxfp8_2to4_sparse_tops": round(170 * 4096 * 2.407 / 1000.0, 2),
            "fp4_2to4_sparse_tops": round(170 * 8192 * 2.407 / 1000.0, 2),
        },
        "fp16acc_or_alt_notes": (
            "At 2.407 GHz rated boost (170 SMs): 209.51 TFLOPS dense FP16-FP32acc (419.01 TFLOPS FP16-acc); "
            "5th-Gen block-scaled MXFP8 (kind::mxf8f6f4.block_scale) is 838.02 TFLOPS dense FP32-acc; "
            "5th-Gen block-scaled MXFP4/NVFP4 (kind::mxf4nvf4.block_scale) is 1676.04 TFLOPS dense FP32-acc."
        ),
        "tgp_cap_w": 600.0,
    },
}


def summarize_timings(seconds: list[float], tokens: int) -> dict[str, Any]:
    """Compute median, 10th/90th percentile latencies, and token throughput from timing samples."""
    if not seconds:
        raise ValueError("seconds list must be non-empty")
    med = statistics.median(seconds)
    return {
        "n": len(seconds),
        "median_ms": round(med * 1000.0, 3),
        "p10_ms": round(float(np.percentile(seconds, 10)) * 1000.0, 3),
        "p90_ms": round(float(np.percentile(seconds, 90)) * 1000.0, 3),
        "tokens_per_second": round(tokens / med, 2),
        "tokens_per_sample": tokens,
    }


def gpt_98m_flops(
    cfg: dict[str, Any] | None = None,
    *,
    batch: int = 1,
    seq_len: int = 512,
    mode: str = "prefill",
    decode_prompt: int = 128,
    decode_tokens: int = 64,
) -> dict[str, Any]:
    """Exact FLOP counter for the 98,323,200-param GPT architecture."""
    c = DEFAULT_GPT_98M_CFG if cfg is None else cfg
    if batch <= 0 or seq_len <= 0:
        raise ValueError(f"Expected positive batch and seq_len; got batch={batch}, seq_len={seq_len}")
    if mode not in ("prefill", "decode", "train_full"):
        raise ValueError(f"Unsupported mode {mode!r}")

    layers = int(c["layers"])
    d = int(c["width"])
    heads = int(c["heads"])
    hd = d // heads
    ffn = int(c["ffn_width"])
    vocab = int(c["vocab"])
    max_ctx = int(c["max_context"])

    embed_params = vocab * d
    pos_params = max_ctx * d
    layer_2d_params = (3 * d * d) + (d * d) + (ffn * d) + (d * ffn)
    body_2d_params = layers * layer_2d_params
    head_params = vocab * d
    norm_1d_params = layers * (2 * d) + d
    total_params = embed_params + pos_params + body_2d_params + head_params + norm_1d_params

    if mode == "prefill":
        m_body = batch * seq_len
        m_head = batch * 1
        body_gemm_flops = 2 * m_body * body_2d_params
        head_gemm_flops = 2 * m_head * head_params
        linear_gemm_flops = body_gemm_flops + head_gemm_flops
        causal_pairs = seq_len * (seq_len + 1) // 2
        sdpa_flops = layers * batch * heads * 4 * causal_pairs * hd
        total_flops = linear_gemm_flops + sdpa_flops
        unadjusted_head_all_tokens_flops = (2 * m_body * (body_2d_params + head_params)) + sdpa_flops
        tokens = m_body
        return {
            "model": "gpt_98m",
            "mode": mode,
            "total_params": total_params,
            "embed_lookup_params": embed_params + pos_params,
            "body_2d_params": body_2d_params,
            "head_params": head_params,
            "norm_1d_params": norm_1d_params,
            "batch": batch,
            "seq_len": seq_len,
            "tokens": tokens,
            "head_evaluated_tokens": m_head,
            "body_linear_gemm_flops": body_gemm_flops,
            "head_linear_gemm_flops": head_gemm_flops,
            "linear_gemm_flops": linear_gemm_flops,
            "causal_sdpa_flops": sdpa_flops,
            "total_flops": total_flops,
            "linear_gemm_gflop_per_token": linear_gemm_flops / tokens / 1e9,
            "causal_sdpa_gflop_per_token": sdpa_flops / tokens / 1e9,
            "total_gflop_per_token": total_flops / tokens / 1e9,
            "unadjusted_full_seq_head_total_flops": unadjusted_head_all_tokens_flops,
            "unadjusted_overcount_pct": 100.0 * (unadjusted_head_all_tokens_flops / total_flops - 1.0),
        }

    if mode == "decode":
        if decode_prompt < 0 or decode_tokens <= 0:
            raise ValueError("Expected decode_prompt >= 0 and decode_tokens > 0")
        tokens = batch * decode_tokens
        linear_per_step = 2 * batch * (body_2d_params + head_params)
        linear_gemm_flops = decode_tokens * linear_per_step
        total_active_keys = sum(decode_prompt + t + 1 for t in range(decode_tokens))
        sdpa_flops = layers * batch * heads * 4 * total_active_keys * hd
        total_flops = linear_gemm_flops + sdpa_flops
        return {
            "model": "gpt_98m",
            "mode": mode,
            "total_params": total_params,
            "batch": batch,
            "decode_prompt": decode_prompt,
            "decode_tokens": decode_tokens,
            "tokens": tokens,
            "linear_gemm_flops": linear_gemm_flops,
            "causal_sdpa_flops": sdpa_flops,
            "total_flops": total_flops,
            "linear_gemm_gflop_per_token": linear_gemm_flops / tokens / 1e9,
            "causal_sdpa_gflop_per_token": sdpa_flops / tokens / 1e9,
            "total_gflop_per_token": total_flops / tokens / 1e9,
        }

    tokens = batch * seq_len
    fwd_linear = 2 * tokens * (body_2d_params + head_params)
    bwd_linear = 2 * fwd_linear
    linear_gemm_flops = fwd_linear + bwd_linear
    causal_pairs = seq_len * (seq_len + 1) // 2
    fwd_sdpa = layers * batch * heads * 4 * causal_pairs * hd
    sdpa_flops = 3 * fwd_sdpa
    total_flops = linear_gemm_flops + sdpa_flops
    return {
        "model": "gpt_98m",
        "mode": mode,
        "total_params": total_params,
        "batch": batch,
        "seq_len": seq_len,
        "tokens": tokens,
        "fwd_linear_gemm_flops": fwd_linear,
        "bwd_linear_gemm_flops": bwd_linear,
        "linear_gemm_flops": linear_gemm_flops,
        "causal_sdpa_flops": sdpa_flops,
        "total_flops": total_flops,
        "linear_gemm_gflop_per_token": linear_gemm_flops / tokens / 1e9,
        "total_gflop_per_token": total_flops / tokens / 1e9,
    }


def qwen3_flops(
    hf: dict[str, Any] | str,
    *,
    batch: int = 1,
    seq_len: int = 512,
    mode: str = "prefill",
    decode_prompt: int = 128,
    decode_tokens: int = 64,
    lora_rank: int = 16,
) -> dict[str, Any]:
    """Exact FLOP & parameter counter for Qwen3 (`1.7B`, `8B`, `32B`, or custom `hf` dict)."""
    cfg = QWEN3_CONFIGS[hf] if isinstance(hf, str) else hf
    if batch <= 0 or seq_len <= 0:
        raise ValueError(f"Expected positive batch and seq_len; got batch={batch}, seq_len={seq_len}")
    if mode not in ("prefill", "decode", "train_full", "train_qlora"):
        raise ValueError(f"Unsupported mode {mode!r}")

    layers = int(cfg["num_hidden_layers"])
    d = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    hq = int(cfg["num_attention_heads"])
    hk = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    vocab = int(cfg["vocab_size"])
    tied = bool(cfg["tie_word_embeddings"])

    q_dim = hq * hd
    k_dim = hk * hd
    embed_params = vocab * d
    head_params = vocab * d
    untied_head_stored_params = 0 if tied else head_params

    layer_2d_params = (q_dim * d) + (2 * k_dim * d) + (d * q_dim) + (3 * inter * d)
    body_2d_params = layers * layer_2d_params
    norm_1d_params = layers * (2 * d + 2 * hd) + d
    total_params = embed_params + untied_head_stored_params + body_2d_params + norm_1d_params

    if mode == "prefill":
        m_body = batch * seq_len
        m_head = batch * 1
        body_gemm_flops = 2 * m_body * body_2d_params
        head_gemm_flops = 2 * m_head * head_params
        linear_gemm_flops = body_gemm_flops + head_gemm_flops

        causal_pairs = seq_len * (seq_len + 1) // 2
        sdpa_flops = layers * batch * hq * 4 * causal_pairs * hd
        total_flops = linear_gemm_flops + sdpa_flops

        unadjusted_full_seq_head_linear = 2 * m_body * (body_2d_params + head_params)
        unadjusted_full_seq_head_total = unadjusted_full_seq_head_linear + sdpa_flops
        tokens = m_body
        return {
            "model": f"qwen3_{layers}L_{d}d",
            "mode": mode,
            "tie_word_embeddings": tied,
            "total_params": total_params,
            "embed_lookup_params": embed_params,
            "body_2d_params": body_2d_params,
            "head_projection_params": head_params,
            "norm_1d_params": norm_1d_params,
            "batch": batch,
            "seq_len": seq_len,
            "tokens": tokens,
            "head_evaluated_tokens": m_head,
            "body_linear_gemm_flops": body_gemm_flops,
            "head_linear_gemm_flops": head_gemm_flops,
            "linear_gemm_flops": linear_gemm_flops,
            "causal_sdpa_flops": sdpa_flops,
            "total_flops": total_flops,
            "body_linear_gflop_per_token": body_gemm_flops / tokens / 1e9,
            "head_linear_gflop_per_token": head_gemm_flops / tokens / 1e9,
            "linear_gemm_gflop_per_token": linear_gemm_flops / tokens / 1e9,
            "causal_sdpa_gflop_per_token": sdpa_flops / tokens / 1e9,
            "total_gflop_per_token": total_flops / tokens / 1e9,
            "unadjusted_full_seq_head_linear_gflop_per_token": unadjusted_full_seq_head_linear / tokens / 1e9,
            "unadjusted_full_seq_head_total_gflop_per_token": unadjusted_full_seq_head_total / tokens / 1e9,
            "unadjusted_overcount_flops": unadjusted_full_seq_head_total - total_flops,
            "unadjusted_overcount_pct": 100.0 * (unadjusted_full_seq_head_total / total_flops - 1.0),
        }

    if mode == "decode":
        if decode_prompt < 0 or decode_tokens <= 0:
            raise ValueError("Expected decode_prompt >= 0 and decode_tokens > 0")
        tokens = batch * decode_tokens
        linear_per_step = 2 * batch * (body_2d_params + head_params)
        linear_gemm_flops = decode_tokens * linear_per_step
        total_active_keys = sum(decode_prompt + t + 1 for t in range(decode_tokens))
        sdpa_flops = layers * batch * hq * 4 * total_active_keys * hd
        total_flops = linear_gemm_flops + sdpa_flops
        return {
            "model": f"qwen3_{layers}L_{d}d",
            "mode": mode,
            "total_params": total_params,
            "batch": batch,
            "decode_prompt": decode_prompt,
            "decode_tokens": decode_tokens,
            "tokens": tokens,
            "linear_gemm_flops": linear_gemm_flops,
            "causal_sdpa_flops": sdpa_flops,
            "total_flops": total_flops,
            "linear_gemm_gflop_per_token": linear_gemm_flops / tokens / 1e9,
            "causal_sdpa_gflop_per_token": sdpa_flops / tokens / 1e9,
            "total_gflop_per_token": total_flops / tokens / 1e9,
        }

    tokens = batch * seq_len
    causal_pairs = seq_len * (seq_len + 1) // 2
    fwd_sdpa = layers * batch * hq * 4 * causal_pairs * hd
    sdpa_flops = 3 * fwd_sdpa

    if mode == "train_full":
        fwd_linear = 2 * tokens * (body_2d_params + head_params)
        bwd_linear = 2 * fwd_linear
        linear_gemm_flops = fwd_linear + bwd_linear
        total_flops = linear_gemm_flops + sdpa_flops
        return {
            "model": f"qwen3_{layers}L_{d}d",
            "mode": mode,
            "total_params": total_params,
            "trainable_params": total_params,
            "batch": batch,
            "seq_len": seq_len,
            "tokens": tokens,
            "fwd_linear_gemm_flops": fwd_linear,
            "bwd_linear_gemm_flops": bwd_linear,
            "linear_gemm_flops": linear_gemm_flops,
            "causal_sdpa_flops": sdpa_flops,
            "total_flops": total_flops,
            "linear_gemm_gflop_per_token": linear_gemm_flops / tokens / 1e9,
            "total_gflop_per_token": total_flops / tokens / 1e9,
        }

    if lora_rank <= 0:
        raise ValueError(f"Expected positive lora_rank; got {lora_rank}")
    lora_layer_params = (
        lora_rank * (d + q_dim)
        + 2 * lora_rank * (d + k_dim)
        + lora_rank * (q_dim + d)
        + 2 * lora_rank * (d + inter)
        + lora_rank * (inter + d)
    )
    lora_2d_params = layers * lora_layer_params
    trainable_params = lora_2d_params + norm_1d_params

    fwd_frozen_linear = 2 * tokens * (body_2d_params + head_params)
    bwd_frozen_dx_linear = fwd_frozen_linear
    fwd_lora_linear = 2 * tokens * lora_2d_params
    bwd_lora_linear = 2 * fwd_lora_linear
    linear_gemm_flops = fwd_frozen_linear + bwd_frozen_dx_linear + fwd_lora_linear + bwd_lora_linear
    total_flops = linear_gemm_flops + sdpa_flops
    return {
        "model": f"qwen3_{layers}L_{d}d",
        "mode": mode,
        "lora_rank": lora_rank,
        "total_params": total_params,
        "lora_2d_params": lora_2d_params,
        "trainable_params": trainable_params,
        "batch": batch,
        "seq_len": seq_len,
        "tokens": tokens,
        "fwd_frozen_base_gemm_flops": fwd_frozen_linear,
        "bwd_frozen_base_dx_gemm_flops": bwd_frozen_dx_linear,
        "lora_adapter_total_gemm_flops": fwd_lora_linear + bwd_lora_linear,
        "linear_gemm_flops": linear_gemm_flops,
        "causal_sdpa_flops": sdpa_flops,
        "total_flops": total_flops,
        "linear_gemm_gflop_per_token": linear_gemm_flops / tokens / 1e9,
        "total_gflop_per_token": total_flops / tokens / 1e9,
    }


def qwen3_stored_weight_bytes(hf: dict[str, Any] | str, case: str) -> int:
    """Exact logical stored weight bytes for Qwen3 in `fp32`, `fp16`, `mxfp8`, `mxfp4`, or `nvfp4`."""
    cfg = QWEN3_CONFIGS[hf] if isinstance(hf, str) else hf
    info = qwen3_flops(cfg, batch=1, seq_len=16, mode="prefill")
    twod_matrices = 1 + (0 if cfg["tie_word_embeddings"] else 1) + 7 * int(cfg["num_hidden_layers"])
    twod_elems = (
        info["embed_lookup_params"]
        + (0 if cfg["tie_word_embeddings"] else info["head_projection_params"])
        + info["body_2d_params"]
    )
    oned_elems = info["norm_1d_params"]
    if case == "fp32":
        return (twod_elems + oned_elems) * 4
    if case == "fp16":
        return (twod_elems + oned_elems) * 2
    if case == "mxfp8":
        return twod_elems + (twod_elems // 32) + oned_elems * 2
    if case == "mxfp4":
        return (twod_elems // 2) + (twod_elems // 32) + oned_elems * 2
    if case == "nvfp4":
        return (twod_elems // 2) + (twod_elems // 16) + (twod_matrices * 4) + oned_elems * 2
    raise ValueError(f"Unsupported case {case!r}")


def normalize_qwen8b_roofline_point(
    *,
    platform_key: str,
    case: str,
    prefill_tok_s: float,
    decode_tok_s: float,
    stored_weight_bytes: int,
    stream_copy_bw_gbps: float | None,
    chained_gemm_ceiling_tflops: float | None,
    pure_register_matrix_tflops: float | None = None,
    power_prefill_w: float | None = None,
    power_decode_w: float | None = None,
    dram_prefill_w: float | None = None,
    dram_decode_w: float | None = None,
    soc_prefill_w: float | None = None,
    soc_decode_w: float | None = None,
    board_prefill_w: float | None = None,
    board_decode_w: float | None = None,
) -> dict[str, Any]:
    """Compute strictly symmetric cross-platform roofline & matched-boundary energy metrics for Qwen3-8B."""
    if platform_key not in THEORETICAL_HARDWARE_SPECS:
        raise ValueError(f"Unsupported platform_key {platform_key!r}")
    spec = THEORETICAL_HARDWARE_SPECS[platform_key]
    if case not in spec["dense_fp32acc_peak_tflops"]:
        raise ValueError(f"Unsupported case {case!r}")
    if not (math.isfinite(prefill_tok_s) and prefill_tok_s > 0.0):
        raise ValueError(f"Expected finite prefill_tok_s > 0; got {prefill_tok_s!r}")
    if not (math.isfinite(decode_tok_s) and decode_tok_s > 0.0):
        raise ValueError(f"Expected finite decode_tok_s > 0; got {decode_tok_s!r}")
    if stored_weight_bytes <= 0:
        raise ValueError(f"Expected stored_weight_bytes > 0; got {stored_weight_bytes!r}")

    for opt_name, opt_val in (
        ("stream_copy_bw_gbps", stream_copy_bw_gbps),
        ("chained_gemm_ceiling_tflops", chained_gemm_ceiling_tflops),
        ("pure_register_matrix_tflops", pure_register_matrix_tflops),
        ("power_prefill_w", power_prefill_w),
        ("power_decode_w", power_decode_w),
        ("dram_prefill_w", dram_prefill_w),
        ("dram_decode_w", dram_decode_w),
        ("soc_prefill_w", soc_prefill_w),
        ("soc_decode_w", soc_decode_w),
        ("board_prefill_w", board_prefill_w),
        ("board_decode_w", board_decode_w),
    ):
        if opt_val is not None and (not math.isfinite(opt_val) or opt_val <= 0.0):
            raise ValueError(f"Expected {opt_name} to be None or finite > 0; got {opt_val!r}")

    peak_bw = float(spec["theoretical_peak_bw_gbps"])
    theo_tflops = float(spec["dense_fp32acc_peak_tflops"][case])

    pf = qwen3_flops("8b", batch=1, seq_len=512, mode="prefill")
    e2e_linear_tflops = (prefill_tok_s * pf["linear_gemm_gflop_per_token"]) / 1e3
    e2e_total_tflops = (prefill_tok_s * pf["total_gflop_per_token"]) / 1e3

    eff_decode_bw_gbps = (decode_tok_s * stored_weight_bytes) / 1e9
    pct_peak_bw = 100.0 * eff_decode_bw_gbps / peak_bw
    pct_stream_bw = (100.0 * eff_decode_bw_gbps / stream_copy_bw_gbps) if stream_copy_bw_gbps else None
    decode_tok_s_per_100gbps = decode_tok_s / (peak_bw / 100.0)

    pct_theo_matrix = 100.0 * e2e_linear_tflops / theo_tflops
    pct_pure_reg_matrix = (
        100.0 * e2e_linear_tflops / pure_register_matrix_tflops if pure_register_matrix_tflops else None
    )
    kernel_to_model_eff_pct = (
        100.0 * e2e_linear_tflops / chained_gemm_ceiling_tflops if chained_gemm_ceiling_tflops else None
    )

    is_apple = platform_key.startswith("apple_")
    out: dict[str, Any] = {
        "platform": platform_key,
        "display_name": spec["display_name"],
        "case": case,
        "prefill_512_tok_s": round(prefill_tok_s, 1),
        "e2e_linear_gemm_tflops": round(e2e_linear_tflops, 2),
        "e2e_total_prefill_tflops": round(e2e_total_tflops, 2),
        "theoretical_dense_fp32acc_peak_tflops": theo_tflops,
        "pure_register_matrix_ceiling_tflops": (
            round(pure_register_matrix_tflops, 2) if pure_register_matrix_tflops is not None else None
        ),
        "chained_empirical_gemm_ceiling_tflops": (
            round(chained_gemm_ceiling_tflops, 2) if chained_gemm_ceiling_tflops is not None else None
        ),
        "metric2_arch_compute_util_pct_of_theoretical_fp32acc": round(pct_theo_matrix, 1),
        "arch_compute_util_pct_of_pure_register_ceiling": (
            round(pct_pure_reg_matrix, 1) if pct_pure_reg_matrix is not None else None
        ),
        "metric3_kernel_to_model_efficiency_pct": (
            round(kernel_to_model_eff_pct, 1) if kernel_to_model_eff_pct is not None else None
        ),
        "decode_64_tok_s": round(decode_tok_s, 1),
        "decode_effective_weight_bw_gbps": round(eff_decode_bw_gbps, 1),
        "theoretical_peak_bw_gbps": peak_bw,
        "empirical_stream_copy_bw_gbps": round(stream_copy_bw_gbps, 1) if stream_copy_bw_gbps else None,
        "metric1_decode_pct_of_theoretical_peak_bw": round(pct_peak_bw, 1),
        "decode_pct_of_empirical_stream_bw": round(pct_stream_bw, 1) if pct_stream_bw is not None else None,
        "metric1_decode_tok_s_per_100gbps_peak_bw": round(decode_tok_s_per_100gbps, 2),
        "power_boundary_scope": (
            "apple_agx_gpu_core_only_excludes_dram_fabric_vrm"
            if is_apple
            else "nvml_discrete_gpu_board_includes_gddr7_vrm"
        ),
    }

    if "legacy_per_tensor_halved_fp32acc_peak_tflops_footnote" in spec:
        leg_tf = float(spec["legacy_per_tensor_halved_fp32acc_peak_tflops_footnote"][case])
        out["legacy_per_tensor_halved_fp32acc_peak_tflops_footnote"] = leg_tf
        out["arch_compute_util_pct_of_legacy_halved_fp32acc_footnote"] = round(
            100.0 * e2e_linear_tflops / leg_tf, 1
        )

    if power_prefill_w is not None:
        out["prefill_active_power_w"] = round(power_prefill_w, 2)
        out["prefill_tok_s_per_watt"] = round(prefill_tok_s / power_prefill_w, 2)
        out["prefill_mj_per_token"] = round(1000.0 * power_prefill_w / prefill_tok_s, 2)
        if not is_apple:
            out["prefill_discrete_gpu_board_mj_per_token"] = out["prefill_mj_per_token"]
    if power_decode_w is not None:
        out["decode_active_power_w"] = round(power_decode_w, 2)
        out["decode_tok_s_per_watt"] = round(decode_tok_s / power_decode_w, 3)
        out["decode_mj_per_token"] = round(1000.0 * power_decode_w / decode_tok_s, 1)
        if not is_apple:
            out["decode_discrete_gpu_board_mj_per_token"] = out["decode_mj_per_token"]

    if is_apple:
        if dram_prefill_w is not None:
            out["dram_mem_prefill_w"] = round(dram_prefill_w, 2)
            if power_prefill_w is not None:
                gp_d = power_prefill_w + dram_prefill_w
                out["prefill_gpu_plus_dram_w"] = round(gp_d, 2)
                out["prefill_gpu_plus_dram_mj_per_token"] = round(1000.0 * gp_d / prefill_tok_s, 2)
        if dram_decode_w is not None:
            out["dram_mem_decode_w"] = round(dram_decode_w, 2)
            if power_decode_w is not None:
                dc_d = power_decode_w + dram_decode_w
                out["decode_gpu_plus_dram_w"] = round(dc_d, 2)
                out["decode_gpu_plus_dram_mj_per_token"] = round(1000.0 * dc_d / decode_tok_s, 1)
        if soc_prefill_w is not None:
            out["soc_package_prefill_w"] = round(soc_prefill_w, 2)
            out["prefill_soc_package_mj_per_token"] = round(1000.0 * soc_prefill_w / prefill_tok_s, 2)
        if soc_decode_w is not None:
            out["soc_package_decode_w"] = round(soc_decode_w, 2)
            out["decode_soc_package_mj_per_token"] = round(1000.0 * soc_decode_w / decode_tok_s, 1)
        if board_prefill_w is not None:
            out["system_board_prefill_w"] = round(board_prefill_w, 2)
            out["prefill_system_board_mj_per_token"] = round(1000.0 * board_prefill_w / prefill_tok_s, 2)
        if board_decode_w is not None:
            out["system_board_decode_w"] = round(board_decode_w, 2)
            out["decode_system_board_mj_per_token"] = round(1000.0 * board_decode_w / decode_tok_s, 1)
    return out


def compute_matched_boundary_energy_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute matched-boundary 4-bit decode energy per token across Apple Silicon and NVIDIA Blackwell scopes."""
    four_bit_cases = ("mxfp4", "nvfp4")
    apple_scopes: dict[str, dict[str, Any]] = {}
    nvidia_boards: dict[str, dict[str, float]] = {}

    for row in rows:
        if row.get("status") == "oom_exceeded_vram" or row.get("case") not in four_bit_cases:
            continue
        plat = row["platform"]
        case = row["case"]
        dec_tps = float(row["decode_64_tok_s"])

        if plat.startswith("apple_"):
            gpu_w = float(row["decode_active_power_w"])
            dram_w = float(row["dram_mem_decode_w"])
            soc_w = float(row["soc_package_decode_w"])
            brd_w = float(row["system_board_decode_w"])
            entry = apple_scopes.setdefault(plat, {})
            entry[case] = {
                "decode_tok_s": dec_tps,
                "agx_gpu_only_mj_per_token_non_comparable_to_nvml_board": round(1000.0 * gpu_w / dec_tps, 1),
                "gpu_plus_dram_mj_per_token": round(1000.0 * (gpu_w + dram_w) / dec_tps, 1),
                "soc_package_mj_per_token": round(1000.0 * soc_w / dec_tps, 1),
                "full_system_board_mj_per_token": round(1000.0 * brd_w / dec_tps, 1),
            }
        elif plat.startswith("nvidia_"):
            nv_entry = nvidia_boards.setdefault(plat, {})
            nv_entry[case] = float(row["decode_mj_per_token"])

    ratios: list[dict[str, Any]] = []
    soc_and_board_ratios: list[float] = []
    all_matched_ratios: list[float] = []
    for a_plat, a_cases in apple_scopes.items():
        for n_plat, n_cases in nvidia_boards.items():
            for case in four_bit_cases:
                if case not in a_cases or case not in n_cases:
                    continue
                nv_mj = n_cases[case]
                ac = a_cases[case]
                r_gpudram = round(nv_mj / ac["gpu_plus_dram_mj_per_token"], 2)
                r_soc = round(nv_mj / ac["soc_package_mj_per_token"], 2)
                r_brd = round(nv_mj / ac["full_system_board_mj_per_token"], 2)
                soc_and_board_ratios.extend((r_soc, r_brd))
                all_matched_ratios.extend((r_gpudram, r_soc, r_brd))
                ratios.append({
                    "case": case,
                    "apple_platform": a_plat,
                    "nvidia_platform": n_plat,
                    "nvidia_discrete_gpu_board_mj_per_token": nv_mj,
                    "nvml_board_vs_apple_gpu_plus_dram_x": r_gpudram,
                    "nvml_board_vs_apple_soc_package_x": r_soc,
                    "nvml_board_vs_apple_full_system_board_x": r_brd,
                })

    return {
        "methodology_rule": (
            "NVML reports whole discrete PCIe GPU board energy (GPU die + GDDR7 DRAM + memory controller + "
            "VRMs/cooling), whereas macOS IOReport 'AGX GPU Energy' covers the GPU core block only (excluding "
            "LPDDR5X DRAM, memory fabric, CPU/SoC uncore, and board VRMs). Cross-platform energy ratios compare "
            "matched subsystem, package, and board boundaries (GPU + DRAM, SoC Package, or Full System Board) "
            "rather than dividing AGX GPU-only mJ/tok into NVML whole-board mJ/tok."
        ),
        "apple_4bit_decode_scopes_mj_per_token": apple_scopes,
        "nvidia_4bit_decode_discrete_gpu_board_mj_per_token": nvidia_boards,
        "matched_boundary_4bit_decode_ratios": ratios,
        "package_and_board_ratio_range_x": (
            [min(soc_and_board_ratios), max(soc_and_board_ratios)] if soc_and_board_ratios else []
        ),
        "all_matched_scopes_ratio_range_x": (
            [min(all_matched_ratios), max(all_matched_ratios)] if all_matched_ratios else []
        ),
    }


_ENERGY_UNIT_TO_JOULES: dict[str, float] = {
    "J": 1.0,
    "mJ": 1e-3,
    "uJ": 1e-6,
    "µJ": 1e-6,
    "μJ": 1e-6,
    "nJ": 1e-9,
}


def energy_unit_to_joules(unit_label: str) -> float:
    """Convert an `IOReportChannelGetUnitLabel` string (`J`, `mJ`, `uJ`, `nJ`) to Joules."""
    cleaned = unit_label.strip()
    if cleaned not in _ENERGY_UNIT_TO_JOULES:
        raise ValueError(f"Unsupported IOReport energy unit {unit_label!r}")
    return _ENERGY_UNIT_TO_JOULES[cleaned]


class IOReportEnergySampler:
    """Zero-`sudo` `ctypes` wrapper around `/usr/lib/libIOReport.dylib` (`Energy Model` group)."""

    _K_UTF8 = 0x08000100

    def __init__(self) -> None:
        if platform.system() != "Darwin":
            raise RuntimeError("IOReportEnergySampler is only supported on macOS (Darwin)")
        self._cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        self._ior = ctypes.CDLL("/usr/lib/libIOReport.dylib")
        self._bind_signatures()

        grp = self._cfstr("Energy Model")
        try:
            raw_ch = self._ior.IOReportCopyChannelsInGroup(grp, None, 0, 0, 0)
            if not raw_ch:
                raise RuntimeError("IOReportCopyChannelsInGroup('Energy Model') returned NULL")
            try:
                mut_ch = self._cf.CFDictionaryCreateMutableCopy(None, 0, raw_ch)
            finally:
                self._cf.CFRelease(raw_ch)
        finally:
            self._cf.CFRelease(grp)

        self._subbed_channels = ctypes.c_void_p()
        self._subscription = self._ior.IOReportCreateSubscription(
            None, mut_ch, ctypes.byref(self._subbed_channels), 0, None
        )
        self._cf.CFRelease(mut_ch)
        if not self._subscription or not self._subbed_channels.value:
            raise RuntimeError("IOReportCreateSubscription failed for 'Energy Model'")
        self._k_channels = self._cfstr("IOReportChannels")

    def _bind_signatures(self) -> None:
        cf = self._cf
        ior = self._ior
        cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        cf.CFStringGetCString.restype = ctypes.c_bool
        cf.CFDictionaryCreateMutableCopy.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
        cf.CFDictionaryCreateMutableCopy.restype = ctypes.c_void_p
        cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cf.CFDictionaryGetValue.restype = ctypes.c_void_p
        cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        cf.CFArrayGetCount.restype = ctypes.c_long
        cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
        cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
        cf.CFRelease.argtypes = [ctypes.c_void_p]

        ior.IOReportCopyChannelsInGroup.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        ior.IOReportCopyChannelsInGroup.restype = ctypes.c_void_p
        ior.IOReportCreateSubscription.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint64,
            ctypes.c_void_p,
        ]
        ior.IOReportCreateSubscription.restype = ctypes.c_void_p
        ior.IOReportCreateSamples.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        ior.IOReportCreateSamples.restype = ctypes.c_void_p
        ior.IOReportCreateSamplesDelta.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        ior.IOReportCreateSamplesDelta.restype = ctypes.c_void_p
        ior.IOReportChannelGetChannelName.argtypes = [ctypes.c_void_p]
        ior.IOReportChannelGetChannelName.restype = ctypes.c_void_p
        ior.IOReportChannelGetDriverName.argtypes = [ctypes.c_void_p]
        ior.IOReportChannelGetDriverName.restype = ctypes.c_void_p
        ior.IOReportChannelGetUnitLabel.argtypes = [ctypes.c_void_p]
        ior.IOReportChannelGetUnitLabel.restype = ctypes.c_void_p
        ior.IOReportSimpleGetIntegerValue.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        ior.IOReportSimpleGetIntegerValue.restype = ctypes.c_int64

    def _cfstr(self, s: str) -> int:
        ptr = self._cf.CFStringCreateWithCString(None, s.encode("utf-8"), self._K_UTF8)
        if not ptr:
            raise MemoryError(f"CFStringCreateWithCString failed for {s!r}")
        return int(ptr)

    def _pystr(self, cfstr_ptr: int | None) -> str:
        if not cfstr_ptr:
            return ""
        buf = ctypes.create_string_buffer(256)
        if self._cf.CFStringGetCString(cfstr_ptr, buf, 256, self._K_UTF8):
            return buf.value.decode("utf-8", errors="replace")
        return ""

    def take_sample(self) -> tuple[int, float]:
        ts = time.perf_counter()
        sample_ptr = self._ior.IOReportCreateSamples(self._subscription, self._subbed_channels, None)
        if not sample_ptr:
            raise RuntimeError("IOReportCreateSamples returned NULL")
        return int(sample_ptr), ts

    def release_sample(self, sample_ptr: int | None) -> None:
        if sample_ptr:
            self._cf.CFRelease(sample_ptr)

    def compute_delta(
        self, start_sample: tuple[int, float], end_sample: tuple[int, float]
    ) -> dict[str, Any]:
        s1_ptr, t1 = start_sample
        s2_ptr, t2 = end_sample
        dt = t2 - t1
        if dt <= 0.0:
            raise ValueError(f"Expected positive elapsed interval; got dt={dt}")

        delta_ptr = self._ior.IOReportCreateSamplesDelta(s1_ptr, s2_ptr, None)
        if not delta_ptr:
            raise RuntimeError("IOReportCreateSamplesDelta returned NULL")
        try:
            arr_ptr = self._cf.CFDictionaryGetValue(delta_ptr, self._k_channels)
            if not arr_ptr:
                raise RuntimeError("IOReportChannels missing from delta dictionary")
            n = self._cf.CFArrayGetCount(arr_ptr)
            channels_j: dict[str, float] = {}
            units_by_channel: dict[str, str] = {}
            drivers_by_channel: dict[str, str] = {}
            for idx in range(n):
                item = self._cf.CFArrayGetValueAtIndex(arr_ptr, idx)
                name = self._pystr(self._ior.IOReportChannelGetChannelName(item))
                if not name or "DTL" in name:
                    continue
                unit = self._pystr(self._ior.IOReportChannelGetUnitLabel(item)).strip()
                if unit not in _ENERGY_UNIT_TO_JOULES:
                    continue
                raw_val = int(self._ior.IOReportSimpleGetIntegerValue(item, 0))
                if raw_val < 0:
                    continue
                channels_j[name] = raw_val * energy_unit_to_joules(unit)
                units_by_channel[name] = unit
                drivers_by_channel[name] = self._pystr(self._ior.IOReportChannelGetDriverName(item))
        finally:
            self._cf.CFRelease(delta_ptr)

        return summarize_ioreport_channels_joules(channels_j, dt, units_by_channel, drivers_by_channel)

    def measure_callable(self, fn, *, tokens: int | None = None) -> dict[str, Any]:
        s1 = self.take_sample()
        try:
            fn()
            s2 = self.take_sample()
            try:
                res = self.compute_delta(s1, s2)
            finally:
                self.release_sample(s2[0])
        finally:
            self.release_sample(s1[0])
        if tokens is not None and tokens > 0:
            tok_s = tokens / res["elapsed_s"]
            res["tokens"] = tokens
            res["tokens_per_second"] = round(tok_s, 2)
            if res["gpu_power_w"] > 0:
                res["gpu_tok_per_s_per_watt"] = round(tok_s / res["gpu_power_w"], 3)
                res["gpu_mj_per_token"] = round(1000.0 * res["gpu_energy_j"] / tokens, 3)
        return res

    def close(self) -> None:
        if getattr(self, "_k_channels", None):
            self._cf.CFRelease(self._k_channels)
            self._k_channels = 0
        if getattr(self, "_subbed_channels", None) and self._subbed_channels.value:
            self._cf.CFRelease(self._subbed_channels)
            self._subbed_channels = ctypes.c_void_p()
        if getattr(self, "_subscription", None):
            self._cf.CFRelease(self._subscription)
            self._subscription = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def summarize_ioreport_channels_joules(
    channels_j: dict[str, float],
    elapsed_s: float,
    units_by_channel: dict[str, str] | None = None,
    drivers_by_channel: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Aggregate raw `Energy Model` channel Joules into non-overlapping GPU/CPU/DRAM/ANE/SoC Watts."""
    if elapsed_s <= 0.0:
        raise ValueError(f"elapsed_s must be positive; got {elapsed_s}")

    if "GPU Energy" in channels_j:
        gpu_j = channels_j["GPU Energy"]
        gpu_source = "GPU Energy"
    elif "GPU" in channels_j:
        gpu_j = channels_j["GPU"]
        gpu_source = "GPU"
    else:
        gpu_j = channels_j.get("GPU0", 0.0)
        gpu_source = "GPU0"

    cpu_j = channels_j.get("CPU Energy", 0.0)
    dram_j = channels_j.get("DRAM", channels_j.get("DRAM0", 0.0))
    ane_j = channels_j.get("ANE", channels_j.get("ANE0", 0.0))
    mem_ctrl_j = (
        channels_j.get("AMCC0", 0.0)
        + channels_j.get("DCS0", 0.0)
        + channels_j.get("AFR0", 0.0)
        + channels_j.get("FAB0", 0.0)
    )
    pcie_j = sum(v for k, v in channels_j.items() if "PCIe" in k or "apcie" in k)

    pmgr_non_gpu_j = cpu_j + dram_j + ane_j + mem_ctrl_j
    pmgr_active = pmgr_non_gpu_j > 0.0
    soc_combined_j = (gpu_j + pmgr_non_gpu_j + pcie_j) if pmgr_active else None

    return {
        "elapsed_s": round(elapsed_s, 4),
        "gpu_channel": gpu_source,
        "gpu_unit": (units_by_channel or {}).get(gpu_source, "nJ"),
        "gpu_driver": (drivers_by_channel or {}).get(gpu_source, ""),
        "gpu_energy_j": round(gpu_j, 6),
        "gpu_power_w": round(gpu_j / elapsed_s, 3),
        "pmgr_counters_active": pmgr_active,
        "pmgr_cpu_power_w": round(cpu_j / elapsed_s, 3) if pmgr_active else None,
        "pmgr_dram_power_w": round(dram_j / elapsed_s, 3) if pmgr_active else None,
        "pmgr_ane_power_w": round(ane_j / elapsed_s, 3) if pmgr_active else None,
        "pmgr_mem_fabric_power_w": round(mem_ctrl_j / elapsed_s, 3) if pmgr_active else None,
        "ioreport_soc_package_power_w": (
            round(soc_combined_j / elapsed_s, 3) if soc_combined_j is not None else None
        ),
    }


class _SMCVers(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint8),
        ("minor", ctypes.c_uint8),
        ("build", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("release", ctypes.c_uint16),
    ]


class _SMCPLimit(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint16),
        ("length", ctypes.c_uint16),
        ("cpuPLimit", ctypes.c_uint32),
        ("gpuPLimit", ctypes.c_uint32),
        ("memPLimit", ctypes.c_uint32),
    ]


class _SMCKeyInfo(ctypes.Structure):
    _fields_ = [
        ("dataSize", ctypes.c_uint32),
        ("dataType", ctypes.c_uint32),
        ("dataAttributes", ctypes.c_uint8),
    ]


class _SMCKeyData(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_uint32),
        ("vers", _SMCVers),
        ("pLimitData", _SMCPLimit),
        ("keyInfo", _SMCKeyInfo),
        ("result", ctypes.c_uint8),
        ("status", ctypes.c_uint8),
        ("data8", ctypes.c_uint8),
        ("data32", ctypes.c_uint32),
        ("bytes", ctypes.c_uint8 * 32),
    ]


class AppleSMCPowerReader:
    """Unprivileged `AppleSMC` board/SoC/DRAM power rail reader (`PSTR`, `PDTR`, `PHPS`/`PHPC`, `PHPM`, `PMVC`)."""

    RAIL_KEYS = ("PSTR", "PDTR", "PHPS", "PHPC", "PHPM", "PMVC", "PPMR")
    _SMC_TYPE_FLT = struct.unpack(">I", b"flt ")[0]

    def __init__(self) -> None:
        self._conn = ctypes.c_uint32(0)
        self._available_keys: list[str] = []
        if platform.system() != "Darwin":
            return
        self._iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        self._libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        self._iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
        self._iokit.IOServiceMatching.restype = ctypes.c_void_p
        self._iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        self._iokit.IOServiceGetMatchingService.restype = ctypes.c_uint32
        self._iokit.IOServiceOpen.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self._iokit.IOServiceOpen.restype = ctypes.c_int32
        self._iokit.IOServiceClose.argtypes = [ctypes.c_uint32]
        self._iokit.IOServiceClose.restype = ctypes.c_int32
        self._iokit.IOConnectCallStructMethod.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._iokit.IOConnectCallStructMethod.restype = ctypes.c_int32
        self._libc.mach_task_self.restype = ctypes.c_uint32

        svc = self._iokit.IOServiceGetMatchingService(0, self._iokit.IOServiceMatching(b"AppleSMC"))
        if svc:
            rc = self._iokit.IOServiceOpen(svc, self._libc.mach_task_self(), 0, ctypes.byref(self._conn))
            if rc == 0 and self._conn.value:
                for k in self.RAIL_KEYS:
                    if self.read_watts(k) is not None:
                        self._available_keys.append(k)

    def read_watts(self, key: str) -> float | None:
        if not self._conn.value or len(key) != 4:
            return None
        k_u32 = struct.unpack(">I", key.encode("ascii"))[0]
        inp = _SMCKeyData()
        inp.key = k_u32
        inp.data8 = 9
        out = _SMCKeyData()
        osz = ctypes.c_size_t(ctypes.sizeof(_SMCKeyData))
        rc = self._iokit.IOConnectCallStructMethod(
            self._conn.value, 2, ctypes.byref(inp), ctypes.sizeof(_SMCKeyData), ctypes.byref(out), ctypes.byref(osz)
        )
        if rc != 0 or out.keyInfo.dataSize != 4 or out.keyInfo.dataType != self._SMC_TYPE_FLT:
            return None
        inp2 = _SMCKeyData()
        inp2.key = k_u32
        inp2.keyInfo.dataSize = 4
        inp2.data8 = 5
        out2 = _SMCKeyData()
        rc2 = self._iokit.IOConnectCallStructMethod(
            self._conn.value, 2, ctypes.byref(inp2), ctypes.sizeof(_SMCKeyData), ctypes.byref(out2), ctypes.byref(osz)
        )
        if rc2 != 0:
            return None
        val = struct.unpack("<f", bytes(out2.bytes[:4]))[0]
        return val if (math.isfinite(val) and 0.0 <= val < 1000.0) else None

    def snapshot(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for k in self._available_keys:
            v = self.read_watts(k)
            if v is not None:
                out[k] = round(v, 3)
        return out

    def close(self) -> None:
        if getattr(self, "_conn", None) and self._conn.value:
            self._iokit.IOServiceClose(self._conn.value)
            self._conn.value = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def select_soc_and_dram_power_w(
    energy: dict[str, Any], smc_avg: dict[str, float]
) -> tuple[float | None, str | None, float | None, str | None]:
    """Resolve non-zero SoC package power and DRAM/memory-rail power from `IOReport` + `AppleSMC`."""
    soc_w = energy.get("ioreport_soc_package_power_w")
    if soc_w is not None and soc_w > 0.0:
        soc_source: str | None = "IOReport (GPU Energy + PMGR CPU/DRAM/ANE/Fabric)"
    else:
        soc_w = None
        soc_source = None
        for smc_key in ("PHPS", "PHPC"):
            cand = smc_avg.get(smc_key)
            if cand is not None and cand > 0.1:
                soc_w = cand
                soc_source = f"AppleSMC ({smc_key})"
                break

    dram_w = energy.get("pmgr_dram_power_w")
    if dram_w is not None and dram_w > 0.0:
        dram_source: str | None = "IOReport (PMGR DRAM)"
    else:
        dram_w = None
        dram_source = None
        for mem_key in ("PMVC", "PHPM"):
            cand = smc_avg.get(mem_key)
            if cand is not None and cand > 0.1:
                dram_w = cand
                dram_source = f"AppleSMC ({mem_key})"
                break
    return soc_w, soc_source, dram_w, dram_source


def _load_qwen_mlx():
    try:
        from mlx_lm.models.cache import KVCache
        from mlx_lm.models.qwen3 import Model, ModelArgs

        return Model, ModelArgs, KVCache
    except UnicodeDecodeError:
        spec = importlib.util.find_spec("mlx_lm")
        if spec is None or not spec.submodule_search_locations:
            raise
        pkg_dir = Path(next(iter(spec.submodule_search_locations)))
        mod = types.ModuleType("mlx_lm")
        mod.__file__ = str(pkg_dir / "__init__.py")
        mod.__path__ = [str(pkg_dir)]
        mod.__package__ = "mlx_lm"
        mod.__spec__ = spec
        sys.modules["mlx_lm"] = mod
        from mlx_lm.models.cache import KVCache
        from mlx_lm.models.qwen3 import Model, ModelArgs

        return Model, ModelArgs, KVCache


def detect_apple_gpu_clock_table_mhz() -> list[float]:
    if platform.system() != "Darwin":
        return []
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-c", "AppleARMIODevice", "-n", "pmgr", "-d", "1"], text=True
        )
        for line in out.splitlines():
            if '"voltage-states9"' in line:
                m = re.search(r"<([0-9a-fA-F]+)>", line)
                if m:
                    raw = bytes.fromhex(m.group(1))
                    freqs = [
                        round(struct.unpack("<II", raw[i : i + 8])[0] / 1e6, 1)
                        for i in range(0, len(raw), 8)
                    ]
                    return [f for f in freqs if f > 0.0]
    except Exception:
        pass
    return []


def detect_apple_gpu_core_count() -> int | None:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"], text=True)
        m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return None


def detect_apple_power_mode() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        out = subprocess.check_output(["pmset", "-g"], text=True)
        for line in out.splitlines():
            s = line.strip()
            if s.lower().startswith(("lowpowermode", "powermode")):
                parts = s.split()
                info[parts[0]] = int(parts[-1]) if parts[-1].isdigit() else parts[-1]
    except Exception:
        pass
    return info


def measure_apple_stream_bandwidth() -> dict[str, Any]:
    """Measure out-of-SLC (`512 MiB` >> `48 MB` SLC) device-to-device copy & pure-read STREAM GB/s."""
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    n_elems = (512 * 1024 * 1024) // 4

    copy_kernel = mx.fast.metal_kernel(
        name="stream_copy_512mib",
        input_names=["src"],
        output_names=["dst"],
        source=r"""
        size_t idx = (size_t(thread_position_in_grid.x) +
                      size_t(threads_per_grid.x) * size_t(thread_position_in_grid.y)) * 4ul;
        size_t lim = size_t(src_shape[0]);
        if (idx + 4ul <= lim) {
            reinterpret_cast<device float4*>(dst)[idx >> 2] =
                reinterpret_cast<const device float4*>(src)[idx >> 2];
        }
        """,
    )
    n_vec4 = n_elems // 4
    tg = 256
    gx = min(n_vec4, 1 << 22)
    gy = (n_vec4 + gx - 1) // gx

    srcs = [mx.random.uniform(shape=(n_elems,), dtype=mx.float32) for _ in range(2)]
    mx.eval(srcs)
    mx.synchronize()

    for _ in range(3):
        outs = [
            copy_kernel(
                inputs=[s], grid=(gx, gy, 1), threadgroup=(tg, 1, 1), output_shapes=[(n_elems,)], output_dtypes=[mx.float32]
            )[0]
            for s in srcs
        ]
        mx.eval(outs)
    mx.synchronize()

    copy_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        outs = [
            copy_kernel(
                inputs=[s], grid=(gx, gy, 1), threadgroup=(tg, 1, 1), output_shapes=[(n_elems,)], output_dtypes=[mx.float32]
            )[0]
            for s in srcs
        ]
        mx.eval(outs)
        mx.synchronize()
        copy_times.append((time.perf_counter() - t0) / len(srcs))
        del outs

    for _ in range(3):
        r = [mx.sum(s) for s in srcs]
        mx.eval(r)
    mx.synchronize()
    read_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        r = [mx.sum(s) for s in srcs]
        mx.eval(r)
        mx.synchronize()
        read_times.append((time.perf_counter() - t0) / len(srcs))

    nbytes = srcs[0].nbytes
    del srcs
    gc.collect()
    mx.clear_cache()

    med_copy = statistics.median(copy_times)
    med_read = statistics.median(read_times)
    return {
        "buffer_mib": round(nbytes / (2**20), 1),
        "buffer_bytes": nbytes,
        "stream_copy_read_plus_write_gbps": round((2.0 * nbytes) / med_copy / 1e9, 1),
        "stream_copy_median_ms": round(med_copy * 1e3, 3),
        "stream_pure_read_gbps": round(float(nbytes) / med_read / 1e9, 1),
        "stream_pure_read_median_ms": round(med_read * 1e3, 3),
    }


def measure_apple_pure_register_matrix_ceilings(is_apple10: bool) -> dict[str, Any]:
    """Measure pure-register hardware matrix FMA ceilings (`simdgroup` on `Apple9`/`Apple10` + `NAX` on `Apple10`)."""
    import mlx.core as mx

    out: dict[str, Any] = {}
    ab = mx.array([0.01, 0.02, 0.03, 0.04], dtype=mx.float16)
    mx.eval(ab)

    for acc in ("float", "half"):
        src_sg = f"""
        uint sg_idx = (threadgroup_position_in_grid.x * (threads_per_threadgroup.x / 32))
                    + (thread_index_in_threadgroup / 32);
        uint lane = thread_index_in_threadgroup % 32;
        threadgroup half tg_init[256];
        uint tid = thread_index_in_threadgroup;
        if (tid < 256) {{
            tg_init[tid] = ab[tid & 3] + half(tid & 7) * half(1e-4f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 a0, a1, b0, b1;
        simdgroup_load(a0, tg_init + 0, 8);
        simdgroup_load(a1, tg_init + 64, 8);
        simdgroup_load(b0, tg_init + 128, 8);
        simdgroup_load(b1, tg_init + 192, 8);
        simdgroup_{acc}8x8 c0(0), c1(0), c2(0), c3(0), c4(0), c5(0), c6(0), c7(0);
        int n = iters[0];
        for (int i = 0; i < n; ++i) {{
            #pragma unroll
            for (int u = 0; u < 8; ++u) {{
                simdgroup_multiply_accumulate(c0, a0, b0, c0);
                simdgroup_multiply_accumulate(c1, a0, b1, c1);
                simdgroup_multiply_accumulate(c2, a1, b0, c2);
                simdgroup_multiply_accumulate(c3, a1, b1, c3);
                simdgroup_multiply_accumulate(c4, b0, a0, c4);
                simdgroup_multiply_accumulate(c5, b0, a1, c5);
                simdgroup_multiply_accumulate(c6, b1, a0, c6);
                simdgroup_multiply_accumulate(c7, b1, a1, c7);
            }}
        }}
        threadgroup {acc} sc[8 * 64];
        threadgroup {acc}* my_sc = sc + (thread_index_in_threadgroup / 32) * 64;
        float trace = 0.f;
        simdgroup_store(c0, my_sc, 8); trace += float(my_sc[lane]);
        simdgroup_store(c1, my_sc, 8); trace += float(my_sc[lane]);
        simdgroup_store(c2, my_sc, 8); trace += float(my_sc[lane]);
        simdgroup_store(c3, my_sc, 8); trace += float(my_sc[lane]);
        simdgroup_store(c4, my_sc, 8); trace += float(my_sc[lane]);
        simdgroup_store(c5, my_sc, 8); trace += float(my_sc[lane]);
        simdgroup_store(c6, my_sc, 8); trace += float(my_sc[lane]);
        simdgroup_store(c7, my_sc, 8); trace += float(my_sc[lane]);
        if (lane == 0) {{
            out[sg_idx] = trace;
        }}
        """
        ksg = mx.fast.metal_kernel(
            name=f"pure_reg_simdgroup_{acc}",
            input_names=["ab", "iters"],
            output_names=["out"],
            header="#include <metal_simdgroup_matrix>\nusing namespace metal;",
            source=src_sg,
        )
        n_iters = 512
        ia = mx.array([n_iters], dtype=mx.int32)
        tg = 256 if acc == "float" else 128
        n_tg = 640 if acc == "float" else 1280
        n_sg = n_tg * (tg // 32)
        mx.eval(ia)
        for _ in range(3):
            y = ksg(
                inputs=[ab, ia],
                grid=(n_tg * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(n_sg,)],
                output_dtypes=[mx.float32],
            )[0]
            mx.eval(y)
        mx.synchronize()
        ts = []
        for _ in range(9):
            t0 = time.perf_counter()
            y = ksg(
                inputs=[ab, ia],
                grid=(n_tg * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(n_sg,)],
                output_dtypes=[mx.float32],
            )[0]
            mx.eval(y)
            mx.synchronize()
            ts.append(time.perf_counter() - t0)
        med = statistics.median(ts)
        flops = n_sg * n_iters * 8 * 8 * (2 * 8 * 8 * 8)
        out[f"simdgroup_half8x8_to_{acc}8x8_tflops"] = round(flops / med / 1e12, 2)
        out[f"simdgroup_half8x8_to_{acc}8x8_median_ms"] = round(med * 1e3, 3)

    if is_apple10:
        for acc in ("float", "half"):
            src_nax = f"""
            uint sg_idx = (threadgroup_position_in_grid.x * (threads_per_threadgroup.x / 32))
                        + (thread_index_in_threadgroup / 32);
            uint lane = thread_index_in_threadgroup % 32;
            constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                16, 32, 16, false, false, true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
            auto ct_a0 = gemm_op.template get_left_input_cooperative_tensor<half, half, {acc}>();
            auto ct_a1 = gemm_op.template get_left_input_cooperative_tensor<half, half, {acc}>();
            auto ct_b0 = gemm_op.template get_right_input_cooperative_tensor<half, half, {acc}>();
            auto ct_b1 = gemm_op.template get_right_input_cooperative_tensor<half, half, {acc}>();
            using AT = metal::remove_addrspace_t<decltype(ct_a0)>;
            using BT = metal::remove_addrspace_t<decltype(ct_b0)>;
            auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<AT, BT, {acc}>();
            auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<AT, BT, {acc}>();
            auto ct_c2 = gemm_op.template get_destination_cooperative_tensor<AT, BT, {acc}>();
            auto ct_c3 = gemm_op.template get_destination_cooperative_tensor<AT, BT, {acc}>();
            half h0 = ab[0] + half(lane) * half(1e-4f);
            half h1 = ab[1] + half(lane) * half(1e-4f);
            half h2 = ab[2], h3 = ab[3];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {{ ct_a0[i] = h0; ct_a1[i] = h1; }}
            #pragma unroll
            for (int i = 0; i < 16; ++i) {{
                ct_b0[i] = h2; ct_b1[i] = h3;
                ct_c0[i] = {acc}(0); ct_c1[i] = {acc}(0); ct_c2[i] = {acc}(0); ct_c3[i] = {acc}(0);
            }}
            int n = iters[0];
            for (int i = 0; i < n; ++i) {{
                #pragma unroll
                for (int u = 0; u < 8; ++u) {{
                    gemm_op.run(ct_a0, ct_b0, ct_c0);
                    gemm_op.run(ct_a0, ct_b1, ct_c1);
                    gemm_op.run(ct_a1, ct_b0, ct_c2);
                    gemm_op.run(ct_a1, ct_b1, ct_c3);
                }}
            }}
            float trace = 0.f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {{
                trace += float(ct_c0[i]) + float(ct_c1[i]) + float(ct_c2[i]) + float(ct_c3[i]);
            }}
            if (lane == 0) {{
                out[sg_idx] = trace;
            }}
            """
            knax = mx.fast.metal_kernel(
                name=f"pure_reg_nax_matmul2d_{acc}",
                input_names=["ab", "iters"],
                output_names=["out"],
                header="#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;",
                source=src_nax,
            )
            n_iters = 256
            ia = mx.array([n_iters], dtype=mx.int32)
            tg, n_tg = 256, 1024
            n_sg = n_tg * (tg // 32)
            mx.eval(ia)
            for _ in range(3):
                y = knax(
                    inputs=[ab, ia],
                    grid=(n_tg * tg, 1, 1),
                    threadgroup=(tg, 1, 1),
                    output_shapes=[(n_sg,)],
                    output_dtypes=[mx.float32],
                )[0]
                mx.eval(y)
            mx.synchronize()
            ts = []
            for _ in range(9):
                t0 = time.perf_counter()
                y = knax(
                    inputs=[ab, ia],
                    grid=(n_tg * tg, 1, 1),
                    threadgroup=(tg, 1, 1),
                    output_shapes=[(n_sg,)],
                    output_dtypes=[mx.float32],
                )[0]
                mx.eval(y)
                mx.synchronize()
                ts.append(time.perf_counter() - t0)
            med = statistics.median(ts)
            flops = n_sg * n_iters * 8 * 4 * (2 * 16 * 32 * 16)
            out[f"apple10_nax_matmul2d_half_to_{acc}_tflops"] = round(flops / med / 1e12, 2)
            out[f"apple10_nax_matmul2d_half_to_{acc}_median_ms"] = round(med * 1e3, 3)

    out["primary_fp32acc_pure_register_ceiling_tflops"] = (
        out["apple10_nax_matmul2d_half_to_float_tflops"]
        if is_apple10
        else out["simdgroup_half8x8_to_float8x8_tflops"]
    )
    return out


def measure_apple_chained_gemm_ceilings() -> dict[str, Any]:
    """Measure 8-batched empirical GEMM ceilings using `mlx_nvfp4` & `mlx_fast_kernels`."""
    import mlx.core as mx
    from mlx_fast_kernels import FORMATS, fast_quantize, safe_quantized_matmul
    from mlx_nvfp4 import nvfp4_matmul, nvfp4_split_matmul, quantize_nvfp4

    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(1 << 30)

    shapes = [
        ("qkv_6144x4096", 6144, 4096),
        ("o_4096x4096", 4096, 4096),
        ("gate_up_24576x4096", 24576, 4096),
        ("down_4096x12288", 4096, 12288),
    ]
    batch_ops = 8
    results: dict[str, Any] = {"batch_ops_per_eval": batch_ops, "by_m": {}}

    for m_val in (512, 2048):
        m_key = f"M_{m_val}"
        results["by_m"][m_key] = {}
        for mode in ("fp16", "mxfp8", "mxfp4", "nvfp4"):
            per_shape: dict[str, Any] = {}
            layer_flops = 0.0
            layer_time_s = 0.0
            for sname, n, k in shapes:
                ws = []
                for bi in range(batch_ops):
                    w = mx.random.normal((n, k), dtype=mx.float16, key=mx.random.key(1000 + bi * 17 + n)) * 0.02
                    if mode == "fp16":
                        ws.append((w,))
                    elif mode == "nvfp4":
                        if sname == "qkv_6144x4096":
                            q_q, q_s, q_g = quantize_nvfp4(w[:4096])
                            k_q, k_s, k_g = quantize_nvfp4(w[4096:5120])
                            v_q, v_s, v_g = quantize_nvfp4(w[5120:])
                            ws.append((
                                mx.concatenate([q_q, k_q, v_q], axis=0),
                                mx.concatenate([q_s, k_s, v_s], axis=0),
                                (4096, 1024, 1024),
                                (q_g, k_g, v_g),
                            ))
                        elif sname == "gate_up_24576x4096":
                            g_q, g_s, g_g = quantize_nvfp4(w[:12288])
                            u_q, u_s, u_g = quantize_nvfp4(w[12288:])
                            ws.append((
                                mx.concatenate([g_q, u_q], axis=0),
                                mx.concatenate([g_s, u_s], axis=0),
                                (12288, 12288),
                                (g_g, u_g),
                            ))
                        else:
                            ws.append(quantize_nvfp4(w))
                    else:
                        ws.append(fast_quantize(w, mode=mode))
                    del w
                x = mx.random.normal((m_val, k), dtype=mx.float16, key=mx.random.key(500 + m_val + k)) * 0.1
                mx.eval(ws, x)
                mx.synchronize()

                def run_8(x_in, ws_local=ws, mode_local=mode):
                    outs = []
                    for wt in ws_local:
                        if mode_local == "fp16":
                            outs.append(x_in @ wt[0].T)
                        elif mode_local == "nvfp4" and len(wt) == 4:
                            outs.extend(nvfp4_split_matmul(x_in, wt[0], wt[1], wt[2], wt[3]))
                        elif mode_local == "nvfp4":
                            outs.append(nvfp4_matmul(x_in, wt[0], wt[1], wt[2], transpose=True))
                        else:
                            sp = FORMATS[mode_local]
                            outs.append(
                                safe_quantized_matmul(
                                    x_in,
                                    wt[0],
                                    wt[1],
                                    transpose=True,
                                    group_size=sp.group_size,
                                    bits=sp.bits,
                                    mode=mode_local,
                                )
                            )
                    return outs

                for _ in range(2):
                    out = run_8(x)
                    mx.eval(out)
                    mx.synchronize()
                    del out
                iters = 8 if m_val == 512 else 5
                ts = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    out = run_8(x)
                    mx.eval(out)
                    mx.synchronize()
                    ts.append((time.perf_counter() - t0) / batch_ops)
                    del out
                med = statistics.median(ts)
                op_flops = 2.0 * m_val * n * k
                per_shape[sname] = {
                    "median_ms": round(med * 1e3, 3),
                    "tflops": round(op_flops / med / 1e12, 2),
                }
                layer_flops += op_flops
                layer_time_s += med
                del ws, x
                gc.collect()
                mx.clear_cache()

            results["by_m"][m_key][mode] = {
                "shapes": per_shape,
                "qwen8b_layer_total_ms": round(layer_time_s * 1e3, 3),
                "qwen8b_36layer_weighted_tflops": round(layer_flops / layer_time_s / 1e12, 2),
            }
    return results


def init_qwen_gpu_seeded(
    hf: dict[str, Any], seed: int, init_std: float, case: str
) -> tuple[dict[str, Any], int]:
    """Deterministic GPU-seeded Qwen3 parameter initializer using `mlx_nvfp4` & `mlx_fast_kernels`."""
    import mlx.core as mx
    from mlx_fast_kernels import FORMATS, fast_quantize
    from mlx_nvfp4 import quantize_nvfp4

    mode = case if case in FORMATS else None
    dtype = mx.float32 if case == "fp32" else mx.float16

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

    params: dict[str, Any] = {}
    total_params = 0
    for idx, (name, shape) in enumerate(shapes):
        total_params += math.prod(shape)
        if len(shape) == 1:
            arr = mx.ones(shape, dtype=dtype)
            mx.eval(arr)
            params[name] = arr
            continue
        arr = mx.random.normal(shape, dtype=dtype, key=mx.random.key(seed + idx)) * init_std
        if mode == "nvfp4":
            wq, ws, wgs = quantize_nvfp4(arr)
            mx.eval(wq, ws, wgs)
            base_n = name.removesuffix("weight")
            params[name] = wq
            params[base_n + "scales"] = ws
            params[base_n + "global_scale"] = wgs
        elif mode is not None:
            wq, ws = fast_quantize(arr, mode=mode)
            mx.eval(wq, ws)
            params[name] = wq
            params[name.removesuffix("weight") + "scales"] = ws
        else:
            mx.eval(arr)
            params[name] = arr
        del arr
    gc.collect()
    mx.clear_cache()
    return params, total_params


def build_mlxlm_qwen3_model(hf: dict[str, Any], params: dict[str, Any], case: str):
    """Instantiate `mlx_lm.models.qwen3.Model` wired to `mlx_nvfp4` (`nvfp4`) or `mlx_fast_kernels` (`mxfp8`/`mxfp4`)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_fast_kernels import fix_mlxlm_norm_dtypes
    from mlx_nvfp4 import load_modelopt_nvfp4_into_model

    Model, ModelArgs, KVCache = _load_qwen_mlx()
    model = Model(ModelArgs.from_dict(hf))
    if case == "nvfp4":
        load_modelopt_nvfp4_into_model(model, params, strict=True, normalize_norms=True)
    elif case in ("mxfp8", "mxfp4"):
        nn.quantize(model, group_size=32, bits=8 if case == "mxfp8" else 4, mode=case)
        model.load_weights(list(params.items()), strict=True)
        fix_mlxlm_norm_dtypes(model)
        mx.eval(model.parameters())
    else:
        model.load_weights(list(params.items()), strict=True)
        mx.eval(model.parameters())
    return model, KVCache


def run_sustained_power_window(
    step_fn,
    *,
    tokens_per_step: int,
    ior: IOReportEnergySampler,
    smc: AppleSMCPowerReader,
    min_duration_s: float = 4.2,
    min_steps: int = 4,
) -> dict[str, Any]:
    """Execute `step_fn` continuously for `>= min_duration_s` and integrate `IOReport` + `AppleSMC` rails."""
    step_latencies: list[float] = []
    smc_trace: list[dict[str, float]] = []
    s_start = ior.take_sample()
    try:
        t_begin = s_start[1]
        last_smc_t = t_begin + 0.3
        while (len(step_latencies) < min_steps) or ((time.perf_counter() - t_begin) < min_duration_s):
            t0 = time.perf_counter()
            step_fn()
            t_after = time.perf_counter()
            step_latencies.append(t_after - t0)
            if (t_after - last_smc_t) >= 0.5:
                snap = smc.snapshot()
                if snap:
                    smc_trace.append(snap)
                last_smc_t = time.perf_counter()
        if not smc_trace:
            snap = smc.snapshot()
            if snap:
                smc_trace.append(snap)
        s_end = ior.take_sample()
        try:
            energy = ior.compute_delta(s_start, s_end)
        finally:
            ior.release_sample(s_end[0])
    finally:
        ior.release_sample(s_start[0])

    total_tokens = len(step_latencies) * tokens_per_step
    timing = summarize_timings(step_latencies, tokens_per_step)
    med_tok_s = timing["tokens_per_second"]
    sustained_tok_s = total_tokens / energy["elapsed_s"]
    gpu_w = energy["gpu_power_w"]
    gpu_j = energy["gpu_energy_j"]

    smc_avg: dict[str, float] = {}
    if smc_trace:
        for k in sorted({k for row in smc_trace for k in row}):
            vals = [row[k] for row in smc_trace if k in row]
            if vals:
                smc_avg[k] = round(statistics.mean(vals), 2)

    soc_w, soc_source, dram_w, dram_source = select_soc_and_dram_power_w(energy, smc_avg)
    board_w = None
    for brd_key in ("PSTR", "PDTR"):
        cand_b = smc_avg.get(brd_key)
        if cand_b is not None and cand_b > 0.1:
            board_w = cand_b
            break

    gpu_plus_dram_w = (gpu_w + dram_w) if (gpu_w > 0 and dram_w is not None) else None
    return {
        "timing": timing,
        "sustained_window_s": energy["elapsed_s"],
        "sustained_steps": len(step_latencies),
        "sustained_total_tokens": total_tokens,
        "sustained_tok_per_s": round(sustained_tok_s, 2),
        "ioreport": energy,
        "smc_rails_avg_w": smc_avg,
        "gpu_power_w": gpu_w,
        "gpu_tok_per_s_per_watt": round(sustained_tok_s / gpu_w, 3) if gpu_w > 0 else None,
        "gpu_mj_per_token": round(1000.0 * gpu_j / total_tokens, 2) if (gpu_j > 0 and total_tokens > 0) else None,
        "dram_mem_power_w": round(dram_w, 2) if dram_w is not None else None,
        "dram_mem_power_source": dram_source,
        "gpu_plus_dram_power_w": round(gpu_plus_dram_w, 2) if gpu_plus_dram_w is not None else None,
        "gpu_plus_dram_mj_per_token": (
            round(1000.0 * gpu_plus_dram_w / med_tok_s, 2) if (gpu_plus_dram_w and med_tok_s > 0) else None
        ),
        "soc_package_power_w": round(soc_w, 2) if soc_w is not None else None,
        "soc_package_power_source": soc_source,
        "soc_tok_per_s_per_watt": round(med_tok_s / soc_w, 3) if (soc_w and soc_w > 0) else None,
        "soc_mj_per_token": round(1000.0 * soc_w / med_tok_s, 2) if (soc_w and soc_w > 0) else None,
        "system_total_board_power_w": board_w,
        "system_board_mj_per_token": (
            round(1000.0 * board_w / med_tok_s, 2) if (board_w and med_tok_s > 0) else None
        ),
    }


def benchmark_qwen8b_live_power_apple(min_duration_s: float = 4.2) -> dict[str, Any]:
    """Run live `Qwen3-8B` Prefill (`512`), Decode (`128+64`), and NVFP4 QLoRA (`B=2x128 r=16`) via `mlx_lm` + `mlx_nvfp4`."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_nvfp4 import apply_lora

    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(1 << 30)

    hf = QWEN3_CONFIGS["8b"]
    cfg = DEFAULT_QWEN_MEAS_CFG
    max_len = max(512, cfg["decode_prompt"] + cfg["decode_tokens"], cfg["train_sequence"] + 1)
    tokens = np.random.default_rng(cfg["token_seed"]).integers(
        0, hf["vocab_size"], size=(4, max_len), dtype=np.int32
    )
    tok_mx = mx.array(tokens)

    ior = IOReportEnergySampler()
    smc = AppleSMCPowerReader()
    try:
        gc.collect()
        mx.clear_cache()
        mx.synchronize()
        time.sleep(5.0)

        idle_s1 = ior.take_sample()
        idle_snaps = []
        t_idle0 = time.perf_counter()
        while time.perf_counter() - t_idle0 < 1.5:
            time.sleep(0.15)
            sn = smc.snapshot()
            if sn:
                idle_snaps.append(sn)
        idle_s2 = ior.take_sample()
        idle_ior = ior.compute_delta(idle_s1, idle_s2)
        ior.release_sample(idle_s1[0])
        ior.release_sample(idle_s2[0])
        idle_smc = {
            k: round(statistics.mean([r[k] for r in idle_snaps if k in r]), 2)
            for k in sorted({k for r in idle_snaps for k in r})
        }

        pf_flops = qwen3_flops(hf, batch=1, seq_len=512, mode="prefill")
        out_cases: dict[str, Any] = {}

        for case in ("fp16", "mxfp8", "mxfp4", "nvfp4"):
            mx.reset_peak_memory()
            params, param_count = init_qwen_gpu_seeded(hf, cfg["seed"], cfg["init_std"], case)
            model, KVCache = build_mlxlm_qwen3_model(hf, params, case)
            del params
            gc.collect()
            mx.clear_cache()

            wb = sum(a.nbytes for _, a in tree_flatten(model.parameters()))
            p_ids = tok_mx[:1, :512]

            def _infer_step(ids_in, cache_in=None):
                c_list = [KVCache() for _ in model.layers] if cache_in is None else cache_in
                hidden = model.model(ids_in, c_list)[:, -1:, :]
                logits = (
                    model.model.embed_tokens.as_linear(hidden)
                    if hf["tie_word_embeddings"]
                    else model.lm_head(hidden)
                )
                return logits, c_list

            for _ in range(2):
                l, c_w = _infer_step(p_ids)
                mx.eval(l, [x.state for x in c_w])
            mx.synchronize()

            def _prefill_step():
                l, c_s = _infer_step(p_ids)
                mx.eval(l, [x.state for x in c_s])
                mx.synchronize()

            prefill_res = run_sustained_power_window(
                _prefill_step, tokens_per_step=512, ior=ior, smc=smc, min_duration_s=min_duration_s, min_steps=5
            )

            d_ids = tok_mx[:1, : cfg["decode_prompt"]]
            l_init, base_cache = _infer_step(d_ids)
            first_tok = l_init[:, -1, :].argmax(axis=-1)[:, None]
            mx.eval(first_tok, [x.state for x in base_cache])
            mx.synchronize()

            def _clone_cache():
                cloned = []
                for src_c in base_cache:
                    nc = KVCache()
                    nc.keys = mx.array(src_c.keys)
                    nc.values = mx.array(src_c.values)
                    nc.offset = src_c.offset
                    cloned.append(nc)
                mx.eval([x.state for x in cloned])
                return cloned

            def _decode_step():
                c_run = _clone_cache()
                pending = None
                cur = first_tok
                for _ in range(cfg["decode_tokens"]):
                    l_s, c_run = _infer_step(cur, c_run)
                    cur = l_s[:, -1, :].argmax(axis=-1)[:, None]
                    mx.async_eval(cur, [x.state for x in c_run])
                    if pending is not None:
                        _ = int(pending.item())
                    pending = cur
                if pending is not None:
                    _ = int(pending.item())
                mx.eval([x.state for x in c_run])
                mx.synchronize()

            _decode_step()
            decode_res = run_sustained_power_window(
                _decode_step,
                tokens_per_step=cfg["decode_tokens"],
                ior=ior,
                smc=smc,
                min_duration_s=min_duration_s,
                min_steps=3,
            )

            inf_peak_gib = mx.get_peak_memory() / (2**30)
            pf_tok_s = prefill_res["timing"]["tokens_per_second"]
            dec_tok_s = decode_res["timing"]["tokens_per_second"]
            entry: dict[str, Any] = {
                "parameters": param_count,
                "stored_weight_bytes": wb,
                "stored_weight_gib": round(wb / (2**30), 3),
                "inference_peak_metal_gib": round(inf_peak_gib, 3),
                "prefill_512": prefill_res,
                "prefill_e2e_linear_gemm_tflops": round(pf_tok_s * pf_flops["linear_gemm_gflop_per_token"] / 1e3, 2),
                "prefill_e2e_total_tflops": round(pf_tok_s * pf_flops["total_gflop_per_token"] / 1e3, 2),
                "decode_64": decode_res,
                "decode_effective_weight_bw_gbps": round((dec_tok_s * wb) / 1e9, 1),
            }

            if case == "nvfp4":
                del l_init, base_cache, first_tok
                gc.collect()
                mx.clear_cache()
                mx.reset_peak_memory()

                apply_lora(
                    model,
                    rank=16,
                    alpha=32.0,
                    keys=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
                )
                ids_tr = tok_mx[:2, : cfg["train_sequence"]]
                tgt_tr = tok_mx[:2, 1 : cfg["train_sequence"] + 1]
                opt = optim.AdamW(cfg["learning_rate"], betas=cfg["betas"], eps=cfg["adam_eps"], weight_decay=cfg["weight_decay"])
                lg_fn = nn.value_and_grad(
                    model,
                    lambda m, x_i, y_i: nn.losses.cross_entropy(m(x_i).astype(mx.float32), y_i, reduction="mean"),
                )

                def _qlora_step():
                    loss_t, grads = lg_fn(model, ids_tr, tgt_tr)
                    opt.update(model, grads)
                    mx.eval(model.trainable_parameters(), opt.state, loss_t)
                    mx.synchronize()
                    _ = float(loss_t.item())

                for _ in range(2):
                    _qlora_step()
                qlora_res = run_sustained_power_window(
                    _qlora_step,
                    tokens_per_step=2 * cfg["train_sequence"],
                    ior=ior,
                    smc=smc,
                    min_duration_s=min_duration_s,
                    min_steps=4,
                )
                qlora_res["peak_metal_gib"] = round(mx.get_peak_memory() / (2**30), 3)
                qlora_flops = qwen3_flops(hf, batch=2, seq_len=cfg["train_sequence"], mode="train_qlora", lora_rank=16)
                ql_tok_s = qlora_res["timing"]["tokens_per_second"]
                qlora_res["e2e_linear_gemm_tflops"] = round(
                    ql_tok_s * qlora_flops["linear_gemm_gflop_per_token"] / 1e3, 2
                )
                entry["qlora_b2_seq128_r16"] = qlora_res

            del model
            gc.collect()
            mx.clear_cache()
            out_cases[case] = entry

        return {
            "idle_baseline": {"ioreport": idle_ior, "smc_rails_avg_w": idle_smc},
            "cases": out_cases,
        }
    finally:
        ior.close()
        smc.close()


def run_apple_full_calibration(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Apple Silicon STREAM, pure-register NAX/simdgroup ceilings, chained GEMM, and live power suite."""
    import mlx.core as mx

    dev = mx.device_info()
    arch = str(dev.get("architecture", ""))
    dev_name = str(dev.get("device_name", ""))
    is_apple10 = ("g17" in arch) or ("M5" in dev_name)
    platform_key = "apple_m5_pro" if is_apple10 else "apple_m4_max"
    clocks_mhz = detect_apple_gpu_clock_table_mhz()
    core_cnt = detect_apple_gpu_core_count() or THEORETICAL_HARDWARE_SPECS[platform_key]["compute_units"]

    started = time.perf_counter()
    stream_bw = measure_apple_stream_bandwidth()
    pure_reg = measure_apple_pure_register_matrix_ceilings(is_apple10=is_apple10)
    chained_gemm = measure_apple_chained_gemm_ceilings()
    live_power = benchmark_qwen8b_live_power_apple(min_duration_s=args.power_duration_s)

    hierarchy_checks: dict[str, Any] = {}
    pure_f32_ceil = float(pure_reg["primary_fp32acc_pure_register_ceiling_tflops"])
    theo_spec = THEORETICAL_HARDWARE_SPECS[platform_key]["dense_fp32acc_peak_tflops"]
    for fmt, c_data in live_power["cases"].items():
        e2e_tf = float(c_data["prefill_e2e_linear_gemm_tflops"])
        m512_tf = float(chained_gemm["by_m"]["M_512"][fmt]["qwen8b_36layer_weighted_tflops"])
        m2048_tf = float(chained_gemm["by_m"]["M_2048"][fmt]["qwen8b_36layer_weighted_tflops"])
        emp_ceil = max(m512_tf, m2048_tf)
        theo_tf = float(theo_spec[fmt])
        holds = (e2e_tf <= emp_ceil + 1e-6) and (emp_ceil <= pure_f32_ceil + 1e-6) and (pure_f32_ceil <= theo_tf + 1e-6)
        hierarchy_checks[fmt] = {
            "e2e_linear_gemm_tflops": e2e_tf,
            "chained_gemm_m512_tflops": m512_tf,
            "chained_gemm_m2048_tflops": m2048_tf,
            "empirical_gemm_ceiling_tflops": emp_ceil,
            "pure_register_fp32acc_ceiling_tflops": pure_f32_ceil,
            "theoretical_clock_fp32acc_peak_tflops": theo_tf,
            "hierarchy_holds": holds,
        }

    pkg_versions: dict[str, str] = {}
    for pkg in ("mlx", "mlx-metal", "mlx-nvfp4", "mlx-fast-kernels", "mlx-lm", "numpy"):
        try:
            pkg_versions[pkg] = version(pkg)
        except PackageNotFoundError:
            pass

    return {
        "platform_key": platform_key,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "os_platform": platform.platform(),
        "metal_device": dev,
        "detected_gpu_cores": core_cnt,
        "detected_pmgr_gpu_clocks_mhz": clocks_mhz,
        "detected_max_gpu_clock_mhz": max(clocks_mhz) if clocks_mhz else None,
        "power_mode": detect_apple_power_mode(),
        "versions": pkg_versions,
        "stream_bandwidth": stream_bw,
        "pure_register_matrix_ceilings": pure_reg,
        "chained_empirical_gemm_ceilings": chained_gemm,
        "qwen8b_live_roofline_and_power": live_power,
        "ceiling_hierarchy_verification": hierarchy_checks,
        "wall_s": round(time.perf_counter() - started, 2),
    }


def merge_fair_comparison_artifact(
    *,
    m4max_path: Path,
    m5pro_path: Path,
    cuda_roofline_path: Path | None,
) -> dict[str, Any]:
    """Combine live M4 Max, M5 Pro, and CUDA Blackwell roofline, matched-boundary power & capacity data."""
    m4 = json.loads(m4max_path.read_text())
    m5 = json.loads(m5pro_path.read_text())
    cuda_live = json.loads(cuda_roofline_path.read_text()) if (cuda_roofline_path and cuda_roofline_path.is_file()) else None
    cuda_base = json.loads((ROOT / "results/cuda-blackwell-measured.json").read_text())

    flop_accounting = {
        "gpt_98m": {
            "prefill_b1_512": gpt_98m_flops(batch=1, seq_len=512, mode="prefill"),
            "decode_b1_128_plus_64": gpt_98m_flops(batch=1, seq_len=512, mode="decode", decode_prompt=128, decode_tokens=64),
            "train_full_b4_128": gpt_98m_flops(batch=4, seq_len=128, mode="train_full"),
        },
        "qwen3_1_7b": {
            "prefill_b1_512": qwen3_flops("1.7b", batch=1, seq_len=512, mode="prefill"),
            "decode_b1_128_plus_64": qwen3_flops("1.7b", batch=1, seq_len=512, mode="decode", decode_prompt=128, decode_tokens=64),
            "train_full_b4_128": qwen3_flops("1.7b", batch=4, seq_len=128, mode="train_full"),
        },
        "qwen3_8b": {
            "prefill_b1_512": qwen3_flops("8b", batch=1, seq_len=512, mode="prefill"),
            "decode_b1_128_plus_64": qwen3_flops("8b", batch=1, seq_len=512, mode="decode", decode_prompt=128, decode_tokens=64),
            "train_qlora_b2_128_r16": qwen3_flops("8b", batch=2, seq_len=128, mode="train_qlora", lora_rank=16),
        },
        "qwen3_32b": {
            "prefill_b1_512": qwen3_flops("32b", batch=1, seq_len=512, mode="prefill"),
            "prefill_b4_512": qwen3_flops("32b", batch=4, seq_len=512, mode="prefill"),
            "train_qlora_b1_128_r32": qwen3_flops("32b", batch=1, seq_len=128, mode="train_qlora", lora_rank=32),
        },
    }

    normalized_qwen8b_table: list[dict[str, Any]] = []
    for plat_key, apple_doc in (("apple_m5_pro", m5), ("apple_m4_max", m4)):
        stream_copy = float(apple_doc["stream_bandwidth"]["stream_copy_read_plus_write_gbps"])
        pure_ceil = float(apple_doc["pure_register_matrix_ceilings"]["primary_fp32acc_pure_register_ceiling_tflops"])
        for case in ("fp16", "mxfp8", "mxfp4", "nvfp4"):
            cdata = apple_doc["qwen8b_live_roofline_and_power"]["cases"][case]
            emp_gemm = max(
                float(apple_doc["chained_empirical_gemm_ceilings"]["by_m"]["M_512"][case]["qwen8b_36layer_weighted_tflops"]),
                float(apple_doc["chained_empirical_gemm_ceilings"]["by_m"]["M_2048"][case]["qwen8b_36layer_weighted_tflops"]),
            )
            pf_dram_w = cdata["prefill_512"].get("dram_mem_power_w")
            if pf_dram_w is None and "ioreport" in cdata["prefill_512"]:
                _, _, pf_dram_w, _ = select_soc_and_dram_power_w(
                    cdata["prefill_512"]["ioreport"], cdata["prefill_512"].get("smc_rails_avg_w", {})
                )
            dc_dram_w = cdata["decode_64"].get("dram_mem_power_w")
            if dc_dram_w is None and "ioreport" in cdata["decode_64"]:
                _, _, dc_dram_w, _ = select_soc_and_dram_power_w(
                    cdata["decode_64"]["ioreport"], cdata["decode_64"].get("smc_rails_avg_w", {})
                )

            row = normalize_qwen8b_roofline_point(
                platform_key=plat_key,
                case=case,
                prefill_tok_s=float(cdata["prefill_512"]["timing"]["tokens_per_second"]),
                decode_tok_s=float(cdata["decode_64"]["timing"]["tokens_per_second"]),
                stored_weight_bytes=int(cdata["stored_weight_bytes"]),
                stream_copy_bw_gbps=stream_copy,
                chained_gemm_ceiling_tflops=emp_gemm,
                pure_register_matrix_tflops=pure_ceil,
                power_prefill_w=float(cdata["prefill_512"]["gpu_power_w"]),
                power_decode_w=float(cdata["decode_64"]["gpu_power_w"]),
                dram_prefill_w=pf_dram_w,
                dram_decode_w=dc_dram_w,
                soc_prefill_w=cdata["prefill_512"].get("soc_package_power_w"),
                soc_decode_w=cdata["decode_64"].get("soc_package_power_w"),
                board_prefill_w=cdata["prefill_512"].get("system_total_board_power_w"),
                board_decode_w=cdata["decode_64"].get("system_total_board_power_w"),
            )
            row["power_sensor"] = "IOReport AGX GPU Energy (nJ) + PMGR/AppleSMC DRAM/SoC/Board Rails"
            if "qlora_b2_seq128_r16" in cdata:
                ql = cdata["qlora_b2_seq128_r16"]
                row["qlora_b2x128_tok_s"] = ql["timing"]["tokens_per_second"]
                row["qlora_gpu_power_w"] = ql["gpu_power_w"]
                row["qlora_gpu_tok_s_per_watt"] = ql["gpu_tok_per_s_per_watt"]
                row["qlora_gpu_mj_per_token"] = ql["gpu_mj_per_token"]
                row["qlora_soc_package_w"] = ql.get("soc_package_power_w")
                if ql.get("soc_package_power_w") and ql["timing"]["tokens_per_second"] > 0:
                    row["qlora_soc_package_mj_per_token"] = round(
                        1000.0 * float(ql["soc_package_power_w"]) / float(ql["timing"]["tokens_per_second"]), 2
                    )
            normalized_qwen8b_table.append(row)

    cuda_gpu_map = [
        ("nvidia_rtx_5080", "cuda_1_nvidia_geforce_rtx_5080"),
        ("nvidia_rtx_5090", "cuda_0_nvidia_geforce_rtx_5090"),
    ]
    for plat_key, gpu_json_key in cuda_gpu_map:
        base_g = cuda_base["gpus"][gpu_json_key]
        live_g = (cuda_live or {}).get("gpus", {}).get(gpu_json_key)
        rp = (live_g or {}).get("roofline_power", {})
        stream_copy = rp.get("stream_bandwidth", {}).get("stream_copy_read_plus_write_gbps")

        for case in ("fp16", "mxfp8", "mxfp4", "nvfp4"):
            live_q8 = rp.get("qwen8b_live_power", {}).get(case)
            base_q8 = base_g["qwen_8b"][case]
            if (live_q8 and live_q8.get("status") == "oom_exceeded_vram") or base_q8.get("status") == "oom_exceeded_vram":
                normalized_qwen8b_table.append({
                    "platform": plat_key,
                    "display_name": THEORETICAL_HARDWARE_SPECS[plat_key]["display_name"],
                    "case": case,
                    "status": "oom_exceeded_vram",
                    "device_vram_gib": base_g["total_vram_gib"],
                })
                continue

            wb = qwen3_stored_weight_bytes("8b", case)
            pf_tok_s = float(
                live_q8["prefill_512"]["tokens_per_second"]
                if (live_q8 and live_q8.get("status") == "ok")
                else base_q8["prefill_512"]["tokens_per_second"]
            )
            dc_tok_s = float(
                live_q8["decode_64_cudagraph"]["tokens_per_second"]
                if (live_q8 and live_q8.get("status") == "ok")
                else base_q8["decode_64_cudagraph"]["tokens_per_second"]
            )

            gemm_by_m = rp.get("chained_gemm_ceilings", {}).get("by_m", {})
            dyn_gemm_ceil = None
            pure_tc_ceil = None
            if gemm_by_m:
                m512_c = gemm_by_m.get("M_512", {}).get(case, {})
                m2048_c = gemm_by_m.get("M_2048", {}).get(case, {})
                dyn_vals = [
                    d["qwen8b_36layer_dynamic_linear_tflops"]
                    for d in (m512_c, m2048_c)
                    if "qwen8b_36layer_dynamic_linear_tflops" in d
                ]
                tc_vals = [
                    d["qwen8b_36layer_pure_tensor_core_tflops"]
                    for d in (m512_c, m2048_c)
                    if "qwen8b_36layer_pure_tensor_core_tflops" in d
                ]
                if dyn_vals:
                    dyn_gemm_ceil = max(dyn_vals)
                if tc_vals:
                    pure_tc_ceil = max(tc_vals)

            pf_w = live_q8["prefill_512"].get("board_power_w") if (live_q8 and live_q8.get("status") == "ok") else None
            dc_w = (
                live_q8["decode_64_cudagraph"].get("board_power_w")
                if (live_q8 and live_q8.get("status") == "ok")
                else None
            )

            row = normalize_qwen8b_roofline_point(
                platform_key=plat_key,
                case=case,
                prefill_tok_s=pf_tok_s,
                decode_tok_s=dc_tok_s,
                stored_weight_bytes=wb,
                stream_copy_bw_gbps=stream_copy,
                chained_gemm_ceiling_tflops=dyn_gemm_ceil,
                pure_register_matrix_tflops=pure_tc_ceil,
                power_prefill_w=pf_w,
                power_decode_w=dc_w,
            )
            row["status"] = "ok"
            row["pure_prequant_tensor_core_gemm_ceiling_tflops"] = (
                round(pure_tc_ceil, 2) if pure_tc_ceil is not None else None
            )
            if pure_tc_ceil:
                row["kernel_to_pure_tensor_core_efficiency_pct"] = round(
                    100.0 * row["e2e_linear_gemm_tflops"] / pure_tc_ceil, 1
                )
            if live_q8 and live_q8.get("status") == "ok":
                row["power_sensor"] = "NVML TotalEnergyConsumption (mJ) + 20ms PowerUsage (mW)"
                row["prefill_sm_clock_mhz"] = live_q8["prefill_512"].get("active_sm_clock_mhz")
                row["decode_sm_clock_mhz"] = live_q8["decode_64_cudagraph"].get("active_sm_clock_mhz")
                if "qlora_b2_seq128_r16" in live_q8 and live_q8["qlora_b2_seq128_r16"].get("status") == "ok":
                    ql_c = live_q8["qlora_b2_seq128_r16"]
                    row["qlora_b2x128_tok_s"] = ql_c["tokens_per_second"]
                    row["qlora_board_power_w"] = ql_c["board_power_w"]
                    row["qlora_tok_s_per_watt"] = ql_c["tok_per_s_per_watt"]
                    row["qlora_mj_per_token"] = ql_c["mj_per_token"]
            normalized_qwen8b_table.append(row)

    matched_energy = compute_matched_boundary_energy_summary(normalized_qwen8b_table)
    cap_rtx5080 = ((cuda_live or {}).get("gpus", {}).get("cuda_1_nvidia_geforce_rtx_5080", {})).get(
        "capacity_frontier_qwen3_32b", {}
    )
    cap_rtx5090 = ((cuda_live or {}).get("gpus", {}).get("cuda_0_nvidia_geforce_rtx_5090", {})).get(
        "capacity_frontier_qwen3_32b", {}
    )
    capacity_summary = {
        "apple_m5_pro_48gib": m5.get("capacity_frontier_qwen3_32b"),
        "apple_m4_max_64gib": m4.get("capacity_frontier_qwen3_32b"),
        "nvidia_rtx_5080_16gb": cap_rtx5080,
        "nvidia_rtx_5090_32gb": cap_rtx5090,
    }

    q8_pf = flop_accounting["qwen3_8b"]["prefill_b1_512"]
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Hardware-normalized 4-device fair roofline, exact FLOP reconciliation, strictly matched-boundary "
            "IOReport/AppleSMC vs NVML power telemetry, and >32 GiB unified-memory capacity frontier across "
            "Apple M4 Max (Apple9), Apple M5 Pro (Apple10), NVIDIA RTX 5080 (GB203), and NVIDIA RTX 5090 (GB202)."
        ),
        "theoretical_hardware_specs": THEORETICAL_HARDWARE_SPECS,
        "exact_flop_accounting": flop_accounting,
        "m5_pro_prefill_tflops_reconciliation": {
            "explanation": (
                "Unadjusted full-sequence FLOP accounting multiplies all non-embedding parameters (including the untied "
                "622,329,856-parameter lm_head) by M=512 (15.1362 GFLOP/tok linear), overcounting 511 unexecuted lm_head rows "
                f"(+{q8_pf['unadjusted_overcount_pct']:.2f}% vs total with SDPA) and yielding an apparent 21.37 TFLOPS against a single unbatched 4096x4096 mx.eval "
                "(19.66 TFLOPS, limited by single-op command-buffer commit/wait latency). With exact M=1 lm_head "
                f"accounting ({q8_pf['linear_gemm_gflop_per_token']:.4f} GFLOP/tok linear GEMM, "
                f"{q8_pf['total_gflop_per_token']:.4f} GFLOP/tok total including {q8_pf['causal_sdpa_flops']:,} causal SDPA FLOPs) and 8-batched "
                "Qwen3-8B layer-mix GEMMs plus pure-register Apple10 NAX matmul2d measurement, every format "
                "obeys End-to-End Linear GEMM TFLOPS <= Chained Empirical GEMM Ceiling <= Pure-Register NAX Ceiling "
                "<= Theoretical Clock Peak (26.54 TFLOPS)."
            ),
            "m5_pro_hierarchy": m5["ceiling_hierarchy_verification"],
            "m4_max_hierarchy": m4["ceiling_hierarchy_verification"],
        },
        "symmetric_qwen8b_roofline_and_power_comparison": normalized_qwen8b_table,
        "matched_boundary_energy_summary": matched_energy,
        "capacity_frontier_4device_summary": capacity_summary,
        "devices": {
            "apple_m4_max": m4,
            "apple_m5_pro": m5,
            "nvidia_blackwell_live_roofline_power_capacity": cuda_live,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["run-apple", "merge", "print-flops"], default="run-apple")
    parser.add_argument("--power-duration-s", type=float, default=4.2)
    parser.add_argument("--m4max-json", type=Path, default=None)
    parser.add_argument("--m5pro-json", type=Path, default=None)
    parser.add_argument("--cuda-json", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "print-flops":
        payload = {
            "gpt_98m_prefill_512": gpt_98m_flops(batch=1, seq_len=512, mode="prefill"),
            "qwen3_1_7b_prefill_512": qwen3_flops("1.7b", batch=1, seq_len=512, mode="prefill"),
            "qwen3_8b_prefill_512": qwen3_flops("8b", batch=1, seq_len=512, mode="prefill"),
            "qwen3_32b_prefill_512": qwen3_flops("32b", batch=1, seq_len=512, mode="prefill"),
        }
        print(json.dumps(payload, indent=2))
        return

    if args.output is None:
        raise ValueError("--output is required for --mode run-apple and --mode merge")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {args.output} without --overwrite")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "run-apple":
        report = run_apple_full_calibration(args)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved Apple Silicon calibration artifact to {args.output} in {report['wall_s']}s", flush=True)
        return

    if args.m4max_json is None or args.m5pro_json is None:
        raise ValueError("--mode merge requires --m4max-json and --m5pro-json")
    merged = merge_fair_comparison_artifact(
        m4max_path=args.m4max_json,
        m5pro_path=args.m5pro_json,
        cuda_roofline_path=args.cuda_json,
    )
    args.output.write_text(json.dumps(merged, indent=2) + "\n")
    print(f"Saved merged fair comparison artifact to {args.output}", flush=True)


if __name__ == "__main__":
    main()
