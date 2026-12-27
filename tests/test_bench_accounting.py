"""Unit tests for FLOP/byte accounting, symmetric roofline invariants, matched-boundary energy, IOReport, and NVML."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import mlx.core as mx

BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

import apple_benchmark as ab
import cuda_benchmark as cb


class BenchAccountingAndPowerTests(unittest.TestCase):
    def test_exact_transformer_flop_and_weight_byte_accounting(self):
        g98 = ab.gpt_98m_flops(batch=1, seq_len=512, mode="prefill")
        q17 = ab.qwen3_flops("1.7b", batch=1, seq_len=512, mode="prefill")
        q8 = ab.qwen3_flops("8b", batch=1, seq_len=512, mode="prefill")
        q32 = ab.qwen3_flops("32b", batch=1, seq_len=512, mode="prefill")

        self.assertEqual(g98["total_params"], 98_323_200)
        self.assertEqual(q17["total_params"], 1_720_574_976)
        self.assertEqual(q8["total_params"], 8_190_735_360)
        self.assertEqual(q32["total_params"], 32_762_123_264)

        self.assertEqual(q8["embed_lookup_params"], 151_936 * 4096)
        self.assertEqual(q8["head_projection_params"], 151_936 * 4096)
        self.assertEqual(q8["head_evaluated_tokens"], 1)
        self.assertEqual(q8["body_linear_gemm_flops"], 7_112_465_842_176)
        self.assertEqual(q8["head_linear_gemm_flops"], 1_244_659_712)
        self.assertEqual(q8["linear_gemm_flops"], 7_113_710_501_888)
        self.assertEqual(q8["causal_sdpa_flops"], 36 * 4 * 32 * (512 * 513 // 2) * 128)
        self.assertAlmostEqual(q8["linear_gemm_gflop_per_token"], 13.893965824, places=9)
        self.assertAlmostEqual(q8["total_gflop_per_token"], 14.04525568, places=8)
        self.assertGreater(g98["unadjusted_overcount_pct"], 0.0)
        self.assertGreater(q8["unadjusted_overcount_pct"], 8.0)
        self.assertGreater(q8["unadjusted_overcount_flops"], 0)

        q8_dec = ab.qwen3_flops("8b", batch=1, seq_len=512, mode="decode", decode_prompt=128, decode_tokens=64)
        self.assertEqual(q8_dec["tokens"], 64)
        self.assertEqual(q8_dec["linear_gemm_flops"], 64 * 2 * (q8["body_2d_params"] + q8["head_projection_params"]))

        q8_qlora = ab.qwen3_flops("8b", batch=2, seq_len=128, mode="train_qlora", lora_rank=16)
        self.assertEqual(q8_qlora["trainable_params"], 43_955_200)
        self.assertEqual(q8_qlora["fwd_frozen_base_gemm_flops"], q8_qlora["bwd_frozen_base_dx_gemm_flops"])

        q17_full = ab.qwen3_flops("1.7b", batch=4, seq_len=128, mode="train_full")
        self.assertEqual(q17_full["bwd_linear_gemm_flops"], 2 * q17_full["fwd_linear_gemm_flops"])

        mini_hf = {
            "model_type": "qwen3",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 128,
            "tie_word_embeddings": False,
        }
        for case in ("fp32", "fp16", "mxfp8", "mxfp4", "nvfp4"):
            p_mini, _ = ab.init_qwen_gpu_seeded(mini_hf, 7, 0.02, case)
            actual_bytes = sum(a.nbytes for a in p_mini.values())
            self.assertEqual(ab.qwen3_stored_weight_bytes(mini_hf, case), actual_bytes)

        for bad_kwargs in (
            {"batch": 0, "seq_len": 16, "mode": "prefill"},
            {"batch": 1, "seq_len": -1, "mode": "prefill"},
            {"batch": 1, "seq_len": 16, "mode": "unknown"},
            {"batch": 1, "seq_len": 16, "mode": "decode", "decode_tokens": 0},
            {"batch": 1, "seq_len": 16, "mode": "train_qlora", "lora_rank": 0},
        ):
            with self.assertRaises(ValueError):
                ab.qwen3_flops("8b", **bad_kwargs)
        with self.assertRaises(ValueError):
            ab.gpt_98m_flops(batch=0, seq_len=16)
        with self.assertRaises(ValueError):
            ab.qwen3_stored_weight_bytes("8b", "int4")

    def test_roofline_invariants_and_strict_matched_boundary_energy_accounting(self):
        specs = ab.THEORETICAL_HARDWARE_SPECS
        for k in ("nvidia_rtx_5080", "nvidia_rtx_5090"):
            p = specs[k]["dense_fp32acc_peak_tflops"]
            sp = specs[k]["dense_fp16acc_or_sparse_tops_footnote"]
            self.assertAlmostEqual(p["mxfp8"] / p["fp16"], 4.0, places=2)
            self.assertAlmostEqual(p["mxfp4"] / p["mxfp8"], 2.0, places=2)
            self.assertEqual(p["mxfp4"], p["nvfp4"])
            self.assertAlmostEqual(sp["fp4_2to4_sparse_tops"] / p["nvfp4"], 2.0, places=2)

        wb_nv = ab.qwen3_stored_weight_bytes("8b", "nvfp4")
        pt_m4 = ab.normalize_qwen8b_roofline_point(
            platform_key="apple_m4_max",
            case="nvfp4",
            prefill_tok_s=882.1,
            decode_tok_s=90.5,
            stored_weight_bytes=wb_nv,
            stream_copy_bw_gbps=411.0,
            chained_gemm_ceiling_tflops=12.82,
            pure_register_matrix_tflops=14.59,
            power_prefill_w=60.94,
            power_decode_w=31.88,
            dram_prefill_w=14.20,
            dram_decode_w=33.23,
            soc_prefill_w=84.67,
            soc_decode_w=83.89,
            board_prefill_w=154.11,
            board_decode_w=131.43,
        )
        self.assertEqual(pt_m4["power_boundary_scope"], "apple_agx_gpu_core_only_excludes_dram_fabric_vrm")
        self.assertAlmostEqual(pt_m4["decode_gpu_plus_dram_mj_per_token"], 719.4, places=1)
        self.assertAlmostEqual(pt_m4["decode_soc_package_mj_per_token"], 927.0, places=1)
        self.assertAlmostEqual(pt_m4["decode_system_board_mj_per_token"], 1452.3, places=1)

        fair_path = BENCH_ROOT / "results/fair-roofline-power-comparison.json"
        cuda_path = BENCH_ROOT / "results/cuda-blackwell-measured.json"
        m5_path = BENCH_ROOT / "results/m5pro-measured.json"
        self.assertTrue(fair_path.is_file())
        self.assertTrue(cuda_path.is_file())
        self.assertTrue(m5_path.is_file())

        doc = json.loads(fair_path.read_text())
        self.assertIn("matched_boundary_energy_summary", doc)
        self.assertIn("unadjusted_overcount_pct", doc["exact_flop_accounting"]["qwen3_8b"]["prefill_b1_512"])
        self.assertIn("kernel_vs_mlx_lm_attribution", doc["devices"]["apple_m4_max"])
        self.assertIn("kernel_vs_mlx_lm_attribution", doc["devices"]["apple_m5_pro"])
        mbe = doc["matched_boundary_energy_summary"]
        lo_pkg, hi_pkg = mbe["package_and_board_ratio_range_x"]
        self.assertGreaterEqual(lo_pkg, 1.25)
        self.assertLessEqual(hi_pkg, 3.0)
        expected_ratio_keys = {
            "case",
            "apple_platform",
            "nvidia_platform",
            "nvidia_discrete_gpu_board_mj_per_token",
            "nvml_board_vs_apple_gpu_plus_dram_x",
            "nvml_board_vs_apple_soc_package_x",
            "nvml_board_vs_apple_full_system_board_x",
        }
        for ratio_row in mbe["matched_boundary_4bit_decode_ratios"]:
            self.assertEqual(set(ratio_row.keys()), expected_ratio_keys)
            self.assertLess(ratio_row["nvml_board_vs_apple_soc_package_x"], 3.0)
            self.assertLess(ratio_row["nvml_board_vs_apple_full_system_board_x"], 2.0)

        for row in doc["symmetric_qwen8b_roofline_and_power_comparison"]:
            if row.get("status") == "oom_exceeded_vram":
                continue
            self.assertLessEqual(row["e2e_linear_gemm_tflops"], row["chained_empirical_gemm_ceiling_tflops"] + 1e-6)
            self.assertLessEqual(
                row["chained_empirical_gemm_ceiling_tflops"], row["pure_register_matrix_ceiling_tflops"] + 1e-6
            )

    def test_ioreport_energy_unit_conversion_and_live_sampling(self):
        self.assertEqual(ab.energy_unit_to_joules("J"), 1.0)
        self.assertEqual(ab.energy_unit_to_joules(" mJ "), 1e-3)
        self.assertEqual(ab.energy_unit_to_joules("uJ"), 1e-6)
        self.assertEqual(ab.energy_unit_to_joules("µJ"), 1e-6)
        self.assertEqual(ab.energy_unit_to_joules("nJ"), 1e-9)
        for bad_unit in ("", "mW", "kWh"):
            with self.assertRaises(ValueError):
                ab.energy_unit_to_joules(bad_unit)

        agg_active = ab.summarize_ioreport_channels_joules(
            {"GPU Energy": 20.0, "GPU0": 18.0, "CPU Energy": 4.0, "DRAM0": 2.0, "AMCC0": 1.0}, 1.0
        )
        self.assertAlmostEqual(agg_active["gpu_power_w"], 20.0, places=3)
        self.assertAlmostEqual(agg_active["ioreport_soc_package_power_w"], 27.0, places=3)

        soc_w, soc_src, dram_w, dram_src = ab.select_soc_and_dram_power_w(
            ab.summarize_ioreport_channels_joules({"GPU Energy": 10.0}, 0.5),
            {"PHPS": 0.0, "PHPC": 34.76, "PMVC": 14.25},
        )
        self.assertAlmostEqual(soc_w, 34.76, places=2)
        self.assertEqual(soc_src, "AppleSMC (PHPC)")
        self.assertAlmostEqual(dram_w, 14.25, places=2)
        self.assertEqual(dram_src, "AppleSMC (PMVC)")

        sampler = ab.IOReportEnergySampler()
        smc = ab.AppleSMCPowerReader()
        try:
            idle_res = sampler.measure_callable(lambda: time.sleep(0.12))
            a = mx.random.normal((2048, 2048), dtype=mx.float16)
            b = mx.random.normal((2048, 2048), dtype=mx.float16)
            mx.eval(a, b)
            mx.synchronize()

            def _burst():
                t_end = time.perf_counter() + 0.18
                while time.perf_counter() < t_end:
                    outs = [a @ b.T for _ in range(6)]
                    mx.eval(outs)
                mx.synchronize()

            busy_res = sampler.measure_callable(_burst, tokens=512)
            self.assertGreater(busy_res["gpu_energy_j"], 0.0)
            self.assertGreater(busy_res["gpu_power_w"], idle_res["gpu_power_w"])
            self.assertIsNone(smc.read_watts("INVALID_KEY"))
        finally:
            sampler.close()
            sampler.close()
            smc.close()
            smc.close()

    def test_nvml_power_sampler_mock_fallbacks_and_trapezoidal_integration(self):
        import torch

        class _FakeNVMLLib:
            def __init__(self, *, uuid_map=None, index_map=None, support_total_energy=True, power_mw=240_000):
                self.uuid_map = uuid_map or {}
                self.index_map = index_map or {}
                self.support_total_energy = support_total_energy
                self.power_mw = power_mw
                self.t0 = time.perf_counter()
                self.shutdown_calls = 0

            def nvmlInit_v2(self) -> int:
                return 0

            def nvmlShutdown(self) -> int:
                self.shutdown_calls += 1
                return 0

            def nvmlDeviceGetHandleByUUID(self, uuid_bytes: bytes, handle_ptr) -> int:
                if uuid_bytes in self.uuid_map:
                    handle_ptr._obj.value = self.uuid_map[uuid_bytes]
                    return 0
                return 6

            def nvmlDeviceGetHandleByIndex_v2(self, idx: int, handle_ptr) -> int:
                if int(idx) in self.index_map:
                    handle_ptr._obj.value = self.index_map[int(idx)]
                    return 0
                return 2

            def nvmlDeviceGetPowerManagementLimit(self, handle: ctypes.c_void_p, lim_ptr) -> int:
                if not handle.value:
                    return 2
                lim_ptr._obj.value = 250_000
                return 0

            def nvmlDeviceGetPowerUsage(self, handle: ctypes.c_void_p, mw_ptr) -> int:
                if not handle.value:
                    return 2
                mw_ptr._obj.value = self.power_mw
                return 0

            def nvmlDeviceGetTotalEnergyConsumption(self, handle: ctypes.c_void_p, mj_ptr) -> int:
                if not self.support_total_energy:
                    return 3
                mj_ptr._obj.value = int(round(100_000.0 + max(0.0, time.perf_counter() - self.t0) * self.power_mw))
                return 0

            def nvmlDeviceGetClockInfo(self, handle: ctypes.c_void_p, _clk_type: int, clk_ptr) -> int:
                if not handle.value:
                    return 2
                clk_ptr._obj.value = 2790
                return 0

        cpu_dev = torch.device("cpu")
        fake1 = _FakeNVMLLib(uuid_map={b"GPU-abcd-1234": 0x5080})
        s1 = cb.NVMLPowerSampler(cpu_dev, physical_gpu_index=1, nvml_lib=fake1, device_uuid_override="abcd-1234")
        w1 = cb.measure_sustained_nvml_window(
            lambda: time.sleep(0.025), tokens_per_step=64, sampler=s1, device=cpu_dev, min_duration_s=0.09, min_steps=3
        )
        self.assertEqual(w1["nvml_energy_source"], "nvmlDeviceGetTotalEnergyConsumption")
        self.assertGreater(w1["mj_per_token"], 0.0)
        s1.close()
        self.assertEqual(fake1.shutdown_calls, 1)

        fake2 = _FakeNVMLLib(index_map={1: 0x5081}, support_total_energy=False, power_mw=180_000)
        s2 = cb.NVMLPowerSampler(cpu_dev, physical_gpu_index=1, nvml_lib=fake2, device_uuid_override="MIG-GPU-missing")
        w2 = cb.measure_sustained_nvml_window(
            lambda: time.sleep(0.025), tokens_per_step=64, sampler=s2, device=cpu_dev, min_duration_s=0.09, min_steps=3
        )
        self.assertEqual(w2["nvml_energy_source"], "nvmlDeviceGetPowerUsage_trapezoidal")
        self.assertAlmostEqual(w2["board_power_w"], 180.0, delta=2.0)
        s2.close()

        with patch.object(cb.ctypes, "CDLL", side_effect=OSError("no nvml")):
            s_none = cb.NVMLPowerSampler(cpu_dev, physical_gpu_index=0)
            self.assertIsNone(s_none.read_power_w())
            s_none.close()

    def test_live_apple_qwen_power_runner_end_to_end_mini_config(self):
        mini_8b = dict(ab.QWEN3_CONFIGS["8b"])
        mini_8b.update({
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
        })
        real_sleep = time.sleep
        with (
            patch.dict(ab.QWEN3_CONFIGS, {"8b": mini_8b}),
            patch.object(ab.time, "sleep", side_effect=lambda s: real_sleep(min(s, 0.03))),
        ):
            res = ab.benchmark_qwen8b_live_power_apple(min_duration_s=0.08)

        self.assertEqual(set(res["cases"].keys()), {"fp16", "mxfp8", "mxfp4", "nvfp4"})
        for fmt, entry in res["cases"].items():
            self.assertGreater(entry["prefill_512"]["timing"]["tokens_per_second"], 0.0)
            self.assertGreater(entry["decode_64"]["timing"]["tokens_per_second"], 0.0)
            self.assertGreater(entry["prefill_512"]["ioreport"]["gpu_energy_j"], 0.0)
            self.assertEqual(entry["stored_weight_bytes"], ab.qwen3_stored_weight_bytes(mini_8b, fmt))
        self.assertIn("qlora_b2_seq128_r16", res["cases"]["nvfp4"])
        self.assertGreater(res["cases"]["nvfp4"]["qlora_b2_seq128_r16"]["timing"]["tokens_per_second"], 0.0)


if __name__ == "__main__":
    unittest.main()
