"""Unit tests for scrape_metrics.py (5-min rolling Prometheus + OOB) and SaltedPromptBuilder."""

from __future__ import annotations

import json
import unittest

from bench_llmd_cpu_oob import SaltedPromptBuilder, generate_deep_swe_tasks
from scrape_metrics import (
    MetricsSnapshot,
    compute_window_delta,
    histogram_quantile,
    parse_prometheus_text,
)


class MetricsAndBenchmarkTest(unittest.TestCase):
    def test_prometheus_parse_and_window_delta(self) -> None:
        prom = """
# HELP vllm:prompt_tokens_total Total prompt tokens
vllm:prompt_tokens_total{model_name="qwen"} 10000
vllm:prompt_tokens_cached_by_source_total{model_name="qwen",source="device"} 5000
vllm:prompt_tokens_cached_by_source_total{model_name="qwen",source="host"} 2500
vllm:request_success_total{finished_reason="stop",model_name="qwen"} 20
vllm:time_to_first_token_seconds_bucket{le="0.5"} 10
vllm:time_to_first_token_seconds_bucket{le="1.0"} 18
vllm:time_to_first_token_seconds_bucket{le="5.0"} 20
vllm:time_to_first_token_seconds_bucket{le="+Inf"} 20
"""
        parsed = parse_prometheus_text(prom)
        self.assertEqual(parsed["vllm:prompt_tokens_total"][0][1], 10000.0)

        s0 = MetricsSnapshot(
            ts=1000.0,
            elapsed_s=0.0,
            num_engines=2,
            prompt_tokens=1000.0,
            cached_device_tokens=400.0,
            cached_host_tokens=100.0,
            requests_ok=2.0,
            ttft_buckets={0.5: 1.0, 1.0: 2.0, 5.0: 2.0, float("inf"): 2.0},
        )
        s1 = MetricsSnapshot(
            ts=1300.0,  # 5-minute window
            elapsed_s=300.0,
            num_engines=2,
            prompt_tokens=11000.0,  # +10,000
            cached_device_tokens=5400.0,  # +5,000 (50%)
            cached_host_tokens=2600.0,  # +2,500 (25%)
            requests_ok=62.0,  # +60 reqs over 300s / 2 engines = 0.1 turns/s/eng
            ttft_buckets={0.5: 31.0, 1.0: 56.0, 5.0: 62.0, float("inf"): 62.0},
            oob_stats={"oob_retains": 100, "evicted_zero": 40},
        )
        delta = compute_window_delta(s0, s1)
        self.assertAlmostEqual(delta["turns_per_s_per_engine"], 0.1, places=4)
        self.assertAlmostEqual(delta["gpu_hit_pct"], 50.0, places=3)
        self.assertAlmostEqual(delta["cpu_hit_pct"], 25.0, places=3)
        self.assertAlmostEqual(delta["total_hit_pct"], 75.0, places=3)
        self.assertAlmostEqual(delta["recomp_pct"], 25.0, places=3)
        self.assertAlmostEqual(delta["ttft_p50_s"], 0.5, places=3)
        self.assertAlmostEqual(delta["ttft_p90_s"], 1.0, places=3)
        self.assertGreater(delta["ttft_p95_s"], 1.0)
        self.assertEqual(delta["oob_stats"]["oob_retains"], 100)

    def test_salted_clones_disjoint_across_copies_shared_within_copy(self) -> None:
        tasks = generate_deep_swe_tasks(num_tasks=2, seed=42)
        t0 = tasks[0]
        orch_turn = t0.steps[0].turn
        sub_turn = t0.steps[0].spawned[0].turns[0]
        builder = SaltedPromptBuilder()

        # Inside copy 1: orchestrator and its spawned subagent share 100% of orch prefix!
        c1_orch = builder.build_tokens(t0.trace_idx, copy_k=1, turn=orch_turn, max_prompt_tokens=65536)
        c1_sub = builder.build_tokens(t0.trace_idx, copy_k=1, turn=sub_turn, max_prompt_tokens=65536)
        self.assertEqual(c1_orch, c1_sub[: len(c1_orch)])

        # Across copy 1 vs copy 2 of the SAME trace: block 0 is completely disjoint!
        c2_orch = builder.build_tokens(t0.trace_idx, copy_k=2, turn=orch_turn, max_prompt_tokens=65536)
        self.assertEqual(len(c1_orch), len(c2_orch))
        self.assertNotEqual(c1_orch[:64], c2_orch[:64])

    def test_histogram_quantile_empty(self) -> None:
        self.assertIsNone(histogram_quantile({}, 0.5))


if __name__ == "__main__":
    unittest.main()
