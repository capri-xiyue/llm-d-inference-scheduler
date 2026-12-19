#!/usr/bin/env python3
"""Periodic vLLM Prometheus + CacheScout OOB stats scraper with 5-min rolling windows.

Can be used either:
  1. Standalone against any currently running vLLM (+ optional OOB CPU policy) test:
       python3 scrape_metrics.py \
         --vllm-urls http://127.0.0.1:8000/metrics \
         --oob-urls  http://127.0.0.1:9400/v1/kv_hints/stats \
         --interval 30 --window-min 5 --warmup-min 30 --duration-min 90 \
         --out /tmp/metrics_timeseries.json
  2. Imported as a background `MetricsScraper` by `bench_llmd_cpu_oob.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import re
import signal
import sys
import threading
import time
from typing import Any
from urllib.request import urlopen

_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|NaN|\+Inf|-Inf)"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def parse_prometheus_text(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """Parse Prometheus exposition text into metric_name -> [(labels, value)]."""
    out: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        name, label_str, val_str = m.group(1), m.group(2), m.group(3)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if math.isnan(val):
            continue
        labels: dict[str, str] = {}
        if label_str:
            for lm in _LABEL_RE.finditer(label_str):
                labels[lm.group(1)] = lm.group(2)
        out.setdefault(name, []).append((labels, val))
    return out


def _sum_metric(
    parsed: dict[str, list[tuple[dict[str, str], float]]],
    candidates: tuple[str, ...],
    label_filter: dict[str, str] | None = None,
) -> float:
    total = 0.0
    for name in candidates:
        rows = parsed.get(name)
        if not rows:
            continue
        for labels, val in rows:
            if label_filter and any(labels.get(k) != v for k, v in label_filter.items()):
                continue
            total += val
        return total
    return 0.0


def _merge_histogram(
    parsed: dict[str, list[tuple[dict[str, str], float]]],
    candidates: tuple[str, ...],
    dest: dict[float, float],
) -> None:
    for name in candidates:
        rows = parsed.get(name)
        if not rows:
            continue
        for labels, val in rows:
            le_raw = labels.get("le")
            if le_raw is None:
                continue
            le = math.inf if le_raw == "+Inf" else float(le_raw)
            dest[le] = dest.get(le, 0.0) + val
        return


def histogram_quantile(
    delta_buckets: dict[float, float], q: float
) -> float | None:
    """Standard Prometheus histogram_quantile(q, buckets) interpolation."""
    if not delta_buckets:
        return None
    items = sorted(delta_buckets.items(), key=lambda kv: kv[0])
    total = items[-1][1]
    if total <= 0.0:
        return None
    rank = q * total
    prev_le = 0.0
    prev_cnt = 0.0
    for le, cnt in items:
        if cnt >= rank:
            if math.isinf(le):
                return prev_le
            span = cnt - prev_cnt
            if span <= 0.0:
                return le
            frac = (rank - prev_cnt) / span
            return prev_le + frac * (le - prev_le)
        prev_le = le
        prev_cnt = cnt
    return prev_le


@dataclass
class MetricsSnapshot:
    ts: float
    elapsed_s: float
    num_engines: int
    prompt_tokens: float = 0.0
    prefix_cache_hits: float = 0.0
    external_prefix_cache_hits: float = 0.0
    cached_device_tokens: float = 0.0
    cached_host_tokens: float = 0.0
    requests_ok: float = 0.0
    preemptions: float = 0.0
    ttft_buckets: dict[float, float] = field(default_factory=dict)
    e2e_buckets: dict[float, float] = field(default_factory=dict)
    oob_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "elapsed_s": round(self.elapsed_s, 2),
            "num_engines": self.num_engines,
            "prompt_tokens": self.prompt_tokens,
            "prefix_cache_hits": self.prefix_cache_hits,
            "external_prefix_cache_hits": self.external_prefix_cache_hits,
            "cached_device_tokens": self.cached_device_tokens,
            "cached_host_tokens": self.cached_host_tokens,
            "requests_ok": self.requests_ok,
            "preemptions": self.preemptions,
            "oob_stats": self.oob_stats,
        }


def compute_window_delta(start: MetricsSnapshot, end: MetricsSnapshot) -> dict[str, Any]:
    """Compute throughput, GPU/CPU/Recomp hit breakdown, and TTFT/E2E quantiles on [start, end]."""
    dt = max(end.ts - start.ts, 1e-6)
    engines = max(end.num_engines, 1)

    d_prompt = max(0.0, end.prompt_tokens - start.prompt_tokens)
    d_gpu = max(0.0, end.cached_device_tokens - start.cached_device_tokens)
    d_cpu = max(0.0, end.cached_host_tokens - start.cached_host_tokens)
    # Fallback when vLLM build does not emit prompt_tokens_cached_by_source_total.
    if d_gpu == 0.0 and d_cpu == 0.0:
        d_gpu = max(0.0, end.prefix_cache_hits - start.prefix_cache_hits)
        d_cpu = max(0.0, end.external_prefix_cache_hits - start.external_prefix_cache_hits)

    d_total_hit = min(d_prompt, d_gpu + d_cpu)
    d_recomp = max(0.0, d_prompt - d_total_hit)
    d_reqs = max(0.0, end.requests_ok - start.requests_ok)
    d_preempt = max(0.0, end.preemptions - start.preemptions)

    def pct(num: float) -> float:
        return round((100.0 * num / d_prompt), 3) if d_prompt > 0 else 0.0

    def bucket_delta(a: dict[float, float], b: dict[float, float]) -> dict[float, float]:
        keys = sorted(set(a) | set(b))
        out: dict[float, float] = {}
        prev = 0.0
        for k in keys:
            v = max(prev, b.get(k, 0.0) - a.get(k, 0.0))
            out[k] = v
            prev = v
        return out

    d_ttft = bucket_delta(start.ttft_buckets, end.ttft_buckets)
    d_e2e = bucket_delta(start.e2e_buckets, end.e2e_buckets)

    def r3(v: float | None) -> float | None:
        return round(v, 4) if v is not None else None

    return {
        "start_elapsed_min": round(start.elapsed_s / 60.0, 2),
        "end_elapsed_min": round(end.elapsed_s / 60.0, 2),
        "window_s": round(dt, 2),
        "requests": int(round(d_reqs)),
        "turns_per_s_total": round(d_reqs / dt, 4),
        "turns_per_s_per_engine": round((d_reqs / dt) / engines, 4),
        "prompt_tokens": int(round(d_prompt)),
        "prompt_toks_per_s": round(d_prompt / dt, 1),
        "gpu_hit_pct": pct(d_gpu),
        "cpu_hit_pct": pct(d_cpu),
        "total_hit_pct": pct(d_total_hit),
        "recomp_pct": pct(d_recomp),
        "preemptions": int(round(d_preempt)),
        "ttft_p50_s": r3(histogram_quantile(d_ttft, 0.50)),
        "ttft_p90_s": r3(histogram_quantile(d_ttft, 0.90)),
        "ttft_p95_s": r3(histogram_quantile(d_ttft, 0.95)),
        "ttft_p99_s": r3(histogram_quantile(d_ttft, 0.99)),
        "e2e_p50_s": r3(histogram_quantile(d_e2e, 0.50)),
        "e2e_p90_s": r3(histogram_quantile(d_e2e, 0.90)),
        "e2e_p95_s": r3(histogram_quantile(d_e2e, 0.95)),
        "oob_stats": end.oob_stats,
    }


def scrape_once(
    vllm_urls: list[str],
    oob_urls: list[str],
    t0: float,
    timeout_s: float = 5.0,
) -> MetricsSnapshot:
    now = time.time()
    snap = MetricsSnapshot(ts=now, elapsed_s=now - t0, num_engines=max(len(vllm_urls), 1))

    for url in vllm_urls:
        try:
            with urlopen(url, timeout=timeout_s) as resp:
                parsed = parse_prometheus_text(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            continue
        snap.prompt_tokens += _sum_metric(parsed, ("vllm:prompt_tokens_total",))
        snap.prefix_cache_hits += _sum_metric(parsed, ("vllm:prefix_cache_hits_total",))
        snap.external_prefix_cache_hits += _sum_metric(
            parsed, ("vllm:external_prefix_cache_hits_total",)
        )
        snap.cached_device_tokens += _sum_metric(
            parsed, ("vllm:prompt_tokens_cached_by_source_total",), {"source": "device"}
        )
        snap.cached_host_tokens += _sum_metric(
            parsed, ("vllm:prompt_tokens_cached_by_source_total",), {"source": "host"}
        )
        snap.requests_ok += _sum_metric(parsed, ("vllm:request_success_total",))
        snap.preemptions += _sum_metric(parsed, ("vllm:num_preemptions_total",))
        _merge_histogram(
            parsed, ("vllm:time_to_first_token_seconds_bucket",), snap.ttft_buckets
        )
        _merge_histogram(
            parsed, ("vllm:e2e_request_latency_seconds_bucket",), snap.e2e_buckets
        )

    agg_oob: dict[str, Any] = {}
    for url in oob_urls:
        try:
            with urlopen(url, timeout=timeout_s) as resp:
                st = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        if not isinstance(st, dict):
            continue
        for k, v in st.items():
            if isinstance(v, (int, float)):
                agg_oob[k] = agg_oob.get(k, 0) + v
    if agg_oob and len(oob_urls) > 1 and "avg_evict_rank_ms" in agg_oob:
        agg_oob["avg_evict_rank_ms"] = round(agg_oob["avg_evict_rank_ms"] / len(oob_urls), 4)
    snap.oob_stats = agg_oob
    return snap


class MetricsScraper:
    """Background periodic scraper producing rolling 5-min windows & steady-state summaries."""

    def __init__(
        self,
        vllm_urls: list[str],
        oob_urls: list[str] | None = None,
        *,
        interval_s: float = 30.0,
        window_s: float = 300.0,
        warmup_s: float = 0.0,
    ) -> None:
        self.vllm_urls = list(vllm_urls)
        self.oob_urls = list(oob_urls or [])
        self.interval_s = max(1.0, float(interval_s))
        self.window_s = max(self.interval_s, float(window_s))
        self.warmup_s = max(0.0, float(warmup_s))
        self._t0 = time.time()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._snapshots: list[MetricsSnapshot] = []
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._t0 = time.time()
        self._record_now()
        self._thread = threading.Thread(target=self._loop, name="vllm-metrics-scraper", daemon=True)
        self._thread.start()

    def _record_now(self) -> None:
        snap = scrape_once(self.vllm_urls, self.oob_urls, self._t0)
        with self._lock:
            self._snapshots.append(snap)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._record_now()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self._record_now()

    def report(self) -> dict[str, Any]:
        with self._lock:
            snaps = list(self._snapshots)

        rolling: list[dict[str, Any]] = []
        for i in range(1, len(snaps)):
            end = snaps[i]
            # Pick the earliest snapshot within window_s (or closest to end.ts - window_s).
            target_ts = end.ts - self.window_s
            start_idx = 0
            best_diff = abs(snaps[0].ts - target_ts)
            for j in range(1, i):
                diff = abs(snaps[j].ts - target_ts)
                if diff <= best_diff:
                    best_diff = diff
                    start_idx = j
            rolling.append(compute_window_delta(snaps[start_idx], end))

        overall = compute_window_delta(snaps[0], snaps[-1]) if len(snaps) >= 2 else {}
        steady = {}
        if len(snaps) >= 2:
            # First snapshot at or after warmup_s.
            steady_start = snaps[0]
            for s in snaps[:-1]:
                if s.elapsed_s >= self.warmup_s:
                    steady_start = s
                    break
            steady = compute_window_delta(steady_start, snaps[-1])

        return {
            "vllm_urls": self.vllm_urls,
            "oob_urls": self.oob_urls,
            "interval_s": self.interval_s,
            "rolling_window_s": self.window_s,
            "warmup_s": self.warmup_s,
            "num_samples": len(snaps),
            "overall": overall,
            "steady_state": steady,
            "rolling_windows": rolling,
            "raw_samples": [s.to_dict() for s in snaps],
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Scrape vLLM Prometheus + CacheScout OOB metrics.")
    ap.add_argument("--vllm-urls", required=True, help="Comma-separated vLLM /metrics URLs")
    ap.add_argument("--oob-urls", default="", help="Comma-separated OOB /v1/kv_hints/stats URLs")
    ap.add_argument("--interval", type=float, default=30.0, help="Scrape interval seconds (default 30)")
    ap.add_argument("--window-min", type=float, default=5.0, help="Rolling window minutes (default 5)")
    ap.add_argument("--warmup-min", type=float, default=0.0, help="Warmup minutes excluded from steady_state")
    ap.add_argument("--duration-min", type=float, default=0.0, help="Total duration minutes (0 = until SIGINT)")
    ap.add_argument("--out", required=True, help="Output JSON file path")
    args = ap.parse_args()

    vllm_urls = [u.strip() for u in args.vllm_urls.split(",") if u.strip()]
    oob_urls = [u.strip() for u in args.oob_urls.split(",") if u.strip()]

    scraper = MetricsScraper(
        vllm_urls,
        oob_urls,
        interval_s=args.interval,
        window_s=args.window_min * 60.0,
        warmup_s=args.warmup_min * 60.0,
    )

    stop_evt = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop_evt.set())
    signal.signal(signal.SIGTERM, lambda *_: stop_evt.set())

    scraper.start()
    try:
        if args.duration_min > 0:
            deadline = time.time() + args.duration_min * 60.0
            while not stop_evt.is_set() and time.time() < deadline:
                stop_evt.wait(min(args.interval, max(0.5, deadline - time.time())))
                with open(args.out, "w") as f:
                    json.dump(scraper.report(), f, indent=2)
        else:
            while not stop_evt.is_set():
                stop_evt.wait(args.interval)
                with open(args.out, "w") as f:
                    json.dump(scraper.report(), f, indent=2)
    finally:
        scraper.stop()
        rep = scraper.report()
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2)
        ss = rep.get("steady_state") or {}
        print(
            f"[scrape_metrics] saved {args.out}: samples={rep['num_samples']} "
            f"steady turns/s/eng={ss.get('turns_per_s_per_engine')} "
            f"gpu={ss.get('gpu_hit_pct')}% cpu={ss.get('cpu_hit_pct')}% recomp={ss.get('recomp_pct')}% "
            f"ttft_p50={ss.get('ttft_p50_s')}s p90={ss.get('ttft_p90_s')}s p95={ss.get('ttft_p95_s')}s",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
