#!/usr/bin/env python3
"""Kaushik-style steady-state & single-pass multi-agent benchmark for llm-d + vLLM CPU OOB.

Design principles:
  - Strictly READ-ONLY on original traces (never modifies any trace file on disk).
  - Supports 3 multi-agent workloads (no 60K one-shot background noise):
      1. `deep_swe`  : Built-in deterministic 36-task / 356-subagent SWE workload
      2. `traces`    : Any single JSON or directory of `rows_*.json` (e.g.
                       `expb_ds47_256k_aligned.json` or `custom_176/traces/`)
  - Two replay modes:
      - `--mode steady` (Kaushik blog style): fixed `--concurrency N` active task
        slots, sampling with replacement from the read-only trace pool. Every
        cloned copy `c{k}` gets a unique `session-id` (`{task_id}#c{k}`) and a
        unique prefix salt (`t{trace_idx}:c{k}:b{hash_id}`), so distinct copies
        never collide in prefix cache while subagents inside one copy still share
        100% of their task prefix. Runs closed-loop for `--duration-min`, discards
        `--warmup-min`, and reports steady-state metrics.
      - `--mode once`: Poisson single-pass replay (`--rate`, `--max-active-tasks`).
  - Sends canonical llm-d headers (`session-id`, `x-llm-d-thread-id`,
    `x-llm-d-parent-thread-id`, `x-cachescout-role`) and optional lifecycle
    `POST /v1/kv/lifecycle` on task end.
  - Periodically scrapes vLLM Prometheus `/metrics` and OOB `/v1/kv_hints/stats`
    via `scrape_metrics.MetricsScraper`, outputting 5-minute rolling windows and
    steady-state GPU/CPU/Recomp + TTFT P50/P90/P95 JSON.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
from urllib.request import Request, urlopen

from scrape_metrics import MetricsScraper


@dataclass
class TurnSpec:
    task_id: str
    agent_id: str
    role: str
    step: int
    action: str
    in_tokens: int
    out_tokens: int
    tool_exec_sec: float
    hash_ids: list[int]
    is_subagent: bool
    agent_ended: bool = False
    task_ended: bool = False


@dataclass
class SubagentSpec:
    agent_id: str
    role: str
    turns: list[TurnSpec]


@dataclass
class OrchestratorStep:
    turn: TurnSpec
    spawned: list[SubagentSpec] = field(default_factory=list)


@dataclass
class TaskSpec:
    trace_idx: int
    task_id: str
    steps: list[OrchestratorStep]
    total_reqs: int


def generate_deep_swe_tasks(num_tasks: int = 36, seed: int = 42, block_size: int = 64) -> list[TaskSpec]:
    """Deterministic multi-subagent SWE generator (matches replay_multiagent_swe_sglang.py)."""
    rng = random.Random(seed)
    tasks: list[TaskSpec] = []
    roles_cfg = [
        ("locator", "tool:grep", 1.5, (2, 3)),
        ("reproducer", "tool:run_repro", 6.0, (2, 3)),
        ("editor", "tool:apply_patch", 3.0, (2, 3)),
        ("tester", "tool:pytest", 16.0, (2, 4)),
    ]
    global_blocks = list(range(1, 33))  # 2K global system/tools prefix

    for idx in range(num_tasks):
        task_id = f"deepswe_{idx:03d}"
        repo_blocks_n = rng.randint(256, 512)  # 16K..32K shared per-task prefix
        base_id = (idx + 1) * 100000
        shared_prefix = global_blocks + [base_id + b for b in range(repo_blocks_n)]
        next_blk = base_id + repo_blocks_n + 1

        steps: list[OrchestratorStep] = []
        total_reqs = 0
        orch_blocks = list(shared_prefix)
        num_waves = rng.randint(3, 4)

        for w in range(num_waves):
            orch_blocks = orch_blocks + [next_blk + b for b in range(rng.randint(8, 24))]
            next_blk += 32
            orch_turn = TurnSpec(
                task_id=task_id,
                agent_id="orchestrator",
                role="orchestrator",
                step=w + 1,
                action="spawn",
                in_tokens=len(orch_blocks) * block_size,
                out_tokens=64,
                tool_exec_sec=0.5,
                hash_ids=list(orch_blocks),
                is_subagent=False,
            )
            step_obj = OrchestratorStep(turn=orch_turn)
            total_reqs += 1

            num_subs = rng.randint(2, 4)
            for s_i in range(num_subs):
                r_name, r_action, base_sleep, (min_t, max_t) = rng.choice(roles_cfg)
                aid = f"w{w}_{r_name}_{s_i}"
                sub_blocks = list(orch_blocks)
                n_turns = rng.randint(min_t, max_t)
                sub_turns: list[TurnSpec] = []
                for t_i in range(n_turns):
                    sub_blocks = sub_blocks + [next_blk + b for b in range(rng.randint(16, 48))]
                    next_blk += 64
                    is_last = t_i == n_turns - 1
                    sleep_s = 0.0 if is_last else max(0.2, base_sleep * rng.uniform(0.8, 1.2))
                    sub_turns.append(
                        TurnSpec(
                            task_id=task_id,
                            agent_id=aid,
                            role=r_name,
                            step=t_i + 1,
                            action="stop" if is_last else r_action,
                            in_tokens=len(sub_blocks) * block_size,
                            out_tokens=64,
                            tool_exec_sec=sleep_s,
                            hash_ids=list(sub_blocks),
                            is_subagent=True,
                            agent_ended=is_last,
                        )
                    )
                    total_reqs += 1
                step_obj.spawned.append(SubagentSpec(agent_id=aid, role=r_name, turns=sub_turns))
            steps.append(step_obj)

        # Final orchestrator wrap-up turn
        orch_blocks = orch_blocks + [next_blk + b for b in range(16)]
        final_turn = TurnSpec(
            task_id=task_id,
            agent_id="orchestrator",
            role="orchestrator",
            step=len(steps) + 1,
            action="stop",
            in_tokens=len(orch_blocks) * block_size,
            out_tokens=64,
            tool_exec_sec=0.0,
            hash_ids=list(orch_blocks),
            is_subagent=False,
            agent_ended=True,
            task_ended=True,
        )
        steps.append(OrchestratorStep(turn=final_turn))
        total_reqs += 1
        tasks.append(TaskSpec(trace_idx=idx, task_id=task_id, steps=steps, total_reqs=total_reqs))
    return tasks


def load_rows_traces(path: Path, max_tasks: int = 0) -> list[TaskSpec]:
    """Read-only loader for expb_ds47_256k_aligned.json or custom_176/traces/ directory."""
    files = sorted(path.glob("rows_*.json")) if path.is_dir() else [path]
    raw_rows: list[dict[str, Any]] = []
    for fp in files:
        with open(fp) as f:
            data = json.load(f)
        raw_rows.extend(data.get("rows", []))
    if max_tasks > 0:
        raw_rows = raw_rows[:max_tasks]

    tasks: list[TaskSpec] = []
    for idx, entry in enumerate(raw_rows):
        row = entry["row"]
        task_id = str(row["id"])
        steps: list[OrchestratorStep] = []
        total_reqs = 0
        for item in row["requests"]:
            if item.get("type") == "subagent":
                sub_reqs = item.get("requests", [])
                if not sub_reqs:
                    continue
                aid = str(item.get("agent_id") or f"sub_{len(steps)}")
                role = str(item.get("subagent_type") or sub_reqs[0].get("role") or "worker")
                turns: list[TurnSpec] = []
                for j, r in enumerate(sub_reqs):
                    turns.append(
                        TurnSpec(
                            task_id=task_id,
                            agent_id=aid,
                            role=str(r.get("role") or role),
                            step=int(r.get("step") or (j + 1)),
                            action=str(r.get("action") or "tool"),
                            in_tokens=int(r["in"]),
                            out_tokens=max(1, int(r.get("out") or 1)),
                            tool_exec_sec=max(0.0, float(r.get("tool_exec_ms") or 0.0) / 1000.0),
                            hash_ids=list(r.get("hash_ids") or []),
                            is_subagent=True,
                            agent_ended=(j == len(sub_reqs) - 1),
                        )
                    )
                    total_reqs += 1
                if steps:
                    steps[-1].spawned.append(SubagentSpec(agent_id=aid, role=role, turns=turns))
            else:
                turn = TurnSpec(
                    task_id=task_id,
                    agent_id="orchestrator",
                    role=str(item.get("role") or "orchestrator"),
                    step=int(item.get("step") or (len(steps) + 1)),
                    action=str(item.get("action") or "tool"),
                    in_tokens=int(item["in"]),
                    out_tokens=max(1, int(item.get("out") or 1)),
                    tool_exec_sec=max(0.0, float(item.get("tool_exec_ms") or 0.0) / 1000.0),
                    hash_ids=list(item.get("hash_ids") or []),
                    is_subagent=False,
                )
                steps.append(OrchestratorStep(turn=turn))
                total_reqs += 1
        if steps:
            steps[-1].turn.agent_ended = True
            steps[-1].turn.task_ended = True
            tasks.append(TaskSpec(trace_idx=idx, task_id=task_id, steps=steps, total_reqs=total_reqs))
    return tasks


class SaltedPromptBuilder:
    """Builds exact-length, prefix-preserving token IDs salted per cloned copy_k.

    Two clones (copy_k1 != copy_k2) of the same read-only trace get completely
    disjoint prefix hashes, while all turns and subagents inside one clone share
    identical token IDs for matching hash_ids.
    """

    def __init__(self, block_size: int = 64, vocab_lo: int = 1000, vocab_hi: int = 120000) -> None:
        self.block_size = block_size
        self.vocab_lo = vocab_lo
        self.vocab_span = vocab_hi - vocab_lo

    def _block_tokens(self, trace_idx: int, copy_k: int, hash_id: int) -> list[int]:
        seed = hashlib.blake2b(
            f"t{trace_idx}:c{copy_k}:b{hash_id}".encode(), digest_size=16
        ).digest()
        rng = random.Random(int.from_bytes(seed, "little"))
        return [self.vocab_lo + rng.randrange(self.vocab_span) for _ in range(self.block_size)]

    def build_tokens(self, trace_idx: int, copy_k: int, turn: TurnSpec, max_prompt_tokens: int) -> list[int]:
        target_len = min(max(1, turn.in_tokens), max_prompt_tokens)
        out: list[int] = []
        if turn.hash_ids:
            for hid in turn.hash_ids:
                if len(out) >= target_len:
                    break
                out.extend(self._block_tokens(trace_idx, copy_k, hid))
        idx = 0
        while len(out) < target_len:
            out.extend(self._block_tokens(trace_idx, copy_k, -(idx + 1)))
            idx += 1
        return out[:target_len]


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (k - lo) * (s[hi] - s[lo])


def _post_json_sync(url: str, body: dict[str, Any], headers: dict[str, str], timeout_s: float) -> tuple[float, float, int]:
    """Streaming OpenAI /v1/completions POST returning (ttft_s, e2e_s, status)."""
    raw = json.dumps(body).encode("utf-8")
    req = Request(url, data=raw, headers={"Content-Type": "application/json", **headers}, method="POST")
    t0 = time.perf_counter()
    ttft: float | None = None
    with urlopen(req, timeout=timeout_s) as resp:
        status = resp.status
        for line in resp:
            if ttft is None and line.startswith(b"data:"):
                ttft = time.perf_counter() - t0
            if b"[DONE]" in line:
                break
        e2e = time.perf_counter() - t0
    return (ttft if ttft is not None else e2e), e2e, status


def _send_lifecycle_sync(lifecycle_url: str, session_id: str, event: str) -> None:
    if not lifecycle_url:
        return
    try:
        req = Request(
            lifecycle_url,
            data=json.dumps({"session": session_id, "event": event}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=2.0) as resp:
            resp.read()
    except Exception:
        pass


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.workload == "deep_swe":
        tasks = generate_deep_swe_tasks(num_tasks=args.max_tasks or 36, seed=args.seed)
    else:
        tasks = load_rows_traces(Path(args.traces), max_tasks=args.max_tasks)
    if not tasks:
        raise RuntimeError("No tasks loaded.")

    builder = SaltedPromptBuilder()
    rng = random.Random(args.seed)
    t_start = time.time()
    warmup_s = args.warmup_min * 60.0
    duration_s = args.duration_min * 60.0
    stop_at = (t_start + duration_s) if args.mode == "steady" else math.inf

    scraper: MetricsScraper | None = None
    vllm_urls = [u.strip() for u in args.vllm_urls.split(",") if u.strip()]
    oob_urls = [u.strip() for u in args.oob_urls.split(",") if u.strip()]
    if vllm_urls:
        scraper = MetricsScraper(
            vllm_urls,
            oob_urls,
            interval_s=args.scrape_interval,
            window_s=args.window_min * 60.0,
            warmup_s=warmup_s,
        )
        scraper.start()

    steady_ttfts: list[float] = []
    steady_e2es: list[float] = []
    all_ttfts: list[float] = []
    all_e2es: list[float] = []
    total_ok = 0
    steady_ok = 0
    total_err = 0
    total_prompt_toks = 0
    steady_prompt_toks = 0
    copy_counter = 0

    endpoint = args.endpoint.rstrip("/") + "/v1/completions"

    async def send_turn(trace_idx: int, copy_k: int, turn: TurnSpec) -> bool:
        nonlocal total_ok, steady_ok, total_err, total_prompt_toks, steady_prompt_toks
        if time.time() >= stop_at:
            return False
        session_id = f"{turn.task_id}#c{copy_k}"
        thread_id = turn.agent_id if turn.is_subagent else session_id
        headers = {
            "session-id": session_id,
            "x-llm-d-thread-id": thread_id,
            "x-cachescout-role": turn.role,
        }
        if turn.is_subagent:
            headers["x-llm-d-parent-thread-id"] = session_id

        max_out = min(max(1, turn.out_tokens), args.max_out_tokens)
        max_prompt = max(64, args.max_model_len - max_out - 16)
        toks = builder.build_tokens(trace_idx, copy_k, turn, max_prompt)
        body = {
            "model": args.model,
            "prompt": toks,
            "max_tokens": max_out,
            "temperature": 0.0,
            "stream": True,
        }
        if args.dry_run:
            await asyncio.sleep(0.005)
            ttft, e2e, status = 0.005, 0.01, 200
        else:
            try:
                ttft, e2e, status = await asyncio.to_thread(
                    _post_json_sync, endpoint, body, headers, args.request_timeout
                )
            except Exception:
                total_err += 1
                return False

        if status >= 300:
            total_err += 1
            return False

        now = time.time()
        total_ok += 1
        total_prompt_toks += len(toks)
        all_ttfts.append(ttft)
        all_e2es.append(e2e)
        if now - t_start >= warmup_s:
            steady_ok += 1
            steady_prompt_toks += len(toks)
            steady_ttfts.append(ttft)
            steady_e2es.append(e2e)
        return True

    async def run_subagent(trace_idx: int, copy_k: int, sub: SubagentSpec) -> None:
        for turn in sub.turns:
            if time.time() >= stop_at:
                return
            ok = await send_turn(trace_idx, copy_k, turn)
            if not ok:
                return
            sleep_s = min(turn.tool_exec_sec, args.max_tool_sleep) * args.sleep_scale
            if sleep_s > 0 and time.time() + sleep_s < stop_at:
                await asyncio.sleep(sleep_s)

    async def run_task_copy(spec: TaskSpec, copy_k: int) -> None:
        session_id = f"{spec.task_id}#c{copy_k}"
        for st in spec.steps:
            if time.time() >= stop_at:
                return
            ok = await send_turn(spec.trace_idx, copy_k, st.turn)
            if not ok:
                return
            if st.spawned:
                await asyncio.gather(*(run_subagent(spec.trace_idx, copy_k, sub) for sub in st.spawned))
            sleep_s = min(st.turn.tool_exec_sec, args.max_tool_sleep) * args.sleep_scale
            if sleep_s > 0 and time.time() + sleep_s < stop_at:
                await asyncio.sleep(sleep_s)
        if args.lifecycle_url and not args.dry_run:
            await asyncio.to_thread(_send_lifecycle_sync, args.lifecycle_url, session_id, "ended")

    if args.mode == "steady":
        # Kaushik-style fixed concurrency worker slots sampling with replacement.
        async def slot_worker(slot_id: int) -> None:
            nonlocal copy_counter
            # Stagger initial start across slots to avoid cold thundering herd.
            if args.stagger_sec > 0:
                await asyncio.sleep(rng.uniform(0.0, args.stagger_sec))
            while time.time() < stop_at:
                spec = rng.choice(tasks)
                copy_counter += 1
                await run_task_copy(spec, copy_counter)

        await asyncio.gather(*(slot_worker(i) for i in range(args.concurrency)))
    else:
        sem = asyncio.Semaphore(args.max_active_tasks)
        running: list[asyncio.Task[None]] = []

        async def bounded_run(spec: TaskSpec, ck: int) -> None:
            async with sem:
                await run_task_copy(spec, ck)

        for spec in tasks:
            copy_counter += 1
            running.append(asyncio.create_task(bounded_run(spec, copy_counter)))
            if args.rate > 0:
                await asyncio.sleep(rng.expovariate(args.rate))
        await asyncio.gather(*running)

    wall_s = max(time.time() - t_start, 1e-6)
    steady_wall_s = max(wall_s - warmup_s, 1e-6) if wall_s > warmup_s else wall_s

    server_metrics = {}
    if scraper is not None:
        scraper.stop()
        server_metrics = scraper.report()

    num_engines = max(len(vllm_urls), args.num_engines, 1)
    result = {
        "config": {
            "mode": args.mode,
            "workload": args.workload,
            "traces": args.traces,
            "model": args.model,
            "seed": args.seed,
            "concurrency": args.concurrency,
            "duration_min": args.duration_min,
            "warmup_min": args.warmup_min,
            "rate": args.rate,
            "max_active_tasks": args.max_active_tasks,
            "max_model_len": args.max_model_len,
            "max_out_tokens": args.max_out_tokens,
            "num_engines": num_engines,
        },
        "client_overall": {
            "wall_s": round(wall_s, 2),
            "requests_ok": total_ok,
            "requests_err": total_err,
            "prompt_tokens": total_prompt_toks,
            "turns_per_s_per_engine": round((total_ok / wall_s) / num_engines, 4),
            "ttft_mean_s": round(sum(all_ttfts) / len(all_ttfts), 4) if all_ttfts else 0.0,
            "ttft_p50_s": round(percentile(all_ttfts, 50), 4),
            "ttft_p90_s": round(percentile(all_ttfts, 90), 4),
            "ttft_p95_s": round(percentile(all_ttfts, 95), 4),
            "e2e_mean_s": round(sum(all_e2es) / len(all_e2es), 4) if all_e2es else 0.0,
            "e2e_p50_s": round(percentile(all_e2es, 50), 4),
            "e2e_p95_s": round(percentile(all_e2es, 95), 4),
        },
        "client_steady_state": {
            "steady_wall_s": round(steady_wall_s, 2),
            "requests_ok": steady_ok,
            "prompt_tokens": steady_prompt_toks,
            "turns_per_s_per_engine": round((steady_ok / steady_wall_s) / num_engines, 4),
            "ttft_mean_s": round(sum(steady_ttfts) / len(steady_ttfts), 4) if steady_ttfts else 0.0,
            "ttft_p50_s": round(percentile(steady_ttfts, 50), 4),
            "ttft_p90_s": round(percentile(steady_ttfts, 90), 4),
            "ttft_p95_s": round(percentile(steady_ttfts, 95), 4),
            "e2e_mean_s": round(sum(steady_e2es) / len(steady_e2es), 4) if steady_e2es else 0.0,
            "e2e_p50_s": round(percentile(steady_e2es, 50), 4),
            "e2e_p95_s": round(percentile(steady_e2es, 95), 4),
        },
        "server_metrics": server_metrics,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Kaushik-style multi-agent benchmark for llm-d + vLLM CPU OOB.")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000", help="Gateway / llm-d OpenAI base URL")
    ap.add_argument("--model", required=True, help="Served model name")
    ap.add_argument("--workload", choices=["deep_swe", "traces"], default="deep_swe")
    ap.add_argument("--traces", default="", help="Path to read-only trace JSON file or rows_*.json dir")
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--mode", choices=["steady", "once"], default="steady")
    ap.add_argument("--concurrency", type=int, default=24, help="Active cloned task slots (--mode steady)")
    ap.add_argument("--duration-min", type=float, default=90.0, help="Total run minutes (--mode steady)")
    ap.add_argument("--warmup-min", type=float, default=30.0, help="Warmup minutes excluded from steady state")
    ap.add_argument("--stagger-sec", type=float, default=30.0, help="Initial random stagger for steady slots")
    ap.add_argument("--rate", type=float, default=0.035, help="Poisson task rate (--mode once)")
    ap.add_argument("--max-active-tasks", type=int, default=14, help="Active cap (--mode once)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--max-out-tokens", type=int, default=512)
    ap.add_argument("--max-tool-sleep", type=float, default=90.0)
    ap.add_argument("--sleep-scale", type=float, default=1.0)
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--num-engines", type=int, default=1)
    ap.add_argument("--vllm-urls", default="", help="Comma-separated vLLM /metrics URLs for periodic scraping")
    ap.add_argument("--oob-urls", default="", help="Comma-separated OOB /v1/kv_hints/stats URLs")
    ap.add_argument("--lifecycle-url", default="", help="Optional EPP /v1/kv/lifecycle URL")
    ap.add_argument("--scrape-interval", type=float, default=30.0)
    ap.add_argument("--window-min", type=float, default=5.0)
    ap.add_argument("--dry-run", action="store_true", help="Run locally without hitting a real server")
    ap.add_argument("--out", default="", help="Output JSON report path")
    args = ap.parse_args()

    res = asyncio.run(run_benchmark(args))
    print(json.dumps(res["client_steady_state"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
