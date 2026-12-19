"""Out-of-band (OOB) CacheScout CPU offloading eviction policy for vLLM.

Zero GPU hooks, zero sitecustomize.py, zero vLLM source edits. Connects directly
to llm-d's kvplacement Executor (capri-xiyue/llm-d-inference-scheduler@feat/cachescout-kvplacement):

  1. In-band request binding: on `on_request_finished()`, reads the agent lease
     ID from `req_context.kv_hints` (`cpu.retain` -> `lease_id`, `ttl_s`,
     `priority`), falling back to `req_context.session_id` or
     `req_context.kv_transfer_params` (`lease_id` or `task_id`/`agent_id`), and
     associates the request's CPU OffloadKeys with that lease.
  2. Out-of-band priority & release: runs a lightweight background HTTP server
     listening on `POST /v1/kv_hints` (matching llm-d `kvplacement/direct.go`
     wire format), accepting:
       - `<tier>.retain`     (`lease_id`, `ttl_s`, optional `priority`)
       - `<tier>.release`    (`lease_id`)
       - `<tier>.invalidate` (`lease_id`)
  3. Eviction: computes additive score V(key) = sum_{active lease l covering key} priority[l]
     and evicts lowest V(key) first (V=0 unowned / released / expired chunks
     first), preserving vLLM's exact LRU recency order across ties.

Loaded out-of-tree via vLLM's official `cache_policy_module_path`:
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cpu_bytes_to_use": 42949672960,
      "eviction_policy": "OOBCacheScoutCPUPolicy",
      "cache_policy_module_path": "oob_cpu_policy"
    }
  }'

Environment variables:
  CACHESCOUT_OOB_HOST      Bind address for the OOB HTTP server (default: 0.0.0.0)
  CACHESCOUT_OOB_PORT      Port for the OOB HTTP server (default: 9400; 0 disables)
  CACHESCOUT_OOB_PATH      HTTP path for kv_hints POSTs (default: /v1/kv_hints)
  CACHESCOUT_DEFAULT_PRIO  Fallback priority when a retain omits priority (default: 50.0)
  CACHESCOUT_DEFAULT_TTL_S Fallback TTL seconds when a retain omits ttl_s (default: 600.0)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import heapq
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
import threading
import time
from typing import Any

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus, order_request_keys
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

logger = logging.getLogger("cachescout_vllm.oob_cpu_policy")

_MAX_OOB_BODY_BYTES = 1 << 20  # 1 MiB safety cap


@dataclass
class _LeaseEntry:
    lease_id: str
    priority: float
    expiry_ts: float
    keys: set[OffloadKey] = field(default_factory=set)
    oob_updated: bool = False


@dataclass
class _ReqHintState:
    lease_id: str | None
    priority: float
    ttl_s: float
    released: list[str]
    releases_applied: bool = False


def _positive_float(value: Any, default: float) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(f) or math.isinf(f) or f <= 0.0:
        return default
    return f


def _extract_inband_lease(
    req_context: ReqContext | None,
    default_priority: float,
    default_ttl_s: float,
) -> tuple[str | None, float, float, list[str]]:
    """Extract (lease_id, priority, ttl_s, released_leases) from ReqContext.

    Supports both vLLM's KvHintsEnvelope (`cpu.retain` / `cpu.release`) and
    plain `session_id` / `kv_transfer_params` fallbacks for stock vLLM builds
    without HTTP kv_hints (#68333).
    """
    if req_context is None:
        return None, default_priority, default_ttl_s, []

    lease_id: str | None = None
    priority = default_priority
    ttl_s = default_ttl_s
    released: list[str] = []

    kv_hints = getattr(req_context, "kv_hints", None)
    if kv_hints is not None:
        actions = (
            kv_hints.get("actions")
            if isinstance(kv_hints, dict)
            else getattr(kv_hints, "actions", None)
        )
        if actions:
            for act in actions:
                atype = (
                    act.get("action_type")
                    if isinstance(act, dict)
                    else getattr(act, "action_type", "")
                )
                payload = (
                    act.get("payload")
                    if isinstance(act, dict)
                    else getattr(act, "payload", None)
                )
                if not isinstance(payload, dict):
                    continue
                lid = str(payload.get("lease_id") or "").strip()
                if not lid:
                    continue
                if atype == "cpu.retain" or str(atype).endswith(".retain"):
                    lease_id = lid
                    if "priority" in payload:
                        priority = _positive_float(payload["priority"], default_priority)
                    if "ttl_s" in payload:
                        ttl_s = _positive_float(payload["ttl_s"], default_ttl_s)
                elif atype in ("cpu.release", "cpu.invalidate") or str(atype).endswith(
                    (".release", ".invalidate")
                ):
                    released.append(lid)

    if lease_id is None:
        params = getattr(req_context, "kv_transfer_params", None)
        if isinstance(params, dict):
            raw_lid = str(params.get("lease_id") or "").strip()
            if raw_lid:
                lease_id = raw_lid
            else:
                tid = str(params.get("task_id") or "").strip()
                aid = str(params.get("agent_id") or "").strip()
                if tid and aid and aid != tid:
                    lease_id = f"{tid}/{aid}"
                elif tid:
                    lease_id = tid
            if "priority" in params:
                priority = _positive_float(params["priority"], priority)
            if "ttl_s" in params:
                ttl_s = _positive_float(params["ttl_s"], ttl_s)

    if lease_id is None:
        sid = getattr(req_context, "session_id", None)
        if isinstance(sid, str) and sid.strip():
            lease_id = sid.strip()

    return lease_id, priority, ttl_s, released


class _OOBHintServer:
    """Background HTTP server receiving llm-d kvplacement/direct.go OOB hints."""

    def __init__(
        self,
        policy: OOBCacheScoutCPUPolicy,
        host: str,
        port: int,
        path: str,
    ) -> None:
        self._policy = policy
        self._path = path

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug(format, *args)

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/healthz":
                    self._send_json(200, {"status": "ok"})
                elif self.path == f"{path}/stats":
                    self._send_json(200, policy.stats())
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if self.path != path:
                    self._send_json(404, {"error": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"error": "invalid Content-Length"})
                    return
                if length <= 0 or length > _MAX_OOB_BODY_BYTES:
                    self._send_json(400, {"error": "invalid body size"})
                    return
                raw = self.rfile.read(length)
                try:
                    msg = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": f"invalid json: {exc}"})
                    return
                if not isinstance(msg, dict) or not isinstance(msg.get("actions"), list):
                    self._send_json(400, {"error": "actions list required"})
                    return
                applied = policy.apply_oob_message(msg)
                self._send_json(200, {"applied": applied})

        self._server = ThreadingHTTPServer((host, port), _Handler)
        self._server.daemon_threads = True
        self.address = self._server.server_address
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="cachescout-cpu-oob",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class OOBCacheScoutCPUPolicy(LRUCachePolicy):
    """vLLM CPU offloading CachePolicy driven by llm-d OOB CacheScout hints."""

    def __init__(
        self,
        cache_capacity: int,
        *,
        oob_host: str | None = None,
        oob_port: int | None = None,
        oob_path: str | None = None,
        default_priority: float | None = None,
        default_ttl_s: float | None = None,
        clock=time.monotonic,
    ) -> None:
        super().__init__(cache_capacity)
        self._clock = clock
        self._lock = threading.Lock()
        self._default_priority = (
            default_priority
            if default_priority is not None
            else _positive_float(os.environ.get("CACHESCOUT_DEFAULT_PRIO"), 50.0)
        )
        self._default_ttl_s = (
            default_ttl_s
            if default_ttl_s is not None
            else _positive_float(os.environ.get("CACHESCOUT_DEFAULT_TTL_S"), 600.0)
        )

        # lease_id -> _LeaseEntry
        self._leases: dict[str, _LeaseEntry] = {}
        # OffloadKey -> set[lease_id]
        self._key_to_leases: dict[OffloadKey, set[str]] = {}
        # OffloadKey -> cached sum(priority) across holding leases (maintained incrementally)
        self._key_scores: dict[OffloadKey, float] = {}

        # Metrics
        self.oob_retains = 0
        self.oob_releases = 0
        self.evict_calls = 0
        self.evicted_zero = 0
        self.evicted_pos = 0
        self.evict_rank_ms = 0.0

        host = oob_host if oob_host is not None else os.environ.get("CACHESCOUT_OOB_HOST", "0.0.0.0")
        port_raw = (
            oob_port
            if oob_port is not None
            else int(os.environ.get("CACHESCOUT_OOB_PORT", "9400"))
        )
        path = oob_path if oob_path is not None else os.environ.get("CACHESCOUT_OOB_PATH", "/v1/kv_hints")

        self._oob_server: _OOBHintServer | None = None
        if port_raw >= 0 and (oob_port is not None or port_raw > 0):
            # Passing oob_port=0 explicitly binds an ephemeral port (handy in tests);
            # env CACHESCOUT_OOB_PORT=0 disables the server.
            if not (oob_port is None and port_raw == 0):
                self._oob_server = _OOBHintServer(self, host, port_raw, path)
                logger.warning(
                    "[CacheScout-CPU-OOB] Listening on http://%s:%d%s (capacity=%d chunks)",
                    self._oob_server.address[0],
                    self._oob_server.address[1],
                    path,
                    cache_capacity,
                )

    @property
    def oob_address(self) -> tuple[str, int] | None:
        return self._oob_server.address if self._oob_server is not None else None

    def close(self) -> None:
        if self._oob_server is not None:
            self._oob_server.close()
            self._oob_server = None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "resident_chunks": len(self.chunks),
                "active_leases": len(self._leases),
                "indexed_keys": len(self._key_to_leases),
                "oob_retains": self.oob_retains,
                "oob_releases": self.oob_releases,
                "evict_calls": self.evict_calls,
                "evicted_zero": self.evicted_zero,
                "evicted_pos": self.evicted_pos,
                "avg_evict_rank_ms": (
                    self.evict_rank_ms / self.evict_calls if self.evict_calls else 0.0
                ),
            }

    # ------------------------------------------------------------------
    # Lease & OOB hint handling
    # ------------------------------------------------------------------

    def _detach_lease_locked(self, lease_id: str) -> bool:
        entry = self._leases.pop(lease_id, None)
        if entry is None:
            return False
        prio = entry.priority
        for key in entry.keys:
            holders = self._key_to_leases.get(key)
            if holders is not None:
                holders.discard(lease_id)
                if not holders:
                    del self._key_to_leases[key]
                    self._key_scores.pop(key, None)
                else:
                    new_score = self._key_scores.get(key, 0.0) - prio
                    if new_score <= 1e-9:
                        # Recompute cleanly to avoid float drift.
                        new_score = sum(
                            self._leases[lid].priority
                            for lid in holders
                            if lid in self._leases
                        )
                    self._key_scores[key] = new_score
        return True

    def _update_lease_priority_locked(self, entry: _LeaseEntry, new_prio: float) -> None:
        delta = new_prio - entry.priority
        if delta == 0.0:
            return
        entry.priority = new_prio
        key_scores = self._key_scores
        for k in entry.keys:
            if k in key_scores:
                key_scores[k] = max(0.0, key_scores[k] + delta)

    def _get_req_hint_state(self, req_context: ReqContext) -> _ReqHintState:
        getter = getattr(req_context, "get_state", None)
        if callable(getter):
            cached = getter(_ReqHintState)
            if isinstance(cached, _ReqHintState):
                return cached
        lease_id, priority, ttl_s, released = _extract_inband_lease(
            req_context, self._default_priority, self._default_ttl_s
        )
        state = _ReqHintState(
            lease_id=lease_id,
            priority=priority,
            ttl_s=ttl_s,
            released=released,
        )
        setter = getattr(req_context, "set_state", None)
        if callable(setter):
            setter(state)
        return state

    def _add_lease_keys_locked(
        self,
        lease_id: str,
        keys: Sequence[OffloadKey] | set[OffloadKey],
        priority: float,
        ttl_s: float,
        *,
        overwrite_priority: bool,
    ) -> None:
        now = self._clock()
        entry = self._leases.get(lease_id)
        if entry is None:
            entry = _LeaseEntry(
                lease_id=lease_id,
                priority=priority,
                expiry_ts=now + ttl_s,
            )
            self._leases[lease_id] = entry
        else:
            if overwrite_priority:
                self._update_lease_priority_locked(entry, priority)
            entry.expiry_ts = max(entry.expiry_ts, now + ttl_s)

        prio = entry.priority
        key_scores = self._key_scores
        for k in keys:
            if k not in entry.keys:
                entry.keys.add(k)
                self._key_to_leases.setdefault(k, set()).add(lease_id)
                key_scores[k] = key_scores.get(k, 0.0) + prio

    def _apply_req_hint_keys(
        self, keys: Sequence[OffloadKey] | set[OffloadKey], req_context: ReqContext
    ) -> None:
        state = self._get_req_hint_state(req_context)
        if not state.lease_id and (not state.released or state.releases_applied):
            return
        with self._lock:
            if state.released and not state.releases_applied:
                for rel_lid in state.released:
                    self._detach_lease_locked(rel_lid)
                state.releases_applied = True
            if state.lease_id and keys:
                existing = self._leases.get(state.lease_id)
                overwrite = existing is None or not existing.oob_updated
                self._add_lease_keys_locked(
                    state.lease_id,
                    keys,
                    state.priority,
                    state.ttl_s,
                    overwrite_priority=overwrite,
                )

    def _expire_leases_locked(self) -> int:
        now = self._clock()
        expired = [
            lid for lid, entry in self._leases.items() if entry.expiry_ts <= now
        ]
        for lid in expired:
            self._detach_lease_locked(lid)
        return len(expired)

    def apply_oob_message(self, msg: dict[str, Any]) -> int:
        """Apply one llm-d direct.go KV hints JSON envelope."""
        actions = msg.get("actions")
        if not isinstance(actions, list):
            return 0
        applied = 0
        now = self._clock()
        with self._lock:
            for act in actions:
                if not isinstance(act, dict):
                    continue
                atype = str(act.get("action_type") or "")
                payload = act.get("payload")
                if not isinstance(payload, dict):
                    continue
                lease_id = str(payload.get("lease_id") or "").strip()
                if not lease_id:
                    continue

                if atype.endswith(".retain"):
                    ttl_s = _positive_float(payload.get("ttl_s"), self._default_ttl_s)
                    prio = _positive_float(
                        payload.get("priority"), self._default_priority
                    )
                    entry = self._leases.get(lease_id)
                    if entry is None:
                        # OOB retain may arrive before on_request_finished binds keys.
                        self._leases[lease_id] = _LeaseEntry(
                            lease_id=lease_id,
                            priority=prio,
                            expiry_ts=now + ttl_s,
                            oob_updated=True,
                        )
                    else:
                        self._update_lease_priority_locked(entry, prio)
                        entry.expiry_ts = now + ttl_s
                        entry.oob_updated = True
                    self.oob_retains += 1
                    applied += 1
                elif atype.endswith((".release", ".invalidate")):
                    # Support exact subagent release ("s1/loc") and optional
                    # whole-session prefix release ("s1/" or "s1:").
                    if lease_id.endswith(("/", ":")):
                        targets = [
                            lid
                            for lid in list(self._leases)
                            if lid.startswith(lease_id)
                        ]
                        for lid in targets:
                            self._detach_lease_locked(lid)
                    else:
                        self._detach_lease_locked(lease_id)
                    self.oob_releases += 1
                    applied += 1
        return applied

    # ------------------------------------------------------------------
    # CachePolicy overrides
    # ------------------------------------------------------------------

    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        super().insert(key, chunk, req_context)
        # Bind the storing request's lease immediately on insert so freshly
        # offloaded chunks do not sit at V(key)=0 while the request is still
        # decoding (before on_request_finished fires).
        self._apply_req_hint_keys((key,), req_context)

    def on_request_access(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        super().on_request_access(keys, req_context)
        resident = [k for k in keys if k in self.chunks]
        if resident:
            self._apply_req_hint_keys(resident, req_context)

    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        super().on_request_finished(
            key_groups, insertion_only_keys, reused_keys, req_context
        )
        req_keys = {
            k
            for k in order_request_keys(key_groups, req_context)
            if k in self.chunks
        }
        self._apply_req_hint_keys(req_keys, req_context)

    def remove(self, key: OffloadKey) -> None:
        super().remove(key)
        with self._lock:
            self._key_scores.pop(key, None)
            holders = self._key_to_leases.pop(key, None)
            if holders:
                for lid in holders:
                    if entry := self._leases.get(lid):
                        entry.keys.discard(key)

    def clear(self) -> None:
        super().clear()
        with self._lock:
            self._leases.clear()
            self._key_to_leases.clear()
            self._key_scores.clear()

    def _score_key_locked(self, key: OffloadKey) -> float:
        return self._key_scores.get(key, 0.0)

    def _iter_candidates(self):
        if hasattr(self, "_iter_evictable"):
            yield from self._iter_evictable()
        else:
            for cls_idx in (0, 1):
                yield from self._indexes[cls_idx]

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n <= 0:
            return []

        t0 = time.perf_counter()
        with self._lock:
            if not self._leases:
                evicted = super().evict(n, protected)
                if evicted is not None:
                    self.evict_calls += 1
                    self.evicted_zero += len(evicted)
                    self.evict_rank_ms += (time.perf_counter() - t0) * 1000.0
                return evicted

            self._expire_leases_locked()
            key_to_leases = self._key_to_leases
            key_scores = self._key_scores
            leases = self._leases
            chunks = self.chunks

            # Fast pass: collect zero-score (released/expired/unowned) chunks in
            # LRU order. Stop early as soon as we already have n zero-score victims.
            zero_victims: list[tuple[OffloadKey, ChunkStatus]] = []
            pos_candidates: list[tuple[float, int, OffloadKey, ChunkStatus]] = []
            idx = 0
            for _, key in self._iter_candidates():
                if key in protected:
                    continue
                chunk = chunks.get(key)
                if chunk is None or chunk.ref_cnt != 0:
                    continue
                score = key_scores.get(key, 0.0)
                if score <= 0.0:
                    zero_victims.append((key, chunk))
                    if len(zero_victims) >= n:
                        break
                else:
                    pos_candidates.append((score, idx, key, chunk))
                idx += 1

            if len(zero_victims) + len(pos_candidates) < n:
                return None

            evicted: list[tuple[OffloadKey, ChunkStatus]] = []
            for key, chunk in zero_victims[:n]:
                self._unindex(key)
                chunks.pop(key, None)
                self._ranks.pop(key, None)
                key_scores.pop(key, None)
                key_to_leases.pop(key, None)
                evicted.append((key, chunk))
                self.evicted_zero += 1

            rem = n - len(evicted)
            if rem > 0:
                if rem == len(pos_candidates):
                    chosen = pos_candidates
                else:
                    chosen = heapq.nsmallest(
                        rem, pos_candidates, key=lambda item: (item[0], item[1])
                    )
                for _, _, key, chunk in chosen:
                    self._unindex(key)
                    chunks.pop(key, None)
                    self._ranks.pop(key, None)
                    key_scores.pop(key, None)
                    holders = key_to_leases.pop(key, None)
                    if holders:
                        for lid in holders:
                            if entry := leases.get(lid):
                                entry.keys.discard(key)
                    evicted.append((key, chunk))
                    self.evicted_pos += 1

            self.evict_calls += 1
            self.evict_rank_ms += (time.perf_counter() - t0) * 1000.0
            if self.evict_calls % 50 == 0:
                avg_ms = self.evict_rank_ms / self.evict_calls
                logger.warning(
                    "[CacheScout-CPU-OOB] evict_calls=%d zero_val=%d pos_val=%d "
                    "leases=%d avg_ms=%.3f resident=%d",
                    self.evict_calls,
                    self.evicted_zero,
                    self.evicted_pos,
                    len(self._leases),
                    avg_ms,
                    len(self.chunks),
                )
        return evicted
