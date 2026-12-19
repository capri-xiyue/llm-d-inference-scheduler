"""Unit & HTTP wire-protocol tests for OOBCacheScoutCPUPolicy (llm-d <-> vLLM CPU)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import sys
import types
import unittest
from urllib.request import Request, urlopen


def _install_vllm_stubs() -> None:
    """Install minimal vLLM kv_offload stubs matching vLLM main / 0.35."""
    if "vllm.v1.kv_offload.cpu.policies.lru" in sys.modules:
        return

    for mod_name in [
        "vllm",
        "vllm.v1",
        "vllm.v1.kv_offload",
        "vllm.v1.kv_offload.base",
        "vllm.v1.kv_offload.cpu",
        "vllm.v1.kv_offload.cpu.policies",
        "vllm.v1.kv_offload.cpu.policies.base",
        "vllm.v1.kv_offload.cpu.policies.lru",
    ]:
        sys.modules[mod_name] = types.ModuleType(mod_name)

    @dataclass
    class FakeReqContext:
        req_id: str
        kv_transfer_params: dict | None = None
        kv_hints: object | None = None
        session_id: str | None = None
        _offload_key_positions: dict = field(default_factory=dict)

        def get_offload_key_position(self, key):
            return self._offload_key_positions.get(key)

    @dataclass
    class FakeChunkStatus:
        chunk_id: int
        ref_cnt: int = 0
        lease_cnt: int = 0

        @property
        def retained(self) -> bool:
            return self.lease_cnt > 0

    def order_request_keys(key_groups, req_context):
        keys = [k for g in key_groups for k in g]
        return keys

    class FakeLRUCachePolicy:
        def __init__(self, cache_capacity: int) -> None:
            self.cache_capacity = cache_capacity
            self.chunks: dict = {}
            self._ranks: dict = {}
            self._evictable: dict = {}
            self._indexes: tuple[dict, dict] = ({}, {})
            self._next_rank = 0

        def _unindex(self, key) -> None:
            ret = self._evictable.pop(key, None)
            if ret is not None:
                self._indexes[ret].pop(key, None)

        def _iter_evictable(self):
            for idx in (0, 1):
                for key, rank in sorted(self._indexes[idx].items(), key=lambda kv: kv[1]):
                    yield (rank, key)

        def insert(self, key, chunk, req_context) -> None:
            self.chunks[key] = chunk
            self._next_rank += 1
            rank = (self._next_rank, 0)
            self._ranks[key] = rank
            if chunk.ref_cnt == 0:
                ret = 1 if chunk.retained else 0
                self._evictable[key] = ret
                self._indexes[ret][key] = rank

        def remove(self, key) -> None:
            self.chunks.pop(key, None)
            self._ranks.pop(key, None)
            self._unindex(key)

        def on_request_finished(
            self, key_groups, insertion_only_keys, reused_keys, req_context
        ) -> None:
            for key in reversed(order_request_keys(key_groups, req_context)):
                if key in self.chunks:
                    self._next_rank += 1
                    rank = (self._next_rank, 0)
                    self._ranks[key] = rank
                    ret = self._evictable.get(key)
                    if ret is not None:
                        self._indexes[ret][key] = rank

        def on_request_access(self, keys, req_context) -> None:
            del keys, req_context

        def evict(self, n: int, protected: set):
            out = []
            for key in list(self._indexes[0]) + list(self._indexes[1]):
                if key in protected:
                    continue
                chunk = self.chunks.get(key)
                if chunk is None or chunk.ref_cnt != 0:
                    continue
                self._unindex(key)
                self.chunks.pop(key, None)
                self._ranks.pop(key, None)
                out.append((key, chunk))
                if len(out) == n:
                    return out
            return None

        def clear(self) -> None:
            self.chunks.clear()
            self._ranks.clear()
            self._evictable.clear()
            self._indexes[0].clear()
            self._indexes[1].clear()

    base_mod = sys.modules["vllm.v1.kv_offload.base"]
    base_mod.OffloadKey = str
    base_mod.ReqContext = FakeReqContext

    pol_base = sys.modules["vllm.v1.kv_offload.cpu.policies.base"]
    pol_base.ChunkStatus = FakeChunkStatus
    pol_base.order_request_keys = order_request_keys

    lru_mod = sys.modules["vllm.v1.kv_offload.cpu.policies.lru"]
    lru_mod.LRUCachePolicy = FakeLRUCachePolicy


_install_vllm_stubs()

from vllm.v1.kv_offload.base import ReqContext  # noqa: E402
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus  # noqa: E402
from oob_cpu_policy import OOBCacheScoutCPUPolicy  # noqa: E402


class OOBCacheScoutCPUPolicyTest(unittest.TestCase):
    def _post_oob(self, policy: OOBCacheScoutCPUPolicy, body: dict) -> dict:
        host, port = policy.oob_address
        req = Request(
            f"http://{host}:{port}/v1/kv_hints",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=2.0) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def test_oob_priority_eviction_and_shared_prefix_sum(self) -> None:
        now = [100.0]
        policy = OOBCacheScoutCPUPolicy(
            cache_capacity=16,
            oob_host="127.0.0.1",
            oob_port=0,
            clock=lambda: now[0],
        )
        self.addCleanup(policy.close)

        # Insert shared prefix + three distinct agent suffixes into CPU pool.
        for i, key in enumerate(
            ["shared_0", "fast_1", "slow_1", "user_1", "oneshot_1"]
        ):
            policy.insert(key, ChunkStatus(chunk_id=i, ref_cnt=0), ReqContext(req_id="init"))

        # Bind leases via in-band kv_hints (exact llm-d envelope format).
        def finish(req_id: str, lease_id: str, keys: list[str], prio: float) -> None:
            ctx = ReqContext(
                req_id=req_id,
                kv_hints={
                    "protocol_version": "0.1",
                    "actions": [
                        {
                            "action_id": "a0",
                            "action_type": "cpu.retain",
                            "action_version": "1.0",
                            "payload": {
                                "lease_id": lease_id,
                                "ttl_s": 600.0,
                                "priority": prio,
                            },
                        }
                    ],
                },
            )
            policy.on_request_finished([keys], set(), set(), ctx)

        finish("r1", "t1/fast", ["shared_0", "fast_1"], 50.0)
        finish("r2", "t1/slow", ["shared_0", "slow_1"], 50.0)
        finish("r3", "t2", ["user_1"], 50.0)

        # Now send llm-d direct.go OOB turn-end re-ranking over real HTTP POST!
        for lease_id, prio in [
            ("t1/fast", 85.0),
            ("t1/slow", 25.0),
            ("t2", 8.0),
        ]:
            res = self._post_oob(
                policy,
                {
                    "protocol_version": "0.1",
                    "message_id": f"m-{lease_id}",
                    "endpoint": "ns/vllm-0",
                    "session_id": lease_id.split("/")[0],
                    "actions": [
                        {
                            "action_id": "a0",
                            "action_type": "node.retain",
                            "action_version": "1.0",
                            "payload": {
                                "lease_id": lease_id,
                                "ttl_s": 600.0,
                                "priority": prio,
                            },
                        }
                    ],
                },
            )
            self.assertEqual(res["applied"], 1)

        # Expected additive scores:
        #   oneshot_1 = 0.0 (unowned)
        #   user_1    = 8.0
        #   slow_1    = 25.0
        #   fast_1    = 85.0
        #   shared_0  = 85.0 + 25.0 = 110.0 (highest!)
        victims = policy.evict(3, protected=set())
        self.assertIsNotNone(victims)
        evicted_keys = [k for k, _ in victims]
        self.assertEqual(evicted_keys, ["oneshot_1", "user_1", "slow_1"])
        self.assertIn("fast_1", policy.chunks)
        self.assertIn("shared_0", policy.chunks)

        # Next eviction must drop fast_1 (85.0) before shared_0 (85.0+25.0=110.0).
        victims2 = policy.evict(1, protected=set())
        self.assertEqual([k for k, _ in victims2], ["fast_1"])

    def test_oob_release_and_ttl_expiry(self) -> None:
        now = [200.0]
        policy = OOBCacheScoutCPUPolicy(
            cache_capacity=16,
            oob_host="127.0.0.1",
            oob_port=0,
            clock=lambda: now[0],
        )
        self.addCleanup(policy.close)

        for i, key in enumerate(["k_sub", "k_keep", "k_exp"]):
            policy.insert(key, ChunkStatus(chunk_id=i, ref_cnt=0), ReqContext(req_id="init"))

        # Test stock-vLLM fallback via kv_transfer_params (no kv_hints needed).
        policy.on_request_finished(
            [["k_sub"]],
            set(),
            set(),
            ReqContext(
                req_id="r-sub",
                kv_transfer_params={"task_id": "task1", "agent_id": "w1"},
            ),
        )
        policy.on_request_finished(
            [["k_keep"]],
            set(),
            set(),
            ReqContext(req_id="r-keep", session_id="task2"),
        )
        policy.on_request_finished(
            [["k_exp"]],
            set(),
            set(),
            ReqContext(req_id="r-exp", session_id="task3"),
        )

        # Give task1/w1 high priority, task2 medium, task3 short TTL (10s).
        self._post_oob(
            policy,
            {
                "actions": [
                    {
                        "action_type": "node.retain",
                        "payload": {"lease_id": "task1/w1", "ttl_s": 600.0, "priority": 90.0},
                    },
                    {
                        "action_type": "node.retain",
                        "payload": {"lease_id": "task2", "ttl_s": 600.0, "priority": 40.0},
                    },
                    {
                        "action_type": "node.retain",
                        "payload": {"lease_id": "task3", "ttl_s": 10.0, "priority": 95.0},
                    },
                ]
            },
        )

        # Subagent task1/w1 exits -> OOB release immediately drops k_sub to V=0.
        self._post_oob(
            policy,
            {
                "actions": [
                    {"action_type": "node.release", "payload": {"lease_id": "task1/w1"}}
                ]
            },
        )
        v1 = policy.evict(1, protected=set())
        self.assertEqual([k for k, _ in v1], ["k_sub"])

        # Advance clock past task3's 10s TTL -> k_exp expires to V=0 and evicts before k_keep.
        now[0] += 15.0
        v2 = policy.evict(1, protected=set())
        self.assertEqual([k for k, _ in v2], ["k_exp"])
        self.assertIn("k_keep", policy.chunks)

        # Check /healthz and /v1/kv_hints/stats endpoints.
        host, port = policy.oob_address
        with urlopen(f"http://{host}:{port}/healthz", timeout=2.0) as r:
            self.assertEqual(r.status, 200)
        with urlopen(f"http://{host}:{port}/v1/kv_hints/stats", timeout=2.0) as r:
            stats = json.loads(r.read().decode("utf-8"))
            self.assertEqual(stats["oob_retains"], 3)
            self.assertEqual(stats["oob_releases"], 1)
            self.assertEqual(stats["evicted_zero"], 2)

    def test_inflight_insert_binds_lease_before_request_finished(self) -> None:
        now = [100.0]
        policy = OOBCacheScoutCPUPolicy(
            cache_capacity=16,
            oob_host="127.0.0.1",
            oob_port=0,
            clock=lambda: now[0],
        )
        self.addCleanup(policy.close)

        # Existing slow session already finished and sits in CPU cache at prio=10.
        ctx_slow = ReqContext(
            req_id="r-slow",
            kv_transfer_params={"lease_id": "task1/tester", "priority": 10.0, "ttl_s": 600.0},
        )
        policy.insert("k_slow", ChunkStatus(chunk_id=0, ref_cnt=0), ctx_slow)
        policy.on_request_finished([["k_slow"]], set(), set(), ctx_slow)

        # New fast subagent stores k_inflight via insert(), but has NOT called
        # on_request_finished() yet (still decoding). An eviction occurs now.
        ctx_fast = ReqContext(
            req_id="r-fast",
            kv_transfer_params={"lease_id": "task1/locator", "priority": 80.0, "ttl_s": 600.0},
        )
        policy.insert("k_inflight", ChunkStatus(chunk_id=1, ref_cnt=0), ctx_fast)

        victims = policy.evict(1, protected=set())
        self.assertEqual([k for k, _ in victims], ["k_slow"])
        self.assertIn("k_inflight", policy.chunks)


if __name__ == "__main__":
    unittest.main()
