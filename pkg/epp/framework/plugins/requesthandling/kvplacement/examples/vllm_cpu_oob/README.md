# Connecting `llm-d` `CacheScoutRetention` to vLLM's CPU Offloading Tier (OOB, Zero GPU Hooks)

This setup runs the **Phase 1 CPU-only OOB experiment** (tracked in `llm-d/llm-d-router#5537`):
- **GPU HBM:** untouched stock vLLM default LRU (**no `sitecustomize.py`, no GPU hooks**).
- **vLLM CPU Offload Tier:** official `OffloadingConnector` + `OOBCacheScoutCPUPolicy` (`cache_policy_module_path`), receiving async OOB `priority` & `release` hints on `:9400/v1/kv_hints`.
- **`llm-d` Router (EPP):** `capri-xiyue/llm-d-inference-scheduler@feat/cachescout-kvplacement` running `cachescout-retention-policy` + `kv-executor`.

## 1. Launch vLLM with `OOBCacheScoutCPUPolicy`

```bash
export PYTHONPATH=/path/to/llm-d-inference-scheduler/pkg/epp/framework/plugins/requesthandling/kvplacement/examples/vllm_cpu_oob:${PYTHONPATH:-}
export CACHESCOUT_OOB_HOST=0.0.0.0
export CACHESCOUT_OOB_PORT=9400
export CACHESCOUT_OOB_PATH=/v1/kv_hints

vllm serve Qwen/Qwen3.5-27B \
  --tensor-parallel-size 2 \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cpu_bytes_to_use": 42949672960,
      "eviction_policy": "OOBCacheScoutCPUPolicy",
      "cache_policy_module_path": "oob_cpu_policy"
    }
  }'
```

Verify the OOB listener is alive:
```bash
curl -s http://<vllm-pod>:9400/healthz
curl -s http://<vllm-pod>:9400/v1/kv_hints/stats
```

## 2. Configure `llm-d` EPP (`feat/cachescout-kvplacement`)

```yaml
plugins:
- type: agent-identity
- type: kv-location-producer
  parameters:
    directTiers:
    - name: node
      port: 9400
      host: pod               # connects to <vllm-pod-ip>:9400/v1/kv_hints
      path: /v1/kv_hints
- type: cachescout-retention-policy
  name: cachescout
  parameters:
    ttl: 10m
    tiers: [node]
    priorityScale: normalized # (1, 100) monotonic in R_a; or "raw"
- type: kv-executor
  parameters:
    policies: [cachescout]
    tier: cpu                 # in-band cpu.retain binds keys; direct.go sends OOB priority/release
    lifecycleAddress: ":9099"
```

## 3. Three-Arm CPU-Only Experiment Matrix

| Arm | `llm-d` Policy | vLLM CPU Eviction Policy | What It Measures |
| :--- | :--- | :--- | :--- |
| **Baseline (LRU)** | none | stock `lru` | Stock vLLM GPU LRU + CPU LRU |
| **Uniform Leases** | `session-lifecycle-policy` | stock `lru` (with `#70151`) | Binary session vs. non-session CPU leases |
| **CacheScout CPU OOB** | `cachescout-retention-policy` | `OOBCacheScoutCPUPolicy` | Learned return-rate priority + instant subagent release on CPU tier (GPU remains default LRU) |
