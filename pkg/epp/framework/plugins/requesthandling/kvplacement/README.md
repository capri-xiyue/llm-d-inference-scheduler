# KV placement policy framework (prototype)

This package is a prototype of the framework proposed in
[#5206](https://github.com/llm-d/llm-d-router/pull/5206). It lets the router
tell engines which KV cache to keep, drop or fetch. You can write your own
policy without touching engine code.

It is not for merge. The API will change.

## The three parts

| Part | What it is | Plugin |
|---|---|---|
| Location | A place that can hold KV. It is data in the data layer. | `kv-location-producer` |
| Policy | Code that decides what should happen to KV. It returns intents. | `session-retention-policy`, `session-lifecycle-policy`, or your own |
| Executor | Code that turns intents into hints and delivers them. | `kv-executor` |

A policy never calls an engine. It names a location and an outcome. The
executor does the rest.

## Locations

A location has an ID, a kind, a tier, an owner and readers.

| Field | Meaning |
|---|---|
| `ID` | The owner, a slash, and the tier. Example: `default/vllm-0/cpu`. |
| `Kind` | `engine` is memory inside the engine. `pod` is a process in the engine's pod. `node` is a process on the engine's node. |
| `Tier` | The tier name. Example: `gpu`, `cpu`, `node`. |
| `Owner` | The endpoint whose engine writes KV here. |
| `Readers` | The endpoints whose engines can load KV from here. |
| `HintURL` | Where the location takes hints with no request. Empty for an engine tier. |

`kv-location-producer` publishes the locations of every endpoint. Every
endpoint gets the same tiers, taken from the producer's configuration. Without
the producer, the executor assumes each endpoint has a `gpu` and a `cpu` tier.

## Intents

| Action | Meaning | Engine tiers | Direct locations |
|---|---|---|---|
| `retain` | Protect KV from eviction for a bounded time. | `cpu.retain`, `vllm.set_priority` | `<tier>.retain` |
| `demote` | Remove the protection. Normal eviction applies again. | `cpu.release` | `<tier>.release` |
| `invalidate` | Remove the KV. | `cpu.invalidate` | `<tier>.invalidate` |
| `fetch` | Bring KV close to the engine before the next request. | not supported | `<tier>.prefetch` |

An intent names KV by a lease ID. The example policies use the session ID.

## How hints are delivered

An engine takes a hint only on a request. The executor writes the hints into
the `kv_hints` field of the request body. An intent for another engine waits
until the next request goes to that engine.

A direct location has its own endpoint. The executor sends its hints at once
over HTTP, with no request to carry them. This is how a session event can act
while the session is idle.

A direct hint is a POST with this body:

```json
{
  "protocol_version": "0.1",
  "message_id": "<uuid>",
  "endpoint": "default/vllm-0",
  "session_id": "s1",
  "actions": [
    {"action_id": "a0", "action_type": "node.retain", "action_version": "1.0",
     "payload": {"lease_id": "s1", "ttl_s": 600}}
  ]
}
```

## Triggers

| Trigger | When | What the policy sees |
|---|---|---|
| `request` | Once per request, after scheduling picked an endpoint. | The session, its leases, and the locations of that endpoint. |
| `lifecycle` | When an agent runtime reports that a session was suspended, resumed or ended. | The session, its leases, and the locations where it holds them. |

The executor listens for session events when `lifecycleAddress` is set:

```sh
curl -X POST http://<router>:9099/v1/kv/lifecycle \
  -d '{"session": "s1", "event": "suspended"}'
```

This listener has no authentication. Do not expose it outside the cluster.

## Configuration

```yaml
plugins:
- type: agent-identity
- type: kv-location-producer
  parameters:
    directTiers:
    - {name: node, port: 9400, host: node}   # host: pod (default) or node
- type: session-lifecycle-policy
  name: keep-sessions
  parameters:
    ttl: 10m
    tiers: [node]                      # also lease on these direct tiers
    invalidateWithoutSession: false    # drop the KV of requests with no session
- type: kv-executor
  parameters:
    policies: [keep-sessions]
    tier: all                          # engine tiers for in-band hints: cpu, gpu or all
    lifecycleAddress: ":9099"
```

Leave out `kv-location-producer` and `tiers` if you only use engine tiers.

## Write your own policy

Implement `KVPlacementPolicy`, register the plugin in
`cmd/epp/runner/runner.go`, and name it under the executor's `policies`.

```go
func (p *MyPolicy) Kind() PolicyKind        { return KindRetention }
func (p *MyPolicy) Triggers() []TriggerType { return []TriggerType{TriggerRequest} }

// Decide runs on the request path. It must not block.
func (p *MyPolicy) Decide(_ context.Context, _ Trigger, s Snapshot) []Intent {
	if s.Session == "" {
		return nil
	}
	return []Intent{{Action: ActionRetain, Lease: s.Session, TTL: 10 * time.Minute}}
}
```

An intent with no `Target` acts on the engine that serves the request. To act
on another location, set `Target` to the ID of a location from `s.Locations`.

The executor runs at most one policy of each kind, `retention` and `placement`.

## Metric

`kv_placement_intents_total{policy, action, outcome}` counts intents, under the
router's metric prefix. The
outcomes are `attached`, `deferred`, `superseded`, `stale`, `dropped`, `sent`
and `failed`.

## What is tested, and what is not

- The engine hints ran on six vLLM engines with 8 B200 GPUs each. They need two
  open vLLM changes: [#68333](https://github.com/vllm-project/vllm/pull/68333)
  for `kv_hints` over HTTP, and
  [#38514](https://github.com/vllm-project/vllm/pull/38514) for
  `vllm.set_priority`.
- The request-scoped `cpu.invalidate` has unit tests only.
- Direct locations and `fetch` have unit tests against a fake tier. No real
  tier takes these hints yet.
- The location producer has unit tests and a config-load test. It has not run
  in a live router.

## Limits

- Every endpoint has the same tiers. The producer does not discover them.
- `Readers` is always the owner. Shared tiers are not modelled yet.
- The executor learns a location from the first request routed to its
  endpoint. A hint for a location it has not seen is dropped.
- No policy of the `placement` kind exists yet. Nothing copies KV between
  endpoints.
- State is per router replica. Replicas do not share leases.
