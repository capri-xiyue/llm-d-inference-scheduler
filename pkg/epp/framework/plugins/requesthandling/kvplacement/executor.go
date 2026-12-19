/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package kvplacement

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	compbasemetrics "k8s.io/component-base/metrics"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	// ExecutorType is the registered type of the executor.
	ExecutorType = "kv-executor"

	fieldKVHints         = "kv_hints"
	fieldKVTransfer      = "kv_transfer_params"
	protocolVersion      = "0.1"
	actionVersion        = "1.0"
	maxLeaseIDLen        = 256 // the engine rejects longer ids
	headerRoleOverride   = "x-cachescout-role"
	headerAgentRole      = "x-agent-role"
	headerActionOverride = "x-cachescout-action"
)

// engineCPUActions maps intents to the hints of the vLLM CPU offload tier.
var engineCPUActions = map[Action]string{
	ActionRetain:     "cpu.retain",
	ActionDemote:     "cpu.release",
	ActionInvalidate: "cpu.invalidate",
}

// Tiers of one engine that the executor can send hints to.
const (
	TierCPU = "cpu" // vLLM CPU offload
	TierGPU = "gpu" // vLLM GPU prefix cache
	// TierAll sends a retain to both. A demote or invalidate reaches only the CPU
	// tier, because GPU hints cannot name an earlier request's blocks.
	TierAll = "all"
)

// gpuPriority is the eviction priority of retained GPU blocks. Every session
// gets the same one, so ties fall back to least recently used.
const gpuPriority = 50

var intentsTotal = prometheus.NewCounterVec(prometheus.CounterOpts{
	Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
	Name:      "kv_placement_intents_total",
	Help: metricsutil.HelpMsgWithStability(
		"KV placement intents, by policy, action and outcome (attached, deferred, dropped).", compbasemetrics.ALPHA),
}, []string{"policy", "action", "outcome"})

// ExecutorConfig configures the executor.
type ExecutorConfig struct {
	// Policies names the policy plugins to run, at most one of each kind.
	Policies []string `json:"policies" pluginRef:""`
	// MaxTTL caps the lease a policy can ask for. Default 1h, the engine's cap.
	MaxTTL *metav1.Duration `json:"maxTTL,omitempty"`
	// MaxActionsPerRequest caps the actions on one request. Default 16.
	MaxActionsPerRequest int `json:"maxActionsPerRequest,omitempty"`
	// Tier is the engine memory the hints act on, "cpu" (default), "gpu" or "all".
	Tier string `json:"tier,omitempty"`
	// LifecycleAddress is where the executor listens for session events, for
	// example ":9099". Empty disables it. The endpoint has no authentication,
	// so it must not be reachable from outside the cluster.
	LifecycleAddress string `json:"lifecycleAddress,omitempty"`
	// ForwardLeaseInKVTransferParams mirrors the request's primary retain
	// lease_id (and optional priority/ttl_s) into payload["kv_transfer_params"]
	// so stock vLLM builds without HTTP kv_hints (#68333) still pass lease
	// ownership to out-of-tree CPU offloading policies.
	ForwardLeaseInKVTransferParams bool `json:"forwardLeaseInKVTransferParams,omitempty"`
}

var (
	_ fwkrh.PreRequest            = &Executor{}
	_ fwkrh.ResponseBodyProcessor = &Executor{}
)

// Executor runs the policies and carries out their intents. Engines accept
// hints only on a request. An intent for another engine therefore waits for
// the next request to that engine. A direct location takes hints on its own
// endpoint, so an intent for it is sent at once.
type Executor struct {
	name       plugin.TypedName
	policies   []KVPlacementPolicy
	maxTTL          time.Duration
	maxActions      int
	tier            string
	forwardKVParams bool
	now             func() time.Time

	mu       sync.Mutex
	deferred map[string][]owned           // location -> intents waiting for a request
	leases   map[string]map[leaseKey]held // session -> its leases
	lastGC   time.Time

	locs    map[string]Location // location ID -> location, learned from requests
	directQ chan directMsg
}

type leaseKey struct{ lease, location string }

type held struct {
	expires time.Time
	asked   time.Time // when the last retain was attached
}

type owned struct {
	Intent
	policy string
	at     time.Time // when the trigger happened
}

const maxDeferredPerLocation = 4096

// ExecutorConfigParser declares the policies as dependencies, so the loader
// creates them first.
func ExecutorConfigParser(raw *json.Decoder, _ plugin.Handle) (any, error) {
	cfg := ExecutorConfig{}
	if raw != nil {
		if err := raw.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse %s config: %w", ExecutorType, err)
		}
	}
	if len(cfg.Policies) == 0 {
		return nil, fmt.Errorf("%s requires at least one policy", ExecutorType)
	}
	return cfg, nil
}

// ExecutorFactory constructs the executor.
func ExecutorFactory(name string, raw *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	parsed, err := ExecutorConfigParser(raw, handle)
	if err != nil {
		return nil, err
	}
	cfg := parsed.(ExecutorConfig)
	policies := make([]KVPlacementPolicy, 0, len(cfg.Policies))
	for _, ref := range cfg.Policies {
		p, err := plugin.PluginByType[KVPlacementPolicy](handle, ref)
		if err != nil {
			return nil, fmt.Errorf("%s: policy %q: %w", ExecutorType, ref, err)
		}
		policies = append(policies, p)
	}
	if m := handle.Metrics(); m != nil {
		var dup prometheus.AlreadyRegisteredError
		if err := m.Register(intentsTotal); err != nil && !errors.As(err, &dup) {
			return nil, err
		}
	}
	e, err := NewExecutor(name, cfg, policies)
	if err != nil {
		return nil, err
	}
	e.StartDirect(handle.Context())
	if cfg.LifecycleAddress != "" {
		if err := e.serveLifecycle(handle.Context(), cfg.LifecycleAddress); err != nil {
			return nil, err
		}
	}
	return e, nil
}

// NewExecutor constructs the executor from resolved policies.
func NewExecutor(name string, cfg ExecutorConfig, policies []KVPlacementPolicy) (*Executor, error) {
	kinds := map[PolicyKind]string{}
	for _, p := range policies {
		if other, dup := kinds[p.Kind()]; dup {
			return nil, fmt.Errorf("%s: policies %q and %q are both %s policies", ExecutorType, other, p.TypedName().Name, p.Kind())
		}
		kinds[p.Kind()] = p.TypedName().Name
	}
	e := &Executor{
		name: plugin.TypedName{Type: ExecutorType, Name: name}, policies: policies,
		maxTTL: time.Hour, maxActions: 16, forwardKVParams: cfg.ForwardLeaseInKVTransferParams,
		now: time.Now, deferred: map[string][]owned{},
		leases: map[string]map[leaseKey]held{},
		locs:   map[string]Location{}, directQ: make(chan directMsg, directQueueSize),
	}
	switch cfg.Tier {
	case "", TierCPU:
		e.tier = TierCPU
	case TierGPU, TierAll:
		e.tier = cfg.Tier
	default:
		return nil, fmt.Errorf("%s: unknown tier %q", ExecutorType, cfg.Tier)
	}
	if cfg.MaxTTL != nil {
		if cfg.MaxTTL.Duration <= 0 {
			return nil, fmt.Errorf("%s: maxTTL must be positive", ExecutorType)
		}
		e.maxTTL = min(e.maxTTL, cfg.MaxTTL.Duration)
	}
	if cfg.MaxActionsPerRequest < 0 {
		return nil, fmt.Errorf("%s: maxActionsPerRequest must not be negative", ExecutorType)
	}
	if cfg.MaxActionsPerRequest > 0 {
		e.maxActions = cfg.MaxActionsPerRequest
	}
	return e, nil
}

func (e *Executor) TypedName() plugin.TypedName { return e.name }

// Consumes declares the session signals. All are optional.
func (e *Executor) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{Optional: map[plugin.DataKey]any{
		agentidentity.AgentIdentityKey:  "",
		agentidentity.ThreadIDKey:       "",
		agentidentity.ParentThreadIDKey: "",
		sessionstate.SessionStateDataKey.WithNonEmptyProducerName(sessionstate.SessionStateProducerType): sessionstate.SessionState{},
		KVLocationsKey.WithNonEmptyProducerName(LocationProducerType):                                    Locations{},
	}}
}

// PreRequest runs the policies and attaches their intents to the request. It
// never fails a request, because a missing hint only costs cache efficiency.
func (e *Executor) PreRequest(ctx context.Context, request *scheduling.InferenceRequest, result *scheduling.SchedulingResult) error {
	logger := log.FromContext(ctx).WithName(e.name.String()).V(logging.DEBUG)
	location := targetLocation(result, e.tier)
	if location == "" || request == nil {
		return nil
	}

	nowTs := e.now()
	trigger := Trigger{Type: TriggerRequest, Location: location, Time: nowTs}
	snapshot := snapshotOf(request)
	snapshot.Leases = e.heldBy(snapshot.Session, trigger.Time)
	snapshot.Locations = e.locationsOf(targetEndpoint(result))
	var now []owned
	for _, p := range e.policies {
		if !hasTrigger(p, trigger.Type) {
			continue
		}
		for _, in := range p.Decide(ctx, trigger, snapshot) {
			o := owned{Intent: in, policy: p.TypedName().Name, at: trigger.Time}
			if o.Target != "" && e.isDirect(o.Target) {
				if e.sendDirect(o, snapshot.Session) && o.Action != ActionFetch {
					e.track(snapshot.Session, o.Target, []owned{o}, trigger.Time)
				}
				continue
			}
			switch {
			case !e.valid(&o):
				record(o, "dropped")
			case o.Target == "" || o.Target == location:
				now = append(now, o)
			case o.Action == ActionRetain || o.Request:
				record(o, "dropped") // these cover the KV of their own request
			default:
				e.deferIntent(o)
			}
		}
	}
	payload, ok := mutablePayload(request)
	if !ok {
		for _, o := range now {
			record(o, "dropped")
		}
		logger.Info("request body cannot carry KV hints", "requestID", request.RequestID)
		return nil
	}
	e.supersede(location, now)
	now = append(now, e.takeDeferred(location, e.maxActions-len(now))...)
	if len(now) > e.maxActions {
		for _, o := range now[e.maxActions:] {
			record(o, "dropped")
		}
		now = now[:e.maxActions]
	}
	// The executor owns the envelope, so a client's own hints never pass.
	_, had := payload[fieldKVHints]
	if len(now) == 0 {
		if had {
			delete(payload, fieldKVHints)
			request.Body.Mutated = true
		}
		return nil
	}
	payload[fieldKVHints] = envelope(now, e.tier)
	if e.forwardKVParams {
		for _, o := range now {
			if o.Action == ActionRetain && o.Lease != "" {
				kvp, _ := payload[fieldKVTransfer].(map[string]any)
				if kvp == nil {
					kvp = map[string]any{}
					payload[fieldKVTransfer] = kvp
				}
				kvp["lease_id"] = o.Lease
				kvp["ttl_s"] = o.TTL.Seconds()
				if o.Priority > 0 {
					kvp["priority"] = o.Priority
				}
				break
			}
		}
	}
	request.Body.Mutated = true
	e.track(snapshot.Session, location, now, trigger.Time)
	for _, o := range now {
		record(o, "attached")
	}
	return nil
}

// ResponseBody runs policies that subscribe to TriggerResponse at end of
// stream. Intents for direct locations are dispatched immediately out-of-band
// (e.g. re-ranking or demoting on a CPU/sidecar tier once the turn-ending
// action is known). Non-retain intents for engine tiers are deferred until the
// next request to that engine.
func (e *Executor) ResponseBody(ctx context.Context, request *scheduling.InferenceRequest, response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	if request == nil || response == nil || !response.EndOfStream {
		return
	}
	hasRespPolicy := false
	for _, p := range e.policies {
		if hasTrigger(p, TriggerResponse) {
			hasRespPolicy = true
			break
		}
	}
	if !hasRespPolicy {
		return
	}

	at := response.CompleteTimestamp
	if at.IsZero() {
		at = e.now()
	}
	owner := ""
	location := ""
	if targetEndpoint != nil {
		owner = targetEndpoint.ID.String()
		if owner != "" {
			location = owner + "/" + e.tier
		}
	}

	trigger := Trigger{Type: TriggerResponse, Location: location, Time: at}
	snapshot := snapshotOf(request)
	snapshot.ResponseHeaders = response.Headers
	snapshot.FinishReason, snapshot.Action = responseOutcome(response)
	snapshot.Error = responseFailed(response)
	snapshot.Leases = e.heldBy(snapshot.Session, at)
	snapshot.Locations = e.locationsForOwner(owner)

	for _, p := range e.policies {
		if !hasTrigger(p, TriggerResponse) {
			continue
		}
		for _, in := range p.Decide(ctx, trigger, snapshot) {
			o := owned{Intent: in, policy: p.TypedName().Name, at: at}
			if o.Target != "" && e.isDirect(o.Target) {
				if o.Action != ActionFetch && e.askedAfter(snapshot.Session, o) {
					record(o, "stale")
				} else if e.sendDirect(o, snapshot.Session) && o.Action != ActionFetch {
					e.track(snapshot.Session, o.Target, []owned{o}, at)
				}
				continue
			}
			// Engine tiers cannot take a retain without a request carrying it.
			if !e.valid(&o) || o.Target == "" || o.Action == ActionRetain {
				record(o, "dropped")
				continue
			}
			if e.askedAfter(snapshot.Session, o) {
				record(o, "stale")
				continue
			}
			e.deferIntent(o)
		}
	}
}

func (e *Executor) valid(o *owned) bool {
	if o.Request {
		// Only the CPU tier can drop the KV a request stored.
		return o.Action == ActionInvalidate && e.tier != TierGPU
	}
	if _, known := engineCPUActions[o.Action]; !known || o.Lease == "" || len(o.Lease) > maxLeaseIDLen {
		return false
	}
	// GPU hints name blocks by token range of the request that carries them. The
	// engine cannot find another request's blocks, and has no GPU invalidate.
	if e.tier == TierGPU && o.Action != ActionRetain {
		return false
	}
	if o.Action == ActionRetain {
		if o.TTL <= 0 {
			return false
		}
		o.TTL = min(o.TTL, e.maxTTL)
	}
	return true
}

func (e *Executor) deferIntent(o owned) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if len(e.deferred[o.Target]) >= maxDeferredPerLocation {
		record(o, "dropped")
		return
	}
	e.deferred[o.Target] = append(e.deferred[o.Target], o)
	record(o, "deferred")
}

func (e *Executor) takeDeferred(location string, room int) []owned {
	e.mu.Lock()
	defer e.mu.Unlock()
	q := e.deferred[location]
	n := min(len(q), max(room, 0))
	if n == 0 {
		return nil
	}
	out := append([]owned(nil), q[:n]...)
	if n == len(q) {
		delete(e.deferred, location)
	} else {
		e.deferred[location] = q[n:]
	}
	return out
}

func clampGPUPriority(priority float64) int {
	if priority <= 0 || math.IsNaN(priority) || math.IsInf(priority, 0) {
		return gpuPriority
	}
	p := int(math.Round(priority))
	if p < 1 {
		return 1
	}
	if p > 100 {
		return 100
	}
	return p
}

// envelope encodes intents for the tier. Deferred actions come after
// the request's own, and each names its own lease.
func envelope(intents []owned, tier string) map[string]any {
	actions := make([]any, 0, len(intents))
	for i, o := range intents {
		if tier != TierCPU && o.Action == ActionRetain {
			actions = append(actions, map[string]any{
				"action_id": fmt.Sprintf("g%d", i), "action_type": "vllm.set_priority", "action_version": actionVersion,
				"payload": map[string]any{
					"apply_at": "completion", "location": "GPU", "priority": clampGPUPriority(o.Priority),
					"blocks":   map[string]any{"type": "token_range", "start": 0, "end": nil},
					"ttl_unit": "ms", "ttl_value": max(o.TTL.Milliseconds(), 1),
				},
			})
		}
		if tier == TierGPU {
			continue
		}
		payload := map[string]any{"lease_id": o.Lease}
		if o.Request {
			payload = map[string]any{"scope": "request"}
		}
		if o.Action == ActionRetain {
			payload["ttl_s"] = o.TTL.Seconds()
			if o.Priority > 0 {
				payload["priority"] = o.Priority
			}
		}
		actions = append(actions, map[string]any{
			"action_id": fmt.Sprintf("a%d", i), "action_type": engineCPUActions[o.Action],
			"action_version": actionVersion, "payload": payload,
		})
	}
	return map[string]any{"protocol_version": protocolVersion, "message_id": uuid.NewString(), "actions": actions}
}

func record(o owned, outcome string) {
	intentsTotal.WithLabelValues(o.policy, string(o.Action), outcome).Inc()
}

func hasTrigger(p KVPlacementPolicy, t TriggerType) bool {
	for _, x := range p.Triggers() {
		if x == t {
			return true
		}
	}
	return false
}

func mutablePayload(request *scheduling.InferenceRequest) (fwkrequest.PayloadMap, bool) {
	if request.Body == nil || request.Body.Payload == nil {
		return nil, false
	}
	payload, ok := request.Body.Payload.(fwkrequest.PayloadMap)
	return payload, ok && payload != nil
}

func targetEndpoint(result *scheduling.SchedulingResult) scheduling.Endpoint {
	if result == nil {
		return nil
	}
	profile := result.ProfileResults[result.PrimaryProfileName]
	if profile == nil || len(profile.TargetEndpoints) == 0 {
		return nil
	}
	return profile.TargetEndpoints[0]
}

func targetLocation(result *scheduling.SchedulingResult, tier string) string {
	if ep := targetEndpoint(result); ep != nil {
		if md := ep.GetMetadata(); md != nil {
			return md.ID.String() + "/" + tier
		}
	}
	return ""
}

func snapshotOf(request *scheduling.InferenceRequest) Snapshot {
	s := Snapshot{RequestID: request.RequestID, Headers: request.Headers}
	s.Session, _ = scheduling.ReadRequestAttribute[string](request, agentidentity.AgentIdentityKey)
	s.Thread, _ = scheduling.ReadRequestAttribute[string](request, agentidentity.ThreadIDKey)
	s.ParentThread, _ = scheduling.ReadRequestAttribute[string](request, agentidentity.ParentThreadIDKey)
	s.Role = headerLookup(request.Headers, headerRoleOverride, headerAgentRole)
	if st, ok := sessionstate.ReadSessionState(request); ok {
		s.SessionRequests, s.LastResponseAt = st.CompletedRequests, st.LastResponseAt
	}
	return s
}

func headerLookup(headers map[string]string, keys ...string) string {
	if len(headers) == 0 {
		return ""
	}
	for _, k := range keys {
		if v := strings.TrimSpace(headers[k]); v != "" {
			return v
		}
	}
	for hk, hv := range headers {
		for _, k := range keys {
			if strings.EqualFold(hk, k) {
				if v := strings.TrimSpace(hv); v != "" {
					return v
				}
			}
		}
	}
	return ""
}

func responseOutcome(response *fwkrh.Response) (finishReason, action string) {
	if response == nil {
		return "", ""
	}
	if response.Completion != nil {
		finishReason = strings.ToLower(strings.TrimSpace(response.Completion.FinishReason))
	}
	if raw := headerLookup(response.Headers, headerActionOverride); raw != "" {
		return finishReason, raw
	}
	switch finishReason {
	case "tool_calls", "function_call":
		return finishReason, "tool"
	case "stop":
		return finishReason, "stop"
	default:
		return finishReason, ""
	}
}

func responseFailed(response *fwkrh.Response) bool {
	if response == nil {
		return false
	}
	if response.TerminationCause != "" && response.TerminationCause != fwkrh.TerminationCauseNatural {
		return true
	}
	if response.Headers != nil {
		status := response.Headers[reqcommon.PseudoHeaderStatus]
		if status == "" {
			status = response.Headers[reqcommon.HeaderStatus]
		}
		if status != "" && errcommon.ModelServerStatusCode(status) != "" {
			return true
		}
	}
	return false
}
