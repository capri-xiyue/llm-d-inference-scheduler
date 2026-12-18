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
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

// custom is a policy written outside the package's own, as a user would.
type custom struct {
	kind PolicyKind
	f    func(Trigger, Snapshot) []Intent
}

func (c custom) TypedName() plugin.TypedName { return plugin.TypedName{Type: "custom", Name: "custom"} }
func (c custom) Kind() PolicyKind            { return c.kind }
func (c custom) Triggers() []TriggerType     { return []TriggerType{TriggerRequest} }
func (c custom) Decide(_ context.Context, t Trigger, s Snapshot) []Intent {
	return c.f(t, s)
}

func send(t *testing.T, e *Executor, pod, session, thread string, payload fwkrequest.PayloadMap) []any {
	t.Helper()
	req := &scheduling.InferenceRequest{RequestID: "r", Body: &fwkrequest.InferenceRequestBody{Payload: payload}}
	if session != "" {
		req.PutAttribute(agentidentity.AgentIdentityKey, session)
		req.PutAttribute(agentidentity.ThreadIDKey, thread)
	}
	ep := scheduling.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: pod}}, nil, nil)
	res := &scheduling.SchedulingResult{PrimaryProfileName: "p", ProfileResults: map[string]*scheduling.ProfileRunResult{"p": {TargetEndpoints: []scheduling.Endpoint{ep}}}}
	require.NoError(t, e.PreRequest(context.Background(), req, res))
	hints, ok := payload[fieldKVHints].(map[string]any)
	if !ok {
		return nil
	}
	require.True(t, req.Body.Mutated)
	require.Equal(t, "0.1", hints["protocol_version"])
	return hints["actions"].([]any)
}

func TestSessionRetention(t *testing.T) {
	e, err := NewExecutor("x", ExecutorConfig{}, []KVPlacementPolicy{&SessionRetention{ttl: 30 * time.Minute}})
	require.NoError(t, err)
	require.Equal(t, []any{map[string]any{"action_id": "a0", "action_type": "cpu.retain", "action_version": "1.0",
		"payload": map[string]any{"lease_id": "s1", "ttl_s": 1800.0}}}, send(t, e, "a", "s1", "s1", fwkrequest.PayloadMap{"model": "m"}))
	sub := send(t, e, "a", "s1", "agent2", fwkrequest.PayloadMap{})
	require.Equal(t, "s1/agent2", sub[0].(map[string]any)["payload"].(map[string]any)["lease_id"])
	require.Nil(t, send(t, e, "a", "", "", fwkrequest.PayloadMap{}), "a one-shot gets no lease")
	p := fwkrequest.PayloadMap{fieldKVHints: "from client"}
	send(t, e, "a", "", "", p)
	require.NotContains(t, p, fieldKVHints, "client hints are removed")
}

func TestDeferredAndLimits(t *testing.T) {
	var out []Intent
	e, err := NewExecutor("x", ExecutorConfig{MaxActionsPerRequest: 2}, []KVPlacementPolicy{custom{KindRetention, func(Trigger, Snapshot) []Intent { return out }}})
	require.NoError(t, err)
	out = []Intent{{Action: ActionDemote, Lease: "l", Target: "ns/b/cpu"}, {Action: ActionRetain, Lease: "l", Target: "ns/b/cpu", TTL: time.Minute},
		{Action: ActionRetain, Lease: "", TTL: time.Minute}, {Action: "fly", Lease: "l"}, {Action: ActionRetain, Lease: "l", TTL: 5 * time.Hour}}
	got := send(t, e, "a", "", "", fwkrequest.PayloadMap{})
	require.Len(t, got, 1, "invalid and remote retains are dropped")
	require.Equal(t, 3600.0, got[0].(map[string]any)["payload"].(map[string]any)["ttl_s"], "ttl is capped")
	out = nil
	got = send(t, e, "b", "", "", fwkrequest.PayloadMap{})
	require.Len(t, got, 1, "the demote rides on the next request to b")
	require.Equal(t, "cpu.release", got[0].(map[string]any)["action_type"])
	require.Nil(t, send(t, e, "b", "", "", fwkrequest.PayloadMap{}), "sent once")
	out = []Intent{{Action: ActionInvalidate, Lease: "1"}, {Action: ActionInvalidate, Lease: "2"}, {Action: ActionInvalidate, Lease: "3"}}
	require.Len(t, send(t, e, "a", "", "", fwkrequest.PayloadMap{}), 2)
}

func TestOnePolicyPerKind(t *testing.T) {
	a := custom{kind: KindRetention}
	_, err := NewExecutor("x", ExecutorConfig{}, []KVPlacementPolicy{a, a})
	require.ErrorContains(t, err, "both retention")
	_, err = NewExecutor("x", ExecutorConfig{}, []KVPlacementPolicy{a, custom{kind: KindPlacement}})
	require.NoError(t, err)
}

func TestLifecycle(t *testing.T) {
	p := &SessionLifecycle{SessionRetention{ttl: 10 * time.Minute}}
	e, err := NewExecutor("x", ExecutorConfig{}, []KVPlacementPolicy{p})
	require.NoError(t, err)
	post := func(body string) int {
		w := httptest.NewRecorder()
		e.handleLifecycle(w, httptest.NewRequest(http.MethodPost, LifecyclePath, strings.NewReader(body)))
		return w.Code
	}
	typ := func(a any) string { return a.(map[string]any)["action_type"].(string) }
	before := time.Now().Add(-time.Minute).Format(time.RFC3339)

	send(t, e, "a", "s1", "s1", fwkrequest.PayloadMap{})
	send(t, e, "a", "s1", "agent2", fwkrequest.PayloadMap{})
	require.Equal(t, http.StatusAccepted, post(`{"session":"s1","event":"suspended"}`))
	got := send(t, e, "b", "", "", fwkrequest.PayloadMap{})
	require.Nil(t, got, "only the engine that holds the KV is told")
	got = send(t, e, "a", "", "", fwkrequest.PayloadMap{})
	require.Len(t, got, 2, "the main thread and the sub-agent")
	require.Equal(t, "cpu.release", typ(got[0]))
	require.Empty(t, e.leases)

	// The session returns before the demote is delivered.
	send(t, e, "a", "s1", "s1", fwkrequest.PayloadMap{})
	post(`{"session":"s1","event":"suspended"}`)
	got = send(t, e, "a", "s1", "s1", fwkrequest.PayloadMap{})
	require.Len(t, got, 1)
	require.Equal(t, "cpu.retain", typ(got[0]))
	require.Nil(t, send(t, e, "a", "", "", fwkrequest.PayloadMap{}))

	// An event from before the latest request arrives late.
	post(`{"session":"s1","event":"suspended","time":"` + before + `"}`)
	require.Nil(t, send(t, e, "a", "", "", fwkrequest.PayloadMap{}))

	post(`{"session":"s1","event":"resumed"}`)
	require.Nil(t, send(t, e, "a", "", "", fwkrequest.PayloadMap{}))
	post(`{"session":"s1","event":"ended"}`)
	require.Equal(t, "cpu.release", typ(send(t, e, "a", "", "", fwkrequest.PayloadMap{})[0]), "the KV may be shared, so it is not invalidated")

	// The session moved: each engine is told to give up its own lease.
	send(t, e, "a", "s2", "s2", fwkrequest.PayloadMap{})
	send(t, e, "b", "s2", "s2", fwkrequest.PayloadMap{})
	post(`{"session":"s2","event":"ended"}`)
	for _, pod := range []string{"a", "b"} {
		require.Equal(t, "cpu.release", typ(send(t, e, pod, "", "", fwkrequest.PayloadMap{})[0]), pod)
	}
	require.Empty(t, e.leases)

	require.Equal(t, http.StatusBadRequest, post(`{"session":"s1","event":"napping"}`))
	require.Equal(t, http.StatusBadRequest, post(`{"event":"ended"}`))
	require.Equal(t, http.StatusBadRequest, post(`nonsense`))
}

func TestGPUTier(t *testing.T) {
	out := []Intent{{Action: ActionRetain, Lease: "s1", TTL: 10 * time.Minute}, {Action: ActionDemote, Lease: "s1"}, {Action: ActionInvalidate, Lease: "s1"}}
	e, err := NewExecutor("x", ExecutorConfig{Tier: TierGPU}, []KVPlacementPolicy{custom{KindRetention, func(Trigger, Snapshot) []Intent { return out }}})
	require.NoError(t, err)
	require.Equal(t, []any{map[string]any{"action_id": "g0", "action_type": "vllm.set_priority", "action_version": "1.0",
		"payload": map[string]any{"apply_at": "completion", "location": "GPU", "priority": 50, "ttl_unit": "ms", "ttl_value": int64(600000),
			"blocks": map[string]any{"type": "token_range", "start": 0, "end": nil}}}},
		send(t, e, "a", "s1", "s1", fwkrequest.PayloadMap{}), "demote and invalidate have no GPU hint that can name the blocks")
	_, err = NewExecutor("x", ExecutorConfig{Tier: "disk"}, nil)
	require.Error(t, err)
}

func TestAllTiers(t *testing.T) {
	e, err := NewExecutor("x", ExecutorConfig{Tier: TierAll}, []KVPlacementPolicy{&SessionRetention{ttl: 10 * time.Minute}})
	require.NoError(t, err)
	var kinds []any
	for _, a := range send(t, e, "a", "s1", "s1", fwkrequest.PayloadMap{}) {
		kinds = append(kinds, a.(map[string]any)["action_type"])
	}
	require.Equal(t, []any{"vllm.set_priority", "cpu.retain"}, kinds)
	require.Nil(t, send(t, e, "a", "", "", fwkrequest.PayloadMap{}), "a one-shot gets no hint")
}

func TestInvalidateWithoutSession(t *testing.T) {
	p := &SessionRetention{ttl: 10 * time.Minute, invalidateWithoutSession: true}
	for _, tier := range []string{TierCPU, TierAll} {
		e, err := NewExecutor("x", ExecutorConfig{Tier: tier}, []KVPlacementPolicy{p})
		require.NoError(t, err)
		require.Equal(t, []any{map[string]any{"action_id": "a0", "action_type": "cpu.invalidate", "action_version": "1.0",
			"payload": map[string]any{"scope": "request"}}}, send(t, e, "a", "", "", fwkrequest.PayloadMap{}), tier)
		got := send(t, e, "a", "s1", "s1", fwkrequest.PayloadMap{})
		last := got[len(got)-1].(map[string]any)
		require.Equal(t, "cpu.retain", last["action_type"], "a session still gets its lease")
		require.Equal(t, "s1", last["payload"].(map[string]any)["lease_id"])
	}
	e, err := NewExecutor("x", ExecutorConfig{Tier: TierGPU}, []KVPlacementPolicy{p})
	require.NoError(t, err)
	require.Nil(t, send(t, e, "a", "", "", fwkrequest.PayloadMap{}), "the GPU tier has no invalidate")
	// An intent for another engine cannot ride on a later request.
	other := custom{kind: KindRetention, f: func(Trigger, Snapshot) []Intent {
		return []Intent{{Action: ActionInvalidate, Request: true, Target: "ns/b/cpu"}}
	}}
	e, err = NewExecutor("x", ExecutorConfig{}, []KVPlacementPolicy{other})
	require.NoError(t, err)
	require.Nil(t, send(t, e, "a", "", "", fwkrequest.PayloadMap{}))
	require.Empty(t, e.deferred, "it was dropped, not deferred")
}
