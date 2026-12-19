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
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

func makeAgentReq(session, thread, parent, role string) (*scheduling.InferenceRequest, fwkrequest.PayloadMap) {
	payload := fwkrequest.PayloadMap{}
	headers := map[string]string{}
	if role != "" {
		headers[headerRoleOverride] = role
	}
	req := &scheduling.InferenceRequest{
		RequestID: "req-" + session + "-" + thread,
		Headers:   headers,
		Body:      &fwkrequest.InferenceRequestBody{Payload: payload},
	}
	if session != "" {
		req.PutAttribute(agentidentity.AgentIdentityKey, session)
		if thread == "" {
			thread = session
		}
		req.PutAttribute(agentidentity.ThreadIDKey, thread)
		if parent != "" {
			req.PutAttribute(agentidentity.ParentThreadIDKey, parent)
		}
	}
	return req, payload
}

func dispatchAgentTurn(
	t *testing.T,
	e *Executor,
	producer *LocationProducer,
	pod, nodeAddr string,
	req *scheduling.InferenceRequest,
	payload fwkrequest.PayloadMap,
) (*fwkdl.EndpointMetadata, []any) {
	t.Helper()
	md := &fwkdl.EndpointMetadata{
		ID:          types.NamespacedName{Namespace: "ns", Name: pod},
		Address:     "192.0.2.1",
		NodeAddress: nodeAddr,
	}
	ep := scheduling.NewEndpoint(md, nil, nil)
	if producer != nil {
		ep.Put(KVLocationsKey.WithNonEmptyProducerName(LocationProducerType), producer.LocationsOf(md))
	}
	res := &scheduling.SchedulingResult{
		PrimaryProfileName: "p",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"p": {TargetEndpoints: []scheduling.Endpoint{ep}},
		},
	}
	require.NoError(t, e.PreRequest(context.Background(), req, res))
	hints, ok := payload[fieldKVHints].(map[string]any)
	if !ok {
		return md, nil
	}
	return md, hints["actions"].([]any)
}

func completeAgentTurn(
	e *Executor,
	req *scheduling.InferenceRequest,
	md *fwkdl.EndpointMetadata,
	finishReason, actionHeader string,
	at time.Time,
) {
	headers := map[string]string{}
	if actionHeader != "" {
		headers[headerActionOverride] = actionHeader
	}
	resp := &fwkrh.Response{
		RequestID:         req.RequestID,
		EndOfStream:       true,
		Headers:           headers,
		TerminationCause:  fwkrh.TerminationCauseNatural,
		CompleteTimestamp: at,
		Completion:        &fwkrh.Completion{FinishReason: finishReason},
	}
	e.ResponseBody(context.Background(), req, resp, md)
}

func TestCacheScoutLearnerBackoffAndWindow(t *testing.T) {
	l := newCacheScoutLearner(csLearnerConfig{
		window:     6,
		nMin:       2,
		sMax:       4,
		minGap:     50 * time.Millisecond,
		defaultGap: 10 * time.Second,
		useMedian:  true,
	})
	t0 := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)

	// Record 2 fast tool gaps (1s) for role="locator", step=1, action="tool:grep".
	for i := range 2 {
		lease := "fast/" + string(rune('a'+i))
		l.ObserveArrival(lease, "fast", "locator", t0)
		l.ObserveCompletion(lease, "tool:grep", t0.Add(100*time.Millisecond))
		l.ObserveArrival(lease, "fast", "locator", t0.Add(1100*time.Millisecond))
	}
	// Record 2 slow tool gaps (20s) for role="tester", step=1, action="tool:pytest".
	for i := range 2 {
		lease := "slow/" + string(rune('a'+i))
		l.ObserveArrival(lease, "slow", "tester", t0)
		l.ObserveCompletion(lease, "tool:pytest", t0.Add(100*time.Millisecond))
		l.ObserveArrival(lease, "slow", "tester", t0.Add(20100*time.Millisecond))
	}

	// Exact (role, step, action) match on a new locator at step 1.
	l.ObserveArrival("probe/loc", "probe", "locator", t0)
	l.ObserveCompletion("probe/loc", "tool:grep", t0.Add(100*time.Millisecond))
	estLoc, ok := l.Estimate("probe/loc")
	require.True(t, ok)
	require.Equal(t, csLevelType, estLoc.level)
	require.InDelta(t, 1.0, estLoc.rate, 1e-6)

	// Backoff to (role, action) when step=2 has no exact samples yet.
	l.ObserveArrival("probe/loc", "probe", "locator", t0.Add(1100*time.Millisecond))
	l.ObserveCompletion("probe/loc", "tool:grep", t0.Add(1200*time.Millisecond))
	estLoc2, ok := l.Estimate("probe/loc")
	require.True(t, ok)
	require.Equal(t, csLevelRoleAction, estLoc2.level)

	// Backoff to (role) on an unseen tool for tester.
	l.ObserveArrival("probe/test", "probe", "tester", t0)
	l.ObserveCompletion("probe/test", "tool:new", t0.Add(100*time.Millisecond))
	estTest, ok := l.Estimate("probe/test")
	require.True(t, ok)
	require.Equal(t, csLevelRole, estTest.level)
	require.Greater(t, estLoc.rate, estTest.rate)

	// Abort clears inFlight without recording a transition.
	beforeWin := len(l.window)
	l.ObserveArrival("probe/err", "probe", "locator", t0)
	l.ObserveAbort("probe/err")
	require.Equal(t, beforeWin, len(l.window))
	require.Equal(t, 0, l.threads["probe/err"].inFlight)
}

func TestCacheScoutTurnEndDirectPriorityOrdering(t *testing.T) {
	tier, nodeAddr, got := fakeTier(t)
	producer, err := NewLocationProducer("", nil, []DirectTier{tier})
	require.NoError(t, err)

	policy, err := NewCacheScoutRetention("cs", cacheScoutConfig{
		TTL:   &metav1.Duration{Duration: 5 * time.Minute},
		Tiers: []string{"node"},
		NMin:  2,
	})
	require.NoError(t, err)

	now := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)
	e, err := NewExecutor("exec", ExecutorConfig{Tier: TierAll}, []KVPlacementPolicy{policy})
	require.NoError(t, err)
	e.now = func() time.Time { return now }

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e.StartDirect(ctx)

	// Helper to drain one direct-tier hint.
	drainDirect := func() map[string]any {
		_, a := next(t, got)
		return a
	}

	// Warm up learner with 2 fast tool turns (1s), 2 slow tool turns (16s), and
	// 2 root human-wait turns (60s).
	for i := range 2 {
		sFast := "train-fast-" + string(rune('0'+i))
		req, pay := makeAgentReq(sFast, "loc", sFast, "locator")
		md, _ := dispatchAgentTurn(t, e, producer, "a", nodeAddr, req, pay)
		drainDirect()
		now = now.Add(100 * time.Millisecond)
		completeAgentTurn(e, req, md, "tool_calls", "tool:search", now)
		drainDirect()
		now = now.Add(1 * time.Second)
		req2, pay2 := makeAgentReq(sFast, "loc", sFast, "locator")
		dispatchAgentTurn(t, e, producer, "a", nodeAddr, req2, pay2)
		drainDirect()

		sSlow := "train-slow-" + string(rune('0'+i))
		req, pay = makeAgentReq(sSlow, "tst", sSlow, "tester")
		md, _ = dispatchAgentTurn(t, e, producer, "a", nodeAddr, req, pay)
		drainDirect()
		now = now.Add(100 * time.Millisecond)
		completeAgentTurn(e, req, md, "tool_calls", "tool:pytest", now)
		drainDirect()
		now = now.Add(16 * time.Second)
		req2, pay2 = makeAgentReq(sSlow, "tst", sSlow, "tester")
		dispatchAgentTurn(t, e, producer, "a", nodeAddr, req2, pay2)
		drainDirect()

		sUser := "train-user-" + string(rune('0'+i))
		req, pay = makeAgentReq(sUser, sUser, "", "root")
		md, _ = dispatchAgentTurn(t, e, producer, "a", nodeAddr, req, pay)
		drainDirect()
		now = now.Add(100 * time.Millisecond)
		completeAgentTurn(e, req, md, "stop", "", now)
		drainDirect()
		now = now.Add(60 * time.Second)
		req2, pay2 = makeAgentReq(sUser, sUser, "", "root")
		dispatchAgentTurn(t, e, producer, "a", nodeAddr, req2, pay2)
		drainDirect()
	}

	// Probe live OOB turn-end re-ranking on the direct tier for all 3 classes.
	probeTurnEnd := func(session, thread, parent, role, finishReason, actionHdr string) (float64, int) {
		req, pay := makeAgentReq(session, thread, parent, role)
		md, engineActions := dispatchAgentTurn(t, e, producer, "a", nodeAddr, req, pay)
		drainDirect() // turn-start direct retain
		gpuPrio := engineActions[0].(map[string]any)["payload"].(map[string]any)["priority"].(int)

		now = now.Add(100 * time.Millisecond)
		completeAgentTurn(e, req, md, finishReason, actionHdr, now)
		a := drainDirect()
		require.Equal(t, "node.retain", a["action_type"])
		pMap := a["payload"].(map[string]any)
		return pMap["priority"].(float64), gpuPrio
	}

	fastPrio, fastGPUPrio := probeTurnEnd("live1", "loc", "live1", "locator", "tool_calls", "tool:search")
	slowPrio, slowGPUPrio := probeTurnEnd("live2", "tst", "live2", "tester", "tool_calls", "tool:pytest")
	userPrio, userGPUPrio := probeTurnEnd("live3", "live3", "", "root", "stop", "")

	// Strict priority separation on direct OOB tier: fast (1s) > slow (16s) > human wait (60s).
	require.Greater(t, fastPrio, slowPrio, "fast tool must outrank slow tool")
	require.Greater(t, slowPrio, userPrio, "slow tool must outrank human wait")
	require.Greater(t, fastPrio, 70.0)
	require.Less(t, userPrio, 15.0)
	// Turn-start in-band GPU priority also separates roles cleanly (1..100).
	require.Greater(t, fastGPUPrio, slowGPUPrio)
	require.Greater(t, slowGPUPrio, userGPUPrio)
}

func TestCacheScoutSubagentStopDemote(t *testing.T) {
	tier, nodeAddr, got := fakeTier(t)
	producer, err := NewLocationProducer("", nil, []DirectTier{tier})
	require.NoError(t, err)

	policy, err := NewCacheScoutRetention("cs", cacheScoutConfig{
		TTL:   &metav1.Duration{Duration: 5 * time.Minute},
		Tiers: []string{"node"},
	})
	require.NoError(t, err)

	now := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)
	e, err := NewExecutor("exec", ExecutorConfig{Tier: TierCPU}, []KVPlacementPolicy{policy})
	require.NoError(t, err)
	e.now = func() time.Time { return now }

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e.StartDirect(ctx)

	// Parent sends turn 1 (holds leases on engine + node).
	parentReq, parentPay := makeAgentReq("task1", "task1", "", "orchestrator")
	dispatchAgentTurn(t, e, producer, "a", nodeAddr, parentReq, parentPay)
	_, a := next(t, got)
	require.Equal(t, "node.retain", a["action_type"])

	// Subagent sends a turn, then finishes with finish_reason="stop".
	subReq, subPay := makeAgentReq("task1", "worker1", "task1", "locator")
	subMD, _ := dispatchAgentTurn(t, e, producer, "a", nodeAddr, subReq, subPay)
	_, a = next(t, got)
	require.Equal(t, "node.retain", a["action_type"])
	require.Equal(t, "task1/worker1", a["payload"].(map[string]any)["lease_id"])

	now = now.Add(200 * time.Millisecond)
	completeAgentTurn(e, subReq, subMD, "stop", "", now)

	// Direct tier gets immediate OOB node.release ONLY for task1/worker1.
	_, a = next(t, got)
	require.Equal(t, "node.release", a["action_type"])
	require.Equal(t, "task1/worker1", a["payload"].(map[string]any)["lease_id"])

	// Engine CPU tier defers cpu.release for task1/worker1 onto the next request to pod a.
	otherReq, otherPay := makeAgentReq("", "", "", "")
	_, engineActions := dispatchAgentTurn(t, e, producer, "a", nodeAddr, otherReq, otherPay)
	require.Len(t, engineActions, 1)
	require.Equal(t, "cpu.release", engineActions[0].(map[string]any)["action_type"])
	require.Equal(t, "task1/worker1", engineActions[0].(map[string]any)["payload"].(map[string]any)["lease_id"])

	// Parent lease remains intact on both engine and direct tier.
	held := e.heldBy("task1", now)
	require.Len(t, held, 2)
	for _, h := range held {
		require.Equal(t, "task1", h.Lease)
	}
}

func TestCacheScoutParentResumeRetiresChildren(t *testing.T) {
	tier, nodeAddr, got := fakeTier(t)
	producer, err := NewLocationProducer("", nil, []DirectTier{tier})
	require.NoError(t, err)

	falseVal := false
	policy, err := NewCacheScoutRetention("cs", cacheScoutConfig{
		TTL:                  &metav1.Duration{Duration: 5 * time.Minute},
		Tiers:                []string{"node"},
		DemoteOnSubagentStop: &falseVal,
	})
	require.NoError(t, err)

	now := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)
	e, err := NewExecutor("exec", ExecutorConfig{Tier: TierCPU}, []KVPlacementPolicy{policy})
	require.NoError(t, err)
	e.now = func() time.Time { return now }

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e.StartDirect(ctx)

	// Parent turn 1 finishes.
	p1, p1Pay := makeAgentReq("t1", "t1", "", "root")
	pMD, _ := dispatchAgentTurn(t, e, producer, "a", nodeAddr, p1, p1Pay)
	next(t, got)
	now = now.Add(100 * time.Millisecond)
	completeAgentTurn(e, p1, pMD, "tool_calls", "", now)
	next(t, got)

	// Child runs and completes (not immediately demoted because DemoteOnSubagentStop=false).
	c1, c1Pay := makeAgentReq("t1", "c1", "t1", "sub")
	cMD, _ := dispatchAgentTurn(t, e, producer, "a", nodeAddr, c1, c1Pay)
	next(t, got)
	now = now.Add(100 * time.Millisecond)
	completeAgentTurn(e, c1, cMD, "stop", "", now)
	next(t, got)

	// Parent resumes turn 2 -> automatically retires idle completed child c1!
	now = now.Add(500 * time.Millisecond)
	p2, p2Pay := makeAgentReq("t1", "t1", "", "root")
	_, engineActions := dispatchAgentTurn(t, e, producer, "a", nodeAddr, p2, p2Pay)

	// Engine request carries parent retain + child cpu.release.
	require.Len(t, engineActions, 2)
	typesSeen := map[string]string{}
	for _, raw := range engineActions {
		m := raw.(map[string]any)
		typesSeen[m["action_type"].(string)] = m["payload"].(map[string]any)["lease_id"].(string)
	}
	require.Equal(t, "t1", typesSeen["cpu.retain"])
	require.Equal(t, "t1/c1", typesSeen["cpu.release"])

	// Direct tier receives both parent retain and child release OOB.
	directSeen := map[string]string{}
	for range 2 {
		_, a := next(t, got)
		directSeen[a["action_type"].(string)] = a["payload"].(map[string]any)["lease_id"].(string)
	}
	require.Equal(t, "t1", directSeen["node.retain"])
	require.Equal(t, "t1/c1", directSeen["node.release"])
}

func TestCacheScoutLifecycleEvictionOnly(t *testing.T) {
	tier, nodeAddr, got := fakeTier(t)
	producer, err := NewLocationProducer("", nil, []DirectTier{tier})
	require.NoError(t, err)

	policy, err := NewCacheScoutRetention("cs", cacheScoutConfig{
		TTL:           &metav1.Duration{Duration: 5 * time.Minute},
		Tiers:         []string{"node"},
		PriorityScale: priorityScaleRaw,
	})
	require.NoError(t, err)

	e, err := NewExecutor("exec", ExecutorConfig{Tier: TierCPU}, []KVPlacementPolicy{policy})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e.StartDirect(ctx)

	req, pay := makeAgentReq("s1", "s1", "", "root")
	dispatchAgentTurn(t, e, producer, "a", nodeAddr, req, pay)
	_, a := next(t, got)
	require.Equal(t, "node.retain", a["action_type"])
	// Raw rate on cold start = 1 / 10s = 0.1.
	require.InDelta(t, 0.1, a["payload"].(map[string]any)["priority"].(float64), 1e-6)

	// EventResumed must NOT emit prefetch (eviction-only).
	e.Lifecycle(ctx, "s1", EventResumed, time.Now())
	select {
	case m := <-got:
		t.Fatalf("eviction-only policy emitted unexpected hint on resume: %v", m)
	case <-time.After(100 * time.Millisecond):
	}

	// EventEnded demotes on direct tier immediately and defers engine release.
	e.Lifecycle(ctx, "s1", EventEnded, time.Now())
	_, a = next(t, got)
	require.Equal(t, "node.release", a["action_type"])
	require.Len(t, e.deferred["ns/a/cpu"], 1)
}

func TestCacheScoutConfigAndFactory(t *testing.T) {
	p, err := CacheScoutFactory("my-cs", json.NewDecoder(strings.NewReader(`{
		"ttl": "5m",
		"tiers": ["node"],
		"window": 1024,
		"nMin": 4,
		"priorityScale": "normalized",
		"invalidateWithoutSession": true
	}`)), nil)
	require.NoError(t, err)
	cs := p.(*CacheScoutRetention)
	require.Equal(t, CacheScoutType, cs.TypedName().Type)
	require.Equal(t, "my-cs", cs.TypedName().Name)
	require.Equal(t, KindRetention, cs.Kind())
	require.Equal(t, []TriggerType{TriggerRequest, TriggerResponse, TriggerLifecycle}, cs.Triggers())

	// One-shot request gets invalidated when invalidateWithoutSession is true.
	intents := cs.Decide(context.Background(), Trigger{Type: TriggerRequest, Time: time.Now()}, Snapshot{})
	require.Equal(t, []Intent{{Action: ActionInvalidate, Request: true}}, intents)

	// Invalid configs are rejected.
	_, err = CacheScoutFactory("bad", json.NewDecoder(strings.NewReader(`{"priorityScale":"bogus"}`)), nil)
	require.Error(t, err)
	_, err = CacheScoutFactory("bad", json.NewDecoder(strings.NewReader(`{"ttl":"0s"}`)), nil)
	require.Error(t, err)
}

func TestForwardLeaseInKVTransferParams(t *testing.T) {
	policy, err := NewCacheScoutRetention("cs", cacheScoutConfig{
		TTL: &metav1.Duration{Duration: 5 * time.Minute},
	})
	require.NoError(t, err)
	e, err := NewExecutor("exec", ExecutorConfig{
		Tier:                           TierCPU,
		ForwardLeaseInKVTransferParams: true,
	}, []KVPlacementPolicy{policy})
	require.NoError(t, err)

	req, pay := makeAgentReq("s1", "worker1", "s1", "locator")
	dispatchAgentTurn(t, e, nil, "a", "", req, pay)
	kvp, ok := pay[fieldKVTransfer].(map[string]any)
	require.True(t, ok, "kv_transfer_params must carry lease metadata when enabled")
	require.Equal(t, "s1/worker1", kvp["lease_id"])
	require.Equal(t, 300.0, kvp["ttl_s"])
	require.Greater(t, kvp["priority"].(float64), 0.0)
}
