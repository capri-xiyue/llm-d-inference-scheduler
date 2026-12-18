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
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

// fakeTier is a node-level KV tier that takes hints over HTTP.
func fakeTier(t *testing.T) (DirectTier, string, chan map[string]any) {
	t.Helper()
	got := make(chan map[string]any, 16)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		m := map[string]any{}
		if json.Unmarshal(body, &m) != nil || r.URL.Path != "/hints" {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		got <- m
	}))
	t.Cleanup(srv.Close)
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)
	p, err := strconv.Atoi(port)
	require.NoError(t, err)
	return DirectTier{Name: "node", Port: p, Host: hostNode, Path: "/hints"}, host, got
}

func sendTo(t *testing.T, e *Executor, producer *LocationProducer, pod, nodeAddr, session string) []any {
	t.Helper()
	payload := fwkrequest.PayloadMap{}
	req := &scheduling.InferenceRequest{RequestID: "r", Body: &fwkrequest.InferenceRequestBody{Payload: payload}}
	if session != "" {
		req.PutAttribute(agentidentity.AgentIdentityKey, session)
		req.PutAttribute(agentidentity.ThreadIDKey, session)
	}
	md := &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: pod}, Address: "192.0.2.1", NodeAddress: nodeAddr}
	ep := scheduling.NewEndpoint(md, nil, nil)
	if producer != nil {
		ep.Put(KVLocationsKey.WithNonEmptyProducerName(LocationProducerType), producer.LocationsOf(md))
	}
	res := &scheduling.SchedulingResult{PrimaryProfileName: "p", ProfileResults: map[string]*scheduling.ProfileRunResult{"p": {TargetEndpoints: []scheduling.Endpoint{ep}}}}
	require.NoError(t, e.PreRequest(context.Background(), req, res))
	hints, ok := payload[fieldKVHints].(map[string]any)
	if !ok {
		return nil
	}
	return hints["actions"].([]any)
}

func next(t *testing.T, got chan map[string]any) (map[string]any, map[string]any) {
	t.Helper()
	select {
	case m := <-got:
		a := m["actions"].([]any)[0].(map[string]any)
		return m, a
	case <-time.After(5 * time.Second):
		t.Fatal("the tier got no hint")
		return nil, nil
	}
}

func TestDirectLocation(t *testing.T) {
	tier, nodeAddr, got := fakeTier(t)
	producer, err := NewLocationProducer("", nil, []DirectTier{tier})
	require.NoError(t, err)
	policy := &SessionLifecycle{SessionRetention{ttl: 10 * time.Minute, tiers: []string{"node"}}}
	e, err := NewExecutor("x", ExecutorConfig{}, []KVPlacementPolicy{policy})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e.StartDirect(ctx)

	// A request leases the KV on the engine in band and on the node location directly.
	actions := sendTo(t, e, producer, "a", nodeAddr, "s1")
	require.Len(t, actions, 1)
	require.Equal(t, "cpu.retain", actions[0].(map[string]any)["action_type"])
	m, a := next(t, got)
	require.Equal(t, "node.retain", a["action_type"])
	require.Equal(t, map[string]any{"lease_id": "s1", "ttl_s": 600.0}, a["payload"])
	require.Equal(t, "ns/a", m["endpoint"])
	require.Equal(t, "s1", m["session_id"])
	require.Len(t, e.heldBy("s1", time.Now()), 2)

	// A resume asks the node location to fetch, with no request in flight.
	e.Lifecycle(ctx, "s1", EventResumed, time.Now())
	_, a = next(t, got)
	require.Equal(t, "node.prefetch", a["action_type"])
	require.Equal(t, map[string]any{"lease_id": "s1"}, a["payload"])
	require.Len(t, e.heldBy("s1", time.Now()), 2, "a fetch keeps the lease")

	// A suspend releases on the node location at once. The engine release waits for a request.
	e.Lifecycle(ctx, "s1", EventSuspended, time.Now())
	_, a = next(t, got)
	require.Equal(t, "node.release", a["action_type"])
	require.Len(t, e.deferred["ns/a/cpu"], 1)
	held := e.heldBy("s1", time.Now())
	require.Len(t, held, 1)
	require.Equal(t, "ns/a/cpu", held[0].Location)
	select {
	case m := <-got:
		t.Fatalf("unexpected hint %v", m)
	case <-time.After(100 * time.Millisecond):
	}
}

func TestDirectLocationDrops(t *testing.T) {
	tier, nodeAddr, got := fakeTier(t)
	producer, err := NewLocationProducer("", nil, []DirectTier{tier})
	require.NoError(t, err)
	var seen Locations
	p := custom{kind: KindPlacement, f: func(_ Trigger, s Snapshot) []Intent {
		seen = s.Locations
		return []Intent{
			{Action: ActionFetch, Lease: "s1"},                                         // an engine tier has no fetch
			{Action: ActionRetain, Lease: "s1", TTL: time.Minute, Target: "ns/b/node"}, // not a known location
			{Action: ActionInvalidate, Request: true, Target: "ns/a/node"},             // needs a request
		}
	}}
	e, err := NewExecutor("x", ExecutorConfig{}, []KVPlacementPolicy{p})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e.StartDirect(ctx)
	require.Nil(t, sendTo(t, e, producer, "a", nodeAddr, "s1"))
	require.Empty(t, e.heldBy("s1", time.Now()))
	require.Len(t, seen, 3, "the policy sees gpu, cpu and node")
	select {
	case m := <-got:
		t.Fatalf("unexpected hint %v", m)
	case <-time.After(100 * time.Millisecond):
	}
	// Without a producer an endpoint has the two engine tiers.
	sendTo(t, e, nil, "c", "", "s2")
	require.Equal(t, engineLocations("ns/c", []string{TierGPU, TierCPU}), seen)
}

func TestLocationProducer(t *testing.T) {
	for _, bad := range [][]DirectTier{
		{{Name: "", Port: 1}}, {{Name: "cpu", Port: 1}}, {{Name: "a/b", Port: 1}}, {{Name: "node"}},
		{{Name: "node", Port: 1, Host: "rack"}}, {{Name: "node", Port: 1}, {Name: "node", Port: 2}},
	} {
		_, err := NewLocationProducer("", nil, bad)
		require.Error(t, err, "%v", bad)
	}
	_, err := NewLocationProducer("", []string{"disk"}, nil)
	require.Error(t, err)
	p, err := NewLocationProducer("", nil, []DirectTier{{Name: "side", Port: 9400}, {Name: "node", Port: 9500, Host: hostNode, Path: "/h"}})
	require.NoError(t, err)
	md := &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: "a"}, Address: "10.0.0.1", NodeAddress: "10.1.0.1"}
	require.Equal(t, Locations{
		{ID: "ns/a/gpu", Kind: LocationEngine, Tier: "gpu", Owner: "ns/a", Readers: []string{"ns/a"}},
		{ID: "ns/a/cpu", Kind: LocationEngine, Tier: "cpu", Owner: "ns/a", Readers: []string{"ns/a"}},
		{ID: "ns/a/side", Kind: LocationPod, Tier: "side", Owner: "ns/a", Readers: []string{"ns/a"}, HintURL: "http://10.0.0.1:9400/v1/kv_hints"},
		{ID: "ns/a/node", Kind: LocationNode, Tier: "node", Owner: "ns/a", Readers: []string{"ns/a"}, HintURL: "http://10.1.0.1:9500/h"},
	}, p.LocationsOf(md))
	md.NodeAddress = ""
	require.Len(t, p.LocationsOf(md), 3, "a tier with no address yet is left out")
	clone := p.LocationsOf(md).Clone().(Locations)
	clone[0].Readers[0] = "x"
	require.Equal(t, "ns/a", p.LocationsOf(md)[0].Readers[0])
}
