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
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// DirectTier is a KV tier that takes hints on its own endpoint. No request has
// to carry them, so a hint can go out the moment a policy decides. An example
// is a cache daemon on the node, or a sidecar of the engine.
type DirectTier struct {
	// Name is the tier, the last part of a location, for example "node". It is
	// also the prefix of the action types, for example "node.retain".
	Name string `json:"name"`
	// Port is where the tier listens.
	Port int `json:"port"`
	// Host picks the address: "pod" (default) is the engine pod's own address,
	// "node" is the address of the node the pod runs on.
	Host string `json:"host,omitempty"`
	// Path is the HTTP path that takes hints. Default /v1/kv_hints.
	Path string `json:"path,omitempty"`
}

const (
	hostPod           = "pod"
	hostNode          = "node"
	defaultDirectPath = "/v1/kv_hints"
	directQueueSize   = 4096
	directWorkers     = 4
	directTimeout     = 2 * time.Second
)

// directVerbs maps intents to the verbs of a direct tier.
var directVerbs = map[Action]string{
	ActionRetain:     "retain",
	ActionDemote:     "release",
	ActionInvalidate: "invalidate",
	ActionFetch:      "prefetch",
}

type hostAddr struct{ pod, node string }

type directMsg struct {
	o    owned
	url  string
	body []byte
}

// LocationOn returns the location of another tier on the same endpoint.
func LocationOn(location, tier string) string {
	return endpointOf(location) + "/" + tier
}

func tierOf(location string) string {
	return location[strings.LastIndex(location, "/")+1:]
}

func endpointOf(location string) string {
	if i := strings.LastIndex(location, "/"); i >= 0 {
		return location[:i]
	}
	return location
}

func validateDirectTiers(tiers []DirectTier) (map[string]DirectTier, error) {
	out := map[string]DirectTier{}
	for _, t := range tiers {
		switch {
		case t.Name == "" || strings.ContainsAny(t.Name, "/."):
			return nil, fmt.Errorf("%s: direct tier name %q is not valid", ExecutorType, t.Name)
		case t.Name == TierCPU || t.Name == TierGPU || t.Name == TierAll:
			return nil, fmt.Errorf("%s: direct tier name %q is an engine tier", ExecutorType, t.Name)
		case t.Port < 1 || t.Port > 65535:
			return nil, fmt.Errorf("%s: direct tier %q needs a port", ExecutorType, t.Name)
		}
		if _, dup := out[t.Name]; dup {
			return nil, fmt.Errorf("%s: direct tier %q is listed twice", ExecutorType, t.Name)
		}
		switch t.Host {
		case "":
			t.Host = hostPod
		case hostPod, hostNode:
		default:
			return nil, fmt.Errorf("%s: direct tier %q: unknown host %q", ExecutorType, t.Name, t.Host)
		}
		if t.Path == "" {
			t.Path = defaultDirectPath
		}
		out[t.Name] = t
	}
	return out, nil
}

// StartDirect starts the senders for direct tiers. They stop with ctx.
func (e *Executor) StartDirect(ctx context.Context) {
	if len(e.direct) == 0 {
		return
	}
	client := &http.Client{Timeout: directTimeout}
	for range directWorkers {
		go func() {
			for {
				select {
				case <-ctx.Done():
					return
				case m := <-e.directQ:
					e.post(ctx, client, m)
				}
			}
		}()
	}
}

func (e *Executor) post(ctx context.Context, client *http.Client, m directMsg) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.url, bytes.NewReader(m.body))
	if err == nil {
		req.Header.Set("Content-Type", "application/json")
		var resp *http.Response
		if resp, err = client.Do(req); err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode >= 300 {
				err = fmt.Errorf("status %d", resp.StatusCode)
			}
		}
	}
	if err != nil {
		record(m.o, "failed")
		log.FromContext(ctx).V(1).Info("direct KV hint failed", "url", m.url, "error", err.Error())
		return
	}
	record(m.o, "sent")
}

func (e *Executor) isDirect(location string) bool {
	_, ok := e.direct[tierOf(location)]
	return ok
}

func (e *Executor) rememberHost(endpoint string, h hostAddr) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.hosts[endpoint] = h
}

// sendDirect queues one intent for a direct tier. It never blocks. It reports
// whether the intent was queued.
func (e *Executor) sendDirect(o owned, session string) bool {
	tier := e.direct[tierOf(o.Target)]
	verb, known := directVerbs[o.Action]
	if !known || o.Request || o.Lease == "" || len(o.Lease) > maxLeaseIDLen || (o.Action == ActionRetain && o.TTL <= 0) {
		record(o, "dropped")
		return false
	}
	endpoint := endpointOf(o.Target)
	e.mu.Lock()
	h, ok := e.hosts[endpoint]
	e.mu.Unlock()
	host := h.pod
	if tier.Host == hostNode {
		host = h.node
	}
	if !ok || host == "" {
		record(o, "dropped") // no request has gone to this endpoint yet
		return false
	}
	payload := map[string]any{"lease_id": o.Lease}
	if o.Action == ActionRetain {
		payload["ttl_s"] = min(o.TTL, e.maxTTL).Seconds()
	}
	message := map[string]any{
		"protocol_version": protocolVersion, "message_id": uuid.NewString(), "endpoint": endpoint,
		"actions": []any{map[string]any{
			"action_id": "a0", "action_type": tier.Name + "." + verb, "action_version": actionVersion, "payload": payload,
		}},
	}
	if session != "" {
		message["session_id"] = session
	}
	body, err := json.Marshal(message)
	if err != nil {
		record(o, "dropped")
		return false
	}
	m := directMsg{o: o, url: "http://" + net.JoinHostPort(host, strconv.Itoa(tier.Port)) + tier.Path, body: body}
	select {
	case e.directQ <- m:
		return true
	default:
		record(o, "dropped") // the tier is slower than the hints arrive
		return false
	}
}
