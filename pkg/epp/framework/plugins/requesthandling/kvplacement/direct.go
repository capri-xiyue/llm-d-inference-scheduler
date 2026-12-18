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
	"net/http"
	"time"

	"github.com/google/uuid"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

const (
	directQueueSize = 4096
	directWorkers   = 4
	directTimeout   = 2 * time.Second
)

// directVerbs maps intents to the verbs of a direct location.
var directVerbs = map[Action]string{
	ActionRetain:     "retain",
	ActionDemote:     "release",
	ActionInvalidate: "invalidate",
	ActionFetch:      "prefetch",
}

type directMsg struct {
	o    owned
	url  string
	body []byte
}

// StartDirect starts the senders for direct locations. They stop with ctx.
func (e *Executor) StartDirect(ctx context.Context) {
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

// locationsOf reads the locations of an endpoint from the data layer and
// remembers them, so a later session event can reach them. Without a location
// producer, an endpoint has the two engine tiers.
func (e *Executor) locationsOf(endpoint scheduling.Endpoint) Locations {
	md := endpoint.GetMetadata()
	if md == nil {
		return nil
	}
	var ls Locations
	if v, ok := endpoint.Get(KVLocationsKey.WithNonEmptyProducerName(LocationProducerType)); ok {
		ls, _ = v.(Locations)
	}
	if len(ls) == 0 {
		ls = engineLocations(md.ID.String(), []string{TierGPU, TierCPU})
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, l := range ls {
		e.locs[l.ID] = l
	}
	return ls
}

func (e *Executor) location(id string) (Location, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	l, ok := e.locs[id]
	return l, ok
}

func (e *Executor) locationsForOwner(owner string) Locations {
	if owner == "" {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	var out Locations
	for _, l := range e.locs {
		if l.Owner == owner {
			out = append(out, l)
		}
	}
	return out
}

func (e *Executor) isDirect(id string) bool {
	l, ok := e.location(id)
	return ok && l.Direct()
}

// sendDirect queues one intent for a direct location. It never blocks. It
// reports whether the intent was queued.
func (e *Executor) sendDirect(o owned, session string) bool {
	loc, ok := e.location(o.Target)
	verb, known := directVerbs[o.Action]
	if !ok || !known || o.Request || o.Lease == "" || len(o.Lease) > maxLeaseIDLen || (o.Action == ActionRetain && o.TTL <= 0) {
		record(o, "dropped")
		return false
	}
	payload := map[string]any{"lease_id": o.Lease}
	if o.Action == ActionRetain {
		payload["ttl_s"] = min(o.TTL, e.maxTTL).Seconds()
		if o.Priority > 0 {
			payload["priority"] = o.Priority
		}
	}
	message := map[string]any{
		"protocol_version": protocolVersion, "message_id": uuid.NewString(), "endpoint": loc.Owner,
		"actions": []any{map[string]any{
			"action_id": "a0", "action_type": loc.Tier + "." + verb, "action_version": actionVersion, "payload": payload,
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
	select {
	case e.directQ <- directMsg{o: o, url: loc.HintURL, body: body}:
		return true
	default:
		record(o, "dropped") // the location is slower than the hints arrive
		return false
	}
}
