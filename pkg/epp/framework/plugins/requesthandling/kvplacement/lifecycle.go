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
	"net"
	"net/http"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// LifecyclePath accepts session events as JSON over POST.
const LifecyclePath = "/v1/kv/lifecycle"

const leaseGCInterval = time.Minute

type lifecycleMessage struct {
	Session string         `json:"session"`
	Event   LifecycleEvent `json:"event"`
	Time    time.Time      `json:"time"` // when it happened; defaults to arrival
}

func (e *Executor) serveLifecycle(ctx context.Context, address string) error {
	listener, err := net.Listen("tcp", address)
	if err != nil {
		return fmt.Errorf("%s: lifecycle listener: %w", ExecutorType, err)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST "+LifecyclePath, e.handleLifecycle)
	server := &http.Server{Handler: mux, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 10 * time.Second}
	go func() {
		if err := server.Serve(listener); !errors.Is(err, http.ErrServerClosed) {
			log.FromContext(ctx).Error(err, "lifecycle server stopped")
		}
	}()
	go func() {
		<-ctx.Done()
		_ = server.Close()
	}()
	return nil
}

func (e *Executor) handleLifecycle(w http.ResponseWriter, r *http.Request) {
	m := lifecycleMessage{}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16)).Decode(&m); err != nil {
		http.Error(w, "invalid event: "+err.Error(), http.StatusBadRequest)
		return
	}
	switch m.Event {
	case EventSuspended, EventResumed, EventEnded:
	default:
		http.Error(w, "unknown event", http.StatusBadRequest)
		return
	}
	if m.Session == "" {
		http.Error(w, "session is required", http.StatusBadRequest)
		return
	}
	if now := time.Now(); m.Time.IsZero() || m.Time.After(now) {
		m.Time = now
	}
	e.Lifecycle(r.Context(), m.Session, m.Event, m.Time)
	w.WriteHeader(http.StatusAccepted)
}

// Lifecycle runs the policies for one session event. An intent for a direct
// location is sent at once. Any other waits for the next request to the engine
// that holds the KV.
func (e *Executor) Lifecycle(ctx context.Context, session string, event LifecycleEvent, at time.Time) {
	trigger := Trigger{Type: TriggerLifecycle, Event: event, Time: at}
	snapshot := Snapshot{Session: session, Leases: e.heldBy(session, time.Now())}
	for _, l := range snapshot.Leases {
		if loc, ok := e.location(l.Location); ok {
			snapshot.Locations = append(snapshot.Locations, loc)
		}
	}
	for _, p := range e.policies {
		if !hasTrigger(p, trigger.Type) {
			continue
		}
		for _, in := range p.Decide(ctx, trigger, snapshot) {
			o := owned{Intent: in, policy: p.TypedName().Name, at: at}
			if o.Target != "" && e.isDirect(o.Target) {
				if o.Action != ActionFetch && e.askedAfter(session, o) {
					record(o, "stale")
				} else if e.sendDirect(o, session) && o.Action != ActionFetch {
					e.track(session, o.Target, []owned{o}, time.Now())
				}
				continue
			}
			// A retain needs a request of its own, so an event cannot grant one.
			if !e.valid(&o) || o.Target == "" || o.Action == ActionRetain {
				record(o, "dropped")
				continue
			}
			if e.askedAfter(session, o) {
				record(o, "stale") // the session has sent a request since the event
				continue
			}
			e.deferIntent(o)
		}
	}
}

func (e *Executor) askedAfter(session string, o owned) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	h, ok := e.leases[session][leaseKey{o.Lease, o.Target}]
	return ok && h.asked.After(o.at)
}

func (e *Executor) heldBy(session string, now time.Time) []HeldLease {
	if session == "" {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	var out []HeldLease
	for k, h := range e.leases[session] {
		if h.expires.After(now) {
			out = append(out, HeldLease{Lease: k.lease, Location: k.location, Expires: h.expires})
		}
	}
	return out
}

// supersede drops waiting intents for a lease that this request retains again.
// Without it, a session that comes back early would lose its new lease.
func (e *Executor) supersede(location string, now []owned) {
	retained := map[string]bool{}
	for _, o := range now {
		if o.Action == ActionRetain {
			retained[o.Lease] = true
		}
	}
	if len(retained) == 0 {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	kept := e.deferred[location][:0]
	for _, o := range e.deferred[location] {
		if retained[o.Lease] {
			record(o, "superseded")
			continue
		}
		kept = append(kept, o)
	}
	if len(kept) == 0 {
		delete(e.deferred, location)
		return
	}
	e.deferred[location] = kept
}

// track remembers which leases exist. Expiry is approximate: the engine starts
// the TTL when the request finishes, and the router counts from its start.
func (e *Executor) track(session, location string, attached []owned, now time.Time) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, o := range attached {
		k := leaseKey{o.Lease, location}
		if o.Action == ActionRetain {
			if session == "" {
				continue
			}
			if e.leases[session] == nil {
				e.leases[session] = map[leaseKey]held{}
			}
			e.leases[session][k] = held{expires: now.Add(o.TTL), asked: now}
			continue
		}
		for s, ls := range e.leases {
			if _, ok := ls[k]; ok {
				delete(ls, k)
				if len(ls) == 0 {
					delete(e.leases, s)
				}
			}
		}
	}
	if now.Sub(e.lastGC) < leaseGCInterval {
		return
	}
	e.lastGC = now
	for s, ls := range e.leases {
		for k, h := range ls {
			if h.expires.Before(now) {
				delete(ls, k)
			}
		}
		if len(ls) == 0 {
			delete(e.leases, s)
		}
	}
}

// SessionLifecycleType is the registered type of the lifecycle policy.
const SessionLifecycleType = "session-lifecycle-policy"

var _ KVPlacementPolicy = &SessionLifecycle{}

// SessionLifecycle retains session KV like SessionRetention. It also gives the
// protection up when the session is suspended or ends. The KV then leaves by
// normal eviction, because other sessions may share its prefix.
type SessionLifecycle struct{ SessionRetention }

// SessionLifecycleFactory constructs the policy.
func SessionLifecycleFactory(name string, raw *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	base, err := SessionRetentionFactory(name, raw, handle)
	if err != nil {
		return nil, err
	}
	p := &SessionLifecycle{*base.(*SessionRetention)}
	p.name.Type = SessionLifecycleType
	return p, nil
}

func (p *SessionLifecycle) Triggers() []TriggerType {
	return []TriggerType{TriggerRequest, TriggerLifecycle}
}

// Decide returns a demote for every lease when the session is suspended or
// ends. When it resumes, it asks each direct location to fetch the KV. An
// engine tier needs nothing on resume: the next request takes a lease again.
func (p *SessionLifecycle) Decide(ctx context.Context, t Trigger, s Snapshot) []Intent {
	if t.Type == TriggerRequest {
		return p.SessionRetention.Decide(ctx, t, s)
	}
	out := make([]Intent, 0, len(s.Leases))
	for _, l := range s.Leases {
		switch {
		case t.Event == EventSuspended || t.Event == EventEnded:
			out = append(out, Intent{Action: ActionDemote, Lease: l.Lease, Target: l.Location})
		case t.Event == EventResumed:
			if loc, ok := s.Location(l.Location); ok && loc.Direct() {
				out = append(out, Intent{Action: ActionFetch, Lease: l.Lease, Target: l.Location})
			}
		}
	}
	return out
}
