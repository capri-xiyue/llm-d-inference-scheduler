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

// Package kvplacement is a prototype of the KV placement policy framework.
// A policy decides what should happen to KV and returns intents. The executor
// turns intents into actions on a KV location. A policy never calls an engine.
package kvplacement

import (
	"context"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// PolicyKind is the responsibility of a policy. An executor runs at most one
// policy of each kind.
type PolicyKind string

const (
	// KindRetention policies keep, demote or invalidate KV.
	KindRetention PolicyKind = "retention"
	// KindPlacement policies copy KV to another location.
	KindPlacement PolicyKind = "placement"
)

// Action is the outcome an intent asks for.
type Action string

const (
	// ActionRetain protects KV from eviction for a bounded time.
	ActionRetain Action = "retain"
	// ActionDemote removes the protection and leaves the KV to normal eviction.
	ActionDemote Action = "demote"
	// ActionInvalidate removes the KV from the location.
	ActionInvalidate Action = "invalidate"
	// ActionFetch asks a location to bring KV close to its engine before the
	// next request needs it. Only a direct tier can take it.
	ActionFetch Action = "fetch"
)

// TriggerType says why a policy runs.
type TriggerType string

const (
	// TriggerRequest fires once per request, after scheduling picked an endpoint.
	TriggerRequest TriggerType = "request"
	// TriggerLifecycle fires when an agent runtime reports a session event.
	// No request is in flight for it.
	TriggerLifecycle TriggerType = "lifecycle"
)

// LifecycleEvent is what happened to a session.
type LifecycleEvent string

const (
	// EventSuspended means the session will not send a request for a while.
	EventSuspended LifecycleEvent = "suspended"
	// EventResumed means the session is about to send requests again.
	EventResumed LifecycleEvent = "resumed"
	// EventEnded means the session will never send another request.
	EventEnded LifecycleEvent = "ended"
)

// Trigger is one occasion for a policy to decide.
type Trigger struct {
	Type     TriggerType
	Location string         // the CPU tier of the endpoint that serves the request; empty for lifecycle
	Event    LifecycleEvent // set for lifecycle
	Time     time.Time      // when the request or event happened
}

// HeldLease is a lease the executor asked for and that has not run out.
type HeldLease struct {
	Lease    string
	Location string
	Expires  time.Time
	// Direct says the location takes hints with no request to carry them.
	Direct bool
}

// Snapshot is what a policy may read. Fields are zero when no producer
// supplies them.
type Snapshot struct {
	Session         string // empty when the request carries no session identity
	Thread          string // main conversation or one sub-agent
	ParentThread    string
	RequestID       string
	Headers         map[string]string
	SessionRequests int64       // requests of the session completed before this one
	LastResponseAt  time.Time   // end of the session's previous response
	Leases          []HeldLease // leases of the session, in every location
}

// Intent names an outcome at a location. It says nothing about how to get there.
type Intent struct {
	Action Action
	// Lease identifies the KV. Retain covers the KV the current request uses.
	// Demote and invalidate act on the KV an earlier retain named the same way.
	Lease string
	// Target is the location. Empty means the trigger's location.
	Target string
	// TTL bounds a retain.
	TTL time.Duration
	// Request makes an invalidate act on the KV that the request carrying it
	// stores. The engine drops that KV when the request finishes. Lease is not
	// used.
	Request bool
}

// KVPlacementPolicy decides what should happen to KV. Implement it, register
// the plugin, and name it in the executor's policies to run a new algorithm.
type KVPlacementPolicy interface {
	plugin.Plugin
	Kind() PolicyKind
	Triggers() []TriggerType
	// Decide runs on the request path and must not block.
	Decide(ctx context.Context, trigger Trigger, snapshot Snapshot) []Intent
}
