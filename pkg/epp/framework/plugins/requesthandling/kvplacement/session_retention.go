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
	"fmt"
	"slices"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// SessionRetentionType is the registered type of the example policy.
const SessionRetentionType = "session-retention-policy"

var _ KVPlacementPolicy = &SessionRetention{}

// SessionRetention retains the KV of requests that belong to a session. A
// request without a session gets no lease, so its KV is evicted first.
type SessionRetention struct {
	name plugin.TypedName
	ttl  time.Duration
	// invalidateWithoutSession drops the KV of a request that has no session
	// when it finishes, so it does not take cache space from sessions.
	invalidateWithoutSession bool
	// tiers are tiers of direct locations that also get a retain, for example "node".
	tiers []string
}

type sessionRetentionConfig struct {
	TTL *metav1.Duration `json:"ttl,omitempty"`
	// InvalidateWithoutSession drops the KV of requests that carry no session.
	InvalidateWithoutSession bool `json:"invalidateWithoutSession,omitempty"`
	// Tiers names tiers of direct locations that also get the lease.
	Tiers []string `json:"tiers,omitempty"`
}

// SessionRetentionFactory constructs the policy. The default TTL is 10 minutes.
func SessionRetentionFactory(name string, raw *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	cfg := sessionRetentionConfig{}
	if raw != nil {
		if err := raw.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse %s config: %w", SessionRetentionType, err)
		}
	}
	ttl := 10 * time.Minute
	if cfg.TTL != nil {
		ttl = cfg.TTL.Duration
	}
	if ttl <= 0 {
		return nil, fmt.Errorf("%s: ttl must be positive", SessionRetentionType)
	}
	return &SessionRetention{name: plugin.TypedName{Type: SessionRetentionType, Name: name}, ttl: ttl,
		invalidateWithoutSession: cfg.InvalidateWithoutSession, tiers: cfg.Tiers}, nil
}

func (p *SessionRetention) TypedName() plugin.TypedName { return p.name }
func (p *SessionRetention) Kind() PolicyKind            { return KindRetention }
func (p *SessionRetention) Triggers() []TriggerType     { return []TriggerType{TriggerRequest} }

// Decide returns one retain per session request. Each turn refreshes the lease.
func (p *SessionRetention) Decide(_ context.Context, _ Trigger, s Snapshot) []Intent {
	if s.Session == "" {
		if p.invalidateWithoutSession {
			return []Intent{{Action: ActionInvalidate, Request: true}}
		}
		return nil
	}
	lease := s.Session
	if s.Thread != "" && s.Thread != s.Session {
		lease += "/" + s.Thread // sub-agents hold their own KV
	}
	out := []Intent{{Action: ActionRetain, Lease: lease, TTL: p.ttl}}
	for _, l := range s.Locations {
		if l.Direct() && slices.Contains(p.tiers, l.Tier) {
			out = append(out, Intent{Action: ActionRetain, Lease: lease, TTL: p.ttl, Target: l.ID})
		}
	}
	return out
}
