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
	"math"
	"slices"
	"sync"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// CacheScoutType is the registered plugin type of the CacheScout eviction-only
// retention policy.
const CacheScoutType = "cachescout-retention-policy"

const (
	priorityScaleNormalized = "normalized"
	priorityScaleRaw        = "raw"
)

var _ KVPlacementPolicy = &CacheScoutRetention{}

// CacheScoutRetention implements an eviction-only CacheScout retention policy
// (arXiv:2608.14624 §3.2-§3.3). It learns per-agent return rates R_a = rho / E[gap]
// online over (role, step, action) with 4-level backoff and emits prioritized
// retain intents and immediate subagent/task demotes. Prefetching is deferred.
type CacheScoutRetention struct {
	name                         plugin.TypedName
	ttl                          time.Duration
	tiers                        []string
	invalidateWithoutSession     bool
	demoteOnSubagentStop         bool
	retireChildrenOnParentResume bool
	priorityScale                string
	refRate                      float64
	defaultGap                   time.Duration

	mu      sync.Mutex
	learner *cacheScoutLearner
}

type cacheScoutConfig struct {
	// TTL is the safety fallback lease TTL. Default 10m.
	TTL *metav1.Duration `json:"ttl,omitempty"`
	// Tiers names direct tiers (e.g. "node", "sidecar") that receive OOB
	// prioritized retain and demote hints.
	Tiers []string `json:"tiers,omitempty"`
	// InvalidateWithoutSession drops the KV of requests without a session.
	InvalidateWithoutSession bool `json:"invalidateWithoutSession,omitempty"`
	// DemoteOnSubagentStop immediately demotes a non-root subagent when its
	// turn ends with finish_reason="stop". Default true.
	DemoteOnSubagentStop *bool `json:"demoteOnSubagentStop,omitempty"`
	// RetireChildrenOnParentResume demotes idle completed child subagents when
	// their parent sends its next turn. Default true.
	RetireChildrenOnParentResume *bool `json:"retireChildrenOnParentResume,omitempty"`
	// Window is the sliding-window capacity of recent transitions. Default 4096.
	Window int `json:"window,omitempty"`
	// NMin is the minimum samples required before using a backoff level. Default 8.
	NMin int `json:"nMin,omitempty"`
	// SMax caps the turn step bucket in (role, step, action). Default 4.
	SMax int `json:"sMax,omitempty"`
	// MinGap clamps observed and estimated gaps from below. Default 50ms.
	MinGap *metav1.Duration `json:"minGap,omitempty"`
	// DefaultGap is used on cold start before enough samples arrive. Default 10s.
	DefaultGap *metav1.Duration `json:"defaultGap,omitempty"`
	// UseMeanGap uses mean instead of median gap when true. Default false (median).
	UseMeanGap bool `json:"useMeanGap,omitempty"`
	// PriorityScale controls how return rate R_a (returns/s) maps to Intent.Priority:
	//   - "normalized" (default): smooth monotonic map 1 + 99*R/(R+refRate) in (1, 100),
	//     preserving resolution for both integer 1..100 GPU hints and float direct tiers.
	//   - "raw": emits R_a directly in returns/second.
	PriorityScale string `json:"priorityScale,omitempty"`
	// RefRate is the half-scale reference return rate (s^-1) for normalized
	// priority. Default 0.2 (5s return gap maps to ~50.5).
	RefRate float64 `json:"refRate,omitempty"`
}

// CacheScoutFactory constructs a CacheScoutRetention policy plugin.
func CacheScoutFactory(name string, raw *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	cfg := cacheScoutConfig{}
	if raw != nil {
		if err := raw.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse %s config: %w", CacheScoutType, err)
		}
	}
	return NewCacheScoutRetention(name, cfg)
}

// NewCacheScoutRetention validates cfg and builds a CacheScoutRetention policy.
func NewCacheScoutRetention(name string, cfg cacheScoutConfig) (*CacheScoutRetention, error) {
	if name == "" {
		name = CacheScoutType
	}
	ttl := 10 * time.Minute
	if cfg.TTL != nil {
		ttl = cfg.TTL.Duration
	}
	if ttl <= 0 {
		return nil, fmt.Errorf("%s: ttl must be positive", CacheScoutType)
	}
	window := cfg.Window
	if window == 0 {
		window = 4096
	}
	if window < 0 {
		return nil, fmt.Errorf("%s: window must be positive", CacheScoutType)
	}
	nMin := cfg.NMin
	if nMin == 0 {
		nMin = 8
	}
	if nMin < 0 {
		return nil, fmt.Errorf("%s: nMin must be positive", CacheScoutType)
	}
	sMax := cfg.SMax
	if sMax == 0 {
		sMax = 4
	}
	if sMax < 0 {
		return nil, fmt.Errorf("%s: sMax must be positive", CacheScoutType)
	}
	minGap := 50 * time.Millisecond
	if cfg.MinGap != nil {
		minGap = cfg.MinGap.Duration
	}
	if minGap <= 0 {
		return nil, fmt.Errorf("%s: minGap must be positive", CacheScoutType)
	}
	defaultGap := 10 * time.Second
	if cfg.DefaultGap != nil {
		defaultGap = cfg.DefaultGap.Duration
	}
	if defaultGap <= 0 {
		return nil, fmt.Errorf("%s: defaultGap must be positive", CacheScoutType)
	}
	scale := cfg.PriorityScale
	if scale == "" {
		scale = priorityScaleNormalized
	}
	if scale != priorityScaleNormalized && scale != priorityScaleRaw {
		return nil, fmt.Errorf("%s: unknown priorityScale %q", CacheScoutType, scale)
	}
	refRate := cfg.RefRate
	if refRate == 0 {
		refRate = 0.2
	}
	if refRate < 0 || math.IsNaN(refRate) || math.IsInf(refRate, 0) {
		return nil, fmt.Errorf("%s: refRate must be positive", CacheScoutType)
	}

	demoteOnStop := true
	if cfg.DemoteOnSubagentStop != nil {
		demoteOnStop = *cfg.DemoteOnSubagentStop
	}
	retireChildren := true
	if cfg.RetireChildrenOnParentResume != nil {
		retireChildren = *cfg.RetireChildrenOnParentResume
	}

	return &CacheScoutRetention{
		name:                         plugin.TypedName{Type: CacheScoutType, Name: name},
		ttl:                          ttl,
		tiers:                        slices.Clone(cfg.Tiers),
		invalidateWithoutSession:     cfg.InvalidateWithoutSession,
		demoteOnSubagentStop:         demoteOnStop,
		retireChildrenOnParentResume: retireChildren,
		priorityScale:                scale,
		refRate:                      refRate,
		defaultGap:                   defaultGap,
		learner: newCacheScoutLearner(csLearnerConfig{
			window:     window,
			nMin:       nMin,
			sMax:       sMax,
			minGap:     minGap,
			defaultGap: defaultGap,
			useMedian:  !cfg.UseMeanGap,
		}),
	}, nil
}

func (p *CacheScoutRetention) TypedName() plugin.TypedName { return p.name }
func (p *CacheScoutRetention) Kind() PolicyKind            { return KindRetention }
func (p *CacheScoutRetention) Triggers() []TriggerType {
	return []TriggerType{TriggerRequest, TriggerResponse, TriggerLifecycle}
}

func sessionLease(session, thread string) string {
	if session == "" {
		return ""
	}
	if thread != "" && thread != session {
		return session + "/" + thread
	}
	return session
}

func (p *CacheScoutRetention) resolveRole(s Snapshot, parentLease string) string {
	if s.Role != "" {
		return s.Role
	}
	if parentLease != "" {
		return "sub"
	}
	return "root"
}

func (p *CacheScoutRetention) mapPriority(rate float64) float64 {
	if rate <= 0 || math.IsNaN(rate) || math.IsInf(rate, 0) {
		return 0
	}
	if p.priorityScale == priorityScaleRaw {
		return rate
	}
	// Smooth strictly-monotonic map into (1, 100) so both integer 1..100
	// engine hints and float direct tiers preserve ranking across 0.1s..300s gaps.
	return 1.0 + 99.0*(rate/(rate+p.refRate))
}

func (p *CacheScoutRetention) coldStartPriority() float64 {
	return p.mapPriority(1.0 / p.defaultGap.Seconds())
}

// Decide implements eviction-only CacheScout decisions across request start,
// response completion, and explicit lifecycle events.
func (p *CacheScoutRetention) Decide(_ context.Context, t Trigger, s Snapshot) []Intent {
	switch t.Type {
	case TriggerRequest:
		return p.decideRequest(t, s)
	case TriggerResponse:
		return p.decideResponse(t, s)
	case TriggerLifecycle:
		return p.decideLifecycle(t, s)
	default:
		return nil
	}
}

func (p *CacheScoutRetention) decideRequest(t Trigger, s Snapshot) []Intent {
	if s.Session == "" {
		if p.invalidateWithoutSession {
			return []Intent{{Action: ActionInvalidate, Request: true}}
		}
		return nil
	}
	lease := sessionLease(s.Session, s.Thread)
	parentLease := ""
	if s.ParentThread != "" && s.ParentThread != s.Thread {
		parentLease = sessionLease(s.Session, s.ParentThread)
	}
	role := p.resolveRole(s, parentLease)

	p.mu.Lock()
	p.learner.ObserveArrival(lease, parentLease, role, t.Time)
	var retired []string
	if p.retireChildrenOnParentResume {
		retired = p.learner.RetireFinishedChildren(lease)
	}
	est, ok := p.learner.Estimate(lease)
	p.mu.Unlock()

	prio := p.coldStartPriority()
	if ok {
		if est.rate <= 0 {
			prio = p.mapPriority(1.0 / p.defaultGap.Seconds())
		} else {
			prio = p.mapPriority(est.rate)
		}
	}

	out := make([]Intent, 0, 1+len(p.tiers)+len(retired))
	out = append(out, Intent{Action: ActionRetain, Lease: lease, TTL: p.ttl, Priority: prio})
	for _, l := range s.Locations {
		if l.Direct() && slices.Contains(p.tiers, l.Tier) {
			out = append(out, Intent{Action: ActionRetain, Lease: lease, TTL: p.ttl, Priority: prio, Target: l.ID})
		}
	}
	if len(retired) > 0 {
		retiredSet := make(map[string]struct{}, len(retired))
		for _, r := range retired {
			retiredSet[r] = struct{}{}
		}
		for _, h := range s.Leases {
			if _, match := retiredSet[h.Lease]; match {
				out = append(out, Intent{Action: ActionDemote, Lease: h.Lease, Target: h.Location})
			}
		}
	}
	return out
}

func (p *CacheScoutRetention) decideResponse(t Trigger, s Snapshot) []Intent {
	if s.Session == "" {
		return nil
	}
	lease := sessionLease(s.Session, s.Thread)
	parentLease := ""
	if s.ParentThread != "" && s.ParentThread != s.Thread {
		parentLease = sessionLease(s.Session, s.ParentThread)
	}

	if s.Error {
		p.mu.Lock()
		p.learner.ObserveAbort(lease)
		p.mu.Unlock()
		return nil
	}

	action := s.Action
	if action == "" {
		action = csActionUnknown
	}

	p.mu.Lock()
	p.learner.ObserveCompletion(lease, action, t.Time)
	if p.demoteOnSubagentStop && parentLease != "" && action == csActionStop {
		p.learner.ObserveEnd(lease)
		p.mu.Unlock()
		return demoteLease(lease, s.Leases)
	}
	est, ok := p.learner.Estimate(lease)
	p.mu.Unlock()

	if ok && est.rate <= 0 {
		return demoteLease(lease, s.Leases)
	}
	prio := p.coldStartPriority()
	if ok {
		prio = p.mapPriority(est.rate)
	}

	// Only emit OOB retains to configured direct tiers; engine tiers do not
	// accept retains without an in-flight request carrying them.
	var out []Intent
	for _, l := range s.Locations {
		if l.Direct() && slices.Contains(p.tiers, l.Tier) {
			out = append(out, Intent{Action: ActionRetain, Lease: lease, TTL: p.ttl, Priority: prio, Target: l.ID})
		}
	}
	return out
}

func (p *CacheScoutRetention) decideLifecycle(t Trigger, s Snapshot) []Intent {
	if t.Event != EventSuspended && t.Event != EventEnded {
		// Eviction-only: ignore EventResumed (no prefetching).
		return nil
	}
	if t.Event == EventEnded {
		seen := make(map[string]struct{}, len(s.Leases))
		p.mu.Lock()
		for _, h := range s.Leases {
			if _, dup := seen[h.Lease]; !dup {
				seen[h.Lease] = struct{}{}
				p.learner.ObserveEnd(h.Lease)
			}
		}
		if s.Session != "" {
			p.learner.ObserveEnd(s.Session)
		}
		p.mu.Unlock()
	}
	out := make([]Intent, 0, len(s.Leases))
	for _, h := range s.Leases {
		out = append(out, Intent{Action: ActionDemote, Lease: h.Lease, Target: h.Location})
	}
	return out
}

func demoteLease(lease string, held []HeldLease) []Intent {
	var out []Intent
	for _, h := range held {
		if h.Lease == lease {
			out = append(out, Intent{Action: ActionDemote, Lease: h.Lease, Target: h.Location})
		}
	}
	return out
}
