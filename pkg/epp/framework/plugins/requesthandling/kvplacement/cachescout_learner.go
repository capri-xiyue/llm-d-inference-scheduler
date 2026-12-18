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
	"math"
	"sort"
	"time"
)

const (
	csActionTool    = "tool"
	csActionSpawn   = "spawn"
	csActionStop    = "stop"
	csActionUnknown = "unknown"
)

type csLearnerConfig struct {
	window     int
	nMin       int
	sMax       int
	minGap     time.Duration
	defaultGap time.Duration
	useMedian  bool
}

type csRequestType struct {
	role   string
	step   int
	action string
}

type csPoolLevel int

const (
	csLevelType csPoolLevel = iota
	csLevelRoleAction
	csLevelRole
	csLevelGlobal
)

type csPoolKey struct {
	role   string
	step   int
	action string
	level  csPoolLevel
}

func csPoolKeys(u csRequestType) [4]csPoolKey {
	return [4]csPoolKey{
		{role: u.role, step: u.step, action: u.action, level: csLevelType},
		{role: u.role, action: u.action, level: csLevelRoleAction},
		{role: u.role, level: csLevelRole},
		{level: csLevelGlobal},
	}
}

type csTransition struct {
	u        csRequestType
	returned bool
	gap      time.Duration
}

type csGapPool struct {
	gaps   []time.Duration
	ended  int
	sorted []time.Duration
	sum    time.Duration
	stale  bool
}

func (p *csGapPool) n() int { return len(p.gaps) + p.ended }

func (p *csGapPool) add(tr csTransition) {
	if tr.returned {
		p.gaps = append(p.gaps, tr.gap)
		p.sum += tr.gap
		p.stale = true
		return
	}
	p.ended++
}

func (p *csGapPool) remove(tr csTransition) {
	if !tr.returned {
		if p.ended > 0 {
			p.ended--
		}
		return
	}
	for i, g := range p.gaps {
		if g == tr.gap {
			last := len(p.gaps) - 1
			p.gaps[i] = p.gaps[last]
			p.gaps = p.gaps[:last]
			p.sum -= tr.gap
			p.stale = true
			return
		}
	}
}

func (p *csGapPool) ensureSorted() {
	if !p.stale && len(p.sorted) == len(p.gaps) {
		return
	}
	p.sorted = append(p.sorted[:0], p.gaps...)
	sort.Slice(p.sorted, func(i, j int) bool { return p.sorted[i] < p.sorted[j] })
	p.stale = false
}

type csThreadState struct {
	role        string
	parentLease string
	step        int
	inFlight    int
	lastAction  string
	completedAt time.Time
	hasLastTurn bool
	spawned     bool
}

type csEstimate struct {
	rho      float64
	expected time.Duration
	rate     float64 // returns per second: rho / expected.Seconds()
	level    csPoolLevel
}

// cacheScoutLearner implements CacheScout §3.2 online transition learning with
// a sliding window and 4-level hierarchical backoff over (role, step, action).
type cacheScoutLearner struct {
	cfg      csLearnerConfig
	window   []csTransition
	next     int
	pools    map[csPoolKey]*csGapPool
	threads  map[string]*csThreadState
	children map[string]map[string]struct{} // parentLease -> childLeases
}

func newCacheScoutLearner(cfg csLearnerConfig) *cacheScoutLearner {
	return &cacheScoutLearner{
		cfg:      cfg,
		pools:    make(map[csPoolKey]*csGapPool),
		threads:  make(map[string]*csThreadState),
		children: make(map[string]map[string]struct{}),
	}
}

func (l *cacheScoutLearner) record(tr csTransition) {
	if len(l.window) < l.cfg.window {
		l.window = append(l.window, tr)
	} else {
		old := l.window[l.next]
		for _, k := range csPoolKeys(old.u) {
			if p := l.pools[k]; p != nil {
				p.remove(old)
				if p.n() == 0 {
					delete(l.pools, k)
				}
			}
		}
		l.window[l.next] = tr
		l.next = (l.next + 1) % l.cfg.window
	}
	for _, k := range csPoolKeys(tr.u) {
		p := l.pools[k]
		if p == nil {
			p = &csGapPool{}
			l.pools[k] = p
		}
		p.add(tr)
	}
}

func (l *cacheScoutLearner) requestTypeOf(t *csThreadState) csRequestType {
	step := min(max(t.step, 1), l.cfg.sMax)
	action := t.lastAction
	if action == "" {
		action = csActionUnknown
	}
	return csRequestType{role: t.role, step: step, action: action}
}

// ObserveArrival records a thread sending its next turn, closing any idle gap
// since its previous completion. If parentLease is non-empty on a child's first
// request, the parent's pending action is upgraded to "spawn".
func (l *cacheScoutLearner) ObserveArrival(lease, parentLease, role string, now time.Time) {
	t, ok := l.threads[lease]
	if !ok {
		if parentLease != "" && parentLease != lease {
			if p, pok := l.threads[parentLease]; pok {
				p.spawned = true
				if p.inFlight == 0 && p.hasLastTurn && (p.lastAction == "" || p.lastAction == csActionUnknown) {
					p.lastAction = csActionSpawn
				}
			}
			if l.children[parentLease] == nil {
				l.children[parentLease] = make(map[string]struct{})
			}
			l.children[parentLease][lease] = struct{}{}
		}
		t = &csThreadState{role: role, parentLease: parentLease}
		l.threads[lease] = t
	} else if role != "" {
		t.role = role
	}

	if t.hasLastTurn && t.inFlight == 0 && !t.completedAt.IsZero() && !now.Before(t.completedAt) {
		gap := now.Sub(t.completedAt)
		if gap < l.cfg.minGap {
			gap = l.cfg.minGap
		}
		l.record(csTransition{
			u:        l.requestTypeOf(t),
			returned: true,
			gap:      gap,
		})
	}
	t.step++
	t.inFlight++
	t.spawned = false
}

// ObserveCompletion records a thread finishing a turn with the observed action.
func (l *cacheScoutLearner) ObserveCompletion(lease, action string, now time.Time) {
	t, ok := l.threads[lease]
	if !ok {
		return
	}
	if t.inFlight > 0 {
		t.inFlight--
	}
	if t.spawned && (action == "" || action == csActionUnknown) {
		action = csActionSpawn
	}
	if action == "" {
		action = csActionUnknown
	}
	t.lastAction = action
	t.completedAt = now
	t.hasLastTurn = true
}

// ObserveAbort decrements inFlight on an errored/aborted stream without
// polluting the transition statistics.
func (l *cacheScoutLearner) ObserveAbort(lease string) {
	if t, ok := l.threads[lease]; ok && t.inFlight > 0 {
		t.inFlight--
	}
}

// ObserveEnd records that a thread retired without returning and cleans up its
// tracked state.
func (l *cacheScoutLearner) ObserveEnd(lease string) {
	t, ok := l.threads[lease]
	if !ok {
		return
	}
	if t.hasLastTurn && t.inFlight == 0 {
		l.record(csTransition{
			u:        l.requestTypeOf(t),
			returned: false,
		})
	}
	if t.parentLease != "" {
		if siblings := l.children[t.parentLease]; siblings != nil {
			delete(siblings, lease)
			if len(siblings) == 0 {
				delete(l.children, t.parentLease)
			}
		}
	}
	delete(l.children, lease)
	delete(l.threads, lease)
}

// RetireFinishedChildren retires idle completed child subagents when their
// parent resumes and returns the retired child lease IDs.
func (l *cacheScoutLearner) RetireFinishedChildren(parentLease string) []string {
	childSet := l.children[parentLease]
	if len(childSet) == 0 {
		return nil
	}
	var retired []string
	for child := range childSet {
		t := l.threads[child]
		if t == nil || t.inFlight > 0 || t.completedAt.IsZero() {
			continue
		}
		retired = append(retired, l.retireSubtree(child)...)
	}
	if len(l.children[parentLease]) == 0 {
		delete(l.children, parentLease)
	}
	sort.Strings(retired)
	return retired
}

func (l *cacheScoutLearner) retireSubtree(lease string) []string {
	var out []string
	for child := range l.children[lease] {
		out = append(out, l.retireSubtree(child)...)
	}
	l.ObserveEnd(lease)
	out = append(out, lease)
	return out
}

// Estimate returns the expected return rate R = rho / E[gap] for lease using
// 4-level hierarchical backoff. When no pool meets nMin, ok is false.
func (l *cacheScoutLearner) Estimate(lease string) (csEstimate, bool) {
	t, ok := l.threads[lease]
	if !ok {
		return csEstimate{}, false
	}
	return l.estimateType(l.requestTypeOf(t))
}

func (l *cacheScoutLearner) estimateType(u csRequestType) (csEstimate, bool) {
	var chosen *csGapPool
	var chosenLevel csPoolLevel
	for _, k := range csPoolKeys(u) {
		if p := l.pools[k]; p != nil && p.n() >= l.cfg.nMin {
			chosen = p
			chosenLevel = k.level
			break
		}
	}
	if chosen == nil {
		return csEstimate{}, false
	}
	total := chosen.n()
	if total == 0 || len(chosen.gaps) == 0 {
		return csEstimate{rho: 0, rate: 0, level: chosenLevel}, true
	}
	chosen.ensureSorted()
	rho := float64(len(chosen.sorted)) / float64(total)
	var estGap time.Duration
	if l.cfg.useMedian {
		estGap = chosen.sorted[len(chosen.sorted)/2]
	} else {
		estGap = chosen.sum / time.Duration(len(chosen.sorted))
	}
	if estGap < l.cfg.minGap {
		estGap = l.cfg.minGap
	}
	rate := rho / estGap.Seconds()
	if math.IsNaN(rate) || math.IsInf(rate, 0) {
		rate = 0
	}
	return csEstimate{
		rho:      rho,
		expected: estGap,
		rate:     rate,
		level:    chosenLevel,
	}, true
}
