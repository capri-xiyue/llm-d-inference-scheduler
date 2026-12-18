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
	"net"
	"slices"
	"strconv"
	"strings"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

// LocationProducerType is the registered type of the location producer.
const LocationProducerType = "kv-location-producer"

// KVLocationsKey identifies the KV locations of an endpoint in the data layer.
var KVLocationsKey = plugin.NewDataKey("KVLocations", LocationProducerType)

// LocationKind says what holds the KV.
type LocationKind string

const (
	// LocationEngine is memory inside the engine process, such as its GPU
	// prefix cache or its CPU offload tier.
	LocationEngine LocationKind = "engine"
	// LocationPod is a process in the engine's pod, such as a sidecar.
	LocationPod LocationKind = "pod"
	// LocationNode is a process on the engine's node, such as a cache daemon.
	LocationNode LocationKind = "node"
)

// Location is one place that can hold KV. The location producer publishes the
// locations of each endpoint. Policies read them, and the executor uses them
// to deliver hints.
type Location struct {
	// ID is unique in the pool: the owner, a slash, and the tier.
	ID   string
	Kind LocationKind
	// Tier is the name of the tier, for example "gpu", "cpu" or "node".
	Tier string
	// Owner is the endpoint whose engine writes KV here.
	Owner string
	// Readers are the endpoints whose engines can load KV from here.
	Readers []string
	// HintURL is where the location takes hints with no request to carry
	// them. It is empty for an engine tier, which takes hints only on a
	// request to its owner.
	HintURL string
}

// Direct says the location takes hints with no request to carry them.
func (l Location) Direct() bool { return l.HintURL != "" }

// Locations are the KV locations of one endpoint.
type Locations []Location

// Clone implements Cloneable.
func (l Locations) Clone() fwkdl.Cloneable {
	out := make(Locations, len(l))
	for i, x := range l {
		x.Readers = slices.Clone(x.Readers)
		out[i] = x
	}
	return out
}

// DirectTier describes a KV tier that takes hints on its own endpoint. No
// request has to carry them, so a hint can go out the moment a policy
// decides. An example is a cache daemon on the node, or a sidecar of the engine.
type DirectTier struct {
	// Name is the tier, for example "node". It is also the prefix of the
	// action types, for example "node.retain".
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
)

type locationProducerConfig struct {
	// EngineTiers are the tiers inside each engine. Default gpu and cpu.
	EngineTiers []string `json:"engineTiers,omitempty"`
	// DirectTiers are tiers next to each engine that take hints directly.
	DirectTiers []DirectTier `json:"directTiers,omitempty"`
}

var (
	_ plugin.ProducerPlugin   = (*LocationProducer)(nil)
	_ fwkdl.Registrant        = (*LocationProducer)(nil)
	_ fwkdl.EndpointExtractor = (*LocationProducer)(nil)
)

// LocationProducer publishes the KV locations of every endpoint. It derives
// them from its configuration: each endpoint has the same tiers.
type LocationProducer struct {
	name   plugin.TypedName
	engine []string
	direct []DirectTier
	slot   *fwkdl.Slot[*fwkdl.DynamicAttribute]
}

// LocationProducerFactory constructs the producer.
func LocationProducerFactory(name string, raw *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	cfg := locationProducerConfig{}
	if raw != nil {
		if err := raw.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse %s config: %w", LocationProducerType, err)
		}
	}
	return NewLocationProducer(name, cfg.EngineTiers, cfg.DirectTiers)
}

// NewLocationProducer validates the tiers and constructs the producer.
func NewLocationProducer(name string, engine []string, direct []DirectTier) (*LocationProducer, error) {
	if name == "" {
		name = LocationProducerType
	}
	if len(engine) == 0 {
		engine = []string{TierGPU, TierCPU}
	}
	seen := map[string]bool{}
	for _, t := range engine {
		if (t != TierGPU && t != TierCPU) || seen[t] {
			return nil, fmt.Errorf("%s: engine tier %q is unknown or listed twice", LocationProducerType, t)
		}
		seen[t] = true
	}
	out := make([]DirectTier, 0, len(direct))
	for _, t := range direct {
		switch {
		case t.Name == "" || strings.ContainsAny(t.Name, "/."):
			return nil, fmt.Errorf("%s: direct tier name %q is not valid", LocationProducerType, t.Name)
		case t.Name == TierCPU || t.Name == TierGPU || t.Name == TierAll:
			return nil, fmt.Errorf("%s: direct tier name %q is an engine tier", LocationProducerType, t.Name)
		case seen[t.Name]:
			return nil, fmt.Errorf("%s: direct tier %q is listed twice", LocationProducerType, t.Name)
		case t.Port < 1 || t.Port > 65535:
			return nil, fmt.Errorf("%s: direct tier %q needs a port", LocationProducerType, t.Name)
		}
		seen[t.Name] = true
		switch t.Host {
		case "":
			t.Host = hostPod
		case hostPod, hostNode:
		default:
			return nil, fmt.Errorf("%s: direct tier %q: unknown host %q", LocationProducerType, t.Name, t.Host)
		}
		if t.Path == "" {
			t.Path = defaultDirectPath
		}
		out = append(out, t)
	}
	return &LocationProducer{
		name: plugin.TypedName{Type: LocationProducerType, Name: name}, engine: engine, direct: out,
		slot: fwkdl.NewSlot[*fwkdl.DynamicAttribute](KVLocationsKey.WithNonEmptyProducerName(name)),
	}, nil
}

func (p *LocationProducer) TypedName() plugin.TypedName { return p.name }

// Produces declares the locations attribute.
func (p *LocationProducer) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{p.slot.DataKey(): Locations{}}
}

// RegisterDependencies subscribes to endpoint changes.
func (p *LocationProducer) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      p.name,
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  p,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// Extract attaches the locations to an endpoint. They are resolved on read,
// so an address change shows up without another event.
func (p *LocationProducer) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	if event.Type == fwkdl.EventDelete || event.Endpoint == nil {
		return nil
	}
	endpoint := event.Endpoint
	p.slot.Put(endpoint.GetAttributes(), &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable {
		return p.LocationsOf(endpoint.GetMetadata())
	}})
	return nil
}

// LocationsOf returns the locations of one endpoint.
func (p *LocationProducer) LocationsOf(md *fwkdl.EndpointMetadata) Locations {
	if md == nil {
		return nil
	}
	owner := md.ID.String()
	out := engineLocations(owner, p.engine)
	for _, t := range p.direct {
		host, kind := md.Address, LocationPod
		if t.Host == hostNode {
			host, kind = md.NodeAddress, LocationNode
		}
		if host == "" {
			continue // the address is not known yet
		}
		out = append(out, Location{
			ID: owner + "/" + t.Name, Kind: kind, Tier: t.Name, Owner: owner, Readers: []string{owner},
			HintURL: "http://" + net.JoinHostPort(host, strconv.Itoa(t.Port)) + t.Path,
		})
	}
	return out
}

// engineLocations are the tiers inside one engine. Only that engine reads them.
func engineLocations(owner string, tiers []string) Locations {
	out := make(Locations, 0, len(tiers))
	for _, t := range tiers {
		out = append(out, Location{ID: owner + "/" + t, Kind: LocationEngine, Tier: t, Owner: owner, Readers: []string{owner}})
	}
	return out
}
