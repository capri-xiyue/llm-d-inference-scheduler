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

package runner

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/kvplacement"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// The executor is listed first: the loader must still create its policy first.
func TestKVPlacementConfigLoads(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	opts := runserver.NewOptions()
	opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: kv-executor
  parameters:
    policies: [keep-sessions]
- type: kv-location-producer
  parameters:
    directTiers:
    - {name: node, port: 9400, host: node}
- type: session-retention-policy
  name: keep-sessions
  parameters:
    ttl: 20m
    tiers: [node]
- type: agent-identity
`
	opts.PoolName = "kv-placement-pool"
	opts.AllowExperimentalPlugins = true
	r := NewRunner()
	raw, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	_, err = r.parseConfigurationPhaseTwo(ctx, raw, datastore.NewDatastore(ctx, r.setupMetricsCollection(opts)), opts.RefreshMetricsInterval)
	require.NoError(t, err)
	require.IsType(t, &kvplacement.Executor{}, r.PluginHandle.Plugin("kv-executor"))
}
