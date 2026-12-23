# vLLM SAIL Model Recipes

This directory holds the canonical serving recipes for **vLLM SAIL** on T-Head
Zhenwu hardware (`zhenwu_m890` / Zhenwu M890 and `zhenwu_810e` / Zhenwu 810E),
one YAML per model at `models/<hf_org>/<hf_repo>.yaml`.

## Layout

```text
recipes/
├── manifest.yaml                 # Schema declarations (aligned with vllm-project/recipes)
├── README.md
└── models/
    └── <hf_org>/<hf_repo>.yaml   # Canonical ppu-serving/v1 serving recipes
```

CI execution policies remain under [`tests/ppu/policy/`](../tests/ppu/policy)
and the [CI matrix guide](../tests/ppu/README.md) links to the Wiki and local render commands.
For authoring rules, hardware-precision bindings, and CI gate admission rules,
see [`tests/ppu/AUTHORING.md`](../tests/ppu/AUTHORING.md).

## GLM-5.4 single-node candidates

The [GLM-5.4 recipe](models/zai-org/GLM-5.4.yaml) targets text generation
with BF16 KV. Device validation is ongoing. All variants are `ci_only` and
require local checkpoints. The default download bundle excludes them, and
the `hf_model_id` values are placeholders.

| Hardware | Variant | Asset key | Baseline | `prefill` | `decode` |
| --- | --- | --- | --- | --- | --- |
| Zhenwu M890 | `default` | `glm-5.4-mxfp4` | TP8, 65,536 tokens | TP4, auto | TP8, auto |
| Zhenwu M890 | `fp8` | `glm-5.4-fp8-block` | TP8, 65,536 tokens | TP8, auto | TP8, auto |
| Zhenwu 810E | `w8a8_int8` | `glm-5.4-w8a8-int8` | TP16, 65,536 tokens | TP16, auto | TP16, auto |

On Zhenwu M890, `default` uses MXFP4 experts and FP8 dense layers. The
`fp8` variant uses native FP8 E4M3 weights in 128×128 blocks and dynamic
activation quantization. The GLM-5.3 FP8 reference used channelwise weights.
Zhenwu 810E uses INT8 weights and activations. Its presets set
`--gpu-memory-utilization` to `0.95` for `prefill` and `0.90` for `decode`.

Omit `--preset` for the eager baseline. Named presets use breakable graphs.
The baseline and `prefill` disable MTP. Both `decode` and `dp_ep_low_latency`
use MTP2 with shared indices. The latter preset is available for both M890
variants and uses TP1, DP8 and EP8 with `deepep_low_latency` and automatic
context sizing. It sets `--max-num-batched-tokens 256` and
`VLLM_SAIL_DEEPEP_LL_MAX_TOKENS=256` to match the scheduler budget to the
per-rank DeepEP low-latency capacity. The baseline, `prefill` and `decode`
retain a 4,096-token scheduler budget.

Set `ASSETS` to a local YAML file mapping the selected asset key to its
checkpoint directory. Pass `--cache disabled` for every configuration so
the resolver adds `--no-enable-prefix-caching`.

```bash
python3 scripts/ci/ppu_recipe.py resolve \
  --recipe recipes/models/zai-org/GLM-5.4.yaml \
  --assets-map "$ASSETS" --variant default --preset decode --cache disabled
```

Check that `resolved_model` names your local directory before launching
the returned `argv` with `server_env`.

### GLM-5.4 single-node benchmark workloads

These workloads follow the GLM-5.3 single-node client commands. Use the
named presets with automatic context sizing and prefix caching disabled.
The GLM Loop implementation uses the registered text model, forced sparse
MQA with ShardQ disabled, BF16 KV, a 4,096-token scheduling budget and at
most 64 sequences. Verify the effective context length in the startup log
before sending long requests. Measure throughput separately from accuracy.

| Hardware | Variant | Preset | Input tokens | Output tokens | Batch | Requests per length |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| M890 | `default` | `prefill` | 4000, 16000 | 1 | 1 | 10 |
| M890 | `default` | `decode` | 4000 | 1500 | 32 | 320 |
| M890 | `default` | `dp_ep_low_latency` | 8000 | 1000 | 64 | 640 |
| M890 | `fp8` | `prefill` | 4000, 16000 | 1 | 1 | 10 |
| M890 | `fp8` | `decode` | 4000 | 1500 | 16 | 160 |
| M890 | `fp8` | `dp_ep_low_latency` | 4000 | 1500 | 32 | 320 |
| 810E | `w8a8_int8` | `prefill` | 4000, 16000, 64000, 100000 | 1 | 1 | 10 |
| 810E | `w8a8_int8` | `decode` | 4096 | 1500 | 16 | 160 |
| 810E | `w8a8_int8` | `decode` | 16 | 1000 | 16 | 160 |

Set `MODEL` to the resolved checkpoint directory, `SERVED_NAME` to the
server's model alias and `PORT` to its listening port. For each input length
in the table, set `INPUT`, `OUTPUT`, `BATCH` and `REQUESTS` and run

```bash
vllm bench serve --model "$SERVED_NAME" --tokenizer "$MODEL" --port "$PORT" \
  --dataset-name random --random-input-len "$INPUT" --random-output-len "$OUTPUT" \
  --max-concurrency "$BATCH" --num-prompts "$REQUESTS" --save-result --save-detailed
```

## Validation & Bundle Export

From the repository root:

```bash
# Validate all recipes, policies, datasets, and 100% variant x preset expansions
python3 scripts/ci/ppu_recipe.py validate --all

# Validate against the real vllm serve argparse parser (inside a vLLM + vllm-sail env)
python3 scripts/ci/ppu_recipe.py validate --all --require-vllm-parser

# Render / check the local CI matrix
python3 scripts/ci/ppu_recipe.py render-matrix --output tests/ppu/recipe-matrix.generated.md
python3 scripts/ci/ppu_recipe.py render-matrix --check

# Export resolved bundle IR for downstream best-practice doc generators
python3 scripts/ci/ppu_recipe.py export --format bundle-v1 --output recipes-bundle.json
```

Use the variant's `sources` for public downloads. The `hf_model_id` field
records the runtime checkpoint identifier. The default bundle omits variants
marked `ci_only`, such as the Qwen3.8-27B TP1 probe.
