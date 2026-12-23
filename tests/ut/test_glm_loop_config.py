# SPDX-License-Identifier: Apache-2.0
"""GLM Loop text config, physical layer ownership and quantization prefixes."""

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import MappingProxyType, SimpleNamespace

import pytest

from tests.support.source import function
from vllm_sail.models.glm_loop.config import text_config, text_name
from vllm_sail.models.glm_loop.hf_config import GlmLoopConfig

MODEL = "vllm_sail/models/glm_loop/model.py"


def checkpoint(method="mxfp4", **fields):
    return {
        "model_type": "glm_loop",
        "architectures": ["GlmLoopForConditionalGeneration"],
        "text_config": {"model_type": "glm_loop_text", **fields},
        "quantization_config": {"quant_method": method},
    }


def fp8_checkpoint():
    raw = checkpoint("fp8")
    raw["quantization_config"].update(
        fmt="e4m3",
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
        modules_to_not_convert=[
            "model.language_model.layers.26.mlp.gate",
            "model.language_model.layers.78.self_attn.indexer.weights_proj",
            "lm_head",
        ],
    )
    return raw


def test_native_fp8_block_preserves_scales_and_maps_exclusions():
    raw = fp8_checkpoint()
    original = deepcopy(raw)
    c = GlmLoopConfig.from_dict(raw)
    assert raw == original
    assert getattr(c, "expert_dtype", None) != "mxfp4"
    assert c.quantization_config == {
        **original["quantization_config"],
        "modules_to_not_convert": [
            "model.layers.26.mlp.gate",
            "model.layers.78.self_attn.indexer.weights_proj",
            "lm_head",
        ],
    }
    for layer, proj in [
        (0, "down_proj"),
        (26, "experts.0.gate_proj"),
        (78, "shared_experts.up_proj"),
    ]:
        key = f"layers.{layer}.mlp.{proj}.weight_scale_inv"
        assert text_name("model.language_model." + key) == "model." + key


@pytest.mark.parametrize(
    "fields",
    [
        {"fmt": "e5m2"},
        {"activation_scheme": "static"},
        {"weight_block_size": [128, 64]},
        {"weight_block_size": None},
        {"modules_to_not_convert": "lm_head"},
        {"modules_to_not_convert": [None]},
        {"ignored_layers": ["lm_head"]},
        {"fp8_channelwise_layers": ["model.language_model.layers.0.mlp.down_proj"]},
        {"expert_dtype": "mxfp4"},
        {"store_dtype": "mxfp4"},
        {"quant_method": "fp8_per_tensor"},
    ],
)
def test_reject_other_fp8_formats(fields):
    raw = fp8_checkpoint()
    raw["quantization_config"].update(fields)
    with pytest.raises(ValueError, match="FP8"):
        text_config(raw)


def test_loop_defaults_survive_transformers_parsing():
    raw = checkpoint()
    c = GlmLoopConfig.from_dict(raw)
    assert c.architectures == ["GlmLoopForCausalLM"]
    assert c.model_type == "glm_moe_dsa"
    assert (c.loop_prelude_layers, c.loop_layers, c.loop_cycles) == (26, 28, 2)
    assert (c.loop_coda_layers, c.loop_swa_window) == (24, 128)
    assert c.num_hidden_layers == 78 and c.num_nextn_predict_layers == 1
    assert c.index_share_for_mtp_iteration is False
    assert c.index_topk_pattern == "F" * 78
    assert c.layer_types == ["indexed_attention"] * 78
    assert c.mlp_layer_types == ["dense"] * 3 + ["sparse"] * 75
    assert c.topk_method == "noaux_tc" and c.scoring_func == "sigmoid"
    assert c.moe_router_dtype == "float32" and c.expert_dtype == "mxfp4"
    assert c.rope_interleave and c.indexer_rope_interleave
    assert c.head_dim == 64 and c.qk_head_dim == 256
    assert c.rope_parameters == {"rope_type": "default", "rope_theta": 1_000_000.0}


@pytest.mark.parametrize("method", ["mxfp4", "compressed-tensors"])
def test_text_export_preserves_physical_layers_and_does_not_mutate_source(method):
    full = {0, 1, *range(2, 78, 4)}
    raw = checkpoint(
        method,
        num_hidden_layers=78,
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        loop_swa_window=128,
        num_nextn_predict_layers=1,
        index_share_for_mtp_iteration=True,
        indexer_types=["full" if i in full else "shared" for i in range(78)],
        index_topk_pattern="F" * 78,
        layer_types=["indexed_attention"] * 78,
        mlp_layer_types=["dense"] * 3 + ["sparse"] * 75,
        rope_interleave=True,
        indexer_rope_interleave=True,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 8_000_000,
            "mrope_section": [8, 12, 12],
        },
        eos_token_id=11,
    )
    raw.update(eos_token_id=10, pad_token_id=3)
    raw["quantization_config"].update(
        ignore=[
            "model.visual.proj",
            "model.language_model.layers.78.self_attn.indexer.weights_proj",
            "lm_head",
        ],
        modules_to_not_convert=["model.language_model.layers.54.mlp.gate"],
    )
    original = deepcopy(raw)
    c = GlmLoopConfig.from_dict(raw)
    assert c.index_topk_pattern == "".join("F" if i in full else "S" for i in range(78))
    assert c.index_share_for_mtp_iteration
    assert c.rope_parameters == {"rope_type": "default", "rope_theta": 8_000_000}
    assert c.eos_token_id == 11 and c.pad_token_id == 3
    assert c.quantization_config["ignore"] == [
        "model.layers.78.self_attn.indexer.weights_proj",
        "lm_head",
    ]
    assert c.quantization_config["modules_to_not_convert"] == [
        "model.layers.54.mlp.gate"
    ]
    assert (getattr(c, "expert_dtype", None) == "mxfp4") == (method == "mxfp4")
    assert raw == original


def test_legacy_schedule_and_mlp_prefix():
    raw = checkpoint(
        index_topk_freq=4,
        index_skip_topk_offset=3,
        mlp_layer_types=["dense"] * 2 + ["sparse"] * 76,
        rope_theta=8_000_000,
    )
    c = text_config(raw)
    assert c["index_topk_pattern"] == "FF" + "FSSS" * 19
    assert c["first_k_dense_replace"] == 2
    assert c["rope_parameters"]["rope_theta"] == 8_000_000
    raw["text_config"]["index_topk_pattern"] = "FS" * 39
    assert text_config(raw)["indexer_types"] == ["full", "shared"] * 39


@pytest.mark.parametrize(
    "fields",
    [
        {"num_hidden_layers": 106},
        {"loop_cycles": 3},
        {"indexer_types": ["full"] * 77},
        {"index_topk_pattern": "F" * 26 + "S" + "F" * 51},
        {"index_topk_pattern": "F" * 54 + "S" + "F" * 23},
        {"layer_types": ["indexed_attention"] * 77 + ["linear_attention"]},
        {"mlp_layer_types": ["sparse"] * 77 + ["dense"]},
        {"first_k_dense_replace": 27},
        {"indexer_rope_interleave": False},
        {"rope_parameters": {"mrope_section": [8, 12, 11]}},
    ],
)
def test_reject_inconsistent_physical_layout(fields):
    with pytest.raises(ValueError, match="GLM Loop"):
        text_config(checkpoint(**fields))


def test_second_cycle_kv_ids_leave_the_physical_mtp_slot_free():
    config = GlmLoopConfig.from_dict(checkpoint())

    class Backbone:
        def __init__(self, *, vllm_config, prefix):
            self.config = config
            impl = SimpleNamespace(topk_indices_buffer=object())
            attn = SimpleNamespace(mla_attn=SimpleNamespace(impl=impl))
            self.layers = [
                SimpleNamespace(i=i, self_attn=SimpleNamespace(mla_attn=attn))
                for i in range(config.num_hidden_layers)
            ]

    model = function(
        MODEL,
        "GlmLoopModel",
        dict(
            DeepseekV2Model=Backbone,
            nn=SimpleNamespace(ModuleList=list, Linear=lambda *a, **kw: object()),
            SparseMLAIndexGroupBuilder=lambda *a: object(),
            get_sparse_mla_index_group_max_rows=lambda cfg: 1,
            _repeat=lambda layer, slot, *a: (layer.i, slot),
        ),
    )
    pc = SimpleNamespace(pipeline_parallel_size=1, use_sequence_parallel_moe=False)
    target = model(vllm_config=SimpleNamespace(parallel_config=pc))
    assert target.second_cycle == list(zip(range(26, 54), range(79, 107), strict=True))


@pytest.mark.requires_runtime
def test_two_loop_gates_preserve_full_residual_with_in_place_layers():
    torch = pytest.importorskip("torch")
    model = function(
        MODEL,
        "GlmLoopModel",
        dict(DeepseekV2Model=object, torch=torch, F=torch.nn.functional),
    )
    order = []

    def layer(i):
        def execute(positions, hidden, residual):
            order.append(i)
            if residual is None:
                residual = hidden
            else:
                residual.add_(hidden)
            # Model a fused residual update which aliases the input.
            residual.add_(i / 8)
            return residual * 0.25, residual

        return execute

    x = torch.tensor([[1.0, 2.0, -0.5], [-0.5, 3.0, 0.0]])
    obj = SimpleNamespace(
        layers=[layer(i) for i in range(4)],
        begin=1,
        end=3,
        end_layer=4,
        hidden_size=3,
        second_cycle=[layer(1), layer(2)],
        loop_damp_gates=[lambda t: t[:, :1], lambda t: t[:, 1:2]],
        norm=lambda h, r: (h + r, None),
    )
    got = model.forward(obj, None, None, inputs_embeds=x.clone())
    assert order == [0, 1, 2, 1, 2, 3]
    expected = x * 1.25
    for i in (0, 1):
        z = ((expected + 0.125) * 1.25 + 0.25) * 1.25
        rms = (
            expected.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps
        ).sqrt()
        beta = (expected / rms)[:, i : i + 1].sigmoid()
        expected = expected + beta * (z - expected)
    torch.testing.assert_close(got, (expected + 0.375) * 1.25)


def _configure_target_quant(source, quant):
    mapper = dataclass(
        function(
            source / "models/utils.py",
            "WeightsMapper",
            dict(__name__=__name__, field=field, replace=replace),
        )
    )
    target = function(
        MODEL,
        "GlmLoopForCausalLM",
        dict(GlmMoeDsaForCausalLM=object, GlmLoopModel=object, WeightsMapper=mapper),
    )
    configure = function(
        source / "model_loader/utils.py",
        "configure_quant_config",
        dict(SupportsQuant=type("SupportsQuant", (), {})),
    )
    configure(quant, target)


@pytest.mark.upstream_source
def test_native_fp8_block_uses_vllm_exclusions_after_raw_config_restore(
    upstream_source_root,
):
    source = upstream_source_root / "vllm/model_executor"
    quant_src = source / "layers/quantization"
    base = function(
        quant_src / "base_config.py",
        "QuantizationConfig",
        dict(ABC=ABC, abstractmethod=abstractmethod),
    )
    fp8 = function(
        quant_src / "fp8.py",
        "Fp8Config",
        dict(QuantizationConfig=base, ACTIVATION_SCHEMES=["static", "dynamic"]),
    )
    raw = fp8_checkpoint()
    quant = fp8.from_config(raw["quantization_config"])
    _configure_target_quant(source, quant)
    parsed = text_config(raw)["quantization_config"]
    assert quant.ignored_layers == parsed["modules_to_not_convert"]
    assert quant.weight_block_size == [128, 128]
    assert quant.activation_scheme == "dynamic" and quant.is_checkpoint_fp8_serialized


@pytest.mark.upstream_source
def test_first_shard_dense_down_proj_gets_channelwise_scale(upstream_source_root):
    # Simulate vLLM restoring the raw quantization lists after HF config parsing.
    # A missing target mapper used to leave layer 0 without down_proj.weight_scale.
    source = upstream_source_root / "vllm/model_executor"
    matches = function(
        source / "layers/quantization/utils/quant_utils.py",
        "is_layer_skipped",
        dict(MappingProxyType=MappingProxyType),
    )
    raw = checkpoint()
    names = [
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
        "model.language_model.layers.26.self_attn.q_b_proj",
        "model.language_model.layers.54.self_attn.o_proj",
    ]
    raw["quantization_config"]["fp8_channelwise_layers"] = names
    parsed = text_config(raw)["quantization_config"]["fp8_channelwise_layers"]
    mapped = []
    _configure_target_quant(
        source,
        SimpleNamespace(
            apply_vllm_mapper=lambda rename: mapped.extend(rename.apply_list(names))
        ),
    )
    assert mapped == parsed
    assert mapped[-2:] == [
        "model.layers.26.self_attn.q_b_proj",
        "model.layers.54.self_attn.o_proj",
    ]
    scale = text_name("model.language_model.layers.0.mlp.down_proj.weight_scale")
    assert scale == "model.layers.0.mlp.down_proj.weight_scale"
    prefix = scale.removesuffix(".weight_scale")
    assert not matches(prefix, names, match_mode="substring")
    assert matches(prefix, mapped, match_mode="substring")
    assert matches(
        "model.layers.0.mlp.gate_up_proj",
        mapped,
        {"gate_up_proj": ["gate_proj", "up_proj"]},
        match_mode="substring",
    )
