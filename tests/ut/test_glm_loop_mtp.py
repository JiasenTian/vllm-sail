# SPDX-License-Identifier: Apache-2.0
"""Check GLM Loop's ownership of the physical NextN layer without a device."""

import importlib.util
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import pytest

from tests.support.source import PACKAGE_ROOT, function


@pytest.fixture
def build_draft(monkeypatch):
    class Predictor:
        def __init__(self, *, vllm_config, prefix):
            self.config = vllm_config.model_config.hf_config
            self.packed = dict(vllm_config.quant_config.packed_modules_mapping)
            layer = SimpleNamespace(
                shared_head=SimpleNamespace(head=object(), norm=object())
            )
            self.model = SimpleNamespace(
                embed_tokens=object(),
                layers={str(self.config.num_hidden_layers): layer},
            )

        def load_weights(self, weights):
            assert iter(weights) is weights
            self.seen = dict(weights)
            return set(self.seen)

    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.deepseek_mtp",
        SimpleNamespace(DeepSeekMTP=Predictor),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.utils",
        SimpleNamespace(WeightsMapper=SimpleNamespace),
    )
    spec = importlib.util.spec_from_file_location(
        "vllm_sail.models.glm_loop._test_mtp",
        PACKAGE_ROOT / "vllm_sail/models/glm_loop/mtp.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def build(count=1):
        config = SimpleNamespace(num_hidden_layers=78, num_nextn_predict_layers=count)
        return module.GlmLoopMTP(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=config),
                quant_config=SimpleNamespace(
                    packed_modules_mapping={"kept": ["other"]}
                ),
            )
        )

    return build


def test_draft_takes_only_physical_mtp_shards(build_draft):
    draft = build_draft()
    assert draft.hf_to_vllm_mapper.orig_to_new_prefix == {
        "model.language_model.": "model."
    }
    assert draft.packed == {
        "kept": ["other"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }
    prefix = "model.language_model.layers."
    ignored = [
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "loop_region_gate_1_1.weight",
        "model.visual.layers.78.weight",
        *(f"{prefix}{i}.eh_proj.weight" for i in (50, 77, 79, 106, 780)),
    ]
    assert all(draft.is_unused_checkpoint_weight(name) for name in ignored)
    suffixes = [
        "enorm.weight",
        "hnorm.weight",
        "eh_proj.weight",
        "shared_head.norm.weight",
        "self_attn.indexer.wk.weight_scale",
        "mlp.shared_experts.down_proj.weight_scale",
        "mlp.experts.1.up_proj.weight",
    ]
    values = {suffix: object() for suffix in suffixes}
    expected = {f"model.layers.78.{name}": value for name, value in values.items()}
    weights = [(name, object()) for name in ignored]
    weights.extend((f"{prefix}78.{name}", tensor) for name, tensor in values.items())
    assert draft.load_weights(iter(weights)) == set(expected)
    assert draft.seen == expected
    # An incremental scale reload may already carry the text-only prefix.
    key = "model.layers.78.self_attn.indexer.wk.weight_scale"
    assert draft.load_weights([(key, expected[key])]) == {key}


@pytest.mark.parametrize("count", [0, 2])
def test_draft_reserves_one_physical_mtp_slot(build_draft, count):
    with pytest.raises(ValueError, match="one physical MTP layer"):
        build_draft(count)


@pytest.mark.upstream_source
def test_pinned_loader_maps_draft_quantization_before_build(
    build_draft, upstream_source_root
):
    source = upstream_source_root / "vllm/model_executor"
    mapper = dataclass(
        function(
            source / "models/utils.py",
            "WeightsMapper",
            dict(__name__=__name__, field=field, replace=replace),
        )
    )
    configure = function(
        source / "model_loader/utils.py",
        "configure_quant_config",
        dict(SupportsQuant=type("SupportsQuant", (), {})),
    )
    model_cls = type(build_draft())
    model_cls.hf_to_vllm_mapper = mapper(**vars(model_cls.hf_to_vllm_mapper))
    # Include an already normalized entry to exercise a repeated mapping.
    names = [
        "model.language_model.layers.78.mlp.shared_experts.gate_proj",
        "model.language_model.layers.78.self_attn.q_a_proj",
        "model.layers.78.self_attn.indexer.wk",
    ]
    mapped = []
    quant = SimpleNamespace(
        apply_vllm_mapper=lambda rename: mapped.extend(rename.apply_list(names))
    )
    configure(quant, model_cls)
    assert mapped == [
        "model.layers.78.mlp.shared_experts.gate_proj",
        "model.layers.78.self_attn.q_a_proj",
        "model.layers.78.self_attn.indexer.wk",
    ]
    assert quant.packed_modules_mapping == model_cls.packed_modules_mapping


@pytest.mark.upstream_source
def test_pinned_mtp_rewrite_is_scoped_to_loop(upstream_source_root):
    from transformers import GlmMoeDsaConfig

    from vllm_sail.models.glm_loop.hf_config import GlmLoopTextConfig

    override = function(
        upstream_source_root / "vllm/config/speculative.py",
        "SpeculativeConfig.hf_config_override",
        {},
    )
    for cls, target, draft in (
        (GlmLoopTextConfig, "GlmLoopForCausalLM", "GlmLoopMTPModel"),
        (GlmMoeDsaConfig, "GlmMoeDsaForCausalLM", "DeepseekV32MTPModel"),
    ):
        config = cls(
            architectures=[target],
            num_hidden_layers=78,
            num_nextn_predict_layers=1,
            index_share_for_mtp_iteration=True,
        )
        result = override(config)
        assert result.architectures == [draft]
        assert result.model_type == "deepseek_mtp"
        assert result.num_hidden_layers == 78
        assert result.n_predict == 1
        assert result.index_share_for_mtp_iteration is True


@pytest.mark.upstream_source
def test_pinned_eagle_binds_target_vocab_but_keeps_draft_norm(
    build_draft, upstream_source_root, monkeypatch
):
    draft = build_draft()
    shared = draft.model.layers["78"].shared_head
    norm = shared.norm
    assert shared.head is None and draft.model.embed_tokens is None
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=object()), lm_head=object()
    )
    spec = SimpleNamespace(
        method="mtp",
        draft_model_config=object(),
        apply_draft_overrides=lambda config: config,
        draft_lm_head_quantization=None,
    )
    config = SimpleNamespace(speculative_config=spec, load_config=object())
    monkeypatch.setitem(
        sys.modules,
        "vllm.compilation.backends",
        SimpleNamespace(set_model_tag=lambda tag: nullcontext()),
    )
    source = upstream_source_root / "vllm/v1/worker/gpu/spec_decode/eagle/utils.py"
    scope = dict(
        nn=SimpleNamespace(ModuleDict=dict),
        PPMissingLayer=type("PPMissingLayer", (), {}),
        BaseLayerWithLoRA=type("BaseLayerWithLoRA", (), {}),
        get_draft_load_config=lambda config: config.load_config,
        get_model=lambda **kwargs: draft,
    )
    for name in (
        "_should_share",
        "maybe_share_target_embed",
        "get_target_lm_head",
        "share_target_lm_head",
        "load_eagle_model",
    ):
        function(source, name, scope)
    assert scope["load_eagle_model"](target, config) is draft
    assert draft.model.embed_tokens is target.model.embed_tokens
    assert shared.head is draft.lm_head is target.lm_head
    assert shared.norm is norm
