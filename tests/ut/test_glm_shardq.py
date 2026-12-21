# SPDX-License-Identifier: Apache-2.0
"""BF16 ShardQ gates and builder behavior without a device runtime."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.source import function

PATCH = "vllm_sail/patch/enhancement/attention/glm_shardq.py"


class FlashImpl:
    supports_shardq = True


@pytest.fixture
def case(monkeypatch):
    platform = NS(is_ppu=lambda: True, is_device_capability=lambda cc: cc == 89)
    config = NS(
        attention_config=NS(sparse_mla_shard_q=True),
        parallel_config=NS(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        compilation_config=NS(cudagraph_mode=NS(mixed_mode=lambda: "NONE")),
        model_config=NS(
            dtype="bf16",
            hf_text_config=NS(model_type="glm_moe_dsa", num_hidden_layers=78),
        ),
    )
    layer = NS(
        impl=FlashImpl(),
        num_heads=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_cache_dtype="auto",
        use_sparse=True,
        use_shardq=False,
        hisparse_cache=None,
        layer_name="model.layers.77.self_attn",
        indexer=NS(indexer_op=NS(k_cache=NS(head_dim=128))),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.utils",
        NS(extract_layer_index=lambda name: int(name.split(".")[2])),
    )
    ns = dict(
        FlashMLASparseImpl=FlashImpl,
        torch=NS(bfloat16="bf16"),
        CUDAGraphMode=NS(FULL="FULL"),
        get_current_vllm_config=lambda: config,
        current_platform=platform,
        mla=NS(allocate_shardq_buffers=Mock()),
        _init=Mock(),
    )
    function(PATCH, "_glm_shardq_enabled", ns)
    function(PATCH, "_eligible", ns)
    function(PATCH, "init_mla", ns)
    return NS(layer=layer, config=config, **ns)


@pytest.mark.parametrize("tp", [2, 4, 8, 16])
@pytest.mark.parametrize("cap", [80, 89])
def test_standard_uses_native_workspace_and_indexer(case, tp, cap):
    case.current_platform.is_device_capability = lambda cc: cc == cap
    case.config.parallel_config.tensor_parallel_size = tp
    layer = case.layer
    layer.num_heads = 64 // tp
    case.init_mla(layer, shardq_eligible=False)
    case._init.assert_called_once_with(layer, shardq_eligible=False)
    case.mla.allocate_shardq_buffers.assert_called_once_with(
        case.config, 64 // tp, 576, 512, "bf16", "bf16"
    )
    assert layer.use_shardq and layer.impl.use_shardq
    cache = layer.indexer.indexer_op.k_cache
    assert cache.use_shardq and cache.shardq_layer_name == layer.layer_name
    assert layer.shardq_index_entry_bytes == 128


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("eligible", [True, False])
def test_flash_respects_public_switch_and_backbone_opt_in(case, eligible, enabled):
    case.config.attention_config.sparse_mla_shard_q = enabled
    case.config.model_config.hf_text_config.model_type = "glm5_next_text"
    case.layer.qk_rope_head_dim = 0
    case.layer.indexer = None
    case.init_mla(case.layer, shardq_eligible=eligible)
    assert case.layer.use_shardq is (enabled and eligible)
    if enabled and eligible:
        case.mla.allocate_shardq_buffers.assert_called_once_with(
            case.config, 8, 512, 512, "bf16", "bf16"
        )
    else:
        case.mla.allocate_shardq_buffers.assert_not_called()


@pytest.mark.parametrize("model_type", ["deepseek_v32", "kimi_k3", "hy_v4", None])
def test_non_glm_does_not_require_glm_layer_attributes(case, model_type):
    case.config.model_config.hf_text_config = NS(model_type=model_type)
    layer = NS(use_sparse=True, use_shardq=False)
    case.init_mla(layer, shardq_eligible=True)
    case._init.assert_called_once_with(layer, shardq_eligible=True)
    case.mla.allocate_shardq_buffers.assert_not_called()
    assert vars(layer) == {"use_sparse": True, "use_shardq": False}


def test_native_shardq_keeps_its_workspace_and_indexer(case):
    case.layer.use_shardq = case.layer.impl.use_shardq = True
    case.init_mla(case.layer, shardq_eligible=True)
    case.mla.allocate_shardq_buffers.assert_not_called()
    assert case.layer.use_shardq and case.layer.impl.use_shardq
    assert vars(case.layer.indexer.indexer_op.k_cache) == {"head_dim": 128}


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("current_platform.is_ppu", lambda: False),
        ("current_platform.is_device_capability", lambda cc: cc == 90),
        ("config.parallel_config.prefill_context_parallel_size", 2),
        ("config.parallel_config.decode_context_parallel_size", 2),
        ("config.parallel_config.tensor_parallel_size", 1),
        ("config.parallel_config.use_ubatching", True),
        ("config.attention_config.sparse_mla_shard_q", False),
        ("config.compilation_config.cudagraph_mode.mixed_mode", lambda: "FULL"),
        ("config.model_config.hf_text_config.model_type", "other"),
        ("config.model_config.dtype", "fp16"),
        ("layer.layer_name", "model.layers.78.self_attn"),
        ("layer.kv_cache_dtype", "fp8_ds_mla"),
        ("layer.kv_cache_dtype", "nvfp4_ds_mla"),
        ("layer.kv_cache_dtype", "float16"),
        ("layer.impl.supports_shardq", False),
        ("layer.kv_lora_rank", 256),
        ("layer.qk_rope_head_dim", 0),
        ("layer.hisparse_cache", object()),
        ("layer.impl", object()),
        ("layer.use_sparse", False),
        ("layer.num_heads", 16),
    ],
)
def test_unsupported_config_keeps_original_path(case, path, value):
    target = case
    *parts, field = path.split(".")
    for part in parts:
        target = getattr(target, part)
    setattr(target, field, value)
    case.init_mla(case.layer)
    case._init.assert_called_once()
    case.mla.allocate_shardq_buffers.assert_not_called()
    assert not case.layer.use_shardq
    assert not hasattr(case.layer.impl, "use_shardq")
    assert vars(case.layer.indexer.indexer_op.k_cache) == {"head_dim": 128}


@pytest.mark.parametrize(
    "model_type,ppu,shard,fp8,enabled,expected",
    [
        ("glm_moe_dsa", True, True, False, True, "common"),
        ("glm5_next_text", True, True, False, True, "common"),
        ("glm_moe_dsa", True, False, False, True, "upstream"),
        ("glm5_next_text", False, True, False, True, "upstream"),
        ("glm_moe_dsa", True, True, True, True, "upstream"),
        ("glm_moe_dsa", True, True, False, False, "upstream"),
        ("glm5_next_text", True, True, False, False, "upstream"),
        ("deepseek_v32", True, True, False, True, "upstream"),
        ("kimi_k3", True, True, False, True, "upstream"),
        ("hy_v4", True, True, False, True, "upstream"),
        (None, True, True, False, True, "upstream"),
    ],
)
def test_only_glm_sharded_bf16_skips_fp8_local_builder(
    case, model_type, ppu, shard, fp8, enabled, expected
):
    case.config.model_config.hf_text_config.model_type = model_type
    case.config.attention_config.sparse_mla_shard_q = enabled

    class Common:
        def build(self, prefix, metadata):
            return "common", prefix, metadata

    class Flash(Common):
        vllm_config = case.config
        use_shardq = shard
        use_fp8_kv_cache = fp8

    build = function(
        PATCH,
        "build_metadata",
        dict(
            _glm_shardq_enabled=case._glm_shardq_enabled,
            FlashMLASparseMetadataBuilder=Flash,
            current_platform=NS(is_ppu=lambda: ppu),
            _build=lambda self, *args: ("upstream", *args),
        ),
    )
    assert build(Flash(), 12, 34) == (expected, 12, 34)
