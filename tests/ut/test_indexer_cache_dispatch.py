# SPDX-License-Identifier: Apache-2.0
"""Run the indexer dispatch body without torch, vLLM or a device.

Device tests cover the imported module, cache bytes and real consumers.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from tests.support.modules import load_patch
from tests.support.source import function


@pytest.mark.parametrize("shard_decode", [False, True])
def test_pcp_profile_reserves_workspace_without_gathering_keys(
    modules, monkeypatch, shard_decode
):
    """Profile before the PCP group exists, passing both flags to the fake op."""
    ns = SimpleNamespace
    group, gather, workspace = Mock(), Mock(), Mock()
    modules("torch", Tensor=object, dtype=object, uint8="uint8", empty=Mock())
    modules("vllm.envs", VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1)
    modules(
        "vllm.compilation.breakable_cudagraph", eager_break_during_capture=lambda f: f
    )
    modules("vllm.distributed.parallel_state", get_pcp_group=group)
    modules("vllm.forward_context", get_forward_context=lambda: ns(attn_metadata=None))
    modules("vllm.logger", init_logger=Mock())
    modules(
        "vllm.platforms",
        current_platform=ns(is_cuda_alike=lambda: False, is_ppu=lambda: False),
    )
    modules("vllm.triton_utils", tl=ns(constexpr=object), triton=ns(jit=lambda f: f))
    modules("vllm.utils.torch_utils", LayerNameType=str, _resolve_layer_name=str)
    modules("vllm.v1.attention.backends.mla.indexer", DeepseekV32IndexerMetadata=ns)
    modules(
        "vllm.v1.attention.ops.common", pack_seq_triton=Mock(), unpack_seq_triton=Mock()
    )
    modules("vllm.v1.attention.ops.pcp", maybe_gather_indexer_k=gather)
    modules("vllm.v1.worker.workspace", current_workspace_manager=lambda: workspace)
    modules(
        "vllm_sail.utils.deep_select",
        can_use_deep_select=Mock(),
        deep_select_topk=Mock(),
        warn_deep_select_fallback=Mock(),
    )
    ops = load_patch("vllm_sail/attention/ops/mla_sparse.py")
    fake = Mock(wraps=ops.ppu_sparse_attn_indexer_fake)
    monkeypatch.setattr(ops, "ppu_sparse_attn_indexer_fake", fake)
    topk = object()
    result = ops.ppu_sparse_attn_indexer(
        ns(device="cpu"),
        "indexer",
        object(),
        ns(dtype="fp8"),
        None,
        None,
        object(),
        128,
        "ue8m0",
        2,
        128,
        64,
        32,
        topk,
        False,
        use_pcp=True,
        pcp_shard_decode_requests=shard_decode,
    )
    assert result is topk
    assert fake.call_args.args[-2:] == (True, shard_decode)
    workspace.get_simultaneous.assert_called_once_with(
        ((32, 128), "fp8"),
        ((32, 4), "uint8"),
        ((ops.RADIX_TOPK_WORKSPACE_SIZE,), "uint8"),
    )
    group.assert_not_called()
    gather.assert_not_called()


@pytest.mark.parametrize("q_dtype", ["int8", "float8_e4m3fn"])
@pytest.mark.parametrize("skip_insert", [False, True])
def test_writer_dispatch_and_speculative_padding(q_dtype, skip_insert):
    layer = "model.layers.0.self_attn.indexer.k_cache"
    slots = SimpleNamespace(shape=(3,))
    metadata = SimpleNamespace(
        slot_mapping=slots,
        num_decodes=0,
        num_prefills=0,
        num_decode_tokens=0,
    )
    int8_writer, fp8_writer = Mock(), Mock()
    namespace = {
        "torch": SimpleNamespace(int8="int8"),
        "get_forward_context": lambda: SimpleNamespace(attn_metadata={layer: metadata}),
        "_resolve_layer_name": lambda name: name,
        "DeepseekV32IndexerMetadata": SimpleNamespace,
        "indexer_k_quant_and_cache_int8": int8_writer,
        "ops": SimpleNamespace(indexer_k_quant_and_cache=fp8_writer),
    }
    indexer = function(
        "vllm_sail/attention/ops/mla_sparse.py", "ppu_sparse_attn_indexer", namespace
    )
    k, topk = MagicMock(), MagicMock()
    cache, weights = object(), object()
    result = indexer(
        SimpleNamespace(shape=(5, 1)),
        layer,
        cache,
        SimpleNamespace(dtype=q_dtype),
        None,
        k,
        weights,
        128,
        "ue8m0",
        2,
        128,
        32,
        32,
        topk,
        skip_insert,
    )

    assert result is topk
    k.__getitem__.assert_called_once_with(slice(None, 3))
    topk.__setitem__.assert_called_once_with(slice(None, 5), -1)
    if skip_insert:
        int8_writer.assert_not_called()
        fp8_writer.assert_not_called()
    elif q_dtype == "int8":
        int8_writer.assert_called_once_with(
            k.__getitem__.return_value, cache, slots, 128
        )
        fp8_writer.assert_not_called()
    else:
        fp8_writer.assert_called_once_with(
            k.__getitem__.return_value, cache, slots, 128, "ue8m0"
        )
        int8_writer.assert_not_called()


@pytest.mark.parametrize("draft,rows", [(False, 4), (False, 8), (True, 4)])
@pytest.mark.parametrize("q_dtype", ["int8", "float8_e4m3fn"])
def test_pcp_indexer_writes_gathered_keys_and_matching_slots(draft, rows, q_dtype):
    """An unexpanded MTP draft trims padding, an expanded step keeps it."""
    ns = SimpleNamespace
    layer = "model.layers.0.self_attn.indexer.k_cache"
    slots = ns(shape=(2 if draft else 8,))
    metadata = ns(
        slot_mapping=slots,
        num_decodes=2 if draft else 0,
        num_prefills=0,
        num_decode_tokens=2 if draft else 0,
        pcp_partitioned=not draft,
    )
    cache, cache_k, cache_slots = object(), object(), object()
    gather = Mock(return_value=(cache_k, cache_slots))
    writer = Mock(side_effect=StopIteration)
    group = Mock(return_value=ns(world_size=2))
    indexer = function(
        "vllm_sail/attention/ops/mla_sparse.py",
        "ppu_sparse_attn_indexer",
        {
            "torch": ns(int8="int8"),
            "get_forward_context": lambda: ns(attn_metadata={layer: metadata}),
            "_resolve_layer_name": lambda name: name,
            "DeepseekV32IndexerMetadata": ns,
            "ops": ns(indexer_k_quant_and_cache=writer),
            "indexer_k_quant_and_cache_int8": writer,
            "get_pcp_group": group,
            "maybe_gather_indexer_k": gather,
        },
    )
    k = MagicMock(shape=(rows, 128))
    with pytest.raises(StopIteration):
        indexer(
            ns(shape=(rows, 1)),
            layer,
            cache,
            ns(dtype=q_dtype),
            None,
            k,
            object(),
            128,
            "ue8m0",
            2,
            128,
            32,
            32,
            MagicMock(),
            False,
            use_pcp=True,
            pcp_shard_decode_requests=True,
        )
    assert group.call_count == int(not draft)
    k.__getitem__.assert_called_once_with(slice(None, 2 if draft else 4))
    if draft:
        gather.assert_not_called()
        cache_k, cache_slots = k.__getitem__.return_value, slots
    else:
        gather.assert_called_once_with(
            k.__getitem__.return_value,
            slots,
            metadata.num_decode_tokens,
            True,
            pcp_shard_decode_requests=True,
        )
    extra = () if q_dtype == "int8" else ("ue8m0",)
    writer.assert_called_once_with(cache_k, cache, cache_slots, 128, *extra)
