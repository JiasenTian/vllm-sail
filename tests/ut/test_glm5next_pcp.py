# SPDX-License-Identifier: Apache-2.0
"""Causal PCP layout and dispatch contracts independent of any accelerator."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from tests.support.modules import load_patch
from tests.support.source import function
from vllm_sail.models.glm5_next.pcp_layout import CausalLayout, plan_pool_rows

PATCH = "vllm_sail/patch/enhancement/attention/glm5next_pcp.py"
RUNTIME = "vllm_sail/models/glm5_next/pcp.py"


@pytest.mark.parametrize("size", [2, 4, 8])
def test_pool_plan_keeps_requests_separate(size):
    # A decode, unaligned continuations, an empty row, and long fresh prefills.
    starts = np.array([3, 2, 0, 1, 0, 17, 0], dtype=np.int32)
    lengths = np.array([1, 15, 0, 2, 35, 3, 1025], dtype=np.int32)
    rows = plan_pool_rows(starts, lengths, size)
    expected = []
    edges = []
    offset = 0
    for start, length in zip(starts.tolist(), lengths.tolist(), strict=False):
        pools = {}
        for i in range(length):
            pools.setdefault((start + i) // size, []).append(offset + i)
        partial = []
        for pool in pools.values():
            if len(pool) == size:
                expected.append(pool)
            else:
                partial.extend(pool)
        if partial:
            edges.append(partial)
        offset += length
    assert rows.complete.tolist() == expected
    assert [row[row >= 0].tolist() for row in rows.edges] == edges
    assert rows.edges.shape[1] <= 2 * (size - 1)


def test_pool_plan_exact_and_sharded_decode():
    full = plan_pool_rows(np.array([0, 4]), np.array([8, 4]), 4)
    assert full.complete.tolist() == [list(range(i, i + 4)) for i in (0, 4, 8)]
    assert full.edges.shape == (0, 0)
    decode = plan_pool_rows(np.array([3, 5, 8]), np.ones(3, dtype=int), 4)
    assert decode.complete.shape == (0, 4)
    assert decode.edges.tolist() == [[0], [1], [2]]


@pytest.mark.parametrize("idle", [False, True])
def test_restore_and_scatter_match_pcp_rank_padding(modules, idle):
    # Exercise the tensor operations with CPU torch when it is available.
    torch = pytest.importorskip("torch")
    if idle:
        gathered = torch.tensor([[9], [0]])
        local = torch.tensor([0])
        restore = torch.tensor([0])
        expected = [[0]]
        count = 0
    else:
        gathered = torch.tensor([[1], [2], [7], [0], [3], [4], [5], [6]])
        local = torch.tensor([0, 1, 6, 0])
        restore = torch.tensor([0, 1, 4, 5, 6, 7, 2])
        expected = [[1], [2], [7], [0]]
        count = 3
    gather = Mock(return_value=gathered)
    modules("vllm.distributed", get_pcp_group=lambda: NS(all_gather=gather))
    layout = CausalLayout(restore, local, count, None, None, None)
    local_values = gathered[-1:] if idle else gathered[:4]
    causal = layout.gather(local_values)
    assert causal.flatten().tolist() == ([9] if idle else list(range(1, 8)))
    assert layout.scatter(causal).tolist() == expected
    assert gather.call_count == 1


@pytest.mark.parametrize("int8", [False, True])
def test_pool_write_keeps_boundaries_and_tail_padding(modules, int8):
    torch = pytest.importorskip("torch")
    compress, update = Mock(), Mock()
    modules(
        "vllm_sail.attention.ops.mla_sparse_kpool",
        write_complete_int8_pools=compress,
        _decode_update_torch=update,
    )
    modules(
        "vllm.models.glm5next.nvidia.ops.kpool_compress",
        kpool_compress_and_write_cache=compress,
        kpool_decode_update_and_maybe_write_cache_batched=update,
    )
    # Request A starts at position 3, spans one pool boundary, includes
    # one complete pool and ends with 2 partial rows. Request B decodes.
    plan = plan_pool_rows(np.array([3, 7]), np.array([7, 1]), 4)
    layout = NS(
        gather=lambda values: values,
        complete=torch.from_numpy(plan.complete),
        edges=torch.from_numpy(plan.edges),
        positions=torch.tensor([3, 4, 5, 6, 7, 8, 9, 7]),
    )
    rows = torch.arange(8).view(8, 1)
    slots = torch.tensor([21, -1, -1, -1, 22, -1, -1, 99])
    layer = NS(
        k_cache=NS(kv_cache="cache"),
        tail_cache=NS(kv_cache="tail"),
        scale_fmt="ue8m0",
        head_dim=1,
    )
    write = function(RUNTIME, "_write_pools", {"torch": torch})
    write(
        layer, layout, rows, rows + 100, "ape", 4, slots, rows.flatten() + 10, int8=int8
    )
    assert ("write_mask" in compress.call_args.kwargs) == (not int8)
    assert ("round_scale" in update.call_args.kwargs) == (not int8)
    assert compress.call_args.args[1].flatten().tolist() == [1, 2, 3, 4]
    assert compress.call_args.args[2].flatten().tolist() == [101, 102, 103, 104]
    assert compress.call_args.args[4].tolist() == [22]
    assert update.call_args.args[2].tolist() == [[10, 15, 16], [17, -1, -1]]
    assert update.call_args.args[6].tolist() == [[21, -1, -1], [99, -1, -1]]
    assert update.call_args.args[7].tolist() == [[3, 8, 9], [7, -1, -1]]


def test_nope_skips_empty_collective_and_retains_explicit_row_count(modules):
    original = Mock()
    gather = Mock(return_value=(NS(shape=(8, 512)), "global slots"))
    modules("vllm.v1.attention.ops.pcp", maybe_gather_indexer_k=gather)
    call = function(
        "vllm_sail/patch/enhancement/attention/mla_attention.py",
        "_gather_latent_ppu",
        {
            "_gather_latent": original,
            "_mla_attention": NS(current_platform=NS(is_ppu=lambda: True)),
        },
    )
    empty = NS(shape=(4, 1, 0), new_empty=lambda shape: shape)
    latent, rope, slots = call("kv", empty, "slots", 1, True, True)
    assert (latent.shape, rope, slots) == ((8, 512), (8, 1, 0), "global slots")
    gather.assert_called_once_with(
        "kv", "slots", 1, True, pcp_shard_decode_requests=True
    )
    original.assert_not_called()
    call("kv", NS(shape=(4, 1, 64)), "slots", 1, True, True)
    call("kv", empty, "slots", None, True)
    call("kv", empty, "slots", 1, False)
    assert original.call_count == 3


def test_manager_only_selects_glm5next_on_ppu(modules):
    platform = NS(is_ppu=lambda: True)
    manager = object()
    original = Mock()
    cfg = NS(
        parallel_config=NS(prefill_context_parallel_size=2),
        model_config=NS(architecture="Glm5NextForConditionalGeneration"),
    )
    modules("vllm_sail.models.glm5_next.pcp", Glm5NextPCPManager=manager)
    namespace = {
        "_ARCHITECTURES": ("Glm5NextForConditionalGeneration", "Glm5NextForCausalLM"),
        "current_platform": platform,
        "_original_manager": original,
        "_pcp": NS(PCPManager=object),
        "_check_config": Mock(),
    }
    function(PATCH, "_enabled", namespace)
    call = function(PATCH, "_build_manager", namespace)
    call(cfg, "ppu", False)
    assert original.call_args.kwargs["cls"] is manager
    cfg.model_config.architecture = "GlmMoeDsaForCausalLM"
    call(cfg, "ppu", False)
    assert original.call_args.kwargs["cls"] is object
    cfg.model_config.architecture = "Glm5NextForCausalLM"
    cfg.parallel_config.prefill_context_parallel_size = 1
    call(cfg, "ppu", False)
    assert original.call_args.kwargs["cls"] is object
    cfg.parallel_config.prefill_context_parallel_size = 2
    platform.is_ppu = lambda: False
    call(cfg, "other", False)
    assert original.call_args.kwargs["cls"] is object
    namespace["_check_config"].assert_called_once()


@pytest.fixture
def runtime(modules):
    context = NS(attn_metadata=None)
    modules("torch")
    modules("vllm.forward_context", get_forward_context=lambda: context)
    modules(
        "vllm.models.glm5next.nvidia.model_state",
        Glm5NextModelState=type("State", (), {}),
    )
    modules("vllm.utils.torch_utils", async_tensor_h2d=lambda rows, device: rows)
    modules("vllm.v1.attention.backends.gdn_attn", GDNAttentionBackend=object)
    modules(
        "vllm.v1.attention.backends.mla.indexer",
        Glm5NextIndexerBackend=type("Index", (), {}),
        KpoolTailBackend=type("Tail", (), {}),
    )
    modules("vllm.v1.kv_cache_interface", MambaSpec=type("Mamba", (), {}))
    modules("vllm.v1.worker.gpu.input_batch", InputBatch=object)
    modules(
        "vllm.v1.worker.gpu.pcp_manager", PCPBatchMetadata=object, PCPManager=object
    )
    modules(
        "vllm_sail.models.glm5_next.pcp_layout",
        CausalLayout=CausalLayout,
        plan_pool_rows=plan_pool_rows,
    )
    return load_patch(RUNTIME), context


def test_split_metadata_retains_cache_group_ids_and_rank_one_slots(
    runtime, monkeypatch
):
    mod, _ = runtime
    state = mod.Glm5NextPCPState()
    state.device = "cpu"
    state.vllm_config = NS(model_config=NS(hf_text_config=NS(index_kpool=4)))
    original = NS(
        num_computed_tokens_np=np.array([0]),
        num_scheduled_tokens=np.array([7]),
        num_tokens=7,
        positions=np.arange(7),
    )
    batch = mod._Batch(
        original=original,
        tables="request blocks",
        slots="request slots",
        restore=np.array([0, 1, 4, 5, 6, 7, 2]),
        local=np.array([2, 3, 4, 5]),
        rank=1,
    )
    local = NS(pcp=batch, num_tokens=4, num_tokens_after_padding=4)

    def group(name, backend, spec=None):
        return NS(layer_names=[name], backend=backend, kv_cache_spec=spec)

    groups = [
        [group("mla", object), group("pool", mod.Glm5NextIndexerBackend)],
        [group("kda", mod.Glm5NextPCPBackend, mod.MambaSpec())],
        [group("tail", mod.KpoolTailBackend)],
    ]
    calls = []

    class Slots(np.ndarray):
        def index_select(self, dim, ids):
            assert dim == 0
            return self[ids]

    def prepare(self, view, mode, tables, slots, selected, config, **kwargs):
        calls.append((view, tables, slots, [len(row) for row in selected]))
        return {
            g.layer_names[0]: NS(slot_mapping=np.arange(8).view(Slots))
            for row in selected
            for g in row
        }

    monkeypatch.setattr(mod.Glm5NextModelState, "prepare_attn", prepare, raising=False)
    step = state.prepare_attn(local, None, "local blocks", "all slots", groups, None)
    assert calls[0] == (local, "local blocks", "all slots", [2, 0, 0])
    assert calls[1] == (original, "request blocks", "request slots", [0, 1, 1])
    assert set(step) == {"mla", "pool", "kda", "tail"}
    assert step["pool"].sail_pool_slots.tolist() == batch.restore.tolist()
    assert step["pool"].slot_mapping.tolist() == [4, 5, 6, 7]
    assert step["mla"].slot_mapping.tolist() == list(range(8))


def test_kda_reconstructs_before_recurrence_and_scatters_after(runtime):
    mod, ctx = runtime
    forward = Mock(return_value="output")
    # Dummy and warmup calls have no real PCP layout.
    assert mod.causal_kda(forward, "kda", "padded", "local pos") == "output"
    forward.assert_called_once_with("kda", "padded", "local pos")
    ctx.attn_metadata = mod._Step()
    ctx.attn_metadata.layout = NS(
        gather=Mock(return_value="causal"),
        scatter=Mock(return_value="local output"),
        positions="global pos",
    )
    assert mod.causal_kda(forward, "kda", "padded", "local pos") == "local output"
    forward.assert_called_with("kda", "causal", "global pos")
    ctx.attn_metadata.layout.scatter.assert_called_once_with("output")
    ctx.attn_metadata = {}
    with pytest.raises(RuntimeError, match="rank-local recurrent metadata"):
        mod.causal_kda(forward, "kda", "padded", "local pos")


def test_kpool_writes_once_and_scoring_keeps_local_q(runtime, monkeypatch):
    mod, ctx = runtime
    op = NS(
        k_cache=NS(prefix="pool"),
        tail_cache=NS(prefix="tail"),
        skip_k_cache_insert=False,
    )
    write = Mock()
    monkeypatch.setattr(mod, "_write_pools", write)
    ctx.attn_metadata = mod._Step(
        pool=NS(sail_pool_slots="ordered"), tail=NS(slot_mapping="ring")
    )
    layout = ctx.attn_metadata.layout = object()
    scorer = mod.kpool_scorer(op, "keys", "gates", "ape", 4)
    write.assert_called_once_with(
        op, layout, "keys", "gates", "ape", 4, "ordered", "ring", int8=False
    )
    assert scorer.skip_k_cache_insert and not op.skip_k_cache_insert
    assert scorer.k_cache is op.k_cache and scorer.tail_cache is op.tail_cache
    assert mod.kpool_scorer(scorer, None, None, None, 4) is scorer
    ctx.attn_metadata = mod._Step()
    assert mod.kpool_scorer(op, None, None, None, 4).skip_k_cache_insert
    assert write.call_count == 1
