# SPDX-License-Identifier: Apache-2.0
"""Causal PCP layout and dispatch contracts independent of any accelerator."""

from dataclasses import dataclass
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


class _Rows(np.ndarray):
    """Tensor operations used by the PCP row planner in the CPU-only suite."""

    def numel(self):
        return self.size

    def contiguous(self):
        return np.ascontiguousarray(self).view(_Rows)

    def index_select(self, dim, ids):
        return self.take(ids, axis=dim)

    def zero_(self):
        self.fill(0)

    def chunk(self, count, dim):
        return np.split(self, count, axis=dim)

    def long(self):
        return self.astype(np.int64)

    def clamp_min(self, minimum):
        return np.maximum(self, minimum)

    def masked_fill(self, mask, value):
        return np.where(mask, value, self)


@pytest.fixture
def row_ops():
    def tensor(values):
        return np.asarray(values).view(_Rows)

    return NS(
        tensor=tensor,
        from_numpy=tensor,
        arange=lambda n: tensor(np.arange(n)),
        cat=lambda values, dim: tensor(np.concatenate(values, axis=dim)),
    )


@pytest.mark.requires_runtime
@pytest.mark.parametrize("idle", [False, True])
def test_restore_and_scatter_match_pcp_rank_padding(modules, idle):
    _check_rank_padding(modules, idle, pytest.importorskip("torch"))


@pytest.mark.parametrize("idle", [False, True])
def test_rank_padding_without_runtime(modules, idle, row_ops):
    _check_rank_padding(modules, idle, row_ops)


def _check_rank_padding(modules, idle, torch):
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
    # Removing padding locally would leave the peers with mismatched shapes.
    with pytest.raises(RuntimeError, match="padded local batch"):
        layout.gather(local_values[:count])
    gather.assert_not_called()
    causal = layout.gather(local_values)
    assert layout.scatter(causal).tolist() == expected
    # Zeroing a padding row must not clobber the real token at index zero.
    assert causal.flatten().tolist() == ([9] if idle else list(range(1, 8)))
    assert gather.call_count == 1
    assert gather.call_args.kwargs == {"dim": 0}


@pytest.mark.requires_runtime
@pytest.mark.parametrize("int8", [False, True])
def test_pool_write_keeps_boundaries_and_tail_padding(modules, int8):
    _check_pool_writes(modules, int8, pytest.importorskip("torch"))


@pytest.mark.parametrize("int8", [False, True])
def test_pool_writes_without_runtime(modules, int8, row_ops):
    _check_pool_writes(modules, int8, row_ops)


def _check_pool_writes(modules, int8, torch):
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
    rows = torch.arange(8).reshape(8, 1)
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

    # Aligned chunks need no tail update. A negative destination skips a
    # non-owned pool, with the INT8 backend doing its own slot masking.
    compress.reset_mock()
    update.reset_mock()
    plan = plan_pool_rows(np.array([0]), np.array([8]), 4)
    layout.complete = torch.from_numpy(plan.complete)
    layout.edges = torch.from_numpy(plan.edges)
    write(layer, layout, rows, rows + 100, "ape", 4, slots, None, int8=int8)
    compress.assert_called_once()
    assert compress.call_args.args[4].tolist() == [-1, 99]
    if not int8:
        assert compress.call_args.kwargs["write_mask"].tolist() == [False, True]
    update.assert_not_called()

    # A decode at the end of a partial pool only goes through the tail ring.
    compress.reset_mock()
    plan = plan_pool_rows(np.array([3]), np.array([1]), 4)
    layout.complete = torch.from_numpy(plan.complete)
    layout.edges = torch.from_numpy(plan.edges)
    write(
        layer, layout, rows[:1], rows[:1] + 100, "ape", 4, slots[:1], rows[0], int8=int8
    )
    compress.assert_not_called()
    update.assert_called_once()
    assert update.call_args.args[6].tolist() == [[21]]
    assert update.call_args.args[7].tolist() == [[3]]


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
    latent, rope, slots = call(
        "kv", empty, "slots", 1, pcp_partitioned=True, pcp_shard_decode_requests=True
    )
    assert (latent.shape, rope, slots) == ((8, 512), (8, 1, 0), "global slots")
    gather.assert_called_once_with(
        "kv", "slots", 1, True, pcp_shard_decode_requests=True
    )
    original.assert_not_called()
    call("kv", NS(shape=(4, 1, 64)), "slots", 1, True, True)
    call("kv", empty, "slots", None, True)
    call("kv", empty, "slots", 1, False)
    assert original.call_count == 3


def test_missing_flash_model_installs_no_partial_hooks(modules, monkeypatch):
    import sys

    # An older installation may expose KDA but fail to import the model.
    modules("vllm.platforms", current_platform=object())
    modules("vllm.models.glm5next.common.kda", Glm5NextLinearAttention=object)
    monkeypatch.setitem(sys.modules, "vllm.models.glm5next.common.model", None)
    register = Mock()
    modules("vllm_sail.patch.utils", patch=register)
    load_patch(PATCH)
    register.assert_not_called()


@pytest.fixture
def flash_patch(modules):
    platform = NS(
        is_ppu=lambda: True,
        supports_fp8=lambda: True,
        is_device_capability=lambda cap: cap == 89,
    )
    cfg = NS(
        parallel_config=NS(
            prefill_context_parallel_size=2,
            tensor_parallel_size=2,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            use_ubatching=False,
        ),
        model_config=NS(
            architecture="Glm5NextForConditionalGeneration",
            enforce_eager=True,
            dtype="bf16",
            hf_text_config=NS(index_kpool=4, model_type="glm5_next_text"),
        ),
        compilation_config=NS(
            cudagraph_mode=NS(
                has_full_cudagraphs=lambda: True,
                has_piecewise_cudagraphs=lambda: True,
            ),
            use_breakable_cudagraph=True,
        ),
        cache_config=NS(
            enable_prefix_caching=False,
            use_replayssm=False,
            use_kda_recoverssm=False,
        ),
        speculative_config=None,
    )

    group = NS(world_size=2, rank_in_group=1, all_reduce=Mock(return_value="summed"))
    modules("vllm.distributed", get_pcp_group=lambda: group)
    splitter = modules(
        "vllm_sail.models.glm5_next.pcp_kda",
        partition_config=Mock(return_value="local config"),
        partition_weights=Mock(),
    )

    class Model:
        @classmethod
        def get_mamba_state_shape_from_config(cls, vllm_config):
            return vllm_config.parallel_config.tensor_parallel_size

        def get_model_state_cls(self):
            return "native state"

    class KDA:
        def __init__(self, config, vllm_config, prefix=""):
            self.prefix = prefix
            self.config = config
            # Upstream queries the backend from its constructor.
            self.backend = self.get_attn_backend()

        def get_attn_backend(self):
            return "native backend"

        def forward(self, hidden_states, positions):
            return self.prefix, hidden_states, positions

    def original(config, device, mm, block_tables=None, cls=None):
        if not config.model_config.enforce_eager:
            return NS(cls=cls, shard_decode_requests=True)
        return cls, device, block_tables

    modules("vllm.platforms", current_platform=platform)
    modules("vllm.models.glm5next.common.model", Glm5NextForCausalLM=Model)
    modules("vllm.models.glm5next.common.kda", Glm5NextLinearAttention=KDA)
    manager = modules(
        "vllm.v1.worker.gpu.pcp_manager",
        PCPManager=object,
        maybe_build_pcp_manager=original,
    )
    runtime = modules(
        "vllm_sail.models.glm5_next.pcp",
        Glm5NextPCPManager=type("Manager", (), {}),
        Glm5NextPCPState=type("State", (), {}),
        Glm5NextPCPBackend=type("Backend", (), {}),
        causal_kda=Mock(return_value="local"),
    )
    load_patch(PATCH)
    model = Model()
    model.vllm_config, model.specialized_decode_config = cfg, None
    return NS(
        cfg=cfg,
        platform=platform,
        manager=manager.maybe_build_pcp_manager,
        model=model,
        kda=KDA,
        group=group,
        splitter=splitter,
        runtime=runtime,
    )


@pytest.mark.parametrize("fp8", [False, True])
def test_flash_installed_manager_and_recurrent_path(flash_patch, fp8):
    f = flash_patch
    f.platform.supports_fp8 = lambda: fp8
    f.platform.is_device_capability = lambda cc: cc == (89 if fp8 else 80)
    assert f.manager(f.cfg, "ppu", False, "blocks") == (
        f.runtime.Glm5NextPCPManager,
        "ppu",
        "blocks",
    )
    assert f.model.get_model_state_cls() is f.runtime.Glm5NextPCPState
    layer = f.kda(None, f.cfg, "linear")
    assert layer.backend is f.runtime.Glm5NextPCPBackend
    assert layer.forward("hidden", "positions") == "local"
    original, *args = f.runtime.causal_kda.call_args.args
    assert args == [layer, "hidden", "positions"]
    assert original(*args) == "summed"
    f.group.all_reduce.assert_called_once_with(("linear", "hidden", "positions"))
    assert layer.config == "local config"
    f.splitter.partition_weights.assert_called_once_with(layer, 1, 2)
    assert f.model.get_mamba_state_shape_from_config(f.cfg) == 4
    assert f.cfg.parallel_config.tensor_parallel_size == 2
    f.group.world_size = 4
    with pytest.raises(RuntimeError, match="group does not match"):
        f.kda(None, f.cfg, "linear")
    with pytest.raises(NotImplementedError, match="two PCP manager"):
        f.manager(f.cfg, "ppu", False, cls=type("Other", (), {}))
    f.model.specialized_decode_config = object()
    with pytest.raises(NotImplementedError, match="specialized"):
        f.model.get_model_state_cls()


@pytest.mark.parametrize("other", ["arch", "pcp1", "platform"])
def test_flash_hooks_leave_unrelated_paths_alone(flash_patch, other):
    f = flash_patch
    if other == "arch":
        f.cfg.model_config.architecture = "GlmMoeDsaForCausalLM"
    elif other == "pcp1":
        f.cfg.parallel_config.prefill_context_parallel_size = 1
    else:
        f.platform.is_ppu = lambda: False
    assert f.manager(f.cfg, "dev", True) == (object, "dev", None)
    assert f.model.get_model_state_cls() == "native state"
    layer = f.kda(None, f.cfg, "linear")
    assert layer.backend == "native backend"
    assert layer.forward("h", "pos") == ("linear", "h", "pos")
    f.runtime.causal_kda.assert_not_called()
    f.group.all_reduce.assert_not_called()
    f.splitter.partition_weights.assert_not_called()
    assert f.model.get_mamba_state_shape_from_config(f.cfg) == 2


@pytest.mark.parametrize(
    "path,value,reason",
    [
        ("platform.is_device_capability", lambda cc: False, "810E"),
        ("cfg.parallel_config.pipeline_parallel_size", 2, "PP=DCP"),
        ("cfg.parallel_config.decode_context_parallel_size", 2, "PP=DCP"),
        ("cfg.parallel_config.use_ubatching", True, "microbatching"),
        ("cfg.cache_config.use_replayssm", True, "replay"),
        ("cfg.cache_config.use_kda_recoverssm", True, "replay"),
        ("cfg.cache_config.enable_prefix_caching", True, "prefix-caching"),
        ("cfg.speculative_config", object(), "speculative"),
        ("cfg.model_config.hf_text_config.index_kpool", 1, "pooled"),
    ],
)
def test_flash_pcp_rejects_unsafe_configs(flash_patch, path, value, reason):
    parent = flash_patch
    *parts, attribute = path.split(".")
    for part in parts:
        parent = getattr(parent, part)
    setattr(parent, attribute, value)
    with pytest.raises(NotImplementedError, match=reason):
        flash_patch.manager(flash_patch.cfg, "ppu", False)


def test_flash_rejects_multimodal_inputs(flash_patch):
    with pytest.raises(NotImplementedError, match="text-only"):
        flash_patch.manager(flash_patch.cfg, "ppu", True)


def test_flash_graph_manager_only_replicates_full_decode(flash_patch):
    f = flash_patch
    f.cfg.model_config.enforce_eager = False
    compilation = f.cfg.compilation_config
    manager = f.manager(f.cfg, "ppu", False)
    assert manager.cls is f.runtime.Glm5NextPCPManager
    assert manager.shard_decode_requests is False
    compilation.cudagraph_mode.has_full_cudagraphs = lambda: False
    assert f.manager(f.cfg, "ppu", False).shard_decode_requests
    compilation.use_breakable_cudagraph = False
    with pytest.raises(NotImplementedError, match="breakable"):
        f.manager(f.cfg, "ppu", False)


@pytest.fixture
def graph_layer(flash_patch, modules):
    f = flash_patch
    f.cfg.model_config.enforce_eager = False

    class Wrapper:
        def __init__(self, inner):
            self.mla_attn = inner

    modules("torch", bfloat16="bf16")
    modules("vllm.config", get_current_vllm_config=lambda: f.cfg)
    modules("vllm.model_executor.layers.mla", MultiHeadLatentAttentionWrapper=Wrapper)
    load_patch("vllm_sail/patch/enhancement/attention/glm_pcp_graph.py")
    f.wrapper = Wrapper
    f.layer = NS(
        use_pcp=True,
        use_sparse=True,
        kv_cache_dtype="auto",
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        pcp_shard_decode_requests=True,
        supports_sparse_pcp_cudagraph=False,
    )
    return f


@pytest.mark.parametrize("flash", [True, False])
def test_graph_capability_is_per_instance(graph_layer, flash):
    f = graph_layer
    other = NS(**vars(f.layer))
    if not flash:
        f.cfg.model_config.architecture = "GlmMoeDsaForCausalLM"
        f.cfg.model_config.hf_text_config.model_type = "glm_moe_dsa"
        f.layer.qk_rope_head_dim = 64
        f.platform.is_device_capability = lambda cap: cap == 80
    layer = f.wrapper(f.layer).mla_attn
    assert layer.supports_sparse_pcp_cudagraph
    assert layer.pcp_shard_decode_requests is (not flash)
    assert not other.supports_sparse_pcp_cudagraph
    assert other.pcp_shard_decode_requests


@pytest.mark.parametrize(
    "path,value",
    [
        ("platform.is_ppu", lambda: False),
        ("platform.is_device_capability", lambda cap: False),
        ("layer.use_pcp", False),
        ("layer.use_sparse", False),
        ("layer.kv_cache_dtype", "fp8_ds_mla"),
        ("layer.kv_lora_rank", 256),
        ("layer.qk_rope_head_dim", 64),
        ("cfg.parallel_config.decode_context_parallel_size", 2),
        ("cfg.parallel_config.pipeline_parallel_size", 2),
        ("cfg.parallel_config.use_ubatching", True),
        ("cfg.model_config.enforce_eager", True),
        ("cfg.model_config.dtype", "fp16"),
        ("cfg.model_config.architecture", "Other"),
        ("cfg.model_config.hf_text_config.model_type", "other"),
        ("cfg.compilation_config.use_breakable_cudagraph", False),
        ("cfg.speculative_config", object()),
    ],
)
def test_graph_capability_does_not_leak(graph_layer, path, value):
    parent = graph_layer
    *parts, attr = path.split(".")
    for part in parts:
        parent = getattr(parent, part)
    setattr(parent, attr, value)
    layer = graph_layer.wrapper(graph_layer.layer).mla_attn
    assert not layer.supports_sparse_pcp_cudagraph
    assert layer.pcp_shard_decode_requests


def test_invalid_pool_size():
    with pytest.raises(ValueError, match="index_kpool"):
        plan_pool_rows(np.array([0]), np.array([1]), 1)


@pytest.fixture
def runtime(modules):
    context = NS(attn_metadata=None)
    modules("torch")
    modules(
        "vllm.compilation.breakable_cudagraph", eager_break_during_capture=lambda fn: fn
    )
    modules(
        "vllm.config", CUDAGraphMode=NS(NONE="NONE", PIECEWISE="PIECEWISE", FULL="FULL")
    )
    modules(
        "vllm.forward_context",
        get_forward_context=lambda: context,
        in_piecewise_cudagraph=lambda: getattr(context, "piecewise", False),
    )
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

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Metadata:
        global_num_tokens: int | None = None
        global_query_lens_np: object = None
        global_seq_lens_cpu_upper_bound_np: object = None
        dcp_local_seq_lens_cpu_upper_bound: object = None

    class Manager:
        def prepare_attn(self, input_batch):
            return "local", "local slots"

    modules(
        "vllm.v1.worker.gpu.pcp_manager", PCPBatchMetadata=Metadata, PCPManager=Manager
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
    local = NS(
        pcp=batch,
        num_tokens=4,
        num_tokens_after_padding=4,
        num_reqs=1,
        is_prefilling_np=np.array([True]),
    )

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


@pytest.mark.parametrize("count", [3, 4])
def test_piecewise_mixed_batch_passes_real_flags_to_hybrid_state(
    runtime, monkeypatch, count
):
    mod, _ = runtime
    state = mod.Glm5NextPCPState()
    state.device = "cpu"
    state.vllm_config = NS(model_config=NS(hf_text_config=NS(index_kpool=4)))
    flags = np.zeros(8, dtype=bool)
    flags[1:count] = True
    original = NS(
        num_computed_tokens_np=np.zeros(count, dtype=np.int32),
        num_scheduled_tokens=np.ones(count, dtype=np.int32),
        num_tokens=count,
        positions=np.arange(count),
    )
    meta = mod._Batch(
        original=original,
        tables=None,
        slots=None,
        restore=None,
        local=None,
        rank=0,
    )
    local = NS(pcp=meta, num_reqs=count, num_tokens=count, is_prefilling_np=flags)
    views = []

    def prepare(self, view, *args, **kwargs):
        if view is not original:
            # Mirror MambaHybridModelState's real-row assignment.
            mask = np.zeros(count, dtype=bool)
            mask[: view.num_reqs] = view.is_prefilling_np
            assert mask.tolist() == [False] + [True] * (count - 1)
        views.append(view)
        return {}

    monkeypatch.setattr(mod.Glm5NextModelState, "prepare_attn", prepare, raising=False)
    state.prepare_attn(local, "PIECEWISE", None, None, [], None)
    assert views[0] is not local and views[0].pcp is meta
    assert views[1] is original
    assert local.is_prefilling_np is flags and len(flags) == 8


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


def test_pcp_manager_preserves_global_rows_and_local_tables(runtime):
    mod, _ = runtime
    manager = mod.Glm5NextPCPManager()
    manager.global_batch = NS(idx_mapping="ids", num_reqs_after_padding=2, num_tokens=3)
    manager._block_tables = NS(gather_block_tables=Mock(return_value=("full",)))
    manager._global_batch_slot_mappings = np.array([[4, 5, 6, -1]])
    manager._hidden_restore_idx = np.array([0, 2, 1])
    manager._local_gather_idx = np.array([1, 0])
    manager.pcp_rank = 1
    batch = NS(
        pcp=NS(
            global_num_tokens=3,
            global_query_lens_np=np.array([3]),
            global_seq_lens_cpu_upper_bound_np=np.array([7]),
        )
    )
    assert manager.prepare_attn(batch) == ("local", "local slots")
    manager._block_tables.gather_block_tables.assert_called_once_with("ids", 2)
    assert batch.pcp.original is manager.global_batch
    assert batch.pcp.tables == ("full",)
    assert batch.pcp.slots.tolist() == [[4, 5, 6]]
    assert batch.pcp.rank == 1
    assert batch.pcp.restore is manager._hidden_restore_idx
    assert batch.pcp.local is manager._local_gather_idx
    assert mod.Glm5NextPCPBackend.supports_pcp()


def test_pool_requires_causal_metadata_and_tail(runtime):
    mod, ctx = runtime
    op = NS(skip_k_cache_insert=False, tail_cache=None)
    ctx.attn_metadata = {}
    with pytest.raises(RuntimeError, match="causal batch"):
        mod.kpool_scorer(op, "k", "g", "ape", 4)
    ctx.attn_metadata = mod._Step()
    ctx.attn_metadata.layout = object()
    with pytest.raises(RuntimeError, match="tail cache"):
        mod.kpool_scorer(op, "k", "g", "ape", 4)


@pytest.fixture
def decode_views(runtime, monkeypatch):
    mod, _ = runtime
    state = mod.Glm5NextPCPState()
    state.vllm_config = NS(scheduler_config=NS(max_num_batched_tokens=16))
    groups = [
        [
            NS(
                backend=mod.Glm5NextIndexerBackend,
                layer_names=["pool"],
                kv_cache_spec=None,
            )
        ]
    ]
    local = NS(
        pcp=None,
        has_prefill=False,
        num_tokens=3,
        num_tokens_after_padding=4,
        num_reqs=3,
        is_prefilling_np=np.zeros(4, dtype=bool),
    )

    class Slots(np.ndarray):
        def new_empty(self, size):
            return np.empty(size, dtype=self.dtype).view(type(self))

        def copy_(self, new):
            self[:] = new
            return self

    views = []

    def prepare(self, view, mode, tables, slots, selected, config, **kwargs):
        views.append(slots.shape)
        assert view.pcp is local.pcp
        if view.pcp is not None:
            assert view is not local
            assert view.is_prefilling_np.shape == (3,)
            assert view.num_tokens_after_padding == 4
        if not selected[0]:
            return {}
        return {"pool": NS(slot_mapping=slots[0].copy().view(Slots))}

    monkeypatch.setattr(mod.Glm5NextModelState, "prepare_attn", prepare, raising=False)

    def run(mode, capture, offset=None):
        # PCPManager fills the entire dummy mapping with PAD_SLOT_ID.
        slots = (
            np.full((1, 8), -1) if offset is None else np.arange(8)[None, :] + offset
        )
        return state.prepare_attn(
            local, mode, None, slots, groups, None, for_capture=capture
        )

    return local, run, views


@pytest.fixture(
    params=[
        # Capture warmup passes NONE. DP idle steps and probe_forward pass
        # the active mode and re-stage the captured buffers for FULL.
        pytest.param(("NONE", False), id="piecewise-warmup"),
        pytest.param(("NONE", True), id="full-warmup"),
        pytest.param(("PIECEWISE", False), id="piecewise-dummy"),
        pytest.param(("FULL", True), id="full-restage"),
    ]
)
def dummy_mode(request):
    return request.param


def test_dummy_preserves_empty_pcp_marker(runtime, decode_views, dummy_mode):
    mod, _ = runtime
    local, run, views = decode_views
    marker = local.pcp = mod.PCPBatchMetadata()
    mode, full = dummy_mode
    step = run(mode, full, 0)
    assert step.native_decode is full and step.layout is None
    assert local.pcp is marker and local.is_prefilling_np.shape == (4,)
    # The indexer sees all ranks. The causal view needs padded rows only
    # for FULL capture and re-staging.
    count = 4 if full else 3
    assert views == [(1, 8), (1, count)]
    assert step["pool"].slot_mapping.tolist() == list(range(count))


@pytest.mark.parametrize(
    "field",
    [
        "global_num_tokens",
        "global_query_lens_np",
        "global_seq_lens_cpu_upper_bound_np",
        "dcp_local_seq_lens_cpu_upper_bound",
        "has_prefill",
    ],
)
def test_dummy_rejects_nonempty_pcp_marker(runtime, decode_views, dummy_mode, field):
    mod, _ = runtime
    local, run, views = decode_views
    mode, full = dummy_mode
    local.has_prefill = field == "has_prefill"
    # A zero count on an idle rank is not the absent count of a dummy batch.
    value = 0 if field == "global_num_tokens" else np.array([1, 1, 1])
    local.pcp = mod.PCPBatchMetadata(**({} if local.has_prefill else {field: value}))
    reason = "replicated decode" if full else "causal batch"
    with pytest.raises(RuntimeError, match=reason):
        run(mode, full, 0)
    assert not views


def test_live_full_replay_rejects_empty_pcp_marker(runtime, decode_views):
    mod, _ = runtime
    local, run, views = decode_views
    local.pcp = mod.PCPBatchMetadata()
    with pytest.raises(RuntimeError, match="replicated decode"):
        run("FULL", False, 0)
    assert not views


def test_full_dummy_overwrites_previous_replay_slots(runtime, decode_views):
    mod, _ = runtime
    local, run, _ = decode_views
    local.pcp = mod.PCPBatchMetadata()
    captured = run("NONE", True)["pool"].slot_mapping
    local.pcp = NS(global_num_tokens=3)
    run("FULL", False, 10)
    assert captured.tolist() == [10, 11, 12, 13]
    local.pcp = mod.PCPBatchMetadata()
    idle = run("FULL", True)["pool"].slot_mapping
    assert idle.ctypes.data == captured.ctypes.data
    assert captured.tolist() == [-1] * 4
    local.pcp = NS(global_num_tokens=3)
    run("FULL", False, 20)
    assert captured.tolist() == [20, 21, 22, 23]


def test_full_decode_reuses_capture_slots_across_replays(runtime, decode_views):
    mod, ctx = runtime
    local, run, views = decode_views
    warmup = run(None, False, 0)
    assert not warmup.native_decode and views[-1] == (1, 3)
    capture = run(None, True, 0)
    original = capture["pool"].slot_mapping
    assert original.tolist() == [0, 1, 2, 3]
    assert views[-2:] == [(1, 8), (1, 4)]
    local.pcp = NS(global_num_tokens=3)
    replay = ctx.attn_metadata = run("FULL", False, 10)
    assert local.is_prefilling_np.shape == (4,)
    assert replay.native_decode and replay.layout is None
    assert replay["pool"].slot_mapping.ctypes.data == original.ctypes.data
    assert original.tolist() == [10, 11, 12, 13]
    layer = NS(skip_k_cache_insert=False)
    assert mod.kpool_scorer(layer, None, None, None, 4) is layer
    local.has_prefill = True
    with pytest.raises(RuntimeError, match="replicated decode"):
        run("FULL", False, 0)
    local.has_prefill = False
    local.pcp.global_num_tokens = 4
    with pytest.raises(RuntimeError, match="replicated decode"):
        run("FULL", False, 0)
    with pytest.raises(RuntimeError, match="causal batch"):
        run("PIECEWISE", False, 0)


def test_piecewise_kda_resolves_live_layout_into_capture_buffer(runtime, monkeypatch):
    mod, ctx = runtime
    ctx.piecewise = True
    out = NS(copy_=Mock())
    monkeypatch.setattr(mod.torch, "empty_like", lambda _: out, raising=False)
    forward = Mock(return_value="warmup")
    assert mod.causal_kda(forward, "kda", "hidden", "positions") is out
    out.copy_.assert_called_with("warmup")
    ctx.attn_metadata = mod._Step()
    ctx.attn_metadata.layout = NS(
        gather=Mock(return_value="ordered"),
        positions="full positions",
        scatter=Mock(return_value="scattered"),
    )
    mod._causal_kda_into(forward, "kda", "hidden", "positions", out)
    forward.assert_called_with("kda", "ordered", "full positions")
    out.copy_.assert_called_with("scattered")
