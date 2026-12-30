# SPDX-License-Identifier: Apache-2.0
"""PCP for the text backbone of GLM-5.3-Flash on M890 and 810E.

MLA queries, Kpool scoring and MoE stay partitioned. KDA is recurrent:
each PCP peer runs the causal sequence for its own subset of heads.
Only K and gate scores are exchanged for the pooled indexer's writes.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.models.glm5next.nvidia.model_state import Glm5NextModelState
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.attention.backends.mla.indexer import (
    Glm5NextIndexerBackend,
    KpoolTailBackend,
)
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.pcp_manager import PCPBatchMetadata, PCPManager

from vllm_sail.models.glm5_next.pcp_layout import CausalLayout, plan_pool_rows


class Glm5NextPCPBackend(GDNAttentionBackend):
    """Only GLM's head-sharded KDA implementation opts in to PCP."""

    @classmethod
    def supports_pcp(cls) -> bool:
        return True


@dataclass(frozen=True, slots=True, kw_only=True)
class _Batch(PCPBatchMetadata):
    original: InputBatch
    tables: tuple[torch.Tensor, ...]
    slots: torch.Tensor
    restore: torch.Tensor
    local: torch.Tensor
    rank: int


class Glm5NextPCPManager(PCPManager):
    """Carry both views of this batch through the regular MRV2 interface."""

    def prepare_attn(self, input_batch):
        tables, slots = super().prepare_attn(input_batch)
        original = self.global_batch
        meta = input_batch.pcp
        assert meta is not None
        assert self._block_tables is not None
        assert self._global_batch_slot_mappings is not None
        assert self._hidden_restore_idx is not None
        assert self._local_gather_idx is not None
        # PCP's tables use separate storage. The runner's ordinary tables
        # are available for the unsplit request rows, including idle peers.
        original_tables = self._block_tables.gather_block_tables(
            original.idx_mapping, original.num_reqs_after_padding
        )
        input_batch.pcp = _Batch(
            global_num_tokens=meta.global_num_tokens,
            global_query_lens_np=meta.global_query_lens_np,
            global_seq_lens_cpu_upper_bound_np=meta.global_seq_lens_cpu_upper_bound_np,
            original=original,
            tables=original_tables,
            slots=self._global_batch_slot_mappings[:, : original.num_tokens],
            restore=self._hidden_restore_idx,
            local=self._local_gather_idx,
            rank=self.pcp_rank,
        )
        return tables, slots


class _Step(dict):
    """Keep per-step tensors off the module and out of subsequent dummy runs."""

    layout: CausalLayout | None = None
    native_decode: bool = False


def _causal_group(group):
    return isinstance(group.kv_cache_spec, MambaSpec) or issubclass(
        group.backend, KpoolTailBackend
    )


class Glm5NextPCPState(Glm5NextModelState):
    def _decode_slots(self, key, slots, count):
        # The compressed slot all-gather returns new storage each step.
        # FULL capture and every subsequent replay must see the same pointer.
        if not hasattr(self, "_pool_slots"):
            self._pool_slots = {}
        if key not in self._pool_slots:
            size = self.vllm_config.scheduler_config.max_num_batched_tokens
            self._pool_slots[key] = slots.new_empty(size)
        return self._pool_slots[key][:count].copy_(slots[:count])

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        # Keep cache group indices stable. Every builder runs exactly once,
        # so its persistent buffers cannot alias the other view of the batch.
        local_groups = [
            [g for g in groups if not _causal_group(g)] for groups in attn_groups
        ]
        causal_groups = [
            [g for g in groups if _causal_group(g)] for groups in attn_groups
        ]
        step = _Step()
        batch = input_batch.pcp
        # MRV2 pads PCP's flags to the graph bucket. MambaHybridModelState
        # copies the real requests into its own padded mask. Keep the runner's
        # batch and all device-side graph buffers intact.
        if (
            batch is not None
            and len(input_batch.is_prefilling_np) > input_batch.num_reqs
        ):
            input_batch = copy(input_batch)
            input_batch.is_prefilling_np = input_batch.is_prefilling_np[
                : input_batch.num_reqs
            ]
        step.native_decode = for_capture or cudagraph_mode == CUDAGraphMode.FULL
        # PPU MODIFICATION: begin
        # MRV2 passes NONE during capture warmup but the active mode on
        # idle DP ranks and in probe_forward. FULL dummy runs re-stage the
        # captured buffers with for_capture=True. Keep the empty PCP marker
        # for expanded slots on both views, but reject it on live FULL replay.
        dummy = (
            isinstance(batch, PCPBatchMetadata)
            and not isinstance(batch, _Batch)
            and (
                cudagraph_mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
                or (cudagraph_mode == CUDAGraphMode.FULL and for_capture)
            )
            and batch.global_num_tokens is None
            and batch.global_query_lens_np is None
            and batch.global_seq_lens_cpu_upper_bound_np is None
            and batch.dcp_local_seq_lens_cpu_upper_bound is None
            and not input_batch.has_prefill
        )
        # PPU MODIFICATION: end
        if step.native_decode:
            # MRV2 only captures FULL for decode. The manager replicates those
            # requests, so recurrent state and the tail ring use the ordinary
            # padded request layout. Rank zero owns all canonical KV slots.
            if (
                batch is not None
                and not dummy
                and (
                    input_batch.has_prefill
                    or batch.global_num_tokens != input_batch.num_tokens
                )
            ):
                raise RuntimeError("GLM PCP FULL requires replicated decode rows")
            original, tables = input_batch, block_tables
            slots = slot_mappings[:, : input_batch.num_tokens_after_padding]
        elif batch is None or dummy:
            # A profiling batch is already unpartitioned. Dummy PCP slots
            # are expanded, whereas the tail builder only owns max_tokens.
            original = input_batch
            tables = block_tables
            slots = slot_mappings[:, : input_batch.num_tokens]
        else:
            if not isinstance(batch, _Batch):
                raise RuntimeError(
                    "GLM PCP requires the causal batch from the PCP manager"
                )
            original, tables, slots = batch.original, batch.tables, batch.slots
            rows = plan_pool_rows(
                original.num_computed_tokens_np,
                original.num_scheduled_tokens,
                self.vllm_config.model_config.hf_text_config.index_kpool,
            )
            step.layout = CausalLayout(
                restore=batch.restore,
                local=batch.local,
                num_local_tokens=input_batch.num_tokens,
                positions=original.positions[: original.num_tokens],
                complete=async_tensor_h2d(rows.complete, device=self.device),
                edges=async_tensor_h2d(rows.edges, device=self.device),
            )

        for view, blocks, mapping, groups in (
            (input_batch, block_tables, slot_mappings, local_groups),
            (original, tables, slots, causal_groups),
        ):
            step.update(
                super().prepare_attn(
                    view,
                    cudagraph_mode,
                    blocks,
                    mapping,
                    groups,
                    kv_cache_config,
                    for_capture=for_capture,
                    ubatch_idx=ubatch_idx,
                    model_specific_attn_metadata=model_specific_attn_metadata,
                )
            )

        # The indexer builder gathers compressed slots in rank-major order.
        # Restore them once per group for writes. The scorer uses the slot
        # count for its query bounds and must see only the local, real rows.
        for groups in local_groups:
            for group in groups:
                if not issubclass(group.backend, Glm5NextIndexerBackend):
                    continue
                meta = step[group.layer_names[0]]
                if step.native_decode:
                    meta.slot_mapping = self._decode_slots(
                        group.layer_names[0],
                        meta.slot_mapping,
                        input_batch.num_tokens_after_padding,
                    )
                    continue
                start = 0
                if step.layout is not None:
                    meta.sail_pool_slots = meta.slot_mapping.index_select(
                        0, step.layout.restore
                    )
                    start = batch.rank * input_batch.num_tokens_after_padding
                meta.slot_mapping = meta.slot_mapping[
                    start : start + input_batch.num_tokens
                ]
        return step


def _causal_kda(forward, layer, hidden_states, positions):
    metadata = get_forward_context().attn_metadata
    if metadata is None or (isinstance(metadata, _Step) and metadata.layout is None):
        return forward(layer, hidden_states, positions)
    if not isinstance(metadata, _Step):
        raise RuntimeError("GLM PCP KDA received rank-local recurrent metadata")
    layout = metadata.layout
    assert layout is not None
    output = forward(layer, layout.gather(hidden_states), layout.positions)
    return layout.scatter(output)


@eager_break_during_capture
def _causal_kda_into(forward, layer, hidden_states, positions, out):
    # Resolve the current request layout at replay time. A profiling batch
    # has no layout and cannot be used to specialize the real gather.
    out.copy_(_causal_kda(forward, layer, hidden_states, positions))


def causal_kda(forward, layer, hidden_states, positions):
    if in_piecewise_cudagraph():
        out = torch.empty_like(hidden_states)
        _causal_kda_into(forward, layer, hidden_states, positions, out)
        return out
    return _causal_kda(forward, layer, hidden_states, positions)


def _write_pools(
    layer, layout, k, gate, ape, pool_size, slots, tail_slots, *, int8=False
):
    if int8:
        from vllm_sail.attention.ops.mla_sparse_kpool import (
            _decode_update_torch as write_edges,
        )
        from vllm_sail.attention.ops.mla_sparse_kpool import (
            write_complete_int8_pools as write_full,
        )

        # The INT8 scatter masks negative slots and uses FP32 scales.
        options = {}
    else:
        from vllm.models.glm5next.nvidia.ops.kpool_compress import (
            kpool_compress_and_write_cache as write_full,
        )
        from vllm.models.glm5next.nvidia.ops.kpool_compress import (
            kpool_decode_update_and_maybe_write_cache_batched as write_edges,
        )

        options = {"round_scale": layer.scale_fmt is not None}

    # Use one collective per layer. Never branch on the local query count.
    kg = layout.gather(torch.cat((k, gate), dim=-1))
    keys, scores = kg.chunk(2, dim=-1)
    cache = layer.k_cache.kv_cache
    full = layout.complete
    if full.shape[0]:
        dest = slots[full[:, -1]].long()
        write_full(
            cache,
            keys[full],
            scores[full],
            ape,
            dest,
            pool_size,
            layer.head_dim,
            **({} if int8 else {"write_mask": dest >= 0, **options}),
        )

    # The ordered kernel stashes each partial token before a later one can
    # finish its pool. The same code handles decode and unaligned chunk starts.
    edges = layout.edges
    if edges.shape[0]:
        invalid = edges < 0
        rows = edges.clamp_min(0)
        write_edges(
            cache,
            layer.tail_cache.kv_cache,
            tail_slots[rows].masked_fill(invalid, -1),
            keys[rows],
            scores[rows],
            ape,
            slots[rows].masked_fill(invalid, -1),
            layout.positions[rows].masked_fill(invalid, -1),
            pool_size,
            layer.head_dim,
            **options,
        )


@eager_break_during_capture
def _update_pools(layer, k, gate, ape, pool_size, *, int8):
    # Reload the tail plan on each piecewise replay. This op only mutates
    # the persistent cache and never returns a transient graph input.
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, _Step):
        raise RuntimeError("GLM PCP Kpool requires the causal batch metadata")
    if metadata.layout is not None:
        if gate is None or ape is None or layer.tail_cache is None or pool_size <= 1:
            raise RuntimeError("GLM PCP requires pooled keys, gates and a tail cache")
        _write_pools(
            layer,
            metadata.layout,
            k,
            gate,
            ape,
            pool_size,
            metadata[layer.k_cache.prefix].sail_pool_slots,
            metadata[layer.tail_cache.prefix].slot_mapping,
            int8=int8,
        )


def kpool_scorer(layer, k, gate, ape, pool_size, *, int8=False):
    """Write once, then use the device scorer with local Q and positions."""
    metadata = get_forward_context().attn_metadata
    if metadata is None or layer.skip_k_cache_insert:
        return layer
    if isinstance(metadata, _Step) and metadata.native_decode:
        return layer
    _update_pools(layer, k, gate, ape, pool_size, int8=int8)
    # The upstream op gates both its prefill and decode writes on this flag.
    # Do not mutate the live layer, even if the scorer raises.
    scorer = copy(layer)
    scorer.skip_k_cache_insert = True
    return scorer
