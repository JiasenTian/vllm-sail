# SPDX-License-Identifier: Apache-2.0
"""Pair GLM Loop's two BF16 FlashMLA caches on a single TP group.

Cycle 1 queries both the sparse selection made by its cycle 0 counterpart
and its own causal window. A position present in both banks contributes two
keys. Merge the two normalizers before the common value up-projection.
"""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.v1.attention.backends.mla.flashmla_sparse import (
        FlashMLASparseImpl,
        FlashMLASparseMetadata,
    )


def _window_indices(
    metadata: FlashMLASparseMetadata, rows: int, window: int
) -> torch.Tensor:
    """Compute logical positions for ragged decode and chunked prefill."""
    req = metadata.req_id_per_token[:rows]
    row = torch.arange(rows, device=req.device, dtype=torch.int32)
    end = metadata.query_start_loc[req + 1]
    # The last query row of each request is at seq_len - 1. Graph padding
    # can map to request zero after the end of its actual query rows.
    pos = metadata.seq_lens[req] - (end - row)
    pos = torch.where(row < end, pos, -1).int()
    offsets = torch.arange(window, device=req.device, dtype=torch.int32)
    logical = (pos - window + 1).clamp_min(0)[:, None] + offsets
    return logical.masked_fill_(logical > pos[:, None], -1)


def _attend(
    impl: FlashMLASparseImpl,
    q: torch.Tensor,
    cache: torch.Tensor,
    metadata: FlashMLASparseMetadata,
    logical: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.v1.attention.backends.mla.sparse_utils import (
        flat_kv_row_view,
        triton_convert_req_index_to_global_index,
    )

    # The two layers can have different block tables and physical page
    # strides. The normal index group caches just one translation per step.
    flat, stride = flat_kv_row_view(cache, metadata.block_size)
    slots, lengths = triton_convert_req_index_to_global_index(
        metadata.req_id_per_token[: q.shape[0]],
        metadata.block_table,
        logical,
        BLOCK_SIZE=metadata.block_size,
        BLOCK_STRIDE_ROWS=stride,
        NUM_TOPK_TOKENS=logical.shape[1],
        return_valid_counts=True,
    )
    # Empty FlashMLA selections have undefined output and LSE. Give padding
    # rows a harmless in-bounds read, then remove both value and mass.
    empty = lengths == 0
    slots[:, 0].masked_fill_(empty, 0)
    output, lse = impl._bf16_flash_mla_kernel(
        q, flat, slots, lengths.clamp_min(1), q.shape[1]
    )
    output.masked_fill_(empty[:, None, None], 0)
    return output, lse.masked_fill(empty[:, None], -torch.inf)


def _merge(
    prefix: tuple[torch.Tensor, torch.Tensor],
    current: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    out0, lse0 = prefix
    out1, lse1 = current
    # SAIL FlashMLA emits natural-log LSE (test_flash_mla_numeric.py).
    weight = torch.sigmoid(lse1.float() - lse0.float())
    weight = weight.masked_fill(torch.isneginf(lse1), 0.0)
    return torch.lerp(out0.float(), out1.float(), weight[..., None]).to(out0.dtype)


def bind_pair(first: MLAAttention, second: MLAAttention, window: int) -> None:
    """Bind once during model construction, before any warmup or capture."""
    from vllm.config import get_current_vllm_config

    config = get_current_vllm_config()
    if not config.attention_config.sparse_mla_force_mqa:
        raise ValueError("GLM Loop requires sparse_mla_force_mqa=true for both cycles")
    if window <= 0 or window % 128:
        raise ValueError("GLM Loop requires a positive window divisible by 128")
    if not first.topk_buffer_width or first.topk_buffer_width % 128:
        raise ValueError("GLM Loop requires a top-k width divisible by 128")
    if first.impl is second.impl or first.layer_name == second.layer_name:
        raise ValueError("GLM Loop needs separate attention layers for each cycle")
    for layer in (first, second):
        if (
            layer.attn_backend.get_name() != "FLASHMLA_SPARSE"
            or layer.kv_cache_dtype not in ("auto", "bfloat16")
            or layer.use_shardq
            or layer.use_pcp
            or layer.impl.dcp_world_size != 1
            or layer.hisparse_cache is not None
            or config.parallel_config.use_ubatching
        ):
            raise ValueError(
                "GLM Loop requires BF16 FLASHMLA_SPARSE without context "
                "parallelism, ShardQ, HiSparse or microbatching"
            )
    if getattr(first.impl, "_glm_loop_paired", False) or getattr(
        second.impl, "_glm_loop_paired", False
    ):
        raise ValueError("GLM Loop attention layer already paired")

    original = first.impl.forward_mqa
    snapshot = None

    def remember(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        nonlocal snapshot
        rows = q[0].shape[0] if isinstance(q, tuple) else q.shape[0]
        if rows != attn_metadata.num_actual_tokens or attn_metadata.topk_start:
            raise RuntimeError("GLM Loop needs all queries on the sparse MQA path")
        # All layers share a mutable indexer buffer. Capture the rows before
        # the next full indexer overwrites them, including on shared layers.
        selected = self.topk_indices_buffer[:rows].clone()
        snapshot = (selected, kv_c_and_k_pe_cache, attn_metadata)
        return original(q, kv_c_and_k_pe_cache, attn_metadata, layer)

    def dual(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        nonlocal snapshot
        if snapshot is None:
            raise RuntimeError("GLM Loop cycle 1 has no cycle 0 selection")
        selected, prefix_cache, prefix_metadata = snapshot
        snapshot = None
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        rows = q.shape[0]
        if rows != selected.shape[0] or rows != attn_metadata.num_actual_tokens:
            raise RuntimeError("GLM Loop cycle 0 and cycle 1 query batches differ")
        if (
            q.dtype != torch.bfloat16
            or prefix_cache.dtype != torch.bfloat16
            or kv_c_and_k_pe_cache.dtype != torch.bfloat16
        ):
            raise TypeError("GLM Loop dual-bank attention requires BF16 queries and KV")
        indices = _window_indices(attn_metadata, rows, window)
        prefix = _attend(self, q, prefix_cache, prefix_metadata, selected)
        current = _attend(self, q, kv_c_and_k_pe_cache, attn_metadata, indices)
        return _merge(prefix, current), None

    first.impl.forward_mqa = MethodType(remember, first.impl)
    second.impl.forward_mqa = MethodType(dual, second.impl)
    first.impl._glm_loop_paired = second.impl._glm_loop_paired = True
