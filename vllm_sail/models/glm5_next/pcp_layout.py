# SPDX-License-Identifier: Apache-2.0
"""Token order for GLM-5.3-Flash PCP. No device imports at module load."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class PoolRows:
    """Rows in the original, unpadded batch. Negative edge rows are padding."""

    complete: np.ndarray
    edges: np.ndarray


def plan_pool_rows(
    starts: np.ndarray, lengths: np.ndarray, pool_size: int
) -> PoolRows:
    """Separate parallel full pools from ordered updates of the tail ring.

    A request can finish a pool begun in an earlier step and start another
    partial pool in this step. Run those edges, in order, in one program per
    request. A full pool between them neither reads nor needs to seed the
    ring. The plan uses host scheduler lengths and never reads a device scalar.
    """
    if pool_size <= 1:
        raise ValueError("GLM-5.3-Flash PCP requires index_kpool > 1")
    lengths = np.asarray(lengths, dtype=np.int64)
    starts = np.asarray(starts, dtype=np.int64)
    offsets = lengths.cumsum() - lengths
    leading = np.minimum((-starts) % pool_size, lengths)
    counts, trailing = np.divmod(lengths - leading, pool_size)

    # Vectorized even for a single prefill with many thousands of pools.
    first = offsets + leading
    bases = first - (counts.cumsum() - counts) * pool_size
    complete = np.repeat(bases, counts)[:, None] + np.arange(
        int(counts.sum()) * pool_size
    ).reshape(-1, pool_size)

    edge_lens = leading + trailing
    active = edge_lens > 0
    cols = np.arange(int(edge_lens.max(initial=0)))
    edge_rows = offsets[active, None] + cols
    edge_rows += (cols >= leading[active, None]) * (counts[active, None] * pool_size)
    edges = np.where(cols < edge_lens[active, None], edge_rows, -1)
    return PoolRows(complete, edges)


@dataclass(frozen=True)
class CausalLayout:
    """PCP's rank-major padded input and its inverse for one eager step."""

    restore: torch.Tensor
    local: torch.Tensor
    num_local_tokens: int
    positions: torch.Tensor
    complete: torch.Tensor
    edges: torch.Tensor

    def gather(self, local_values: torch.Tensor) -> torch.Tensor:
        from vllm.distributed import get_pcp_group

        # Even an idle decode rank contributes its padded rows to this call.
        if local_values.shape[0] != self.local.numel():
            raise RuntimeError("GLM PCP input does not match the padded local batch")
        gathered = get_pcp_group().all_gather(local_values.contiguous(), dim=0)
        return gathered.index_select(0, self.restore)

    def scatter(self, causal_values: torch.Tensor) -> torch.Tensor:
        local = causal_values.index_select(0, self.local)
        # PCP uses index zero for padding. Do not route that request's
        # activation through the residual stream of the idle rows.
        local[self.num_local_tokens :].zero_()
        return local
