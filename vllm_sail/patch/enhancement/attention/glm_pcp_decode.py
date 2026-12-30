# SPDX-License-Identifier: Apache-2.0
"""Use PCP-local FULL graphs while building GLM DSA inputs in global order."""

from dataclasses import dataclass
from functools import wraps

from vllm.config import CUDAGraphMode
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu import model_runner, pcp_manager
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_sail.patch.utils import patch

_RUNNER = "vllm.v1.worker.gpu.model_runner"
_REMOVE_WHEN = (
    "MRV2 dispatches sharded decode by rank-local request capacity and "
    "preserves all global request rows until PCP partitioning."
)
_dispatch = model_runner.dispatch_cg_and_sync_dp
_prepare = model_runner.GPUModelRunner.prepare_inputs
_partition = pcp_manager.PCPManager.partition_batch


def _sharded_glm(config):
    p = config.parallel_config
    model = config.model_config
    return (
        p.pcp_shard_decode_requests
        and p.data_parallel_size == 1
        and p.pipeline_parallel_size == 1
        and not p.use_ubatching
        and config.speculative_config is None
        and model.architecture == "GlmMoeDsaForCausalLM"
        and model.hf_text_config.model_type == "glm_moe_dsa"
        and not model.enforce_eager
        and current_platform.is_ppu()
    )


@patch(
    _RUNNER,
    "dispatch_cg_and_sync_dp",
    reason="A FULL graph for sharded GLM decode only needs the busiest rank's rows.",
    remove_when=_REMOVE_WHEN,
)
@wraps(_dispatch)
def dispatch_cg_and_sync_dp(
    cudagraph_manager,
    num_reqs,
    num_tokens,
    uniform_token_count,
    dp_size,
    dp_rank,
    *args,
    **kwargs,
):
    # MRV2 already replaced num_tokens with the maximum across PCP ranks.
    # With one token per request this is exactly the common decode row count.
    if (
        0 < num_tokens < num_reqs
        and uniform_token_count == 1
        and dp_size == 1
        and not args
        and kwargs.get("uniform_decode")
        and not kwargs.get("need_eager")
        and not kwargs.get("allow_ubatching")
        and kwargs.get("dp_sync_state") is None
        and cudagraph_manager is not None
        and _sharded_glm(cudagraph_manager.vllm_config)
        and num_tokens
        == cdiv(
            num_reqs,
            cudagraph_manager.vllm_config.parallel_config.prefill_context_parallel_size,
        )
    ):
        desc, sync = _dispatch(
            cudagraph_manager, num_tokens, num_tokens, 1, dp_size, dp_rank, **kwargs
        )
        if desc.cg_mode == CUDAGraphMode.FULL:
            return desc, sync
    # A NONE descriptor carries num_reqs into global input preparation too.
    return _dispatch(
        cudagraph_manager,
        num_reqs,
        num_tokens,
        uniform_token_count,
        dp_size,
        dp_rank,
        *args,
        **kwargs,
    )


@dataclass(frozen=True, kw_only=True)
class _GlobalBatch(BatchExecutionDescriptor):
    local: BatchExecutionDescriptor


@patch(
    _RUNNER,
    "GPUModelRunner.prepare_inputs",
    reason="Keep global query offsets and sequence lengths until GLM PCP partitions them.",
    remove_when=_REMOVE_WHEN,
)
@wraps(_prepare)
def prepare_inputs(
    self, scheduler_output, batch_req_state, batch_desc, num_active_loras
):
    if (
        batch_desc.cg_mode == CUDAGraphMode.FULL
        and batch_desc.uniform_token_count == 1
        and self.pcp_manager is not None
        and batch_desc.num_reqs is not None
        and batch_desc.num_reqs < len(batch_req_state.req_ids)
        and _sharded_glm(self.vllm_config)
    ):
        # Only this call sees the global view. Graph lookup and replay must
        # retain the original immutable descriptor, including bucket padding.
        batch_desc = _GlobalBatch(
            local=batch_desc,
            cg_mode=batch_desc.cg_mode,
            num_reqs=len(batch_req_state.req_ids),
            num_tokens=batch_req_state.num_tokens,
            uniform_token_count=1,
        )
    return _prepare(
        self, scheduler_output, batch_req_state, batch_desc, num_active_loras
    )


@patch(
    "vllm.v1.worker.gpu.pcp_manager",
    "PCPManager.partition_batch",
    reason="Restore the captured GLM decode bucket for padding, including empty ranks.",
    remove_when=_REMOVE_WHEN,
)
@wraps(_partition)
def partition_batch(self, input_batch, batch_desc):
    if isinstance(batch_desc, _GlobalBatch):
        batch_desc = batch_desc.local
    return _partition(self, input_batch, batch_desc)
