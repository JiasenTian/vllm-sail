# SPDX-License-Identifier: Apache-2.0
"""Per-layer PCP graph capabilities for the GLM sparse MLA wrapper on PPU."""

from functools import wraps

import torch
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.mla import MultiHeadLatentAttentionWrapper
from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch

_init = MultiHeadLatentAttentionWrapper.__init__


@patch(
    "vllm.model_executor.layers.mla",
    "MultiHeadLatentAttentionWrapper.__init__",
    reason=(
        "GLM uses the shared MLA layer. Its PPU indexer gathers PCP keys "
        "and the Flash state manager supplies graph-stable decode rows."
    ),
    remove_when="The GLM DSA and GLM5Next wrappers opt in to sparse PCP graphs upstream.",
)
@wraps(_init)
def init_glm_pcp(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    if not current_platform.is_ppu():
        return
    layer = self.mla_attn
    if not layer.use_pcp or not layer.use_sparse:
        return
    config = get_current_vllm_config()
    parallel = config.parallel_config
    model = config.model_config
    graphs = config.compilation_config
    family = getattr(model.hf_text_config, "model_type", None)
    flash = family == "glm5_next_text" and model.architecture in (
        "Glm5NextForCausalLM",
        "Glm5NextForConditionalGeneration",
    )
    standard = family == "glm_moe_dsa" and model.architecture == "GlmMoeDsaForCausalLM"
    if (
        not (standard or flash)
        or model.enforce_eager
        or model.dtype != torch.bfloat16
        or (
            graphs.cudagraph_mode.has_piecewise_cudagraphs()
            and not graphs.use_breakable_cudagraph
        )
        or parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.use_ubatching
        or config.speculative_config is not None
        or layer.kv_cache_dtype not in ("auto", "bfloat16")
        or layer.kv_lora_rank != 512
        or layer.qk_rope_head_dim != (0 if flash else 64)
        or not (
            current_platform.is_device_capability(80)
            or current_platform.is_device_capability(89)
        )
    ):
        return
    if flash and graphs.cudagraph_mode.has_full_cudagraphs():
        # Match the manager's replicated decode rows without modifying the
        # global parallel config or the standard GLM sharded decode path.
        layer.pcp_shard_decode_requests = False
    layer.supports_sparse_pcp_cudagraph = True
