# SPDX-License-Identifier: Apache-2.0
"""Route GLM-5.3-Flash to the head-sharded KDA implementation."""

from __future__ import annotations

from copy import copy

from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch

_MANAGER = "vllm.v1.worker.gpu.pcp_manager"
_MODEL = "vllm.models.glm5next.common.model"
_KDA = "vllm.models.glm5next.common.kda"
_REMOVE_WHEN = (
    "The supported vLLM revision handles GLM-5.3-Flash KDA and Kpool PCP "
    "natively on PPU, including sharded decode and NoPE KV updates."
)
_ARCHITECTURES = ("Glm5NextForCausalLM", "Glm5NextForConditionalGeneration")


def _enabled(config):
    return (
        config.parallel_config.prefill_context_parallel_size > 1
        and config.model_config.architecture in _ARCHITECTURES
        and current_platform.is_ppu()
    )


def _check_config(config, supports_mm_inputs):
    p = config.parallel_config
    cache = config.cache_config
    fp8 = current_platform.supports_fp8()
    if not current_platform.is_device_capability(89 if fp8 else 80):
        raise NotImplementedError("GLM-5.3-Flash PCP requires M890 FP8 or 810E INT8")
    if (
        p.pipeline_parallel_size != 1
        or p.decode_context_parallel_size != 1
        or p.use_ubatching
    ):
        raise NotImplementedError(
            "GLM-5.3-Flash PCP requires PP=DCP=1 without microbatching"
        )
    if supports_mm_inputs:
        raise NotImplementedError("GLM-5.3-Flash PCP requires text-only inputs")
    if not config.model_config.enforce_eager:
        compilation = config.compilation_config
        if (
            compilation.cudagraph_mode.has_piecewise_cudagraphs()
            and not compilation.use_breakable_cudagraph
        ):
            raise NotImplementedError(
                "GLM-5.3-Flash PCP requires breakable piecewise graphs"
            )
    if (
        cache.enable_prefix_caching
        or cache.use_replayssm
        or cache.use_kda_recoverssm
        or config.speculative_config is not None
    ):
        raise NotImplementedError(
            "GLM-5.3-Flash PCP requires --no-enable-prefix-caching and "
            "no speculative decoding or recurrent-state replay"
        )
    if (getattr(config.model_config.hf_text_config, "index_kpool", None) or 0) <= 1:
        raise NotImplementedError("GLM-5.3-Flash PCP requires a pooled indexer")


def _build_manager(
    vllm_config, device, supports_mm_inputs, block_tables=None, cls=None
):
    if cls is None:
        cls = _pcp.PCPManager
    enabled = _enabled(vllm_config)
    if enabled:
        _check_config(vllm_config, supports_mm_inputs)
        if cls is not _pcp.PCPManager:
            raise NotImplementedError("Cannot combine two PCP manager implementations")
        from vllm_sail.models.glm5_next.pcp import Glm5NextPCPManager

        cls = Glm5NextPCPManager
    manager = _original_manager(
        vllm_config, device, supports_mm_inputs, block_tables=block_tables, cls=cls
    )
    if (
        enabled
        and not vllm_config.model_config.enforce_eager
        and vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
    ):
        # The captured KDA recurrence needs one stable row per decode request.
        # Use the native replicated decode layout on this manager only. Prefills
        # still use PCP's paired chunks and the rank-zero KV write mask.
        manager.shard_decode_requests = False
    return manager


def _state_cls(self):
    if not _enabled(self.vllm_config):
        return _original_state_cls(self)
    if self.specialized_decode_config is not None:
        raise NotImplementedError("GLM PCP does not support latency_specialized decode")
    from vllm_sail.models.glm5_next.pcp import Glm5NextPCPState

    return Glm5NextPCPState


def _kda_init(self, config, vllm_config, prefix=""):
    self._sail_causal_pcp = _enabled(vllm_config)
    if not self._sail_causal_pcp:
        return _original_init(self, config, vllm_config, prefix)
    from vllm.distributed import get_pcp_group

    from vllm_sail.models.glm5_next.pcp_kda import partition_config, partition_weights

    parallel = vllm_config.parallel_config
    group = get_pcp_group()
    if group.world_size != parallel.prefill_context_parallel_size:
        raise RuntimeError("GLM KDA PCP group does not match the configured size")
    _original_init(self, partition_config(config, parallel), vllm_config, prefix)
    partition_weights(self, group.rank_in_group, group.world_size)


def _kda_state_shape(cls, vllm_config):
    if _enabled(vllm_config):
        # The cache planner runs before the process groups are initialized.
        # Give the native shape calculator the effective head partition count.
        vllm_config = copy(vllm_config)
        parallel = copy(vllm_config.parallel_config)
        parallel.tensor_parallel_size *= parallel.prefill_context_parallel_size
        vllm_config.parallel_config = parallel
    return _original_shape(cls, vllm_config)


def _forward_heads(layer, hidden_states, positions):
    from vllm.distributed import get_pcp_group

    partial = _original_forward(layer, hidden_states, positions)
    return get_pcp_group().all_reduce(partial)


def _kda_backend(self):
    if not self._sail_causal_pcp:
        return _original_backend(self)
    from vllm_sail.models.glm5_next.pcp import Glm5NextPCPBackend

    return Glm5NextPCPBackend


def _kda_forward(self, hidden_states, positions):
    if not self._sail_causal_pcp:
        return _original_forward(self, hidden_states, positions)
    from vllm_sail.models.glm5_next.pcp import causal_kda

    return causal_kda(_forward_heads, self, hidden_states, positions)


# Older transformers builds do not have the GLM-5.3-Flash model family.
try:
    from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
    from vllm.models.glm5next.common.model import Glm5NextForCausalLM
except ImportError:
    pass
else:
    from vllm.v1.worker.gpu import pcp_manager as _pcp

    _original_manager = _pcp.maybe_build_pcp_manager
    _original_state_cls = Glm5NextForCausalLM.get_model_state_cls
    _original_shape = Glm5NextForCausalLM.get_mamba_state_shape_from_config.__func__
    _original_init = Glm5NextLinearAttention.__init__
    _original_backend = Glm5NextLinearAttention.get_attn_backend
    _original_forward = Glm5NextLinearAttention.forward

    patch(
        _MANAGER,
        "maybe_build_pcp_manager",
        reason="Pass the GLM causal layout manager through MRV2's cls hook.",
        remove_when=_REMOVE_WHEN,
    )(_build_manager)
    patch(
        _MODEL,
        "Glm5NextForCausalLM.get_model_state_cls",
        reason="Build recurrent and tail metadata from original request rows.",
        remove_when=_REMOVE_WHEN,
    )(_state_cls)
    patch(
        _MODEL,
        "Glm5NextForCausalLM.get_mamba_state_shape_from_config",
        reason="Match planned convolution and recurrent state widths to TP x PCP.",
        remove_when=_REMOVE_WHEN,
    )(_kda_state_shape)
    patch(
        _KDA,
        "Glm5NextLinearAttention.__init__",
        reason="Shard KDA projection weights and causal state over PCP before native TP.",
        remove_when=_REMOVE_WHEN,
    )(_kda_init)
    patch(
        _KDA,
        "Glm5NextLinearAttention.get_attn_backend",
        reason="Advertise PCP only on the GLM KDA layer with causal gather and scatter.",
        remove_when=_REMOVE_WHEN,
    )(_kda_backend)
    patch(
        _KDA,
        "Glm5NextLinearAttention.forward",
        reason="Sum contributions from disjoint KDA heads before selecting local tokens.",
        remove_when=_REMOVE_WHEN,
    )(_kda_forward)
