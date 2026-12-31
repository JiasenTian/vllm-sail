# SPDX-License-Identifier: Apache-2.0
"""Opt-in V900 GLM-5.3-Flash mHC prenorm launch plan."""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import cache
from importlib import metadata
from weakref import WeakValueDictionary

from vllm_sail import envs

# Best post + pre median per measured graph shape. No interpolation.
_SPLITS = {64: 32, 128: 32, 256: 32, 512: 16, 1024: 8, 2048: 4, 4096: 4}
_VERIFIED = "1.1.0.dev383+ppu1.7-202612171500"
_weights: WeakValueDictionary = WeakValueDictionary()
_models: WeakValueDictionary = WeakValueDictionary()
logger = logging.getLogger("vllm.models.glm5next.common.model")


@cache
def _supported() -> bool:
    from vllm_sail.utils.deep_gemm import is_deep_gemm_supported, is_ppu_17

    if not is_ppu_17() or not is_deep_gemm_supported():
        return False
    try:
        version = metadata.version("deep_gemm")
    except metadata.PackageNotFoundError:
        return False
    if version != _VERIFIED:
        logger.warning("GLM mHC split-K disabled for unverified DeepGEMM %s", version)
        return False
    import deep_gemm

    return callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None))


def prepare(model, vllm_config) -> None:
    """Bind only this GLM model's projection weights, before tracing or capture."""
    if not envs.VLLM_SAIL_GLM5NEXT_MHC_SPLIT_K:
        return
    cfg = model.config
    if not cfg.mhc or cfg.hidden_size != 4096 or cfg.hc_mult != 4 or not _supported():
        return

    import torch

    registered = 0
    for layer in model._active_layers:
        for name in ("hc_attn_fn", "hc_ffn_fn"):
            fn = getattr(layer, name, None)
            if (
                fn is not None
                and fn.is_cuda
                and fn.dtype == torch.float32
                and fn.shape == (24, 16384)
                and fn.is_contiguous()
            ):
                _weights[(fn.device, fn.data_ptr())] = fn
                registered += 1
    if registered:
        _models[id(vllm_config)] = model
        logger.info("GLM mHC split-K %s for %d projections", _SPLITS, registered)


def splits_for(x, fn) -> int:
    """Called only inside the existing custom op. Its fake impl stays unchanged."""
    if not _weights or x.shape[0] not in _SPLITS:
        return 1
    import torch

    if (
        torch.compiler.is_compiling()
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 16384
        or fn.dtype != torch.float32
        or fn.shape != (24, 16384)
        or not x.is_contiguous()
        or not fn.is_contiguous()
        or x.device != fn.device
    ):
        return 1
    # A rewrapped Parameter may share storage; reject moved or replaced weights.
    ptr = fn.data_ptr()
    owner = _weights.get((fn.device, ptr))
    return _SPLITS[x.shape[0]] if owner is not None and owner.data_ptr() == ptr else 1


def warmup_keys(original, kernel, config, **kwargs):
    if (
        id(config) not in _models
        or kwargs["hidden_size"] != 4096
        or kwargs["hc_mult"] != 4
        or kwargs.get("include_broadcast_splits", False)
    ):
        return original(kernel, config, **kwargs)

    # Keep single-split and small-token fused post/pre keys. Replace the generic
    # GPU heuristic with exactly the measured shapes reachable by this engine.
    kwargs["include_pre_gemm_splits"] = False
    keys = original(kernel, config, **kwargs)
    limit = config.scheduler_config.max_num_batched_tokens
    extra = sorted({s for m, s in _SPLITS.items() if m <= limit})
    return keys + [
        replace(key, n_splits=s)
        for key in keys
        if key.n_splits == 1 and not key.is_broadcast
        for s in extra
    ]
