# SPDX-License-Identifier: Apache-2.0
"""Split GLM-5.3-Flash KDA heads over the existing PCP and TP groups.

Each PCP rank owns a contiguous interval of heads. The ordinary TP loaders
then split that interval again. No changes to process-global TP state or
other layers are needed. The output is summed first by the native row
projection over TP, then over PCP, before selecting local token rows.
"""

from __future__ import annotations

from copy import copy


def partition_config(config, parallel):
    heads = config.linear_num_heads
    tp = parallel.tensor_parallel_size
    pcp = parallel.prefill_context_parallel_size
    if heads <= 0 or heads % (tp * pcp):
        raise ValueError(
            f"GLM KDA requires linear_num_heads={heads} divisible by TP={tp} x PCP={pcp}"
        )
    local = copy(config)
    local.linear_num_heads = heads // pcp
    return local


def _select_interval(param, rank, size, *, axis=0, merged=False):
    """Slice the checkpoint first, preserving the layer's TP-aware loader."""
    load = param.weight_loader

    def load_local(param, loaded_weight, *args, **kwargs):
        if merged:
            shard = args[0] if args else kwargs.get("loaded_shard_id")
            # GLM's f_a and g_a down projections are replicated, even under TP.
            if shard in (4, 5):
                return load(param, loaded_weight, *args, **kwargs)
            if shard not in (0, 1, 2, 3):
                raise ValueError("GLM KDA requires separate q, k, v, b, f_a and g_a")
        # A_log may be stored as [H] or [1, 1, H, 1].
        dim = 0 if loaded_weight.ndim == 1 else axis
        width, remainder = divmod(loaded_weight.shape[dim], size)
        if remainder or not width:
            raise ValueError("GLM KDA checkpoint cannot be split across PCP ranks")
        weight = loaded_weight.narrow(dim, rank * width, width)
        return load(param, weight, *args, **kwargs)

    param.weight_loader = load_local


def partition_weights(layer, rank, size):
    if not 0 <= rank < size:
        raise ValueError("Invalid GLM KDA PCP rank")
    # GLM-5.3-Flash FP8, MXFP4 and INT8 checkpoints store KDA projections
    # in BF16. Do not silently load an unpartitioned per-channel scale.
    for module in (
        layer.in_proj_qkvbfg_a,
        layer.f_b_proj,
        layer.g_b_proj,
        layer.o_proj,
    ):
        if any(name != "weight" for name, _ in module.named_parameters(recurse=False)):
            raise NotImplementedError("GLM PCP requires unquantized KDA projections")
    _select_interval(layer.in_proj_qkvbfg_a.weight, rank, size, merged=True)
    _select_interval(layer.f_b_proj.weight, rank, size)
    _select_interval(layer.g_b_proj.weight, rank, size)
    _select_interval(layer.conv1d.weight, rank, size)
    _select_interval(layer.A_log, rank, size, axis=2)
    _select_interval(layer.dt_bias, rank, size)
    _select_interval(layer.o_proj.weight, rank, size, axis=1)
