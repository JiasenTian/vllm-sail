# SPDX-License-Identifier: Apache-2.0
"""Exercise KDA weight partitioning without an accelerator or PyTorch."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from vllm_sail.models.glm5_next.pcp_kda import partition_config, partition_weights


class Array(np.ndarray):
    def narrow(self, dim, start, width):
        return self.take(range(start, start + width), axis=dim)


def _parameter():
    return NS(weight_loader=Mock(side_effect=lambda p, w, *a, **kw: w))


def _linear():
    weight = _parameter()
    return NS(weight=weight, named_parameters=lambda recurse: [("weight", weight)])


def _layer():
    return NS(
        in_proj_qkvbfg_a=_linear(),
        f_b_proj=_linear(),
        g_b_proj=_linear(),
        o_proj=_linear(),
        conv1d=_linear(),
        A_log=_parameter(),
        dt_bias=_parameter(),
    )


@pytest.mark.parametrize("tp,pcp", [(1, 2), (1, 4), (2, 2), (2, 4), (4, 2)])
def test_kda_weights_cover_heads_once_across_both_axes(tp, pcp):
    cfg = NS(linear_num_heads=64)
    parallel = NS(tensor_parallel_size=tp, prefill_context_parallel_size=pcp)
    local = partition_config(cfg, parallel)
    assert cfg.linear_num_heads == 64 and local.linear_num_heads == 64 // pcp
    width = 64 // pcp // tp
    seen = []
    for rank in range(pcp):
        layer = _layer()
        partition_weights(layer, rank, pcp)
        merged = layer.in_proj_qkvbfg_a.weight
        values = np.arange(64).view(Array)
        replicated = np.arange(7).view(Array)
        for shard in [4, 5]:
            assert merged.weight_loader(merged, replicated, shard) is replicated
        for t in range(tp):
            s = slice(t * width, (t + 1) * width)
            first = (rank * tp + t) * width
            expected = values[first : first + width]
            seen.extend(expected.tolist())
            for shard in range(4):
                got = merged.weight_loader(merged, values[:, None], shard)
                np.testing.assert_array_equal(got[s, 0], expected)
            for p in [layer.f_b_proj.weight, layer.g_b_proj.weight, layer.dt_bias]:
                np.testing.assert_array_equal(p.weight_loader(p, values)[s], expected)
            conv = layer.conv1d.weight
            for shard in range(3):
                got = conv.weight_loader(conv, values[:, None, None], shard)
                np.testing.assert_array_equal(got[s, 0, 0], expected)
            a = layer.A_log
            for data in [values, values.reshape(1, 1, -1, 1)]:
                got = a.weight_loader(a, data).reshape(-1)
                np.testing.assert_array_equal(got[s], expected)
            proj = layer.o_proj.weight
            got = proj.weight_loader(proj, values[None, :])
            np.testing.assert_array_equal(got[0, s], expected)
    assert seen == list(range(64))


def test_kda_invalid_topology_or_weight_layout():
    with pytest.raises(ValueError, match="divisible"):
        partition_config(
            NS(linear_num_heads=6),
            NS(tensor_parallel_size=2, prefill_context_parallel_size=2),
        )
    layer = _layer()
    with pytest.raises(ValueError, match="PCP rank"):
        partition_weights(layer, 2, 2)
    layer.f_b_proj.named_parameters = lambda recurse: [("weight_scale", _parameter())]
    with pytest.raises(NotImplementedError, match="unquantized"):
        partition_weights(layer, 0, 2)
    layer = _layer()
    partition_weights(layer, 0, 2)
    merged = layer.in_proj_qkvbfg_a.weight
    with pytest.raises(ValueError, match="separate"):
        merged.weight_loader(merged, np.arange(4).view(Array))
    with pytest.raises(ValueError, match="cannot be split"):
        merged.weight_loader(merged, np.arange(3).view(Array), loaded_shard_id=3)


@pytest.mark.parametrize("tp,pcp", [(1, 4), (2, 2), (4, 2)])
def test_head_shards_reassemble_prefill_and_decode(tp, pcp):
    """A per-head scan checks channel order, state continuity and output sums."""
    rng = np.random.default_rng(750)
    x = rng.normal(size=(12, 7))
    heads, dim = 16, 3
    qkv = rng.normal(size=(3, heads * dim, 7)).view(Array)
    out = rng.normal(size=(7, heads * dim)).view(Array)
    decay = rng.uniform(0.1, 0.9, size=heads).view(Array)

    def run(qkv_weight, output, coefficient):
        size = len(coefficient)
        state = np.zeros((size, dim, dim))
        rows = []
        # One streaming prefill with an unaligned chunk boundary and two decodes.
        for chunk in np.split(x, [3, 10, 11]):
            for token in chunk:
                q, k, v = (qkv_weight @ token).reshape(3, size, dim)
                state = coefficient[:, None, None] * state + k[:, :, None] * v[:, None]
                rows.append(output @ np.einsum("hi,hij->hj", q, state).ravel())
        return np.stack(rows), state

    expected, reference_state = run(qkv, out, decay)
    rows, states = [], []
    for rank in range(pcp):
        layer = _layer()
        partition_weights(layer, rank, pcp)
        merged = layer.in_proj_qkvbfg_a.weight
        proj = layer.o_proj.weight
        a = layer.A_log
        local_qkv = np.stack(
            [merged.weight_loader(merged, w, i) for i, w in enumerate(qkv)]
        )
        local_o = proj.weight_loader(proj, out)
        local_a = a.weight_loader(a, decay)
        partials = []
        for weights in zip(
            np.split(local_qkv, tp, axis=1),
            np.split(local_o, tp, axis=1),
            np.split(local_a, tp),
            strict=True,
        ):
            partial, state = run(*weights)
            states.append(state)
            partials.append(partial)
        rows.append(np.sum(partials, axis=0))
    np.testing.assert_allclose(np.concatenate(states), reference_state, atol=1e-12)
    np.testing.assert_allclose(np.sum(rows, axis=0), expected, atol=1e-12)
