# SPDX-License-Identifier: Apache-2.0
"""CPU reference for the two GLM Loop MLA passes, with no vLLM dependency."""

import sys
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.requires_runtime


@pytest.fixture
def runtime(monkeypatch):
    torch = pytest.importorskip("torch")
    from vllm_sail.models.glm_loop import dual_bank

    config = NS(
        attention_config=NS(sparse_mla_force_mqa=True),
        parallel_config=NS(use_ubatching=False),
    )

    def flat(cache, block):
        width = cache.shape[-1]
        stride = cache.stride(0) // width
        rows = (cache.shape[0] - 1) * stride + block
        return cache.as_strided((rows, width), (width, 1)), stride

    def remap(req, table, logical, **kwargs):
        assert kwargs["return_valid_counts"]
        assert logical.dtype == torch.int32
        assert kwargs["NUM_TOPK_TOKENS"] == logical.shape[1]
        block = kwargs["BLOCK_SIZE"]
        idx = logical.clamp_min(0)
        pages = table[req[:, None], idx // block]
        slots = pages * kwargs["BLOCK_STRIDE_ROWS"] + idx % block
        return slots.masked_fill(logical < 0, -1), (logical >= 0).sum(-1).int()

    monkeypatch.setitem(
        sys.modules, "vllm.config", NS(get_current_vllm_config=lambda: config)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.attention.backends.mla.sparse_utils",
        NS(flat_kv_row_view=flat, triton_convert_req_index_to_global_index=remap),
    )

    def sparse(q, cache, slots, lengths, heads):
        assert q.shape[1] == heads
        assert (lengths > 0).all() and (slots[:, 0] >= 0).all()
        kv = cache[slots.clamp_min(0)].float().masked_fill((slots < 0)[..., None], 0)
        scores = (q.float() @ kv.transpose(-2, -1)) / 4
        invalid = torch.arange(slots.shape[1])[None, :] >= lengths[:, None]
        scores.masked_fill_(invalid[:, None, :], -torch.inf)
        out = scores.softmax(-1) @ kv[..., :8]
        return out.bfloat16(), scores.logsumexp(-1)

    def layer(name):
        return NS(
            layer_name=name,
            topk_buffer_width=2048,
            attn_backend=NS(get_name=lambda: "FLASHMLA_SPARSE"),
            kv_cache_dtype="auto",
            use_shardq=False,
            use_pcp=False,
            hisparse_cache=None,
            impl=NS(
                dcp_world_size=1,
                forward_mqa=lambda *_: ("original", None),
                _bf16_flash_mla_kernel=sparse,
            ),
        )

    return torch, dual_bank, config, layer("layers.26"), layer("layers.78")


def test_glm_loop_pair_guards(runtime):
    _, module, config, first, second = runtime
    config.attention_config.sparse_mla_force_mqa = False
    with pytest.raises(ValueError, match="force_mqa"):
        module.bind_pair(first, second, 128)
    config.attention_config.sparse_mla_force_mqa = True
    with pytest.raises(ValueError, match="window"):
        module.bind_pair(first, second, 100)
    with pytest.raises(ValueError, match="separate"):
        module.bind_pair(first, first, 128)
    module.bind_pair(first, second, 128)
    with pytest.raises(ValueError, match="already paired"):
        module.bind_pair(first, second, 128)
    with pytest.raises(RuntimeError, match="no cycle 0"):
        second.impl.forward_mqa(None, None, None, None)


@pytest.mark.parametrize(
    ("lengths", "queries", "padding", "split_q"),
    [
        ((1, 127, 128, 129, 2047, 2048, 2049, 4100), (1, 2, 1, 3, 2, 3, 3, 4), 2, True),
        ((0, 9, 28), (0, 1, 1), 4, False),
        ((263,), (10,), 0, False),
        ((2,), (2,), 1, True),
    ],
)
def test_glm_loop_against_joint_softmax(runtime, lengths, queries, padding, split_q):
    torch, module, _, first, second = runtime
    generator = torch.Generator().manual_seed(123)
    module.bind_pair(first, second, 128)
    rows = sum(queries) + padding
    starts = torch.tensor((0, *queries)).cumsum(0).int()
    request = torch.repeat_interleave(
        torch.arange(len(queries), dtype=torch.int32), torch.tensor(queries)
    )
    request = torch.cat((request, torch.zeros(padding, dtype=torch.int32)))

    def make_bank(block, stride):
        columns = (max(lengths) + block - 1) // block
        pages = columns * len(lengths)
        table = torch.randperm(pages, dtype=torch.int32, generator=generator) + 1
        metadata = NS(
            num_actual_tokens=rows,
            req_id_per_token=request,
            seq_lens=torch.tensor(lengths, dtype=torch.int32),
            query_start_loc=starts,
            topk_start=0,
            block_table=table.view(len(lengths), columns),
            block_size=block,
        )
        cache = torch.randn(pages + 1, stride, 16, generator=generator).bfloat16()
        # Catch undefined empty-row output leaking into the final weighted sum.
        cache[0].fill_(torch.nan)
        return cache[:, :block], metadata

    def read(cache, meta, req, ids):
        pages = meta.block_table[req, ids // meta.block_size]
        return cache[pages, ids % meta.block_size].float()

    q = torch.randn(rows, 3, 16, generator=generator).bfloat16()
    cache0, meta0 = make_bank(64, 80)
    cache1, meta1 = make_bank(128, 160)
    logical = torch.full((rows, 2048), -1, dtype=torch.int32)
    expected = torch.zeros(rows, 3, 8)
    windows = module._window_indices(meta1, rows, 128)
    row = 0
    for req, (size, count) in enumerate(zip(lengths, queries, strict=True)):
        for end in range(size - count + 1, size + 1):
            anchor = torch.randperm(end, generator=generator)[:2048]
            logical[row, : len(anchor)] = anchor
            recent = torch.arange(max(0, end - 128), end)
            assert torch.equal(windows[row, : len(recent)], recent)
            assert (windows[row, len(recent) :] == -1).all()
            # A shared position appears once from each distinct KV cache.
            union = torch.cat(
                (read(cache0, meta0, req, anchor), read(cache1, meta1, req, recent))
            )
            probs = (q[row].float() @ union.T / 4).softmax(-1)
            expected[row] = probs @ union[:, :8]
            row += 1
    assert (windows[row:] == -1).all()

    first.impl.topk_indices_buffer = logical
    query = q.split((12, 4), dim=-1) if split_q else q
    assert first.impl.forward_mqa(query, cache0, meta0, first) == ("original", None)
    logical.fill_(0)  # a later indexer overwrites the shared scratch buffer
    actual, lse = second.impl.forward_mqa(query, cache1, meta1, second)
    assert lse is None and actual.isfinite().all()
    torch.testing.assert_close(actual.float(), expected, atol=0.007, rtol=0.005)
    with pytest.raises(RuntimeError, match="no cycle 0"):
        second.impl.forward_mqa(query, cache1, meta1, second)
