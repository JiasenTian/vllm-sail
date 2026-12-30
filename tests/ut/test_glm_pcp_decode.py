# SPDX-License-Identifier: Apache-2.0
"""Exercise MRV2 dispatch, global input construction and local graph padding."""

import builtins
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.support.modules import load_patch


def test_decode_runner_import_follows_attention_and_model_providers(monkeypatch):
    # MRV2 caches providers when imported. Exercise the actual package entry
    # point with inert leaf patches so this also runs without vLLM.
    original = builtins.__import__
    imports = []
    package = "vllm_sail.patch.enhancement"

    def import_patch(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("vllm_sail.patch.") and fromlist:
            imports.extend((name, leaf) for leaf in fromlist)
            return Mock()
        return original(name, globals, locals, fromlist, level)

    with monkeypatch.context() as scope:
        scope.setattr(builtins, "__import__", import_patch)
        load_patch("vllm_sail/patch/enhancement/__init__.py")

    runner = imports.index((f"{package}.attention", "glm_pcp_decode"))
    assert imports.index((package, "attention")) < runner
    assert imports.index((package, "models")) < runner


@dataclass(frozen=True)
class Descriptor:
    cg_mode: str
    num_tokens: int
    num_reqs: int | None
    uniform_token_count: int | None = None


@pytest.fixture
def runtime(modules):
    mode = NS(FULL="FULL", PIECEWISE="PIECEWISE", NONE="NONE")
    platform = NS(is_ppu=lambda: True)
    config = NS(
        parallel_config=NS(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=16,
            data_parallel_size=1,
            pcp_shard_decode_requests=True,
            use_ubatching=False,
        ),
        model_config=NS(
            architecture="GlmMoeDsaForCausalLM",
            hf_text_config=NS(model_type="glm_moe_dsa"),
            enforce_eager=False,
        ),
        speculative_config=None,
    )
    manager = NS(vllm_config=config, graphs={}, calls=[], fallback=mode.PIECEWISE)

    def dispatch(
        cudagraph_manager,
        num_reqs,
        num_tokens,
        uniform_token_count,
        dp_size,
        dp_rank,
        **kwargs,
    ):
        manager.calls.append((num_reqs, num_tokens, dp_size, dp_rank, kwargs))
        graph = manager.graphs.get(num_tokens)
        if graph and graph.num_reqs >= num_reqs:
            return graph, None
        rows = num_reqs if manager.fallback == mode.NONE else None
        return Descriptor(manager.fallback, num_tokens, rows), None

    class PCP:
        def partition_batch(self, input_batch, batch_desc):
            return input_batch, batch_desc

    class Runner:
        def prepare_inputs(
            self, scheduler_output, batch_req_state, batch_desc, num_active_loras
        ):
            # ModelRunner bounds both host query offsets and seq_lens before
            # the manager has accessed globally numbered rows.
            rows = batch_desc.num_reqs or len(batch_req_state.req_ids)
            inputs = NS(offsets=list(range(rows + 1)), seq_lens=[1] * rows)
            return self.pcp_manager.partition_batch(inputs, batch_desc)

    modules("vllm.config", CUDAGraphMode=mode)
    modules("vllm.utils.math_utils", cdiv=lambda n, d: -(n // -d))
    modules("vllm.platforms", current_platform=platform)
    modules("vllm.v1.worker.gpu.cudagraph_utils", BatchExecutionDescriptor=Descriptor)
    modules("vllm.v1.worker.gpu.pcp_manager", PCPManager=PCP)
    runner = modules(
        "vllm.v1.worker.gpu.model_runner",
        GPUModelRunner=Runner,
        dispatch_cg_and_sync_dp=dispatch,
    )
    load_patch("vllm_sail/patch/enhancement/attention/glm_pcp_decode.py")
    r = Runner()
    r.pcp_manager = PCP()
    r.vllm_config = config
    return NS(
        dispatch=runner.dispatch_cg_and_sync_dp,
        manager=manager,
        cfg=config,
        platform=platform,
        runner=r,
    )


@pytest.mark.parametrize(
    ("pcp", "batch", "bucket"),
    [
        (2, 32, 16),
        (4, 17, 8),
        (8, 32, 4),
        (16, 8, 1),
        (16, 17, 2),
        (16, 32, 2),
        (16, 33, 4),
    ],
)
def test_global_rows_survive_local_full_dispatch(runtime, pcp, batch, bucket):
    r = runtime
    r.cfg.parallel_config.prefill_context_parallel_size = pcp
    peak = (batch + pcp - 1) // pcp
    captured = Descriptor("FULL", bucket, bucket, 1)
    r.manager.graphs[peak] = captured
    desc, sync = r.dispatch(
        r.manager, batch, peak, 1, 1, 0, max_query_len=1, uniform_decode=True
    )
    assert desc is captured and sync is None
    assert r.manager.calls == [
        (peak, peak, 1, 0, dict(max_query_len=1, uniform_decode=True))
    ]
    state = NS(req_ids=list(range(batch)), num_tokens=batch)
    inputs, local = r.runner.prepare_inputs(None, state, desc, 0)
    assert inputs.offsets == list(range(batch + 1))
    assert len(inputs.seq_lens) == batch
    assert local is captured
    for rank in range(pcp):
        rows = state.req_ids[rank::pcp]
        assert len(rows) <= local.num_reqs
        assert [inputs.offsets[i + 1] - inputs.offsets[i] for i in rows] == [1] * len(
            rows
        )


@pytest.mark.parametrize("mode", ["PIECEWISE", "NONE"])
def test_missing_capture_preserves_global_inputs(runtime, mode):
    r = runtime
    r.manager.fallback = mode
    desc, _ = r.dispatch(r.manager, 32, 2, 1, 1, 0, uniform_decode=True)
    assert desc == Descriptor(mode, 2, 32 if mode == "NONE" else None)
    inputs, local = r.runner.prepare_inputs(None, NS(req_ids=range(32)), desc, 0)
    assert inputs.offsets[-1] == 32
    assert local is desc


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("platform.is_ppu", lambda: False),
        ("cfg.model_config.architecture", "Glm5NextForCausalLM"),
        ("cfg.model_config.hf_text_config.model_type", "deepseek_v32"),
        ("cfg.model_config.enforce_eager", True),
        ("cfg.parallel_config.pcp_shard_decode_requests", False),
        ("cfg.parallel_config.pipeline_parallel_size", 2),
        ("cfg.parallel_config.data_parallel_size", 2),
        ("cfg.parallel_config.use_ubatching", True),
        ("cfg.speculative_config", object()),
    ],
)
def test_unrelated_execution_unchanged(runtime, path, value):
    obj = runtime
    *attrs, last = path.split(".")
    for attr in attrs:
        obj = getattr(obj, attr)
    setattr(obj, last, value)
    runtime.manager.graphs[2] = Descriptor("FULL", 2, 2, 1)
    desc, _ = runtime.dispatch(runtime.manager, 32, 2, 1, 1, 0, uniform_decode=True)
    assert desc.cg_mode == "PIECEWISE"
    assert runtime.manager.calls == [(32, 2, 1, 0, dict(uniform_decode=True))]


@pytest.mark.parametrize(
    ("rows", "tokens", "q", "dp", "kwargs"),
    [
        (1, 1, 1, 1, {}),
        (32, 32, 1, 1, {}),
        (32, 3, 1, 1, {}),
        (32, 0, None, 1, {}),
        (32, 2, None, 1, {}),
        (32, 4, 2, 1, {}),
        (32, 2, 1, 2, {}),
        (32, 2, 1, 1, dict(need_eager=True)),
        (32, 2, 1, 1, dict(uniform_decode=False)),
        (32, 2, 1, 1, dict(allow_ubatching=True)),
        (32, 2, 1, 1, dict(dp_sync_state=object())),
    ],
)
def test_dispatch_passes_original_shape_through(runtime, rows, tokens, q, dp, kwargs):
    opts = {"uniform_decode": True, **kwargs}
    runtime.dispatch(runtime.manager, rows, tokens, q, dp, 0, **opts)
    assert runtime.manager.calls == [(rows, tokens, dp, 0, opts)]
