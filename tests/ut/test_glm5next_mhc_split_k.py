# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the opt-in GLM-5.3-Flash V900 mHC launch plan."""

import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.support.modules import load_patch
from vllm_sail.models.glm5_next import mhc_split_k as plan

FLAG = "VLLM_SAIL_GLM5NEXT_MHC_SPLIT_K"
EXPECTED = {64: 32, 128: 32, 256: 32, 512: 16, 1024: 8, 2048: 4, 4096: 4}


class Tensor:
    is_cuda = True
    device = "cuda:0"

    def __init__(self, *shape, dtype="fp32"):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return id(self)


class Model:
    config = SimpleNamespace(mhc=True, hidden_size=4096, hc_mult=4)

    def __init__(self):
        self.layer = SimpleNamespace(
            hc_attn_fn=Tensor(24, 16384), hc_ffn_fn=Tensor(24, 16384)
        )
        self._active_layers = [self.layer]


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    compiler = SimpleNamespace(is_compiling=lambda: False)
    torch = SimpleNamespace(
        compiler=compiler,
        bfloat16="bf16",
        float32="fp32",
        zeros=Mock(side_effect=lambda *s, **k: s),
    )
    dg = SimpleNamespace(
        is_ppu_17=Mock(return_value=True),
        is_deep_gemm_supported=Mock(return_value=True),
        tf32_hc_prenorm_gemm=Mock(),
    )
    version = Mock(return_value="1.1.0.dev383+ppu1.7-202612171500")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm_sail.utils.deep_gemm", dg)
    monkeypatch.setitem(sys.modules, "deep_gemm", dg)
    monkeypatch.setattr(plan.metadata, "version", version)
    cfg = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=4096))
    plan._supported.cache_clear()
    yield SimpleNamespace(torch=torch, dg=dg, cfg=cfg, model=Model(), version=version)
    plan._supported.cache_clear()
    plan._models.clear()
    plan._weights.clear()


def test_only_registered_projections_and_measured_shapes(backend):
    b = backend
    plan.prepare(b.model, b.cfg)
    plan.prepare(b.model, b.cfg)
    b.dg.tf32_hc_prenorm_gemm.assert_not_called()
    fn = b.model.layer.hc_attn_fn
    for m in (0, 1, 32, 63, 65, 127, 129, 513, 2049, 8192, *EXPECTED):
        x = Tensor(m, 16384, dtype="bf16")
        expected = EXPECTED.get(m, 1)
        assert plan.splits_for(x, fn) == expected
        assert plan.splits_for(x, b.model.layer.hc_ffn_fn) == expected
        assert plan.splits_for(x, Tensor(24, 16384)) == 1
    b.version.assert_called_once_with("deep_gemm")
    b.dg.is_ppu_17.assert_called_once_with()
    assert plan.splits_for(Tensor(64, 16384), fn) == 1
    assert plan.splits_for(Tensor(64, 4096, dtype="bf16"), fn) == 1
    b.torch.compiler.is_compiling = lambda: True
    assert plan.splits_for(Tensor(64, 16384, dtype="bf16"), fn) == 1


@pytest.mark.parametrize(
    "gate", ["flag", "device", "gemm", "api", "version", "metadata", "shape"]
)
def test_unverified_runtime_stays_single_split(backend, monkeypatch, gate):
    b = backend
    if gate == "flag":
        monkeypatch.setenv(FLAG, "0")
    elif gate == "device":
        b.dg.is_ppu_17.return_value = False
    elif gate == "gemm":
        b.dg.is_deep_gemm_supported.return_value = False
    elif gate == "api":
        b.dg.tf32_hc_prenorm_gemm = None
    elif gate == "version":
        b.version.return_value = "1.1.0.dev383+unverified"
    elif gate == "metadata":
        b.version.side_effect = plan.metadata.PackageNotFoundError("deep_gemm")
    else:
        b.model.config = SimpleNamespace(mhc=True, hidden_size=5120, hc_mult=4)
    plan.prepare(b.model, b.cfg)
    assert not plan._weights and not plan._models
    if gate in ("flag", "device", "gemm", "shape"):
        b.version.assert_not_called()


def test_no_eligible_projections_preserves_default_warmup(backend):
    b = backend
    del b.model.layer.hc_attn_fn
    b.model.layer.hc_ffn_fn.is_cuda = False
    plan.prepare(b.model, b.cfg)
    assert not plan._weights and not plan._models
    original = Mock(return_value=[])
    opts = dict(hidden_size=4096, hc_mult=4, include_pre_gemm_splits=True)
    assert plan.warmup_keys(original, None, b.cfg, **opts) is original.return_value
    original.assert_called_once_with(None, b.cfg, **opts)


@pytest.fixture
def prenorm(backend, modules):
    platform = SimpleNamespace(is_ppu=Mock(return_value=True))
    modules("vllm.platforms", current_platform=platform)
    modules("vllm.utils.torch_utils", direct_register_custom_op=Mock())
    modules("vllm_sail.models.glm5_next.mhc_split_k", splits_for=plan.splits_for)
    fallback = Mock()
    modules(
        "vllm.model_executor.kernels.mhc.tilelang_kernels",
        _HC_PRENORM_GEMM_TILELANG_KERNEL=fallback,
    )

    def upstream(*args, **kwargs):
        return args, kwargs

    tilelang = modules(
        "vllm.model_executor.kernels.mhc.tilelang",
        _hc_prenorm_gemm_outputs=upstream,
        mhc_pre_tilelang=Mock(),
        _mhc_pre_tilelang_fake=Mock(),
        mhc_fused_post_pre_tilelang=Mock(),
        _mhc_fused_post_pre_tilelang_fake=Mock(),
    )
    load_patch("vllm_sail/patch/enhancement/attention/mhc_tilelang.py")
    return SimpleNamespace(
        op=tilelang._hc_prenorm_gemm_outputs, fallback=fallback, platform=platform
    )


@pytest.mark.parametrize("m,split", [*EXPECTED.items(), (65, 1)])
def test_launch_matches_accumulators(backend, prenorm, m, split):
    b = backend
    plan.prepare(b.model, b.cfg)
    x = Tensor(m, 16384, dtype="bf16")
    fn = b.model.layer.hc_attn_fn
    out, sq = prenorm.op(x, fn, hidden_size=4096, hc_mult=4)
    assert out == (split, m, 24) and sq == (split, m)
    b.dg.tf32_hc_prenorm_gemm.assert_called_once_with(x, fn, out, sq, split)
    assert all(c.kwargs["dtype"] == "fp32" for c in b.torch.zeros.call_args_list)


def test_tilelang_fallback_ignores_registered_splits(backend, prenorm):
    b = backend
    plan.prepare(b.model, b.cfg)
    x, fn = Tensor(128, 16384, dtype="bf16"), b.model.layer.hc_attn_fn
    assert plan.splits_for(x, fn) == 32
    b.dg.is_deep_gemm_supported.return_value = False
    out, sq = prenorm.op(x, fn, hidden_size=4096, hc_mult=4)
    assert out == (1, 128, 24) and sq == (1, 128)
    prenorm.fallback.assert_called_once_with(x, fn, out, sq, 4096, 4)
    b.dg.tf32_hc_prenorm_gemm.assert_not_called()


def test_non_ppu_delegates_before_allocating(backend, prenorm):
    prenorm.platform.is_ppu.return_value = False
    args = Tensor(128, 16384, dtype="bf16"), backend.model.layer.hc_attn_fn
    opts = dict(hidden_size=4096, hc_mult=4, use_tilelang_fallback=False)
    assert prenorm.op(*args, **opts) == (args, opts)
    backend.torch.zeros.assert_not_called()
    backend.dg.is_deep_gemm_supported.assert_not_called()


@dataclass(frozen=True)
class Key:
    n_splits: int
    norm_eps: float
    is_broadcast: bool = False


@pytest.mark.parametrize(
    "limit,extra",
    [(63, set()), (64, {32}), (512, {16, 32}), (4096, {4, 8, 16, 32})],
)
def test_warmup_retains_fused_and_covers_exact_splits(backend, limit, extra):
    b = backend
    b.cfg.scheduler_config.max_num_batched_tokens = limit
    plan.prepare(b.model, b.cfg)
    base = [Key(1, 1e-5), Key(1, 1e-6), Key(8, 1e-5)]
    original = Mock(return_value=base)
    opts = dict(hidden_size=4096, hc_mult=4, include_pre_gemm_splits=True)
    keys = plan.warmup_keys(original, None, b.cfg, **opts)
    assert original.call_args.kwargs["include_pre_gemm_splits"] is False
    assert set(keys) == set(base) | {Key(s, e) for s in extra for e in (1e-5, 1e-6)}
    assert plan.warmup_keys(original, None, object(), **opts) is base
    assert original.call_args.kwargs == opts


def test_installed_patch_binds_after_weight_replacement(backend, modules):
    b = backend
    previous = b.model.layer.hc_attn_fn

    class MoE:
        def _init_mega_moe_experts(self):
            pass

        def forward(self):
            pass

    class ModelWrapper:
        language_model = SimpleNamespace(model=b.model, vllm_config=b.cfg)

        def process_weights_after_loading(self):
            b.model.layer.hc_attn_fn = Tensor(24, 16384)

    class BigFuse:
        def get_warmup_keys(self, vllm_config, **kwargs):
            return [Key(1, 1e-5), Key(8, 1e-5)]

    modules("vllm_sail", envs=plan.envs)
    modules("vllm_sail.models.glm5_next", mhc_split_k=plan)
    modules("vllm.platforms", current_platform=SimpleNamespace(is_ppu=lambda: True))
    modules("vllm.logger", init_logger=lambda name: SimpleNamespace())
    modules(
        "vllm.models.glm5next.nvidia.ops.kpool_compress", fwht128_quant_fp8=lambda q: q
    )
    modules(
        "vllm.models.glm5next.common.model",
        Glm5NextMoE=MoE,
        Glm5NextForConditionalGeneration=ModelWrapper,
    )
    modules(
        "vllm.model_executor.kernels.mhc.tilelang_kernels",
        MhcPreBigFuseTileLangKernel=BigFuse,
    )
    load_patch("vllm_sail/patch/enhancement/models/glm5_next.py")
    assert not plan._weights
    kernel = BigFuse()
    ModelWrapper().process_weights_after_loading()
    x = Tensor(64, 16384, dtype="bf16")
    assert plan.splits_for(x, previous) == 1
    assert plan.splits_for(x, b.model.layer.hc_attn_fn) == 32
    keys = kernel.get_warmup_keys(b.cfg, hidden_size=4096, hc_mult=4)
    assert {k.n_splits for k in keys} == {1, 4, 8, 16, 32}
