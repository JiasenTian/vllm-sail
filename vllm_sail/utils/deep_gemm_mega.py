# SPDX-License-Identifier: Apache-2.0
"""Supported PPU MegaMoE formats and lazy access to DeepGEMM."""

from __future__ import annotations

import functools
import importlib
from typing import NamedTuple


class MegaMoEFormat(NamedTuple):
    kernel: str
    transform: str | None
    activations: tuple[str, ...]
    min_hidden: int
    hidden_multiple: int
    intermediate_multiple: int


MEGA_MOE_FORMATS = {
    "fp8xfp8": MegaMoEFormat(
        "fp8_fp8_mega_moe",
        "transform_weights_for_fp8_mega_moe",
        ("swiglu", "swiglu_oai", "situ"),
        256,
        256,
        128,
    ),
    "fp4xfp4": MegaMoEFormat(
        "fp4_fp4_mega_moe", None, ("swiglu", "situ"), 2048, 512, 64
    ),
    "fp8xfp4": MegaMoEFormat(
        "fp8_fp4_mega_moe",
        "transform_weights_for_w4a8_mega_moe",
        ("swiglu", "situ"),
        256,
        256,
        128,
    ),
    "bf16xfp4": MegaMoEFormat(
        "bf16_fp4_mega_moe",
        "transform_weights_for_w4a16_mega_moe",
        ("situ",),
        256,
        256,
        128,
    ),
    "int8xint8": MegaMoEFormat(
        "int8_int8_mega_moe",
        "transform_weights_for_mega_moe",
        ("swiglu", "swiglu_oai", "situ"),
        2048,
        512,
        256,
    ),
}


MEGA_MOE_FP8_CHANNELWISE = "fp8_channelwise"
MEGA_MOE_INT8_CHANNELWISE = "int8_channelwise"


def mma_type_for_expert_dtype(expert_dtype: str) -> str:
    """Select the 810E INT8 kernel or the configured MXFP4 kernel."""
    from vllm_sail import envs as sail_envs

    if expert_dtype == "int8":
        return "int8xint8"
    mma_type = sail_envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE
    if mma_type == "int8xint8":
        raise ValueError("VLLM_SAIL_MEGA_MOE_MMA_TYPE=int8xint8 requires INT8 experts.")
    return mma_type


def mega_moe_kernel_kwargs(mma_type, activation, fast_math):
    """Translate vLLM's gated activation into DeepGEMM epilogue arguments."""
    name = activation.name
    kwargs = {"fast_math": fast_math}
    if name == "swiglu":
        # vLLM computes gate * sigmoid(alpha * gate) * (up + beta).
        if activation.beta == 1 and activation.alpha > 0:
            name = "swiglu_oai"
            kwargs["activation_alpha"] = activation.alpha
        elif activation.beta != 0 or activation.alpha != 1:
            raise ValueError(
                f"Unsupported SAIL MegaMoE SwiGLU parameters: "
                f"alpha={activation.alpha}, beta={activation.beta}."
            )
        kwargs["activation_clamp"] = activation.clamp
    elif name == "situ":
        kwargs["situ_beta"] = activation.alpha
        kwargs["situ_linear_beta"] = activation.beta or None
    else:
        raise ValueError(f"Unsupported vLLM MegaMoE activation {name!r}.")

    fmt = MEGA_MOE_FORMATS[mma_type]
    if name not in fmt.activations:
        raise ValueError(
            f"SAIL MegaMoE {mma_type} does not support activation {name!r}."
        )
    kwargs["activation"] = name
    if fmt.transform is None:
        kwargs["recipe"] = (1, 1, 32)
    return kwargs


def check_channelwise_expert_projections(
    quant_config, prefix, num_experts, projections, *, quant_type="float"
):
    """Require matching static channel weights and dynamic token inputs."""
    targets = quant_config.target_scheme_map
    if prefix in quant_config.ignore:
        raise ValueError(f"{prefix}: routed experts are ignored by quantization")

    if any(
        name.startswith(("re:", prefix + "."))
        or name == prefix
        or prefix.startswith(name + ".")
        for name in targets.keys() | set(quant_config.ignore)
    ):
        from vllm.model_executor.layers.fused_moe import RoutedExperts

        quant_config._add_fused_moe_to_target_scheme_map()
        layer = object.__new__(RoutedExperts)
        names = (
            f"{prefix}.{expert_id}.{proj}"
            for expert_id in range(num_experts)
            for proj in projections
        )
        schemes = ((name, quant_config.get_scheme_dict(layer, name)) for name in names)
    else:
        # Without overrides all projections inherit the same scheme.
        schemes = ((prefix, targets.get("RoutedExperts", targets.get("Linear"))),)

    for name, scheme in schemes:
        if quant_type is None:
            weight_spec = (scheme or {}).get("weights")
            quant_type = getattr(weight_spec, "type", None)
        if quant_type not in ("float", "int"):
            raise ValueError(f"{name}: expected FP8 or INT8 routed weights.")
        precision = "FP8" if quant_type == "float" else "INT8"
        for key, strategy, dynamic in (
            ("weights", "channel", False),
            ("input_activations", "token", True),
        ):
            spec = (scheme or {}).get(key)
            if not (
                spec is not None
                and spec.type == quant_type
                and spec.num_bits == 8
                and spec.symmetric
                and spec.strategy == strategy
                and spec.dynamic is dynamic
                and spec.block_structure is None
                and spec.group_size is None
            ):
                raise ValueError(
                    f"{name}: expected symmetric {precision} {key} with "
                    f"strategy={strategy} and dynamic={dynamic}."
                )
    return quant_type


@functools.cache
def mega_moe_api(mma_type: str):
    """Resolve only the DeepGEMM API required by the selected mode."""
    fmt = MEGA_MOE_FORMATS[mma_type]
    try:
        module = importlib.import_module("deep_gemm.mega")
    except ImportError as exc:
        raise RuntimeError(
            "PPU MegaMoE requires DeepGEMM-for-sail with deep_gemm.mega support."
        ) from exc
    required = ["get_symm_buffer_for_mega_moe", "mega_moe_pre_dispatch", fmt.kernel]
    if fmt.transform is not None:
        required.append(fmt.transform)
    missing = [name for name in required if not callable(getattr(module, name, None))]
    if missing:
        raise RuntimeError(
            f"PPU MegaMoE API is missing for {mma_type}: {', '.join(missing)}"
        )
    return module


def check_mega_moe_supported(
    device, hidden_size: int, intermediate_size: int | None, mma_type: str | None
):
    from vllm.platforms import current_platform

    from vllm_sail.utils.deep_gemm import is_deep_gemm_supported

    device_id = device.index or 0
    if mma_type is None:
        device_name = "Zhenwu 810E or Zhenwu M890"
    else:
        device_name = "Zhenwu 810E" if mma_type == "int8xint8" else "Zhenwu M890"
    if not (current_platform.is_ppu() and is_deep_gemm_supported()):
        raise NotImplementedError(f"SAIL MegaMoE requires {device_name} and DeepGEMM.")
    if mma_type == "int8xint8":
        capability = current_platform.get_device_capability(device_id=device_id)
        supported = capability is not None and (capability.major, capability.minor) == (
            8,
            0,
        )
    elif mma_type is None:
        capability = current_platform.get_device_capability(device_id=device_id)
        supported = capability is not None and (
            (capability.major, capability.minor) == (8, 0)
            or current_platform.has_device_capability(89, device_id=device_id)
        )
    else:
        supported = current_platform.has_device_capability(89, device_id=device_id)
    if not supported:
        raise NotImplementedError(f"SAIL MegaMoE requires {device_name} and DeepGEMM.")
    if mma_type is None:
        return
    fmt = MEGA_MOE_FORMATS[mma_type]
    if intermediate_size is not None and (
        hidden_size < fmt.min_hidden
        or hidden_size % fmt.hidden_multiple
        or intermediate_size <= 0
        or intermediate_size % fmt.intermediate_multiple
    ):
        raise ValueError(
            f"SAIL MegaMoE {mma_type} requires H >= {fmt.min_hidden} divisible by "
            f"{fmt.hidden_multiple} and positive I divisible by {fmt.intermediate_multiple}."
        )
    mega_moe_api(mma_type)
