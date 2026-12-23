# SPDX-License-Identifier: Apache-2.0
"""Translate the multimodal checkpoint to a physical-layer text model."""

import re
from copy import deepcopy


def text_name(name: str) -> str | None:
    if name.startswith("model.visual."):
        return None
    if name.startswith("model.language_model."):
        return "model." + name.removeprefix("model.language_model.")
    if name.startswith("loop_region_gate_"):
        m = re.fullmatch(r"loop_region_gate_1_([01])(\.(?:weight|bias))?", name)
        if m is None:
            raise ValueError(f"Unrecognized loop gate {name}")
        return f"model.loop_damp_gates.{m[1]}{m[2] or ''}"
    return name


def _indexer_types(c: dict, n: int) -> list[str]:
    """Resolve the physical layer schedule before reserving any extra KV slots."""
    if c.get("indexer_types") is not None:
        return c["indexer_types"]
    pattern = c.get("index_topk_pattern")
    if isinstance(pattern, str):
        if set(pattern) - {"F", "S"}:
            raise ValueError("Invalid GLM Loop indexer pattern")
        return ["full" if mode == "F" else "shared" for mode in pattern]
    if pattern is not None:
        return list(pattern)
    freq = max(1, c.get("index_topk_freq", 1))
    offset = c.get("index_skip_topk_offset", 2)
    return [
        "full" if max(i - offset + 1, 0) % freq == 0 else "shared" for i in range(n)
    ]


def _text_rope(c: dict) -> dict:
    # Text tokens have identical time, height and width positions.
    c.setdefault("rope_interleave", True)
    c.setdefault("indexer_rope_interleave", True)
    c.setdefault("qk_rope_head_dim", 64)
    legacy = c.pop("rope_scaling", None)
    rope = c.get("rope_parameters")
    if rope is None:
        rope = legacy or {}
    theta = c.pop("rope_theta", None)
    rope.setdefault("rope_theta", theta if theta is not None else 1_000_000.0)
    rope.setdefault("rope_type", "default")
    sections = rope.pop("mrope_section", [8, 12, 12])
    if (
        not c["rope_interleave"]
        or not c["indexer_rope_interleave"]
        or c.get("position_embedding_type", "mrope-interleave") != "mrope-interleave"
        or rope["rope_type"] != "default"
        or rope.get("partial_rotary_factor", 1.0) != 1.0
        or not sections
        or len(sections) != 3
        or min(sections) <= 0
        or 2 * sum(sections) != c["qk_rope_head_dim"]
    ):
        raise ValueError("Expected default interleaved GLM Loop rotary embeddings")
    return rope


def text_config(raw: dict) -> dict:
    c = deepcopy(raw["text_config"])
    c.setdefault("loop_cycles", 2)
    if c["model_type"] != "glm_loop_text" or c["loop_cycles"] != 2:
        raise ValueError("Expected a two-cycle GLM Loop text model")
    # Some exports only declare the tokenizer and dtype on the wrapper.
    for key in (
        "vocab_size",
        "tie_word_embeddings",
        "eos_token_id",
        "pad_token_id",
        "bos_token_id",
        "dtype",
    ):
        if key not in c and raw.get(key) is not None:
            c[key] = deepcopy(raw[key])
    # The generic DeepSeek layer would otherwise select a softmax router
    # without the GLM correction bias. Draft configs also need the FP32 dtype.
    c.setdefault("topk_method", "noaux_tc")
    c.setdefault("scoring_func", "sigmoid")
    c.setdefault("moe_router_dtype", "float32")
    c.setdefault("num_nextn_predict_layers", 1)
    c.setdefault("index_share_for_mtp_iteration", False)
    c.setdefault("loop_swa_window", 128)
    start = c.setdefault("loop_prelude_layers", 26)
    stop = start + c.setdefault("loop_layers", 28)
    coda = c.setdefault("loop_coda_layers", 24)
    n = c.setdefault("num_hidden_layers", 78)
    if not (0 < start < stop < n and stop + coda == n):
        raise ValueError("Inconsistent physical GLM Loop layer counts")
    modes = _indexer_types(c, n)
    layers = c.pop("layer_types", None)
    if (
        len(modes) != n
        or set(modes) - {"full", "shared"}
        or any(modes[i] != "full" for i in (0, start, stop))
        or (layers is not None and layers != ["indexed_attention"] * n)
    ):
        raise ValueError("Invalid GLM Loop indexer layout")
    mlp = c.pop("mlp_layer_types", None)
    dense = c.get("first_k_dense_replace")
    if dense is None:
        dense = mlp.count("dense") if mlp is not None else 3
    if not 0 <= dense <= start or (
        mlp is not None and mlp != ["dense"] * dense + ["sparse"] * (n - dense)
    ):
        raise ValueError("Expected a dense MLP prefix within the GLM Loop prelude")
    c["rope_parameters"] = _text_rope(c)
    c.update(
        model_type="glm_moe_dsa",
        architectures=["GlmLoopForCausalLM"],
        first_k_dense_replace=dense,
        indexer_types=modes,
        index_topk_pattern="".join("S" if m == "shared" else "F" for m in modes),
        moe_layer_freq=1,
        head_dim=c["qk_rope_head_dim"],
    )
    quant = deepcopy(raw["quantization_config"])
    if quant["quant_method"] == "mxfp4":
        c["expert_dtype"] = "mxfp4"
    elif quant["quant_method"] == "fp8":
        # Native block weights use vLLM's FP8 loader and weight_scale_inv.
        # Do not route mixed experts or per-channel scales through this path.
        exclusions = quant.get("modules_to_not_convert")
        if (
            quant.get("fmt") != "e4m3"
            or quant.get("activation_scheme") != "dynamic"
            or quant.get("weight_block_size") != [128, 128]
            or not isinstance(exclusions, list)
            or not all(isinstance(name, str) for name in exclusions)
            or quant.get("ignored_layers")
            or quant.get("fp8_channelwise_layers")
            or quant.get("expert_dtype", "fp8") != "fp8"
            or quant.get("store_dtype", "fp8") != "fp8"
        ):
            raise ValueError("Expected native dynamic E4M3 FP8 128x128 block weights")
    elif quant["quant_method"] != "compressed-tensors":
        raise ValueError("Expected MXFP4, block FP8 or compressed-tensors weights")
    for key in ("ignore", "fp8_channelwise_layers", "modules_to_not_convert"):
        if key in quant:
            quant[key] = [
                mapped for name in quant[key] if (mapped := text_name(name)) is not None
            ]
    c["quantization_config"] = quant
    return c


def register_config():
    from transformers import AutoConfig

    from .hf_config import GlmLoopConfig

    AutoConfig.register("glm_loop", GlmLoopConfig, exist_ok=True)
