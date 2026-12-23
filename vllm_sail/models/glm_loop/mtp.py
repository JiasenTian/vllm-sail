# SPDX-License-Identifier: Apache-2.0
"""Text-only GLM Loop draft using the PPU-compatible DeepSeek MLA predictor."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.deepseek_mtp import DeepSeekMTP
from vllm.model_executor.models.utils import WeightsMapper

from .config import text_name

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
    from vllm.config import VllmConfig


class GlmLoopMTP(DeepSeekMTP):
    """Run one physical NextN block, reusing it across speculative steps.

    The loader applies the text prefix mapping to the draft's quantization
    lists before building its layers. The extra mtp_block component belongs
    to parameter names only. The inherited predictor computes its own first
    Top-K and exposes compaction and index reuse hooks to the speculator.
    """

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config = vllm_config.model_config.hf_config
        if config.num_nextn_predict_layers != 1:
            raise ValueError("GLM Loop requires exactly one physical MTP layer")
        # Resolve fused FP8 channelwise and INT8 exclusions before construction.
        quant = vllm_config.quant_config
        if quant is not None:
            quant.packed_modules_mapping = {
                **quant.packed_modules_mapping,
                **self.packed_modules_mapping,
            }
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # The checkpoint only contains the target embedding and output matrix.
        # load_eagle_model installs them after loading. Keep the draft's own
        # shared_head.norm and drop the uninitialized vocabulary parameters.
        self.model.embed_tokens = None
        self.model.layers[str(config.num_hidden_layers)].shared_head.head = None

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        # DefaultModelLoader can skip entire target-only safetensors shards.
        # The draft sits at physical layer 78 even though the loop runs 106 slots.
        layer = self.config.num_hidden_layers
        return not name.startswith(
            (f"model.language_model.layers.{layer}.", f"model.layers.{layer}.")
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Mixed shards can still contain target tensors. DeepSeekMTP owns the
        # mtp_block rewrite, expert sharding and fused projection loading.
        return super().load_weights(
            (mapped, tensor)
            for name, tensor in weights
            if not self.is_unused_checkpoint_weight(name)
            and (mapped := text_name(name)) is not None
        )
