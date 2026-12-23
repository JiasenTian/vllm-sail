# SPDX-License-Identifier: Apache-2.0
"""Load the GLM Loop text backbone and select its own NextN loader."""

from transformers import GlmMoeDsaConfig, PretrainedConfig

from .config import text_config


class GlmLoopTextConfig(GlmMoeDsaConfig):
    def update(self, config_dict):
        # SpeculativeConfig rewrites the text config into a DeepSeek draft.
        # Keep its metadata and select the Loop-specific checkpoint mapping.
        if self.model_type == "deepseek_mtp" and config_dict.get("architectures") == [
            "DeepseekV32MTPModel"
        ]:
            config_dict = {**config_dict, "architectures": ["GlmLoopMTPModel"]}
        super().update(config_dict)


class GlmLoopConfig(PretrainedConfig):
    model_type = "glm_loop"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return GlmLoopTextConfig.from_dict(text_config(config_dict), **kwargs)
