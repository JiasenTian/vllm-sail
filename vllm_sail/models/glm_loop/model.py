# SPDX-License-Identifier: Apache-2.0
"""GLM Loop with shared physical decoder weights and distinct attention caches."""

from copy import copy

import torch
from torch import nn
from torch.nn import functional as F
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2Model,
    GlmMoeDsaForCausalLM,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.v1.attention.backends.mla.index_group import (
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)

from .config import text_name
from .dual_bank import bind_pair


def _share_children(module):
    # Reuse the actual projection and MoE modules, including any tensors
    # replaced by quantization during process_weights_after_loading.
    result = copy(module)
    result._modules = module._modules.copy()
    return result


def _repeat(layer, slot, prefix, vllm_config, builder):
    repeated = _share_children(layer)
    repeated.layer_idx = slot
    attn = repeated.self_attn = _share_children(layer.self_attn)
    first = layer.self_attn.mla_attn.mla_attn
    attn.indexer = attn.indexer_rope_emb = None
    modules = MLAModules(
        kv_a_layernorm=attn.kv_a_layernorm,
        kv_b_proj=attn.kv_b_proj,
        rotary_emb=attn.rotary_emb,
        o_proj=attn.o_proj,
        fused_qkv_a_proj=attn.fused_qkv_a_proj,
        kv_a_proj_with_mqa=None,
        q_a_layernorm=attn.q_a_layernorm,
        q_b_proj=attn.q_b_proj,
        q_proj=None,
        indexer=None,
        is_sparse=True,
        topk_indices_buffer=first.impl.topk_indices_buffer,
        index_group_builder=builder,
    )
    attn.mla_attn = MultiHeadLatentAttentionWrapper(
        attn.hidden_size,
        attn.num_local_heads,
        attn.scaling,
        attn.qk_nope_head_dim,
        attn.qk_rope_head_dim,
        attn.v_head_dim,
        attn.q_lora_rank,
        attn.kv_lora_rank,
        modules,
        vllm_config.cache_config,
        vllm_config.quant_config,
        f"{prefix}.layers.{slot}.self_attn",
        skip_topk=True,
    )
    bind_pair(
        first,
        attn.mla_attn.mla_attn,
        vllm_config.model_config.hf_config.loop_swa_window,
    )
    return repeated


class GlmLoopModel(DeepseekV2Model):
    def __init__(self, *, vllm_config, prefix=""):
        pc = vllm_config.parallel_config
        if pc.pipeline_parallel_size != 1 or pc.use_sequence_parallel_moe:
            raise ValueError(
                "GLM Loop requires one pipeline stage and replicated residuals"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        c = self.config
        self.begin = c.loop_prelude_layers
        self.end = self.begin + c.loop_layers
        self.loop_damp_gates = nn.ModuleList(
            nn.Linear(c.hidden_size, 1, bias=True) for _ in range(c.loop_cycles)
        )
        topk = self.layers[
            self.begin
        ].self_attn.mla_attn.mla_attn.impl.topk_indices_buffer
        builder = SparseMLAIndexGroupBuilder(
            topk, get_sparse_mla_index_group_max_rows(vllm_config)
        )
        # Keep the physical checkpoint namespace. Only the second cycle
        # allocates new KV slots, numbered after the backbone.
        self.second_cycle = nn.ModuleList(
            _repeat(
                self.layers[self.begin + i],
                c.num_hidden_layers + c.num_nextn_predict_layers + i,
                prefix,
                vllm_config,
                builder,
            )
            for i in range(c.loop_layers)
        )

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        hidden = (
            self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        )
        residual = None
        for i in range(self.begin):
            hidden, residual = self.layers[i](positions, hidden, residual)
        hidden = hidden + residual
        for k, gate in enumerate(self.loop_damp_gates):
            x = hidden
            beta = torch.sigmoid(gate(F.rms_norm(x, (self.hidden_size,))))
            hidden, residual = x.clone(), None
            for i in range(self.end - self.begin):
                layer = self.layers[self.begin + i] if k == 0 else self.second_cycle[i]
                hidden, residual = layer(positions, hidden, residual)
            hidden = x + beta * ((hidden + residual) - x)
        residual = None
        for i in range(self.end, self.end_layer):
            hidden, residual = self.layers[i](positions, hidden, residual)
        return self.norm(hidden, residual)[0]


class GlmLoopForCausalLM(GlmMoeDsaForCausalLM):
    model_cls = GlmLoopModel
    # vLLM restores the original top-level quantization_config after the
    # Transformers parser returns. Map its lists before constructing layers.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )

    def load_weights(self, weights):
        def mapped():
            for name, tensor in weights:
                name = text_name(name)
                if name is None:
                    continue
                if (
                    name.startswith("model.layers.")
                    and int(name.split(".")[2]) >= self.config.num_hidden_layers
                ):
                    continue
                yield name, tensor

        loaded = super().load_weights(mapped())
        expected = {
            f"model.loop_damp_gates.{i}.{p}" for i in (0, 1) for p in ("weight", "bias")
        }
        if missing := expected - loaded:
            raise ValueError(f"Missing GLM Loop gates: {sorted(missing)}")
        return loaded
