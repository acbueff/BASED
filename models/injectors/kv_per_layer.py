"""
Per-layer KV injection.

Projects state tokens into per-layer key and value tensors, injected
via past_key_values. Each layer gets a dedicated, layer-appropriate
representation of the compressed context — unlike soft-token prepend
which injects at the embedding level only.

Activation Beacon (ICLR 2025) showed per-layer activation compression
scores 34.9 on LongBench vs 12.9 for AutoCompressor (soft-token).
"""

import torch
import torch.nn as nn
from typing import Dict, Any
from torch import Tensor
from transformers.cache_utils import DynamicCache

from models.injectors.base import StateInjectorBase
from models.registry import register


@register("injector", "kv_per_layer")
class KVPerLayerInjector(StateInjectorBase):

    def __init__(
        self,
        hidden_dim: int,
        num_state_tokens: int,
        num_layers: int = 28,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        **kwargs,
    ):
        super().__init__(hidden_dim, num_state_tokens)
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        kv_dim = num_kv_heads * head_dim

        self.k_projs = nn.ModuleList([
            nn.Linear(hidden_dim, kv_dim) for _ in range(num_layers)
        ])
        self.v_projs = nn.ModuleList([
            nn.Linear(hidden_dim, kv_dim) for _ in range(num_layers)
        ])

    def prepare_inputs(
        self,
        state_tokens: Tensor,
        chunk_embeds: Tensor,
        chunk_attention_mask: Tensor,
        chunk_position_ids: Tensor,
        state_position_ids: Tensor,
    ) -> Dict[str, Any]:
        B, m, D = state_tokens.shape
        _, C, _ = chunk_embeds.shape
        device = chunk_embeds.device

        cache = DynamicCache()
        for layer_idx in range(self.num_layers):
            k = self.k_projs[layer_idx](state_tokens)
            v = self.v_projs[layer_idx](state_tokens)
            k = k.view(B, m, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, m, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cache.update(k, v, layer_idx)

        past_mask = torch.ones(B, m, device=device, dtype=chunk_attention_mask.dtype)
        attention_mask = torch.cat([past_mask, chunk_attention_mask], dim=1)

        position_ids = chunk_position_ids + m

        return {
            "inputs_embeds": chunk_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": cache,
            "_loss_mask": torch.ones(B, C, device=device, dtype=torch.bool),
            "_kv_injection": True,
        }
