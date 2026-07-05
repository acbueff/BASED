"""
KV-projection prepend injector.

Projects state tokens through per-head linear layers before prepending,
giving each attention head a specialized view of the compressed state.
Still uses inputs_embeds injection (not direct KV cache manipulation).
"""

import torch
import torch.nn as nn
from typing import Dict, Any
from torch import Tensor

from models.injectors.base import StateInjectorBase
from models.registry import register


@register("injector", "prepend_kv")
class PrependKVInjector(StateInjectorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, num_heads: int = 12, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)
        self.head_projs = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim // num_heads) for _ in range(num_heads)
        ])
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def prepare_inputs(
        self,
        state_tokens: Tensor,
        chunk_embeds: Tensor,
        chunk_attention_mask: Tensor,
        chunk_position_ids: Tensor,
        state_position_ids: Tensor,
    ) -> Dict[str, Any]:
        head_outputs = [proj(state_tokens) for proj in self.head_projs]
        multi_head = torch.cat(head_outputs, dim=-1)
        projected_state = self.norm(state_tokens + self.out_proj(multi_head))

        B, m, D = projected_state.shape
        inputs_embeds = torch.cat([projected_state, chunk_embeds], dim=1)
        state_mask = torch.ones(B, m, device=chunk_embeds.device, dtype=chunk_attention_mask.dtype)
        attention_mask = torch.cat([state_mask, chunk_attention_mask], dim=1)
        position_ids = torch.cat([state_position_ids, chunk_position_ids], dim=1)

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
