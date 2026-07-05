"""
Flamingo-style gated cross-attention injector.

A learned sigmoid gate controls how much state information is
injected. The gate is conditioned on the mean of chunk embeddings,
allowing the model to modulate injection based on current context.
"""

import torch
import torch.nn as nn
from typing import Dict, Any
from torch import Tensor

from models.injectors.base import StateInjectorBase
from models.registry import register


@register("injector", "gated_cross")
class GatedCrossInjector(StateInjectorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, init_scale: float = 0.0, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.gate_bias = nn.Parameter(torch.full((hidden_dim,), init_scale))

    def prepare_inputs(
        self,
        state_tokens: Tensor,
        chunk_embeds: Tensor,
        chunk_attention_mask: Tensor,
        chunk_position_ids: Tensor,
        state_position_ids: Tensor,
    ) -> Dict[str, Any]:
        B, m, D = state_tokens.shape
        chunk_summary = chunk_embeds.mean(dim=1, keepdim=True).expand(-1, m, -1)
        gate_input = torch.cat([state_tokens, chunk_summary], dim=-1)
        gate = torch.sigmoid(self.gate_proj(gate_input) + self.gate_bias)
        gated_state = state_tokens * gate

        inputs_embeds = torch.cat([gated_state, chunk_embeds], dim=1)
        state_mask = torch.ones(B, m, device=chunk_embeds.device, dtype=chunk_attention_mask.dtype)
        attention_mask = torch.cat([state_mask, chunk_attention_mask], dim=1)
        position_ids = torch.cat([state_position_ids, chunk_position_ids], dim=1)

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
