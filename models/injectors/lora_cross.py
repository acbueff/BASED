"""
LoRA cross-attention injector.

Applies a low-rank projection (bottleneck) to state tokens before
prepending. Tests whether constraining the injection capacity helps
the model learn more compact state representations.
"""

import torch
import torch.nn as nn
from typing import Dict, Any
from torch import Tensor

from models.injectors.base import StateInjectorBase
from models.registry import register


@register("injector", "lora_cross")
class LoRACrossInjector(StateInjectorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, rank: int = 64, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)
        self.down = nn.Linear(hidden_dim, rank, bias=False)
        self.up = nn.Linear(rank, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.zeros_(self.up.weight)

    def prepare_inputs(
        self,
        state_tokens: Tensor,
        chunk_embeds: Tensor,
        chunk_attention_mask: Tensor,
        chunk_position_ids: Tensor,
        state_position_ids: Tensor,
    ) -> Dict[str, Any]:
        projected_state = self.norm(state_tokens + self.up(self.down(state_tokens)))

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
