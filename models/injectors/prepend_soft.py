"""
Soft-token prepend injector.

Concatenates state vectors as extra inputs_embeds before the chunk tokens.
The base model sees them as normal tokens and produces K/V through its
standard forward pass. Labels for state positions are set to -100 (ignored).
"""

from typing import Dict, Any

import torch
from torch import Tensor

from models.injectors.base import StateInjectorBase
from models.registry import register


@register("injector", "prepend_soft")
class PrependSoftInjector(StateInjectorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)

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

        # Concat embeddings: [state_tokens | chunk_embeds]
        inputs_embeds = torch.cat([state_tokens, chunk_embeds], dim=1)  # (B, m+C, D)

        # Extend attention mask: state tokens are always attended to
        state_mask = torch.ones(B, m, device=device, dtype=chunk_attention_mask.dtype)
        attention_mask = torch.cat([state_mask, chunk_attention_mask], dim=1)  # (B, m+C)

        # Concat position IDs: [state_positions | chunk_positions]
        position_ids = torch.cat([state_position_ids, chunk_position_ids], dim=1)  # (B, m+C)

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
