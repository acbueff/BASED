"""
Multi-layer (deep) prepend injector.

Applies a small 2-layer transformer to state tokens before prepending,
giving the injection path more expressive power to adapt the state
representation to the base model's embedding space.
"""

import torch
import torch.nn as nn
from typing import Dict, Any
from torch import Tensor

from models.injectors.base import StateInjectorBase
from models.registry import register


@register("injector", "multi_layer")
class MultiLayerInjector(StateInjectorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, num_layers: int = 2, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 2,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def prepare_inputs(
        self,
        state_tokens: Tensor,
        chunk_embeds: Tensor,
        chunk_attention_mask: Tensor,
        chunk_position_ids: Tensor,
        state_position_ids: Tensor,
    ) -> Dict[str, Any]:
        B, m, D = state_tokens.shape
        processed_state = self.transformer(state_tokens)

        inputs_embeds = torch.cat([processed_state, chunk_embeds], dim=1)
        state_mask = torch.ones(B, m, device=chunk_embeds.device, dtype=chunk_attention_mask.dtype)
        attention_mask = torch.cat([state_mask, chunk_attention_mask], dim=1)
        position_ids = torch.cat([state_position_ids, chunk_position_ids], dim=1)

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
