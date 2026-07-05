"""
Learned positional embedding scheme.

Uses inherited_rope position IDs for RoPE (same as inherited_rope),
but ALSO adds a per-slot learned embedding vector to the state token
representations before injection. This lets the model learn what
positional signal is most useful for each state slot.

The trainable embedding adds parameters: m * hidden_dim.
"""

import torch
import torch.nn as nn
from torch import Tensor

from models.position.base import PositionSchemeBase
from models.registry import register


@register("position", "learned_embed")
class LearnedEmbedPosition(PositionSchemeBase):

    def __init__(self, num_state_tokens: int, hidden_dim: int = 1536, **kwargs):
        super().__init__(num_state_tokens)
        self.embed = nn.Embedding(num_state_tokens, hidden_dim)
        nn.init.normal_(self.embed.weight, std=0.02)

    def assign_positions(
        self,
        batch_size: int,
        chunk_idx: int,
        chunk_size: int,
        device: str = "cpu",
    ) -> Tensor:
        positions = torch.arange(self.num_state_tokens, device=device)
        return positions.unsqueeze(0).expand(batch_size, -1)

    def get_chunk_start_position(self, chunk_idx: int, chunk_size: int) -> int:
        return self.num_state_tokens

    def apply_position_embedding(self, state_tokens: Tensor) -> Tensor:
        B, m, D = state_tokens.shape
        idx = torch.arange(m, device=state_tokens.device)
        return state_tokens + self.embed(idx).unsqueeze(0)
