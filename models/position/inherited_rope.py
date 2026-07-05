"""
Inherited RoPE position scheme.

State tokens get contiguous position IDs [0, 1, ..., m-1].
Chunk tokens get contiguous IDs starting at m: [m, m+1, ..., m+C-1].
"""

import torch
from torch import Tensor

from models.position.base import PositionSchemeBase
from models.registry import register


@register("position", "inherited_rope")
class InheritedRoPEPosition(PositionSchemeBase):

    def __init__(self, num_state_tokens: int, **kwargs):
        super().__init__(num_state_tokens)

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
