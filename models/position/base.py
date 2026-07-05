"""Abstract base class for positional encoding schemes for state tokens."""

from abc import ABC, abstractmethod

import torch.nn as nn
from torch import Tensor


class PositionSchemeBase(ABC, nn.Module):
    """
    Assigns position IDs to state tokens given chunk context.
    Returns: position_ids tensor of shape (batch, num_state_tokens)
    """

    def __init__(self, num_state_tokens: int, **kwargs):
        super().__init__()
        self.num_state_tokens = num_state_tokens

    @abstractmethod
    def assign_positions(
        self,
        batch_size: int,
        chunk_idx: int,
        chunk_size: int,
        device: str = "cpu",
    ) -> Tensor:
        """
        Returns position IDs for state tokens: (batch, num_state_tokens).
        Also returns the starting position for chunk tokens so they can
        be assigned contiguous IDs after the state positions.
        """
        ...

    def get_chunk_start_position(
        self, chunk_idx: int, chunk_size: int
    ) -> int:
        """Returns the first position ID for chunk tokens."""
        return self.num_state_tokens

    def apply_position_embedding(self, state_tokens: Tensor) -> Tensor:
        """Optionally add learned positional info to state token embeddings.
        Default: identity (no-op). Override in schemes that learn embeddings."""
        return state_tokens
