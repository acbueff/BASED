"""Abstract base class for chunk encoders."""

from abc import ABC, abstractmethod

import torch.nn as nn
from torch import Tensor


class ChunkEncoderBase(ABC, nn.Module):
    """
    Maps chunk hidden states to m summary vectors.
    Input:  (batch, chunk_len, hidden_dim)
    Output: (batch, num_state_tokens, hidden_dim)
    """

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_state_tokens = num_state_tokens

    @abstractmethod
    def forward(self, chunk_hidden: Tensor) -> Tensor:
        ...
