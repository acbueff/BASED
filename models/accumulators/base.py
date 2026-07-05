"""Abstract base class for state accumulators."""

from abc import ABC, abstractmethod

import torch.nn as nn
from torch import Tensor


class StateAccumulatorBase(ABC, nn.Module):
    """
    Recurrently updates the accumulated state given new chunk encoding.
    Input:  prev_state (batch, m, hidden_dim), new_encoding (batch, m, hidden_dim)
    Output: updated_state (batch, m, hidden_dim)
    """

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_state_tokens = num_state_tokens

    @abstractmethod
    def forward(self, prev_state: Tensor, new_encoding: Tensor) -> Tensor:
        ...
