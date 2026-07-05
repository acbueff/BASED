"""Abstract base class for state injection adapters."""

from abc import ABC, abstractmethod
from typing import Dict, Any

import torch.nn as nn
from torch import Tensor


class StateInjectorBase(ABC, nn.Module):
    """
    Prepares inputs for the base model with state tokens injected.

    Given state_tokens and chunk input_ids, produces a dict of keyword
    arguments that can be passed to the base model's forward() method.
    """

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_state_tokens = num_state_tokens

    @abstractmethod
    def prepare_inputs(
        self,
        state_tokens: Tensor,
        chunk_embeds: Tensor,
        chunk_attention_mask: Tensor,
        chunk_position_ids: Tensor,
        state_position_ids: Tensor,
    ) -> Dict[str, Any]:
        """
        Returns a dict with keys like 'inputs_embeds', 'attention_mask',
        'position_ids', 'labels' that can be passed to the base model.
        """
        ...
