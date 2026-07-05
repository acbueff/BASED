"""Identity accumulator: ignores previous state, passes through new encoding only."""

from torch import Tensor

from models.accumulators.base import StateAccumulatorBase
from models.registry import register


@register("accumulator", "identity")
class IdentityAccumulator(StateAccumulatorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)

    def forward(self, prev_state: Tensor, new_encoding: Tensor) -> Tensor:
        return new_encoding
