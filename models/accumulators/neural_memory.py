"""
Neural-memory accumulator (Titans / MIRAS-inspired).

This accumulator treats the carried state S_{k-1} in (B, m, D) as an
*associative value memory* that is updated online, at test time, by a
closed-form gradient step on an L2 associative-memory loss. It captures the
three ideas that distinguish the Titans long-term memory module from a fixed
gate (Behrouz & Zhong, "Titans: Learning to Memorize at Test Time",
arXiv:2501.00663; the MIRAS framework that generalises it):

  1. Surprise-driven update. We read the memory with content-based queries,
     measure the prediction error (the "surprise"), and write that error back.
     The per-slot learning rate eta_k is *data dependent*, so surprising chunks
     move the memory more than predictable ones.
  2. Adaptive forgetting. A data-dependent decay alpha_k acts as a retention
     gate, letting the memory release stale content (Titans' weight decay).
  3. Momentum. The surprise signal is carried with a learned momentum beta so a
     single salient event influences several subsequent updates (Titans'
     momentary surprise + past surprise decomposition).

Faithfulness / simplification note: Titans realises memory as the *weights* of a
deep MLP updated by gradient descent. HASTE's accumulator interface threads a
fixed (B, m, D) activation state through the recurrence, so we realise the
memory on that activation state instead (the linear-associative-memory case of
MIRAS) while keeping a non-linear *readout* (`phi`) for expressivity. The write
direction `(v - read)` is exactly the negative gradient of
0.5 * ||read - v||^2, matching the Titans linear update, and the whole step is
differentiable so the projections/gates are trained end-to-end through the
chunk recurrence (the length curriculum supplies the unroll).

The optional momentum buffer is a non-trainable running tensor. It is reset
whenever the incoming `prev_state` is all zeros, which is exactly the start of a
sequence (`HASTEModel.init_state` returns zeros), so it never leaks across
independent sequences/batches.
"""

import torch
import torch.nn as nn
from torch import Tensor

from models.accumulators.base import StateAccumulatorBase
from models.registry import register


@register("accumulator", "neural_memory")
class NeuralMemoryAccumulator(StateAccumulatorBase):

    def __init__(
        self,
        hidden_dim: int,
        num_state_tokens: int,
        readout_hidden_factor: int = 2,
        use_momentum: bool = True,
        **kwargs,
    ):
        super().__init__(hidden_dim, num_state_tokens)
        self.use_momentum = use_momentum
        self.scale = hidden_dim ** -0.5

        # Associative addressing: queries read the memory, values are written.
        self.to_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_v = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Deep (non-linear) memory readout: gives the memory more expressive
        # power than a plain vector state, as Titans argues for deep memory.
        mem_hidden = hidden_dim * readout_hidden_factor
        self.phi = nn.Sequential(
            nn.Linear(hidden_dim, mem_hidden),
            nn.GELU(),
            nn.Linear(mem_hidden, hidden_dim),
        )

        # Data-dependent gates produce per-slot scalars from [prev_state, new].
        self.lr_gate = nn.Linear(hidden_dim * 2, 1)      # surprise step size eta
        self.forget_gate = nn.Linear(hidden_dim * 2, 1)  # retention/decay alpha

        # Learned momentum coefficient (in (0, 1) via sigmoid).
        self.momentum_logit = nn.Parameter(torch.tensor(0.0))

        self.norm = nn.LayerNorm(hidden_dim)

        # Bias the forget gate toward retention at init so early training keeps
        # most of the accumulated state (avoids wiping memory before the gates
        # have learned anything useful).
        nn.init.constant_(self.forget_gate.bias, -2.0)
        nn.init.constant_(self.lr_gate.bias, 0.0)

        # Non-trainable running momentum buffer (lazily shaped to the batch).
        self._momentum = None

    def _reset_momentum_if_needed(self, prev_state: Tensor) -> None:
        """Reset momentum at the start of a sequence (prev_state all zeros)."""
        need_reset = (
            self._momentum is None
            or self._momentum.shape != prev_state.shape
            or self._momentum.device != prev_state.device
            or bool((prev_state.abs().sum() == 0).item())
        )
        if need_reset:
            self._momentum = torch.zeros_like(prev_state)

    def forward(self, prev_state: Tensor, new_encoding: Tensor) -> Tensor:
        # --- content-based read of the current memory ---
        q = self.to_q(new_encoding)                      # (B, m, D)
        v = self.to_v(new_encoding)                      # (B, m, D)
        mem = self.phi(prev_state)                       # (B, m, D) deep readout

        scores = torch.matmul(q, prev_state.transpose(1, 2)) * self.scale  # (B, m, m)
        attn = torch.softmax(scores, dim=-1)
        read = torch.matmul(attn, mem)                   # (B, m, D)

        # --- surprise: negative gradient of 0.5 * ||read - v||^2 ---
        surprise = v - read                              # (B, m, D)

        # --- data-dependent gates ---
        gate_in = torch.cat([prev_state, new_encoding], dim=-1)  # (B, m, 2D)
        eta = torch.sigmoid(self.lr_gate(gate_in))       # (B, m, 1)
        alpha = torch.sigmoid(self.forget_gate(gate_in))  # (B, m, 1)

        # --- write with optional momentum ---
        if self.use_momentum:
            self._reset_momentum_if_needed(prev_state)
            beta = torch.sigmoid(self.momentum_logit)
            momentum = beta * self._momentum + eta * surprise
            updated = (1.0 - alpha) * prev_state + momentum
            # Detach the stored momentum so the graph does not grow across the
            # full chunk recurrence (inner-loop memory, as in Titans).
            self._momentum = momentum.detach()
        else:
            updated = (1.0 - alpha) * prev_state + eta * surprise

        return self.norm(updated)
