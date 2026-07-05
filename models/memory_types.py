"""
Memory-type embeddings and gating for the two-lane architecture.

Three memory types:
  GIST  (0) — soft state tokens carrying diffuse/contextual information
  FACT  (1) — re-encoded retained tokens carrying exact retrievable facts
  CHUNK (2) — current input chunk tokens

Type embeddings are added to each segment's representations before the
frozen decoder, giving it a learned signal to distinguish memory lanes.

GistGate is an optional MLP that modulates the gist state before injection,
allowing learned suppression/amplification of gist dimensions.
"""

import torch
import torch.nn as nn
from torch import Tensor


GIST_TYPE = 0
FACT_TYPE = 1
CHUNK_TYPE = 2
NUM_MEMORY_TYPES = 3


class MemoryTypeEmbedding(nn.Module):
    """Learned embeddings added per-position based on memory type."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(NUM_MEMORY_TYPES, hidden_dim)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(
        self,
        gist_embeds: Tensor,
        chunk_embeds: Tensor,
        fact_embeds: Tensor = None,
    ) -> tuple:
        """Add type embeddings to each segment.

        Args:
            gist_embeds: (B, m, D) soft state token embeddings
            chunk_embeds: (B, C, D) current chunk embeddings
            fact_embeds: (B, k, D) retained fact token embeddings, or None

        Returns:
            Tuple of typed embeddings in same order as inputs.
        """
        gist_typed = gist_embeds + self.embedding.weight[GIST_TYPE]
        chunk_typed = chunk_embeds + self.embedding.weight[CHUNK_TYPE]

        if fact_embeds is not None:
            fact_typed = fact_embeds + self.embedding.weight[FACT_TYPE]
            return gist_typed, chunk_typed, fact_typed
        return gist_typed, chunk_typed, None


class GistGate(nn.Module):
    """Learned gate that modulates gist state before injection.

    Produces a per-dimension scalar in [0, 1] that controls how much
    of each gist dimension passes through to the decoder.
    """

    def __init__(self, hidden_dim: int, bottleneck: int = 256):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, gist_state: Tensor) -> Tensor:
        """Apply learned gating to gist state.

        Args:
            gist_state: (B, m, D)

        Returns:
            gated: (B, m, D) — element-wise gated gist state
        """
        return gist_state * self.gate(gist_state)
