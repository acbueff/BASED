"""
Token Retention Module — selects and retains important raw tokens across chunks.

Used by the hybrid architecture: soft state tokens provide global gist,
retained raw tokens provide retrievable facts.

Strategies:
  surprise       — tokens with highest NTP loss (original, poor for retrieval)
  tie            — O16 label-free long-range-dependency importance: surprise_local − surprise_full
                   (HIGH ⇒ distant within-chunk context helps ⇒ keep). Pre-computed by run_haste's
                   double base-forward (`base_forward_tie`) and threaded into score_and_select.
  uniform        — every n-th token (control)
  ner            — regex-based entity/number detection (no training)
  learned        — MLP on hidden states trained via self-distillation (Phase 7)
  recon_error    — tokens the soft state FAILED to capture (high reconstruction error)
  state_dissim   — tokens most dissimilar to the soft state centroid
  retrieval_head — attention from sparse retrieval heads only (Wu et al., ICLR 2025)
  span_recon     — sentence-level aggregation of recon_error scores
  leverage       — SVD-based statistical leverage / outlier scoring (Compactor-style)
  passage_anomaly — local coherence deviation at sentence level
  random         — random token selection (diagnostic baseline)
"""

import json
import re
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

def _ntp_surprise_from_logits(chunk_logits: Tensor, input_ids: Tensor) -> Tensor:
    """Per-token NTP surprise from chunk logits (the shared CE; used by BOTH the gate path
    (`base_forward_surprise`) and the eval path (`TokenRetainer.compute_surprise`) so the two are
    byte-identical given identical logits). chunk_logits: (B, C, V); input_ids: (B, C).
    Returns (B, C); position 0 = 0 (no left context to predict it)."""
    B, C = input_ids.shape
    shift_logits = chunk_logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    per_token_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        reduction="none",
    ).reshape(B, C - 1)
    return torch.cat([
        torch.zeros(B, 1, device=input_ids.device, dtype=per_token_loss.dtype),
        per_token_loss,
    ], dim=1)


def base_forward_logits(base_model, input_ids: Tensor) -> Tensor:
    """Logits of a chunk under a PLAIN base-model forward — NO accumulated HASTE soft state, LoRA
    adapters DISABLED if present (REQ R3-7). The single forward used by both the §A.4 surprise gate
    (PG19) and Arm A selection (RULER), so the gated surprise IS the selection surprise. (B, C) ->
    (B, C, V)."""
    import contextlib
    disable = getattr(base_model, "disable_adapter", None)
    ctx = disable() if callable(disable) else contextlib.nullcontext()
    with torch.no_grad(), ctx:
        return base_model(input_ids=input_ids).logits


def base_forward_surprise(base_model, input_ids: Tensor) -> Tensor:
    """Canonical Direction-B surprise (REQ R3-7): per-token NTP loss of a chunk under the raw base
    forward (no state, LoRA off). = `_ntp_surprise_from_logits(base_forward_logits(...), ...)`.
    Called identically by the §A.4 gate (PG19) and — via the same base logits fed to
    `compute_surprise` — by Arm A selection in `run_haste` (RULER). (B, C) -> (B, C)."""
    return _ntp_surprise_from_logits(base_forward_logits(base_model, input_ids), input_ids)


def _banded_causal_mask4d(C: int, W: int, device, dtype) -> Tensor:
    """Width-W CAUSAL banded additive mask (REQ T2-3, O16/TIE). Shape (1,1,C,C); 0.0 where position p
    may attend to key q and `finfo.min` (≈ -inf) elsewhere. Allowed iff `p-W+1 <= q <= p` — i.e. the W
    most-recent keys INCLUDING self (so position i-1, which predicts token i, sees context [i-W, i-1]).
    This is a 4D FLOAT mask (NOT a 2D padding mask, which would NOT override causality -> the model
    would attend to all past keys -> surprise_local ≈ surprise_full -> TIE ≈ 0, the F18-class trap the
    code lane flagged)."""
    idx = torch.arange(C, device=device)
    allowed = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= (idx[:, None] - (W - 1)))  # (C,C)
    m = torch.zeros(1, 1, C, C, device=device, dtype=dtype)
    m.masked_fill_(~allowed[None, None], torch.finfo(dtype).min)
    return m


def base_forward_local_surprise(base_model, input_ids: Tensor, W: int) -> Tensor:
    """Per-token surprise under a WIDTH-W causal-banded forward (REQ T2-3, O16/TIE): each position
    attends only to its W most-recent keys (incl. self) via `_banded_causal_mask4d`, LoRA disabled, no
    state. The local term of TIE. (B, C) -> (B, C). NB the banded 4D float mask is passed as
    `attention_mask`; the committed test `tests/test_tie_local_forward.py` asserts (at i >> W) that this
    actually changes the logits vs the full forward — so a backend that silently drops the 4D mask is
    caught, not certified."""
    import contextlib
    B, C = input_ids.shape
    try:
        dt = next(base_model.parameters()).dtype
    except StopIteration:
        dt = torch.float32
    mask4d = _banded_causal_mask4d(C, int(W), input_ids.device, dt)
    disable = getattr(base_model, "disable_adapter", None)
    ctx = disable() if callable(disable) else contextlib.nullcontext()
    with torch.no_grad(), ctx:
        logits = base_model(input_ids=input_ids, attention_mask=mask4d).logits
    return _ntp_surprise_from_logits(logits, input_ids)


def base_forward_tie(base_model, input_ids: Tensor, W: int) -> Tensor:
    """Canonical O16 TIE signal (long-range-dependency importance; REQ T2-1):
    `TIE_i = logP(x_i|full-left) − logP(x_i|local-window-W) = surprise_local − surprise_full` (HIGH ⇒
    the distant within-chunk context makes x_i easier ⇒ long-range-dependent ⇒ keep). It is a
    WITHIN-CHUNK (≤ chunk length, no cross-chunk state) signal. `TIE_i := 0` for `i < W` (EXPLICIT,
    REQ T2-7 — those positions have no W-wide left window, so the local≡full degeneracy is zeroed
    rather than left as float noise). One forward each for the full + banded terms; LoRA off. (B,C)->(B,C)."""
    full = base_forward_surprise(base_model, input_ids)             # surprise_full = −logP(x_i|x_<i)
    local = base_forward_local_surprise(base_model, input_ids, W)    # surprise_local = −logP(x_i|x_{i−W..i−1})
    tie = local - full
    W = int(W)
    if W > 0:
        tie[:, :W] = 0.0
    return tie


# Regex patterns for entity-like tokens (numbers, codes, proper-noun-like capitalised words)
_NEEDLE_PATTERNS = [
    re.compile(r'\b\d{3,}\b'),          # 3+ digit numbers
    re.compile(r'\b[A-Z][a-z]+\b'),     # Capitalised words (names, places)
    re.compile(r'\b[A-Z]{2,}\b'),       # Acronyms
    re.compile(r'key_[A-Za-z]'),        # RULER multikey format
]


class LearnedTokenScorer(nn.Module):
    """Small MLP that scores tokens for retention based on hidden states.

    Inspired by LKV (arxiv:2605.06676) — per-token scoring from
    hidden representations, trained via self-distillation.

    feature_mode (Direction B / Arm B, REQ R3-7):
      "none"          — the legacy ``hidden_dim->bottleneck->1`` head. The branch constructs the
                        Sequential IDENTICALLY to the pre-Arm-B class (same submodule names
                        ``scorer.0``/``scorer.2``, same init order), so the ``state_dict`` keys+shapes
                        are BYTE-IDENTICAL to ``clean.pt`` and the M3a downstream ckpts:
                        ``load_state_dict(strict=True)`` round-trips. DEFAULT.
      "plus_surprise" — augments the input with a z-normalized per-token surprise scalar:
                        ``s_i = MLP([h_i ; znorm(surprise_i)])``; the first Linear is
                        ``(hidden_dim+1)->bottleneck``. ``znorm`` uses FROZEN running (mean, std)
                        buffers fit on the PG19 TRAIN split (recorded in ``_meta``; see
                        ``scripts/train_downstream_selector.py``). Raw NTP CE is 0..~15 nats vs
                        ~unit-scale hiddens, so the scale MUST be normalized or the feature is
                        dominated / ignored by accident.
    """

    def __init__(self, hidden_dim: int, bottleneck: int = 256, feature_mode: str = "none",
                 query_mode: str = "none"):
        super().__init__()
        if feature_mode not in ("none", "plus_surprise"):
            raise ValueError(
                f"feature_mode must be 'none' or 'plus_surprise', got {feature_mode!r}")
        if query_mode not in ("none", "query"):
            raise ValueError(f"query_mode must be 'none' or 'query', got {query_mode!r}")
        self.feature_mode = feature_mode
        # query_mode (M3b / A1, REQ T2-3/T3-4): "none" = query-BLIND (default; the ratified F21/O11/M1/
        # M3a/F31/F32/F33 path). "query" = the A1 query-conditioned head s_i = MLP([h_i; ⟨h_q,h_i⟩; h_q⊙h_i]).
        # A plain attribute (NOT a buffer/param) so it is NOT in the state_dict — byte-identity is preserved;
        # `eval_selector_swap._scorer_query_mode` reads it (getattr default "none") to gate h_q pooling.
        self.query_mode = query_mode
        # in_dim layout (feature order in forward MUST match): h_i (hidden_dim) ⊕ [znorm(surprise) (1) if
        # plus_surprise] ⊕ [⟨h_q,h_i⟩ (1) ⊕ h_q⊙h_i (hidden_dim) if query]. With both "none" ⇒ in_dim ==
        # hidden_dim and the Sequential is EXACTLY the legacy one (submodule names scorer.0/scorer.2), so
        # load_state_dict(strict=True) round-trips clean.pt / the M3a/Δ/TIE ckpts (T1-4a byte-identity test).
        in_dim = (hidden_dim
                  + (1 if feature_mode == "plus_surprise" else 0)
                  + ((hidden_dim + 1) if query_mode == "query" else 0))
        self.scorer = nn.Sequential(
            nn.Linear(in_dim, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, 1),
        )
        if feature_mode == "plus_surprise":
            # Frozen z-norm stats for the surprise scalar (fit on PG19 TRAIN; see _meta).
            # Persistent buffers so they travel in the state_dict and apply unchanged at eval.
            self.register_buffer("surprise_mean", torch.zeros(1))
            self.register_buffer("surprise_std", torch.ones(1))

    def forward(self, hidden_states: Tensor, h_q: Optional[Tensor] = None,
                surprise: Optional[Tensor] = None) -> Tensor:
        """Score each token for retention.

        Args:
            hidden_states: (B, C, D) from the model's forward pass
            h_q: (B, 1, D) pooled query/probe state. Accepted for the M0 plumbing so the
                query signal can flow end-to-end; the base (query-blind) scorer IGNORES it.
                The A1 query-conditioned head (M3) overrides this method to consume h_q.
            surprise: (B, C) per-token surprise scalar; REQUIRED iff feature_mode=="plus_surprise",
                ignored otherwise. z-normalized with the frozen buffers, then concatenated as the
                last input feature.

        Returns:
            scores: (B, C) — higher = more important to retain
        """
        # ── A1 query-conditioned head (M3b, REQ): s_i = MLP([h_i ; ⟨h_q,h_i⟩ ; h_q⊙h_i]). The feature
        #    order MUST match the in_dim layout: h_i ⊕ [znorm(surprise)] ⊕ ⟨h_q,h_i⟩ ⊕ h_q⊙h_i. ──
        if self.query_mode == "query":
            if h_q is None:
                raise ValueError("query_mode='query' (A1) requires the `h_q` argument (pooled query state).")
            # h_q: (B,1,D) broadcasts over the C tokens of hidden_states (B,C,D).
            dot = (hidden_states * h_q).sum(dim=-1, keepdim=True)   # (B,C,1) = ⟨h_q,h_i⟩
            prod = hidden_states * h_q                              # (B,C,D) = h_q⊙h_i
            feats = [hidden_states]
            if self.feature_mode == "plus_surprise":
                if surprise is None:
                    raise ValueError("feature_mode='plus_surprise' requires the `surprise` argument.")
                s = (surprise - self.surprise_mean) / (self.surprise_std + 1e-8)
                feats.append(s.unsqueeze(-1))
            feats.extend([dot, prod])
            return self.scorer(torch.cat(feats, dim=-1)).squeeze(-1)
        # ── query_mode == "none": the legacy query-blind path (byte-identical to clean.pt / Δ / TIE) ──
        if self.feature_mode == "plus_surprise":
            if surprise is None:
                raise ValueError("feature_mode='plus_surprise' requires the `surprise` argument.")
            s = (surprise - self.surprise_mean) / (self.surprise_std + 1e-8)
            x = torch.cat([hidden_states, s.unsqueeze(-1)], dim=-1)
        else:
            x = hidden_states
        return self.scorer(x).squeeze(-1)

    @staticmethod
    def derive_hidden_dim(state_dict):
        """Recover the backbone hidden_dim from a saved scorer state_dict (base-model-agnostic; 3B probe /
        scale work). in_dim = hidden_dim + [1 if plus_surprise] + [hidden_dim+1 if query]; so with the
        surprise-buffer presence known, the PARITY of (in_dim - surprise) disambiguates blind vs query for
        any EVEN hidden_dim (1536, 2048, 3584, … — all real backbones): core even ⇒ blind (h=core);
        core odd ⇒ query (h=(core-1)/2). This is why a hard-coded 1536 is no longer needed anywhere."""
        in_dim = int(state_dict["scorer.0.weight"].shape[1])
        surprise = 1 if "surprise_mean" in state_dict else 0
        core = in_dim - surprise
        return core if core % 2 == 0 else (core - 1) // 2

    @staticmethod
    def detect_arch(state_dict, hidden_dim: int = None):
        """(feature_mode, query_mode) implied by a saved state_dict (M3b T3-4 — single source of truth so
        the eval/gate harnesses load A1 / surprise / clean.pt scorers with the RIGHT architecture). hidden_dim
        defaults to None → DERIVED from the state_dict (derive_hidden_dim), so 1.5B (1536) and 3B (2048)
        both load correctly with no hard-coded dim. The first Linear's in_features = hidden_dim +
        [1 if plus_surprise] + [hidden_dim+1 if query]; feature_mode is read from the surprise buffers'
        presence. Raises on an in_dim that matches no valid layout (fail-closed)."""
        if hidden_dim is None:
            hidden_dim = LearnedTokenScorer.derive_hidden_dim(state_dict)
        in_dim = int(state_dict["scorer.0.weight"].shape[1])
        feature_mode = "plus_surprise" if "surprise_mean" in state_dict else "none"
        base = hidden_dim + (1 if feature_mode == "plus_surprise" else 0)
        if in_dim == base:
            query_mode = "none"
        elif in_dim == base + (hidden_dim + 1):
            query_mode = "query"
        else:
            raise ValueError(f"scorer in_dim={in_dim} matches no valid layout for hidden_dim={hidden_dim}, "
                             f"feature_mode={feature_mode} (expected {base} [blind] or {base + hidden_dim + 1} [query]).")
        return feature_mode, query_mode

    @classmethod
    def from_state_dict(cls, state_dict, hidden_dim: int = None, bottleneck: int = 256):
        """Construct the scorer with the hidden_dim + feature_mode + query_mode IMPLIED by state_dict, then
        load it strict. hidden_dim is DERIVED from the state_dict by default (derive_hidden_dim) — the sd is
        the single source of truth for arch — so a caller's stale hard-coded value (e.g. the legacy 1536) is
        ignored and BOTH 1.5B (1536) and 3B (2048) load correctly. clean.pt / M3a/Δ/TIE round-trip
        byte-identically; A1 (3073) / surprise (1537) heads get the right architecture. (The file-identity /
        O11-forged-parity checks stay at the call site.)"""
        hidden_dim = cls.derive_hidden_dim(state_dict)   # sd is authoritative; ignore any stale passed value
        feature_mode, query_mode = cls.detect_arch(state_dict, hidden_dim=hidden_dim)
        scorer = cls(hidden_dim=hidden_dim, bottleneck=bottleneck,
                     feature_mode=feature_mode, query_mode=query_mode)
        scorer.load_state_dict(state_dict)
        return scorer


class TokenRetainer(nn.Module):

    def __init__(self, max_retained: int = 256, strategy: str = "surprise",
                 block_size: Optional[int] = None):
        super().__init__()
        self.max_retained = max_retained
        self.strategy = strategy
        # M2 (DEC15 / C3): contiguous block selection. None ⇒ byte-identical legacy token top-k
        # (F21/O11/M1 reproduce). An int (64) groups tokens into contiguous blocks on ABSOLUTE
        # positions (block b = [b*block_size, (b+1)*block_size)), scores each block by the MEAN of
        # its per-token logits, and emits whole blocks; blocks EXPAND back to flat (ids, positions,
        # scores) tuples before the M1 dedup so the downstream contract is unchanged.
        self.block_size = block_size
        self.learned_scorer = None
        self._tokenizer = None
        self._retrieval_heads: Optional[List[Tuple[int, int]]] = None
        self._attn_hooks: List = []
        self._captured_attentions: Dict[int, Tensor] = {}

    def compute_surprise(
        self,
        logits: Tensor,
        input_ids: Tensor,
        loss_mask: Tensor,
    ) -> Tensor:
        """Per-token surprise from NTP logits. High loss = surprising = worth retaining.

        Args:
            logits: (B, seq_len, V) from the model forward pass
            input_ids: (B, C) chunk token IDs
            loss_mask: (B, seq_len) True for chunk positions

        Returns:
            surprise: (B, C) per-token surprise scores
        """
        # B==1 only (the eval path is always batch-1); fail loudly if a B>1 path is ever introduced
        # so loss_mask[0] does not silently mis-locate chunk positions (code r2 NIT).
        assert loss_mask.shape[0] == 1, f"compute_surprise is batch_size==1 only; got {loss_mask.shape[0]}"
        chunk_positions = loss_mask[0].nonzero(as_tuple=True)[0]
        chunk_logits = logits[:, chunk_positions, :]
        # Shared CE so eval surprise == gate surprise given identical logits (REQ R3-7).
        return _ntp_surprise_from_logits(chunk_logits, input_ids)

    def compute_ner_scores(
        self,
        input_ids: Tensor,
        tokenizer=None,
    ) -> Tensor:
        """Score tokens by regex-based entity/number detection.

        Tokens that decode to numbers, capitalised words, or RULER-format
        keys get high scores. No training required.

        Args:
            input_ids: (B, C) chunk token IDs
            tokenizer: tokenizer for decoding (uses self._tokenizer if None)

        Returns:
            scores: (B, C) — 1.0 for entity tokens, 0.0 otherwise
        """
        tok = tokenizer or self._tokenizer
        B, C = input_ids.shape
        scores = torch.zeros(B, C, device=input_ids.device)

        for b in range(B):
            ids = input_ids[b].tolist()
            for i, tid in enumerate(ids):
                token_str = tok.decode([tid])
                for pattern in _NEEDLE_PATTERNS:
                    if pattern.search(token_str):
                        scores[b, i] = 1.0
                        # Also mark surrounding context (±2 tokens)
                        for j in range(max(0, i - 2), min(C, i + 3)):
                            scores[b, j] = max(scores[b, j].item(), 0.5)
                        scores[b, i] = 1.0
                        break

        return scores

    def compute_learned_scores(
        self,
        hidden_states: Tensor,
        h_q: Optional[Tensor] = None,
    ) -> Tensor:
        """Score tokens using the learned MLP scorer.

        Args:
            hidden_states: (B, C, D) from the model forward pass
            h_q: (B, 1, D) pooled query/probe state, threaded through from the harness (M0).
                The base query-blind scorer ignores it; the A1 head (M3) consumes it.

        Returns:
            scores: (B, C)
        """
        if self.learned_scorer is None:
            raise RuntimeError("Learned scorer not initialised. Set retainer.learned_scorer.")
        return self.learned_scorer(hidden_states, h_q)

    def _block_pool(
        self,
        positions: Tensor,
        scores: Tensor,
    ) -> Tuple[List[int], Dict[int, Tensor], Dict[int, Tensor]]:
        """Group tokens into contiguous blocks on ABSOLUTE positions (B==1 only).

        Block b = [b*block_size, (b+1)*block_size); a token at absolute position p belongs to
        block (p // block_size). The block score is the MEAN of its members' per-token logits
        (method §C-C3.3 — makes the coverage loss well-posed; coherent with the M1 abs-position
        dedup, robust to dedup'd partial boundary blocks). Returns the block ids (sorted, unique)
        plus per-block member index tensors (into the flat (B==1) row) and per-block scalar scores.

        Args:
            positions: (1, n) ABSOLUTE document positions of the flat tokens
            scores:    (1, n) per-token importance scores aligned with positions

        Returns:
            block_ids:      sorted unique block ids present
            members:        {block_id: LongTensor of flat indices in this block}
            block_scores:   {block_id: scalar Tensor = mean of member scores}
        """
        bs = self.block_size
        pos = positions[0]
        sc = scores[0]
        blk = (pos // bs).long()
        block_ids = sorted(int(b) for b in torch.unique(blk).tolist())
        members: Dict[int, Tensor] = {}
        block_scores: Dict[int, Tensor] = {}
        for b in block_ids:
            idx = (blk == b).nonzero(as_tuple=True)[0]
            members[b] = idx
            block_scores[b] = sc[idx].mean()
        return block_ids, members, block_scores

    def _topn_blocks(
        self,
        ids: Tensor,
        positions: Tensor,
        scores: Tensor,
        n_blocks: int,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Pool (ids, positions, scores) into abs-position blocks, keep the top-n by MEAN score,
        and EXPAND the kept blocks back to flat (ids, positions, scores) tuples (B==1 only).

        The flat expansion (rather than a per-block summary) keeps the downstream contract — the
        M1 dedup, the injector, every eval call-site — unchanged. Tokens within a kept block carry
        the block's MEAN score so the global merge_buffer re-pool is consistent. Output flat tokens
        are returned in position-sorted order within the kept set.

        Args:
            ids:       (1, n) token ids
            positions: (1, n) ABSOLUTE positions
            scores:    (1, n) per-token scores
            n_blocks:  number of whole blocks to keep (top-n by block mean score)
        """
        # Selection is non-differentiable (the M2b block-coverage loss is computed in the trainer on
        # the scorer's block logits directly, NOT via this path), so detach: avoids a grad-graph
        # retained across chunks (a 32K memory risk) + the requires_grad→float() warning.
        block_ids, members, block_scores = self._block_pool(positions, scores.detach())
        # Top-n blocks by mean score; tie-break by block id (lower abs position first) for determinism.
        ranked = sorted(block_ids, key=lambda b: (-float(block_scores[b]), b))
        keep_blocks = ranked[:n_blocks]
        if not keep_blocks:
            empty = ids[:, :0]
            return empty, positions[:, :0].long(), scores[:, :0]
        keep_idx = torch.cat([members[b] for b in keep_blocks])
        keep_idx = keep_idx.sort().values            # position order within the kept set
        sel_ids = ids[:, keep_idx]
        sel_pos = positions[:, keep_idx].long()
        # Stamp each kept token with its block's MEAN score so the downstream global re-pool sees a
        # well-defined per-block constant (avoids a token within a kept block out-scoring a whole block).
        sel_sc = scores[:, keep_idx].detach().clone()
        for b in keep_blocks:
            m = members[b]
            # locate these members within keep_idx (sorted) — boolean membership test
            mask = torch.isin(keep_idx, m)
            sel_sc[0, mask] = block_scores[b]
        return sel_ids, sel_pos, sel_sc

    def select_tokens(
        self,
        input_ids: Tensor,
        scores: Tensor,
        chunk_start_pos: int,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Select top tokens from current chunk for the retention buffer.

        Args:
            input_ids: (B, C) chunk token IDs
            scores: (B, C) per-token importance scores (from any strategy)
            chunk_start_pos: position offset for this chunk in the document

        Returns:
            selected_ids: (B, n) token IDs
            selected_positions: (B, n) original document positions
            selected_scores: (B, n) importance scores
        """
        B, C = input_ids.shape
        device = input_ids.device

        # M2 block path (per-chunk): emit WHOLE contiguous blocks (NOT a pre-filtered top-k). Pool
        # ALL C chunk tokens onto the abs-position 64-tok grid, score each block by the MEAN of its
        # per-token logits, keep the top (max_retained//2)//block_size = 2 blocks, and emit EVERY
        # token of those blocks (so a needle landing in a kept block survives intact — the coverage
        # fix). Blocks expand back to flat (ids, positions, scores) tuples so merge_buffer's M1 dedup
        # + the downstream contract are unchanged. None ⇒ the legacy flat top-k below is returned
        # verbatim (byte-identical → F21/O11/M1 reproduce). B==1 only (the eval/diagnostic path).
        if self.block_size is not None:
            assert B == 1, f"block_size path is batch_size==1 only; got {B}"
            n_blocks = max(1, (self.max_retained // 2) // self.block_size)
            all_positions = (torch.arange(C, device=device).unsqueeze(0) + chunk_start_pos).long()
            return self._topn_blocks(input_ids, all_positions, scores, n_blocks)

        if self.strategy == "uniform":
            stride = max(1, C // (self.max_retained // 4))
            indices = torch.arange(0, C, stride, device=device).unsqueeze(0).expand(B, -1)
        else:
            n_select = min(self.max_retained // 2, C)
            _, indices = scores.topk(n_select, dim=1)

        selected_ids = torch.gather(input_ids, 1, indices)
        selected_scores = torch.gather(scores, 1, indices)
        selected_positions = (indices + chunk_start_pos).long()

        return selected_ids, selected_positions, selected_scores

    def merge_buffer(
        self,
        prev_ids: Optional[Tensor],
        prev_positions: Optional[Tensor],
        prev_scores: Optional[Tensor],
        new_ids: Tensor,
        new_positions: Tensor,
        new_scores: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Merge new selections with buffer, keep top-k by score, sorted by position."""
        if prev_ids is None:
            all_ids = new_ids
            all_positions = new_positions
            all_scores = new_scores
        else:
            all_ids = torch.cat([prev_ids, new_ids], dim=1)
            all_positions = torch.cat([prev_positions, new_positions], dim=1)
            all_scores = torch.cat([prev_scores, new_scores], dim=1)

        # M2 block path (GLOBAL, before the M1 dedup): re-pool the merged buffer into abs-position
        # blocks, keep the top max_retained//block_size = 4 blocks (for L'=64 ⇒ 256 token budget),
        # and EXPAND back to flat (ids, positions, scores) tuples. The expansion runs BEFORE the M1
        # dedup so the dedup + topk + sort below execute UNCHANGED on the flat tokens (a partially-
        # deduped boundary block just yields a smaller member set — benign). None ⇒ this is skipped
        # entirely and the legacy dedup→topk→sort path is byte-identical (F21/O11/M1 reproduce).
        if self.block_size is not None:
            assert all_positions.shape[0] == 1, \
                f"block_size path is batch_size==1 only; got {all_positions.shape[0]}"
            n_blocks = max(1, self.max_retained // self.block_size)
            all_ids, all_positions, all_scores = self._topn_blocks(
                all_ids, all_positions, all_scores, n_blocks)

        # Position-keyed dedup (M1 boundary-overlap, DEC15): overlapping selection windows can surface
        # the SAME absolute document position from two adjacent chunks; keep one entry per position (the
        # highest-scoring occurrence) so an overlap-region token is counted ONCE against the k budget.
        # No-op when positions are already unique (the non-overlap path) → F21/O11/existing evals
        # reproduce byte-identically. Guarded to B==1 (the eval path; overlap is an eval-harness change).
        B, N = all_positions.shape
        if B == 1 and torch.unique(all_positions[0]).numel() < N:
            pos = all_positions[0].tolist()
            sc = all_scores[0].tolist()
            best = {}  # abs_position -> (score, buffer_index)
            for i, (p, s) in enumerate(zip(pos, sc)):
                if p not in best or s > best[p][0]:
                    best[p] = (s, i)
            keep = torch.tensor(sorted(idx for _, idx in best.values()),
                                device=all_ids.device, dtype=torch.long)
            all_ids = all_ids[:, keep]
            all_positions = all_positions[:, keep]
            all_scores = all_scores[:, keep]

        k = min(self.max_retained, all_ids.shape[1])
        _, top_idx = all_scores.topk(k, dim=1)

        kept_ids = torch.gather(all_ids, 1, top_idx)
        kept_positions = torch.gather(all_positions, 1, top_idx)
        kept_scores = torch.gather(all_scores, 1, top_idx)

        sorted_idx = kept_positions.argsort(dim=1)
        kept_ids = torch.gather(kept_ids, 1, sorted_idx)
        kept_positions = torch.gather(kept_positions, 1, sorted_idx)
        kept_scores = torch.gather(kept_scores, 1, sorted_idx)

        return kept_ids, kept_positions, kept_scores

    def compute_recon_error_scores(
        self,
        hidden_states: Tensor,
        state: Tensor,
    ) -> Tensor:
        """Score tokens by reconstruction error from the soft state.

        Tokens that the soft state FAILED to capture get high scores.
        These are exactly the tokens the retention buffer should keep —
        they carry information the soft compression lost.

        Uses a simple nearest-neighbour reconstruction: for each token,
        find its distance to the closest state token. Tokens far from
        all state tokens are poorly represented.

        Args:
            hidden_states: (B, C, D) chunk token representations
            state: (B, m, D) current soft state

        Returns:
            scores: (B, C) — higher = more poorly represented = should retain
        """
        dtype = hidden_states.dtype
        h = F.normalize(hidden_states.float(), dim=-1)
        s = F.normalize(state.float(), dim=-1)
        sim = torch.bmm(h, s.transpose(1, 2))
        max_sim, _ = sim.max(dim=2)
        return (1.0 - max_sim).to(dtype)

    def compute_state_dissim_scores(
        self,
        hidden_states: Tensor,
        state: Tensor,
    ) -> Tensor:
        """Score tokens by dissimilarity to the state centroid.

        Simpler variant: tokens far from the mean of state tokens
        in cosine space are poorly represented by the compressed state.

        Args:
            hidden_states: (B, C, D) chunk token representations
            state: (B, m, D) current soft state

        Returns:
            scores: (B, C) — higher = more dissimilar to state centroid
        """
        dtype = hidden_states.dtype
        centroid = state.float().mean(dim=1, keepdim=True)
        h = F.normalize(hidden_states.float(), dim=-1)
        c = F.normalize(centroid, dim=-1)
        sim = (h * c).sum(dim=-1)
        return (1.0 - sim).to(dtype)

    def load_retrieval_heads(self, json_path: str, top_k: int = 17):
        """Load retrieval head indices from identification script output."""
        with open(json_path, "r") as f:
            data = json.load(f)
        heads = data["retrieval_heads"][:top_k]
        self._retrieval_heads = [(h["layer"], h["head"]) for h in heads]
        self._retrieval_head_layers = sorted(set(l for l, _ in self._retrieval_heads))

    def register_attn_hooks(self, base_model):
        """Register forward hooks on retrieval-head layers to capture attention."""
        self.remove_attn_hooks()
        self._captured_attentions = {}

        inner = getattr(base_model, "model", None)
        if inner is not None and hasattr(inner, "model") and not hasattr(inner, "layers"):
            inner = inner.model
        if inner is None or not hasattr(inner, "layers"):
            raise RuntimeError("Cannot find model.layers for attention hooks")

        for layer_idx in self._retrieval_head_layers:
            layer = inner.layers[layer_idx]
            attn_module = layer.self_attn

            def make_hook(li):
                def hook_fn(module, args, kwargs, output):
                    if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
                        self._captured_attentions[li] = output[1].detach()
                return hook_fn

            h = attn_module.register_forward_hook(make_hook(layer_idx), with_kwargs=True)
            self._attn_hooks.append(h)

    def remove_attn_hooks(self):
        for h in self._attn_hooks:
            h.remove()
        self._attn_hooks = []
        self._captured_attentions = {}

    def compute_retrieval_head_scores(
        self,
        seq_len: int,
        chunk_offset: int,
        device: torch.device,
    ) -> Tensor:
        """Score chunk tokens by attention received from retrieval heads.

        After a forward pass with hooks registered, the captured attentions
        contain per-head attention weights. We sum attention received by each
        chunk position from ALL query positions, but only from retrieval heads.

        Args:
            seq_len: total sequence length of the forward pass (m + k + C)
            chunk_offset: position where chunk tokens start in the sequence
            device: tensor device

        Returns:
            scores: (1, chunk_len) — higher = more attended by retrieval heads
        """
        if not self._captured_attentions:
            return torch.ones(1, seq_len - chunk_offset, device=device)

        chunk_len = seq_len - chunk_offset
        scores = torch.zeros(1, chunk_len, device=device)

        for layer_idx, head_idx in self._retrieval_heads:
            if layer_idx not in self._captured_attentions:
                continue
            attn = self._captured_attentions[layer_idx]  # (B, n_heads, S, S)
            head_attn = attn[0, head_idx]  # (S, S) — [query, key]
            received = head_attn[:, chunk_offset:].sum(dim=0)  # sum over all query positions
            scores[0] += received.to(device)

        self._captured_attentions = {}
        return scores

    def compute_span_recon_scores(
        self,
        hidden_states: Tensor,
        state: Tensor,
        input_ids: Tensor,
        tokenizer=None,
    ) -> Tensor:
        """Score tokens using sentence-level aggregation of reconstruction error.

        Computes per-token recon_error, then aggregates to sentence/span level
        (max score within each span), and assigns the span score to all tokens
        in that span. This preserves full semantic units (entire needle sentences).

        Args:
            hidden_states: (B, C, D) chunk token representations
            state: (B, m, D) current soft state
            input_ids: (B, C) for sentence boundary detection
            tokenizer: for decoding to find sentence boundaries

        Returns:
            scores: (B, C) — span-aggregated reconstruction error
        """
        token_scores = self.compute_recon_error_scores(hidden_states, state)
        B, C = input_ids.shape

        tok = tokenizer or self._tokenizer
        if tok is None:
            return token_scores

        for b in range(B):
            ids = input_ids[b].tolist()
            text = tok.decode(ids)

            boundaries = [0]
            offset = 0
            for i, tid in enumerate(ids):
                t = tok.decode([tid])
                if any(c in t for c in ".!?\n") and i > boundaries[-1] + 3:
                    boundaries.append(i + 1)
            if boundaries[-1] != C:
                boundaries.append(C)

            for s_idx in range(len(boundaries) - 1):
                start = boundaries[s_idx]
                end = boundaries[s_idx + 1]
                if start >= end:
                    continue
                span_max = token_scores[b, start:end].max()
                token_scores[b, start:end] = span_max

        return token_scores

    def compute_leverage_scores(
        self,
        hidden_states: Tensor,
        rank: int = 64,
    ) -> Tensor:
        """Score tokens by statistical leverage — outliers in embedding space.

        Computes a low-rank SVD approximation of the chunk's hidden states,
        then scores each token by its distance from the low-rank subspace.
        High-leverage tokens carry information not captured by the dominant
        directions (which correspond to gist/theme).

        Inspired by Compactor (arxiv:2507.08143).

        Args:
            hidden_states: (B, C, D) chunk token representations
            rank: number of singular vectors for the low-rank approximation

        Returns:
            scores: (B, C) — higher = more outlier-like
        """
        dtype = hidden_states.dtype
        B, C, D = hidden_states.shape
        scores = torch.zeros(B, C, device=hidden_states.device, dtype=dtype)

        for b in range(B):
            h = hidden_states[b].float()  # (C, D)
            h_centered = h - h.mean(dim=0, keepdim=True)
            r = min(rank, C, D)
            try:
                U, S, Vh = torch.linalg.svd(h_centered, full_matrices=False)
                # Projection onto top-r subspace
                proj = U[:, :r] @ U[:, :r].T @ h_centered  # (C, D)
                residual = h_centered - proj
                scores[b] = residual.norm(dim=-1).to(dtype)
            except Exception:
                scores[b] = torch.ones(C, device=hidden_states.device, dtype=dtype)

        return scores

    def compute_passage_anomaly_scores(
        self,
        hidden_states: Tensor,
        input_ids: Tensor,
        window_size: int = 5,
        tokenizer=None,
    ) -> Tensor:
        """Score tokens by passage-level anomaly — local coherence deviation.

        For each sentence, compute cosine similarity between its mean embedding
        and the mean of its neighbors' embeddings. Sentences that don't fit
        their local context (topically alien but grammatically fluent) get
        high scores. This targets RULER needles which are passage-level anomalies.

        Args:
            hidden_states: (B, C, D) chunk token representations
            input_ids: (B, C) for sentence boundary detection
            window_size: number of neighboring sentences for local context
            tokenizer: for decoding to find sentence boundaries

        Returns:
            scores: (B, C) — higher = more locally anomalous
        """
        dtype = hidden_states.dtype
        B, C = input_ids.shape
        scores = torch.zeros(B, C, device=hidden_states.device, dtype=dtype)

        tok = tokenizer or self._tokenizer
        if tok is None:
            return scores

        for b in range(B):
            ids = input_ids[b].tolist()

            # Find sentence boundaries
            boundaries = [0]
            for i, tid in enumerate(ids):
                t = tok.decode([tid])
                if any(c in t for c in ".!?\n") and i > boundaries[-1] + 3:
                    boundaries.append(i + 1)
            if boundaries[-1] != C:
                boundaries.append(C)

            n_sents = len(boundaries) - 1
            if n_sents < 3:
                scores[b] = torch.ones(C, device=hidden_states.device, dtype=dtype)
                continue

            # Compute mean embedding per sentence
            sent_embeds = []
            for s_idx in range(n_sents):
                start, end = boundaries[s_idx], boundaries[s_idx + 1]
                sent_embeds.append(hidden_states[b, start:end].float().mean(dim=0))
            sent_embeds = torch.stack(sent_embeds)  # (n_sents, D)
            sent_embeds = F.normalize(sent_embeds, dim=-1)

            # For each sentence, compute similarity to local neighbor window
            half_w = window_size // 2
            for s_idx in range(n_sents):
                neighbors = []
                for j in range(max(0, s_idx - half_w), min(n_sents, s_idx + half_w + 1)):
                    if j != s_idx:
                        neighbors.append(sent_embeds[j])
                if not neighbors:
                    continue
                local_mean = F.normalize(torch.stack(neighbors).mean(dim=0, keepdim=True), dim=-1)
                sim = (sent_embeds[s_idx:s_idx+1] * local_mean).sum(dim=-1).item()
                anomaly = 1.0 - sim  # high = doesn't fit neighbors

                start, end = boundaries[s_idx], boundaries[s_idx + 1]
                scores[b, start:end] = anomaly

        return scores.to(dtype)

    def score_and_select(
        self,
        input_ids: Tensor,
        chunk_start_pos: int,
        logits: Optional[Tensor] = None,
        loss_mask: Optional[Tensor] = None,
        hidden_states: Optional[Tensor] = None,
        state: Optional[Tensor] = None,
        tokenizer=None,
        needle_positions=None,
        query_hidden: Optional[Tensor] = None,
        tie_scores: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Unified scoring + selection dispatch based on self.strategy.

        Call this instead of compute_surprise + select_tokens separately.

        Args:
            needle_positions: needle span(s) in ABSOLUTE document positions, used ONLY by the
                "oracle" strategy. Back-compatible: a single (start, end) tuple marks one span;
                a LIST of (start, end) tuples (R3-4) marks EVERY span (the all-k mk needle frame).
                With a list, the oracle ASSERTS the retained position set ⊇ ∪ all-k spans that fall
                in this chunk (true perfect selection, not merely ≤ budget kept).
            query_hidden: (B, 1, D) pooled query/probe state from the harness (M0 plumbing).
                Passed to the learned scorer; the base query-blind scorer ignores it, the A1
                query-conditioned head (M3) consumes it. None for non-query strategies.
            tie_scores: (B, C) PRE-computed per-token TIE signal for strategy=="tie" (O16, REQ
                T2-2). run_haste owns the double forward (`base_forward_tie`); this method only
                selects on the supplied tensor. The eval path (`tie_scores` from `base_forward_tie`)
                and the miner path (`run_tie_mine`, same `base_forward_tie`) therefore route through
                ONE signal function — the alignment test asserts byte-identity within ε=1e-4.
        """
        if self.strategy == "oracle":
            B, C = input_ids.shape
            scores = torch.zeros(B, C, device=input_ids.device, dtype=torch.float)
            # Normalize to a list of spans. Back-compat: a bare (start, end) tuple is ONE span; a
            # list whose first element is itself a (start, end) pair is the all-k (R3-4) frame.
            spans: List[Tuple[int, int]] = []
            is_list_of_spans = False
            if needle_positions is not None:
                first = needle_positions[0]
                is_list_of_spans = isinstance(first, (tuple, list))
                if is_list_of_spans:
                    spans = [(int(sp[0]), int(sp[1])) for sp in needle_positions]
                else:
                    spans = [(int(needle_positions[0]), int(needle_positions[1]))]

            # Mark EVERY span (clamped to this chunk's relative frame); track the in-chunk
            # union (ABSOLUTE positions) for the perfect-selection assert.
            chunk_union: Set[int] = set()
            for ns, ne in spans:
                rel_start = max(0, ns - chunk_start_pos)
                rel_end = min(C, ne - chunk_start_pos)
                if rel_start < C and rel_end > 0:
                    scores[:, rel_start:rel_end] = 10.0
                    chunk_union.update(range(chunk_start_pos + rel_start,
                                             chunk_start_pos + rel_end))

            sel_ids, sel_pos, sel_sc = self.select_tokens(input_ids, scores, chunk_start_pos)

            # R3-4: assert the retained position set ⊇ ∪ all-k spans (in this chunk). The LIST
            # (all-k) oracle frame is a HARD perfect-selection contract; fail-closed if a marked
            # span token was dropped (e.g. by the block-quantization budget). A bare (start,end)
            # TUPLE keeps the legacy behavior (no assert) for the existing one-needle oracle
            # call-sites (eval_haste_eager, eval_niah_lora, paper_exp_*, run_two_lane, ...).
            if is_list_of_spans and chunk_union:
                retained = set(int(p) for p in sel_pos[0].tolist())
                missing = chunk_union - retained
                assert not missing, (
                    f"oracle (list-of-spans) did NOT retain ∪ all-k spans in chunk "
                    f"@{chunk_start_pos}: {len(missing)} needle positions dropped "
                    f"(budget/block-quantization loss): {sorted(missing)[:8]}...")
            return sel_ids, sel_pos, sel_sc
        elif self.strategy == "ner":
            scores = self.compute_ner_scores(input_ids, tokenizer=tokenizer)
        elif self.strategy == "learned" and self.learned_scorer is not None:
            if hidden_states is None:
                raise ValueError("Learned strategy requires hidden_states")
            scores = self.compute_learned_scores(hidden_states, h_q=query_hidden)
        elif self.strategy == "recon_error":
            if hidden_states is None or state is None:
                raise ValueError("recon_error strategy requires hidden_states and state")
            scores = self.compute_recon_error_scores(hidden_states, state)
        elif self.strategy == "state_dissim":
            if hidden_states is None or state is None:
                raise ValueError("state_dissim strategy requires hidden_states and state")
            scores = self.compute_state_dissim_scores(hidden_states, state)
        elif self.strategy == "retrieval_head":
            seq_len = logits.shape[1] if logits is not None else input_ids.shape[1]
            chunk_offset = seq_len - input_ids.shape[1]
            scores = self.compute_retrieval_head_scores(
                seq_len, chunk_offset, input_ids.device,
            )
            if scores.shape[1] != input_ids.shape[1]:
                scores = scores[:, :input_ids.shape[1]]
        elif self.strategy == "span_recon":
            if hidden_states is None or state is None:
                raise ValueError("span_recon strategy requires hidden_states and state")
            scores = self.compute_span_recon_scores(
                hidden_states, state, input_ids, tokenizer=tokenizer,
            )
        elif self.strategy == "leverage":
            if hidden_states is None:
                raise ValueError("leverage strategy requires hidden_states")
            scores = self.compute_leverage_scores(hidden_states)
        elif self.strategy == "passage_anomaly":
            if hidden_states is None:
                raise ValueError("passage_anomaly strategy requires hidden_states")
            scores = self.compute_passage_anomaly_scores(
                hidden_states, input_ids, tokenizer=tokenizer,
            )
        elif self.strategy == "random":
            scores = torch.rand_like(input_ids, dtype=torch.float)
        elif self.strategy == "tie":
            # O16 (REQ T2-2): label-free long-range-dependency selector. The signal is computed by
            # run_haste's double base-forward (`base_forward_tie`) and passed in pre-computed, so the
            # eval-path TIE is byte-identical to the miner-path TIE (the alignment test certifies it).
            # No fallback to logits/surprise: a missing tie_scores is a wiring bug, not a soft default.
            if tie_scores is None:
                raise ValueError(
                    "strategy='tie' requires a pre-computed tie_scores tensor (run_haste must compute "
                    "models.retention.base_forward_tie per chunk and thread it here; REQ T2-2).")
            if tie_scores.shape != input_ids.shape:
                raise ValueError(
                    f"tie_scores shape {tuple(tie_scores.shape)} != input_ids shape "
                    f"{tuple(input_ids.shape)} (per-token TIE signal must align to the chunk).")
            # Fail-closed on a corrupted signal: a NaN/Inf in tie_scores makes topk's selection
            # undefined (IEEE NaN-compare), so a silently-corrupt forward would pick arbitrary tokens.
            # The signal must be finite before it drives retention (red-team T2-2-C).
            if not torch.isfinite(tie_scores).all():
                raise ValueError(
                    "tie_scores contains NaN/Inf — refusing to select on a corrupted TIE signal "
                    "(a degenerate base forward would otherwise produce undefined top-k).")
            scores = tie_scores.to(dtype=torch.float)
        elif self.strategy == "surprise" and logits is not None:
            scores = self.compute_surprise(logits, input_ids, loss_mask)
        elif self.strategy == "ner_plus_surprise" and logits is not None:
            ner_scores = self.compute_ner_scores(input_ids, tokenizer=tokenizer)
            surprise_scores = self.compute_surprise(logits, input_ids, loss_mask)
            surprise_norm = surprise_scores / (surprise_scores.max(dim=1, keepdim=True).values + 1e-8)
            scores = ner_scores + 0.5 * surprise_norm
        else:
            scores = torch.ones_like(input_ids, dtype=torch.float)

        return self.select_tokens(input_ids, scores, chunk_start_pos)
