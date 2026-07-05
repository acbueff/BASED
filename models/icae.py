"""
ICAE — In-Context Autoencoder baseline (Ge et al., 2024, arXiv:2307.06945) for HASTE's O2/W2.

This is the **learned-compression baseline** required by DEC6/O2 and ratified (design) in
REV_2026-06-22_03_o2-learned-compression-baseline__methods__r3 (`ship`). It is built **in-repo on the same
Qwen2.5-1.5B backbone** (not ported) so the only moving part vs HASTE is the architecture — same backbone,
precision, trial generator, splits, and eval harness (the control logic that made the W1 selector panel
interpretable).

Faithful ICAE mechanism:
  • A small set of N learnable **memory-slot** embeddings is appended to the context.
  • A **LoRA-adapted encoder pass** (LoRA ON) runs [context ; memory_slots] through the full base model;
    the final-layer hidden states at the N slot positions are the compressed memory (B, N, D).
  • A **FROZEN decoder** (same weights, `peft.disable_adapter()` → LoRA OFF) conditions on those N memory
    vectors to reconstruct the context (AE), continue text (LM), or answer a prompt (PWC). This is ICAE's
    defining LoRA-encoder + frozen-decoder + memory-slot design (DEC7: the architecture closest to HASTE).

Contrast with HASTE (the axis under test, DEC3): HASTE retains k=256 **raw/verbatim** tokens + m=64 soft
state tokens; ICAE retains **no** raw tokens — all information passes through N soft memory slots. The W2
comparison is at **matched budget** (N=320 slots ≈ HASTE's 256 raw + 64 soft token-equivalents).

Two training arms (the ratified minimum decisive set):
  • `standard`   — AE + LM objectives only (the standard learned-compression baseline reviewers expect).
  • `supervised` — AE + LM + PWC needle/fact objective on the SAME synthetic needle family HASTE's selector
                   saw (the residual-W1 architecture-vs-supervision test reserved by F21).

No raw-token retention, no learned selector, no HASTE encoder/accumulator/injector — this module is
deliberately independent of `models/haste_model.py` so the baseline is transparent and auditable.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from transformers import PreTrainedModel


class ICAEBaseline(nn.Module):
    """ICAE compressor over a PEFT(LoRA)-wrapped base model.

    The base model MUST be a PEFT model (`get_peft_model(base, LoraConfig(...))`) so that the encoder pass
    can use LoRA and the decoder pass can drop it via `disable_adapter()`. Only the memory-slot embeddings
    and the learnable AE/PWC prompt tokens are new parameters; LoRA params live inside the PEFT model.
    """

    def __init__(
        self,
        base_model: PreTrainedModel,    # ENCODER: PEFT(LoRA)-wrapped base (LoRA mode) OR a plain trainable base (full-FT)
        num_mem_slots: int = 320,
        hidden_dim: int = 1536,
        init_std: float = 0.02,
        frozen_decoder: Optional[PreTrainedModel] = None,  # full-FT: a SEPARATE held frozen base copy (decoder)
    ):
        super().__init__()
        # Two modes (Probe D, DEC13 addendum `per REV_2026-06-24_05_…__methods__r2`):
        #   • LoRA mode (frozen_decoder=None): ONE PEFT base — encoder = LoRA ON, decoder = disable_adapter().
        #     Canonical ICAE (DEC7); this path is unchanged from the pre-Probe-D implementation.
        #   • full-FT mode (frozen_decoder given): `base_model` is a FULLY trainable base copy (the encoder) and
        #     `frozen_decoder` is a SEPARATE immutable base copy (original pretrained weights, requires_grad=False)
        #     used for the reconstruction pass. Once base weights train, peft.disable_adapter() no longer yields a
        #     frozen decoder, so ICAE's defining frozen-decoder property (DEC7) is preserved by an explicit held
        #     copy rather than the adapter toggle. Label this arm `ICAE + full-encoder-FT`.
        self.full_ft = frozen_decoder is not None
        if not self.full_ft:
            assert hasattr(base_model, "peft_config"), \
                "ICAEBaseline (LoRA mode) requires a PEFT-wrapped base (get_peft_model); decode needs disable_adapter()."
        self.base_model = base_model            # the ENCODER (PEFT in LoRA mode; plain trainable base in full-FT)
        self.frozen_decoder = frozen_decoder    # the held frozen DECODER (full-FT only; None in LoRA mode)
        self.num_mem = num_mem_slots
        self.hidden_dim = hidden_dim

        if self.full_ft:
            for p in self.base_model.parameters():        # encoder: every weight trains (maximal capacity)
                p.requires_grad = True
            for p in self.frozen_decoder.parameters():    # decoder: never updated (the held frozen copy)
                p.requires_grad = False
            self.frozen_decoder.eval()                    # no dropout; held in eval even under model.train()
        else:
            # Freeze every base parameter except LoRA (the encoder's only trainable base weights).
            for name, p in self.base_model.named_parameters():
                if "lora_" not in name:
                    p.requires_grad = False

        ref = next(p for p in self.base_model.parameters())
        dev, dt = ref.device, ref.dtype
        # Learnable memory-slot tokens (ICAE's compression registers).
        self.memory_embeddings = nn.Parameter(
            torch.randn(num_mem_slots, hidden_dim, device=dev, dtype=dt) * init_std)
        # Learnable task-prompt tokens that tell the frozen decoder which job to do.
        #   ae_token  → "reconstruct the context from memory" (autoencoding)
        self.ae_token = nn.Parameter(torch.randn(1, hidden_dim, device=dev, dtype=dt) * init_std)
        # Learnable MASK token for the memory-reliance AE objective (approved REV_2026-06-24_02): during AE
        # training a fraction of the teacher-forced INPUT context tokens are replaced with this token, so the
        # frozen decoder must recover them from memory — breaking the dead-channel collapse (Probe B / F24).
        # Unused at eval: the ratified `_05 r2` gate is CLEAN teacher-forced reconstruction (sole admission).
        self.mask_token = nn.Parameter(torch.randn(1, hidden_dim, device=dev, dtype=dt) * init_std)

    # ---- embedding helpers (navigate the PEFT wrapper; route encoder vs frozen-decoder in full-FT) ----
    def _embed_enc(self, ids: Tensor) -> Tensor:
        """Encoder-side token embeddings (the context fed into compress)."""
        return self.base_model.get_input_embeddings()(ids)

    def _embed_dec(self, ids: Tensor) -> Tensor:
        """Decoder-side token embeddings (prompt/target fed to the frozen decoder). In LoRA mode encoder and
        decoder share one base, so this is the same table; in full-FT it is the HELD frozen decoder's table."""
        if self.full_ft:
            return self.frozen_decoder.get_input_embeddings()(ids)
        return self.base_model.get_input_embeddings()(ids)

    def train(self, mode: bool = True):
        """Keep the held frozen decoder in eval (no dropout / no co-adaptation) even when the wrapper is set
        to train — full-FT only."""
        super().train(mode)
        if self.full_ft and self.frozen_decoder is not None:
            self.frozen_decoder.eval()
        return self

    # ---- ENCODER: compress a context into N memory vectors ---------------------------------------
    def compress(self, context_ids: Tensor) -> Tensor:
        """[context ; memory_slots] → final-layer hidden states at the N slot positions. (B, N, D)

        The encoder is LoRA-adapted (LoRA mode) or the fully trainable base copy (full-FT). Positions are
        contiguous: context at 0..L-1, the memory slots at L..L+N-1.
        """
        B, L = context_ids.shape
        ctx = self._embed_enc(context_ids)                               # (B, L, D)
        mem = self.memory_embeddings.unsqueeze(0).expand(B, -1, -1)       # (B, N, D)
        inp = torch.cat([ctx, mem], dim=1)                               # (B, L+N, D)
        pos = torch.arange(L + self.num_mem, device=context_ids.device).unsqueeze(0).expand(B, -1)
        out = self.base_model(inputs_embeds=inp, position_ids=pos, output_hidden_states=True)
        mem_hidden = out.hidden_states[-1][:, -self.num_mem:, :]          # (B, N, D)
        return mem_hidden

    # ---- DECODER (frozen): condition on memory, score a target -----------------------------------
    def _decode_logits(self, memory: Tensor, prompt_embeds: Tensor, target_embeds: Tensor) -> Tensor:
        """Frozen-decoder forward over [memory ; prompt ; target]; returns full logits. (B, N+P+T, V)

        LoRA mode: `disable_adapter()` turns LoRA off so the decoder is the unmodified frozen base — ICAE's
        defining "frozen decoder" property. full-FT mode: a SEPARATE held frozen-decoder copy is used instead
        (once base weights train, the adapter toggle no longer freezes anything — DEC13 addendum). Inputs are
        cast to the decoder dtype so the fp32-master encoder memory composes with the bf16 frozen decoder.
        """
        B = memory.shape[0]
        if self.full_ft:
            dt = next(self.frozen_decoder.parameters()).dtype
            inp = torch.cat([memory.to(dt), prompt_embeds.to(dt), target_embeds.to(dt)], dim=1)
            S = inp.shape[1]
            pos = torch.arange(S, device=memory.device).unsqueeze(0).expand(B, -1)
            out = self.frozen_decoder(inputs_embeds=inp, position_ids=pos)
            return out.logits
        inp = torch.cat([memory, prompt_embeds, target_embeds], dim=1)   # (B, N+P+T, D)
        S = inp.shape[1]
        pos = torch.arange(S, device=memory.device).unsqueeze(0).expand(B, -1)
        with self.base_model.disable_adapter():
            out = self.base_model(inputs_embeds=inp, position_ids=pos)
        return out.logits

    # ---- training losses -------------------------------------------------------------------------
    def ae_loss(self, context_ids: Tensor, ctx_dropout_p: float = 0.0) -> Tensor:
        """Autoencoding: reconstruct `context_ids` from its memory, prompted by the [AE] token.

        Decoder sees [memory ; AE_token ; context[:-1]] and is scored on predicting context (teacher
        forced, next-token). This is ICAE's core near-lossless objective; the AE-fidelity gate (G1) checks
        it at ≤4× compression on held-out validation.

        `ctx_dropout_p` > 0 enables the **memory-reliance** objective (approved REV_2026-06-24_02): an i.i.d.
        fraction `ctx_dropout_p` of the teacher-forced INPUT context embeddings is replaced with `mask_token`
        (targets unchanged), so masked positions can only be predicted from memory — breaking the
        dead-channel collapse (Probe B / F24). Task-agnostic; training-only (eval passes p=0).
        """
        B, L = context_ids.shape
        memory = self.compress(context_ids)
        ae = self.ae_token.unsqueeze(0).expand(B, -1, -1)                # (B, 1, D)
        tgt_in = self._embed_dec(context_ids)                            # (B, L, D); teacher-forced inputs
        if ctx_dropout_p > 0.0:
            drop = (torch.rand(B, L, device=tgt_in.device) < ctx_dropout_p).unsqueeze(-1)  # (B, L, 1)
            tgt_in = torch.where(drop, self.mask_token.view(1, 1, -1).to(tgt_in.dtype), tgt_in)
        logits = self._decode_logits(memory, ae, tgt_in)                 # (B, N+1+L, V)
        # The token at position (N + 1 + i - 1) predicts context_ids[:, i].
        N = self.num_mem
        pred = logits[:, N: N + L, :]                                    # predictions aligned to targets
        return nn.functional.cross_entropy(
            pred.reshape(-1, pred.size(-1)).float(), context_ids.reshape(-1))

    def pwc_loss(self, context_ids: Tensor, prompt_ids: Tensor, answer_ids: Tensor) -> Tensor:
        """Prompt-with-context: given memory + a prompt/question, predict the answer (the supervised arm's
        needle/fact objective). Loss is on answer positions only."""
        B = context_ids.shape[0]
        memory = self.compress(context_ids)
        prompt = self._embed_dec(prompt_ids)                             # (B, P, D)
        ans = self._embed_dec(answer_ids)                               # (B, A, D)
        logits = self._decode_logits(memory, prompt, ans)               # (B, N+P+A, V)
        N, P, A = self.num_mem, prompt_ids.shape[1], answer_ids.shape[1]
        # Position (N + P + j - 1) predicts answer_ids[:, j].
        pred = logits[:, N + P - 1: N + P + A - 1, :]                    # (B, A, V)
        return nn.functional.cross_entropy(
            pred.reshape(-1, pred.size(-1)).float(), answer_ids.reshape(-1))

    # ---- evaluation ------------------------------------------------------------------------------
    @torch.no_grad()
    def answer_em(self, context_ids: Tensor, prompt_ids: Tensor, answer_ids: Tensor) -> int:
        """Teacher-forced exact match for one trial (matches evaluation.niah_trials.eval_teacher_forcing):
        compress context → frozen-decode [memory ; prompt ; answer] → argmax over answer positions. 0/1."""
        memory = self.compress(context_ids)
        prompt = self._embed_dec(prompt_ids)
        ans = self._embed_dec(answer_ids)
        logits = self._decode_logits(memory, prompt, ans)
        N, P, A = self.num_mem, prompt_ids.shape[1], answer_ids.shape[1]
        pred = logits[0, N + P - 1: N + P + A - 1, :]                    # (A, V)
        n_correct = int((pred.argmax(-1) == answer_ids[0]).sum().item())
        return int(n_correct == A)

    @torch.no_grad()
    def reconstruct_accuracy(self, context_ids: Tensor) -> float:
        """G1 fidelity: token-level teacher-forced reconstruction accuracy of `context_ids` from memory.
        Denominator = all context tokens. Used by the AE-fidelity gate at the ≤4× operating point."""
        return self.reconstruct_accuracy_pair(context_ids)[0]

    @torch.no_grad()
    def reconstruct_accuracy_pair(self, context_ids: Tensor) -> Tuple[float, float]:
        """Paired reconstruction accuracy (recon_real, recon_zero) for the normalized memory-headroom G1
        gate (ratified `per REV_2026-06-23_05_…__methods__r2`): same decoder/prompt/target, real memory vs
        memory vectors replaced by ZEROS. `recon_zero` is the frozen-LM floor that the gate normalizes out."""
        B, L = context_ids.shape
        memory = self.compress(context_ids)
        ae = self.ae_token.unsqueeze(0).expand(B, -1, -1)
        tgt_in = self._embed_dec(context_ids)
        N = self.num_mem

        def _acc(mem: Tensor) -> float:
            logits = self._decode_logits(mem, ae, tgt_in)
            pred = logits[:, N: N + L, :].argmax(-1)                     # (B, L)
            return float((pred == context_ids).float().mean().item())

        return _acc(memory), _acc(torch.zeros_like(memory))

    @torch.no_grad()
    def decoder_fingerprint(self) -> Optional[float]:
        """Sum of every held-decoder parameter in float64 — a cheap fingerprint to assert the frozen decoder
        never co-adapts during full-FT (identical before vs after training). None in LoRA mode."""
        if not self.full_ft:
            return None
        total = 0.0
        for p in self.frozen_decoder.parameters():
            total += float(p.detach().double().sum().item())
        return total

    # ---- checkpoint -------------------------------------------------------------------------------
    # LoRA mode: memory/prompt tokens + LoRA deltas (`base::`). full-FT mode: memory/prompt tokens + the ENTIRE
    # trained encoder (`enc::`); the frozen decoder is NOT saved (it is the original pretrained base, rebuilt
    # fresh at eval), keeping the held-frozen-decoder property explicit and the checkpoint a single source.
    def trainable_state_dict(self) -> dict:
        state = {"memory_embeddings": self.memory_embeddings.detach().cpu(),
                 "ae_token": self.ae_token.detach().cpu(),
                 "mask_token": self.mask_token.detach().cpu()}
        if self.full_ft:
            state["full_ft"] = True
            for k, v in self.base_model.state_dict().items():
                state[f"enc::{k}"] = v.detach().cpu()       # the full trained encoder (all base weights)
            return state
        for k, v in self.base_model.state_dict().items():
            if "lora_" in k:
                state[f"base::{k}"] = v.detach().cpu()
        return state

    def load_trainable_state(self, state: dict):
        with torch.no_grad():
            self.memory_embeddings.copy_(state["memory_embeddings"].to(self.memory_embeddings))
            self.ae_token.copy_(state["ae_token"].to(self.ae_token))
            if "mask_token" in state:                       # backward-compat: pre-2026-06-24 ckpts lack it
                self.mask_token.copy_(state["mask_token"].to(self.mask_token))
        if state.get("full_ft"):
            assert self.full_ft, "full-FT checkpoint but model built in LoRA mode (pass frozen_decoder)"
            enc = {k[len("enc::"):]: v for k, v in state.items() if k.startswith("enc::")}
            self.base_model.load_state_dict(enc, strict=True)   # full encoder must match exactly
            return len(enc), 0
        lora = {k[len("base::"):]: v for k, v in state.items() if k.startswith("base::")}
        missing, unexpected = self.base_model.load_state_dict(lora, strict=False)
        return len(lora), len(unexpected)
