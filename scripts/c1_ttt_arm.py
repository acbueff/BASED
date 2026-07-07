#!/usr/bin/env python
"""C1-TTT — the qTTT-at-8B arm + the oracle-span arm + the FLOP-matching protocol + controls.

Implements the T-P01 TTT arm per c1_ttt_frozen_meta.json (RE-IMPLEMENT: qTTT has NO public code). The
recipe is FROZEN in the meta (data_VERIFIED_in_T0.qTTT_recipe): query-PROJECTION-only grads, AdamW wd=0.01,
k=128-token span, N=32 steps, LR swept {3e-4,3e-5,1e-5,3e-6,1e-6,3e-7} on a HELD-OUT dev split only, and the
compute-match rule T_think = 2*N*k. Mechanism = query-projection sharpening to raise the target-distractor
attention margin (a RETRIEVAL mechanism; OOLONG aggregation is the regime-mismatch bet the lane makes).

TWO arms live here:
  qTTT-at-8B    : the plain query-only arm (NO F22 evidence alignment — that is T-RUN). Adapts q_proj on a
                  self-supervised query-conditioned objective, then answers from the FULL context.
  oracle-span   : the diff-in-diff CEILING arm (Fable e2). SAME loop, but the adaptation target is the GOLD
                  evidence span (constructible on OOLONG-synth from context_window_text_with_labels). If GOLD
                  spans can't clear +0.05, no learned F22 target can -> kills the F22 build.

Plus the MANDATORY controls: the wrong/shuffled-query control (a shuffled query must NOT gain) and the
held-out-dev LR sweep (the sweep must never touch the T-P01 test items).

CPU-TESTABLE: every scheduling / selection / FLOP / control / LR-sweep function below is PURE (torch-free).
The one torch-dependent piece is `qttt_adapt` (the GPU inner loop) — it lazy-imports torch and is exercised
by a tiny real CPU nn.Module in test_c1_ttt.py (and flagged for the GPU run in T-P01; NOT run here).

⚠ T-P01 RE-IMPLEMENTATION NOTE: `query_conditioned_nll_loss` below is a FAITHFUL-BUT-UNVERIFIED default of
the qTTT self-supervised objective. It MUST be aligned to arXiv:2512.13898 §3.3 and PASS the LongBench-v2
replication gate (meta.T_P01_replication_gate, Fable e1) before a T-P01 negative counts as a boundary.
"""
from __future__ import annotations
import json

# ══════════════════════════════════════════════════════════════════════════════
# FROZEN qTTT recipe (mirrors c1_ttt_frozen_meta.json::qTTT_recipe / controls)
# ══════════════════════════════════════════════════════════════════════════════
QPROJ_PATTERNS = ("q_proj",)                       # query-PROJECTION-only grads (the qTTT mechanism)
WD = 0.01                                          # AdamW weight decay
K_SPAN = 128                                       # supervision span length (tokens)
N_STEPS = 32                                       # test-time gradient steps
LR_SWEEP = (3e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7)    # swept on HELD-OUT dev ONLY
WRONG_QUERY_SHIFT = 1                              # shuffled-query control offset (i -> (i+shift)%n)


# ══════════════════════════════════════════════════════════════════════════════
# FLOP-matching protocol (PURE) — FROZEN: T_think = 2*N*k; report equal-N AND equal-FLOP
# ══════════════════════════════════════════════════════════════════════════════

def flop_matched_think_tokens(n_steps=N_STEPS, k=K_SPAN):
    """The FROZEN compute-match rule (meta.controls[1] / qTTT T_think ~= 2*N*k). With N=32, k=128 ->
    T_think=8192. The thinking arm is given EXACTLY this many reasoning tokens so its compute matches the
    TTT budget. No post-hoc tuning of N to win (pre-committed)."""
    return 2 * n_steps * k


def flop_report(n_steps=N_STEPS, k=K_SPAN):
    """Emit BOTH comparison points the meta requires: equal-N (same #gradient steps) and equal-FLOP (the
    thinking arm gets T_think tokens). Returned verbatim into the results JSON so the protocol is auditable."""
    return {"n_steps": n_steps, "k_span": k, "T_think_tokens": flop_matched_think_tokens(n_steps, k),
            "rule": "T_think = 2*N*k (FROZEN, meta.controls[1]); report equal-N + equal-FLOP; no post-hoc N tuning"}


# ══════════════════════════════════════════════════════════════════════════════
# Parameter selection (PURE) — query-projection-only grads
# ══════════════════════════════════════════════════════════════════════════════

def select_query_proj_names(param_names, patterns=QPROJ_PATTERNS):
    """Return the subset of parameter NAMES that are query-projection weights (the ONLY params qTTT trains).
    Pure string logic so the selection is unit-testable without a model."""
    return [n for n in param_names if any(pat in n for pat in patterns)]


def freeze_all_but_query_proj(model):
    """Set requires_grad=True ONLY on query-projection params, False elsewhere. Returns the trainable
    name list (for logging). Lazy — takes any object exposing named_parameters()."""
    trainable = []
    for n, p in model.named_parameters():
        want = any(pat in n for pat in QPROJ_PATTERNS)
        p.requires_grad_(want)
        if want:
            trainable.append(n)
    if not trainable:
        raise ValueError(f"no query-projection params matched {QPROJ_PATTERNS} — check the model's naming "
                         "(Qwen3 uses '...self_attn.q_proj.weight')")
    return trainable


# ══════════════════════════════════════════════════════════════════════════════
# Controls (PURE)
# ══════════════════════════════════════════════════════════════════════════════

def shuffle_queries(questions, shift=WRONG_QUERY_SHIFT):
    """Wrong-query control: trial i is adapted with trial (i+shift)%n's question. A gain here => the effect
    is NOT query-driven => KILL (meta.controls[0]). Deterministic (no RNG) so it is reproducible/logged.
    With n>=2 and shift not a multiple of n, every mapped query differs from the original."""
    n = len(questions)
    if n < 2:
        raise ValueError("shuffle_queries needs >=2 items for a valid wrong-query control")
    return [questions[(i + shift) % n] for i in range(n)]


# ══════════════════════════════════════════════════════════════════════════════
# Held-out LR sweep (PURE) — the sweep must NEVER touch the test items (controls[2])
# ══════════════════════════════════════════════════════════════════════════════

def split_dev_test(ids, n_dev, seed=42):
    """Deterministic dev/test partition of pre-drawn ids. The LR sweep runs on `dev` ONLY; `test` is frozen
    and scored once with the dev-chosen LR. Closes the hidden-DOF that games +5pp (controls[2])."""
    import random
    rng = random.Random(seed)
    shuffled = list(ids)
    rng.shuffle(shuffled)
    dev = sorted(shuffled[:n_dev])
    test = sorted(shuffled[n_dev:])
    if set(dev) & set(test):
        raise AssertionError("dev/test leak")
    return dev, test


def pick_best_lr(dev_score_by_lr):
    """Pick the LR maximizing mean dev score; tie-break to the SMALLEST LR (the most conservative / least
    likely to overfit q_proj). `dev_score_by_lr`: {lr: mean_dev_score}. Returns the chosen lr."""
    if not dev_score_by_lr:
        raise ValueError("empty dev sweep")
    best = max(dev_score_by_lr.values())
    return min(lr for lr, s in dev_score_by_lr.items() if s == best)


# ══════════════════════════════════════════════════════════════════════════════
# GPU inner loop (lazy torch) — the actual test-time adaptation. FLAGGED for T-P01; NOT run in T1a.
# ══════════════════════════════════════════════════════════════════════════════

def query_conditioned_nll_loss(model, ctx_ids, target_ids, device):
    """DEFAULT qTTT self-supervised objective (⚠ RE-IMPLEMENT/VERIFY vs arXiv:2512.13898 §3.3 before the
    replication gate): teacher-forced NLL of the `target_ids` (the query, or the oracle span) conditioned on
    the context. Adapting q_proj to lower this NLL sharpens query->context attention. torch-only."""
    import torch
    seq = torch.tensor([list(ctx_ids) + list(target_ids)], dtype=torch.long, device=device)
    n_ctx = len(ctx_ids)
    logits = model(input_ids=seq).logits[0]                       # (L, V)
    logp = torch.log_softmax(logits[n_ctx - 1:-1].float(), dim=-1)  # predict target positions
    tgt = seq[0, n_ctx:]
    return -logp.gather(1, tgt.unsqueeze(1)).mean()


def qttt_adapt(model, ctx_ids, target_ids, *, n_steps=N_STEPS, lr=1e-5, wd=WD, device="cpu",
               loss_fn=query_conditioned_nll_loss):
    """Per-query test-time training (GPU in T-P01). (1) snapshot q_proj weights, (2) AdamW over q_proj ONLY
    for `n_steps` on loss_fn, (3) return a restore() closure that reverts q_proj to baseline (adaptation is
    PER-QUERY; each item starts from the frozen base). The caller then reads the answer off the FULL context
    with the adapted weights BEFORE calling restore(). Returns (losses, restore)."""
    import torch
    trainable = freeze_all_but_query_proj(model)
    params = [p for n, p in model.named_parameters() if any(t == n for t in trainable)]
    snapshot = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    losses = []
    model.train()
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, ctx_ids, target_ids, device)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()

    def restore():
        with torch.no_grad():
            for p, s in zip(params, snapshot):
                p.copy_(s)
    return losses, restore


def oracle_span_target_ids(trial, tokenizer, k=K_SPAN):
    """oracle-span arm target: the GOLD evidence span token ids, capped to k. On OOLONG-synth the labeled
    context (context_window_text_with_labels) marks the atomic chunks that answer the question; T-P01 parses
    those label markers to the gold char span. Here we expose the CONTRACT + a fail-closed stub: the caller
    must supply trial['gold_span_text'] (built by the T-P01 label parser). torch-free except tokenization."""
    span = trial.get("gold_span_text")
    if not span:
        raise ValueError("oracle-span arm requires trial['gold_span_text'] (T-P01 builds it from "
                         "context_window_text_with_labels); absent -> cannot run the ceiling arm")
    ids = tokenizer.encode(span, add_special_tokens=False)
    return ids[:k]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="C1-TTT arm — recipe/protocol inspection (no GPU)")
    ap.add_argument("--show-recipe", action="store_true")
    args = ap.parse_args()
    if args.show_recipe:
        print(json.dumps({
            "qproj_patterns": QPROJ_PATTERNS, "wd": WD, "k_span": K_SPAN, "n_steps": N_STEPS,
            "lr_sweep": LR_SWEEP, "wrong_query_shift": WRONG_QUERY_SHIFT,
            "flop_report": flop_report(),
            "arms": ["qTTT-at-8B (query-only, NO F22)", "oracle-span (gold-span ceiling, Fable e2)"],
            "controls": ["wrong/shuffled-query (must not gain)", "held-out-dev LR sweep (never touches test)"],
        }, indent=2))
    else:
        ap.error("pass --show-recipe (the GPU inner loop is invoked by eval_c1_ttt in T-P01)")
