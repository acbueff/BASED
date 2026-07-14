#!/usr/bin/env python
"""qselect_kv — QSELECT-KV: query-conditioned KV/token COMPRESSION contest @ matched budget on MMLongBench.

METHODS-PAPER framing (human-sanctioned family-rescope). The DEFINED win: our query-AWARE attention selector
beats the QUERY-AGNOSTIC compression family at matched token budget r%. Full-context = reference CEILING (not a
competitor); retrieval = a reference row (outside the family); SnapKV = a query-AWARE CO-FAMILY port (reported,
NOT claimed to beat — it is the honest sibling of our method).

WHAT "OURS" IS (corrected after milestone-12): ours = the WORKING IN-PLACE qattn scorer (question appended
last, question->context attention captured at the END of the full-context prefill, per-chunk MAX-agg) — the
exact mechanism validated in `niah_coverage.load_text_qattn` / `c1_selector.load_scorer` (found needles at
cov 1.0). This is ~= SnapKV (both in-place, query-aware, question-last). The prior "position-invariant isolated
per-chunk" variant (ours_isolated) was KILLED by milestone 12 (cov 0.0, slow) — it is retained ONLY as a
labelled mechanism-contrast ABLATION (`--isolated-ablation`), never the headline.

THE HONEST HEADLINE we test: query-AWARE (ours ~= SnapKV) > query-AGNOSTIC {H2O, FastV, LOOK-M, random, trunc}.
Precedent for the axis: Quest (text) query-aware 99% vs query-agnostic H2O 0-10% recall @1K budget.

FAMILY (each implemented FAITHFULLY to the published algorithm — see the per-scorer docstrings + citations in
`_score_chunks`; a strawman here is the program's #1 recurring failure mode):
  ours          [OURS, query-AWARE]  in-place question->context attn, per-chunk MAX. (== niah_coverage scorer)
  snapkv        [CO-FAMILY, aware]   SnapKV obs-window + 1D max-pool (Li et al. 2024).      report, don't beat.
  h2o           [FAMILY, agnostic]   accumulated attention received per KV pos (Zhang 2023).      BEAT.
  fastv         [FAMILY, agnostic]   layer-2 attention rank, prune low (Chen 2024).               BEAT.
  lookm         [FAMILY, agnostic]   text-prior KV eviction/merge ranking (Wan 2024).             BEAT.
  random,trunc  [FAMILY, agnostic]   matched-budget controls.                                     BEAT.
  full, oracle  [REFERENCE]          ceiling / evidence-set ceiling.

CELLS: counting (MM-NIAH counting-text, lossy stress) + longdocurl (docQA retention, full~0.66 ceiling).
       reasoning-text = STRESS cell only (dense RAG saturates it +17pp; NOT a primary claim).
BUDGETS: r in {5,10,20}% (per-instance realized token budget equalized across arms).

PROPOSED endpoint (orchestrator freezes): at r=10%, LB95(ours - best query-AGNOSTIC) > 0 per cell, observed
>= +4pp on >=1 cell, no cell < family-best-2pp. Strata: gold-position tercile (early-gold = mechanism) + modality.

Usage: `--selftest` (CPU: pure asserts + faithfulness check on a tiny CPU model) |
       `--smoke K [--cell counting|longdocurl|reasoning|all]` | `--run [--cell ...]` | `--score FILE`.
       (--run / --smoke are the GPU paths — the orchestrator runs them; this module is CPU-prepped only.)

SUPERSEDED (2026-07-14): the program pivoted to PAQ (multi-query, reversibility axis) — see `scripts/paq.py`.
This module's SINGLE-QUERY family contest is retained as the paper's REFERENCE-ROW panel, BUT its GPU self-
attention capture (`TextBackend._self_attn` / `VisionBackend.family_scores` via output_attentions=True) OOMs at
scale (~77GB text / vision cuDNN crash — coordinator smoke). Do NOT run this at >=8K. The OOM-SAFE per-layer
forward-hook capture (canonical H2O accumulated-during-prefill; never all-layers-at-once) lives in `paq.py`
(`HookedBackend`); run the family via `paq.py --cell counting` (single-query text) instead. The PURE helpers
here (maxpool1d, select_budget, chunk_agg, lookm_from_h2o, endpoint, ...) are reused by paq.py and are fine.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import niah_screen as N
import niah_reason as R
import mmlb_scoring

OUT = "research/qselect_kv_results.jsonl"
VERDICT = "research/qselect_kv_verdict.json"

# ── contest config ──
BUDGETS = [0.05, 0.10, 0.20]          # matched token-budget fractions
GATE_R = 0.10                          # the endpoint is evaluated here
FASTV_LAYER = 2                        # FastV prunes AFTER layer 2 (Chen et al. 2024, K=2, 0-indexed)
SNAPKV_POOL = 13                       # SnapKV 1D pooling kernel (Li et al. 2024)
LOOKM_TEXT_PRIOR = 1.0                 # LOOK-M text-prior bonus (Wan et al. 2024): text KV preserved over visual
SELF_ATTN_CHUNK = 64                   # chunk for the self-attention capture (H2O/FastV) — bounds 128K peak mem
PREFILL_CHUNK = 512                    # chunk for the cheap (output_attentions=False) prefill
QUERY_AGNOSTIC = ("h2o", "fastv", "lookm", "random", "trunc")   # the family OURS must beat
CO_FAMILY = ("snapkv",)                # query-aware sibling: reported, NOT beaten
REFERENCE = ("full", "oracle", "retrieval")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# PURE — CPU-selftestable selection + per-chunk score construction + endpoint
# ════════════════════════════════════════════════════════════════════════════════════════════════

def maxpool1d(x: List[float], k: int = 3) -> List[float]:
    """SnapKV's 1D max-pool (window k): a high-attention token pulls its neighbourhood so the kept span is not
    fragmented (Li et al. 2024 §3.2 "pooling")."""
    n = len(x); h = k // 2
    return [max(x[max(0, i - h):min(n, i + h + 1)]) for i in range(n)]


def chunk_agg(token_scores: List[float], spans: List[Tuple[int, int]], agg: str = "max") -> List[float]:
    """Aggregate per-token scores into per-chunk scores over each chunk's [start,end) token span."""
    out = []
    for a, b in spans:
        seg = token_scores[a:b]
        if not seg:
            out.append(0.0); continue
        out.append(max(seg) if agg == "max" else sum(seg) / len(seg))
    return out


def lookm_from_h2o(h2o_chunk: List[float], is_text: List[bool], prior: float = LOOKM_TEXT_PRIOR) -> List[float]:
    """LOOK-M ranking: attention-based eviction score (== H2O) with a TEXT-PRIOR — text units are preserved,
    visual units are the ones compressed/merged (Wan et al. 2024). We normalise the attention score to [0,1] and
    add `prior` to text chunks so text ranks above visual at matched budget. On a PURE-text cell every chunk is
    text -> lookm ranking == h2o ranking (LOOK-M's multimodal contribution degenerates on pure text; it is only
    DISTINCT on the multimodal longdocurl cell). Query-AGNOSTIC by construction (no question input)."""
    mx = max(h2o_chunk) if h2o_chunk and max(h2o_chunk) > 0 else 1.0
    return [(s / mx) + (prior if t else 0.0) for s, t in zip(h2o_chunk, is_text)]


def select_budget(chunk_scores: List[float], chunk_tokens: List[int], r: float) -> List[int]:
    """Keep the top chunks by score until cumulative tokens >= r * total (per-instance MATCHED token budget)."""
    total = sum(chunk_tokens); budget = max(1, int(r * total))
    order = sorted(range(len(chunk_scores)), key=lambda i: (-chunk_scores[i], i))
    keep, tot = [], 0
    for i in order:
        keep.append(i); tot += chunk_tokens[i]
        if tot >= budget:
            break
    return sorted(keep)


def realized_tokens(keep: Sequence[int], chunk_tokens: Sequence[int]) -> int:
    return int(sum(chunk_tokens[i] for i in keep))


def gold_tercile(needle: Sequence[int], n_units: int) -> Optional[str]:
    """Tercile of the FIRST gold unit's relative position (early-gold = the mechanism stratum)."""
    if not needle or n_units <= 0:
        return None
    t = min(needle) / n_units
    return "early" if t < 1 / 3 else ("mid" if t < 2 / 3 else "late")


def needle_cov(keep: Sequence[int], needle: Sequence[int]) -> Optional[float]:
    if not needle:
        return None
    return sum(1 for g in needle if g in set(keep)) / len(needle)


def endpoint(per_arm: Dict[str, List[float]], method: str = "ours",
             family: Sequence[str] = QUERY_AGNOSTIC) -> Dict:
    """LB95(method - each query-AGNOSTIC family member), best-of-family, and the gate booleans."""
    m = per_arm[method]
    fam = [f for f in family if f in per_arm and per_arm[f]]
    lbs = {f: K.paired_bootstrap_lb95(m, per_arm[f]) for f in fam}
    best = max(fam, key=lambda f: sum(per_arm[f]) / len(per_arm[f])) if fam else None
    fam_accs = {f: sum(per_arm[f]) / len(per_arm[f]) for f in fam}
    fam_best_acc = fam_accs[best] if best else 0.0
    out = {"method_acc": sum(m) / len(m),
           "family_accs": fam_accs,
           "best_family": best,
           "vs_best_family": lbs[best] if best else None,
           "min_lb95_over_family": min((lbs[f]["lb95"] for f in fam), default=None),
           "beat_best_family_lb95": (lbs[best]["lb95"] > 0) if best else False,
           # no cell < family-best - 2pp : method within 2pp of the family best (observed)
           "not_below_family_best_2pp": (sum(m) / len(m)) >= fam_best_acc - 0.02}
    if "snapkv" in per_arm and per_arm["snapkv"]:
        out["snapkv_acc"] = sum(per_arm["snapkv"]) / len(per_arm["snapkv"])
        out["vs_snapkv"] = K.paired_bootstrap_lb95(m, per_arm["snapkv"])   # reported, not a gate
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════
# SELFTEST (pure) + FAITHFULNESS CHECK (tiny CPU model)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def selftest():
    # pure selection + pooling
    assert maxpool1d([0, 1, 0, 0, 0], 3) == [1, 1, 1, 0, 0]
    assert select_budget([0.1, 0.9, 0.5, 0.2], [10, 10, 10, 10], 0.25) == [1]
    assert select_budget([0.1, 0.9, 0.5, 0.2], [10, 10, 10, 10], 0.5) == [1, 2]
    assert chunk_agg([0, 0.4, 0.1, 0, 0.9], [(0, 3), (3, 5)], "max") == [0.4, 0.9]
    # LOOK-M text-prior: text ranks above visual; pure-text -> == h2o order
    lm = lookm_from_h2o([0.9, 0.1, 0.5], [True, True, False]); assert lm[0] > lm[2] and lm[1] < lm[0]
    assert lookm_from_h2o([0.9, 0.1], [True, True]) == [1.0 + LOOKM_TEXT_PRIOR, (0.1 / 0.9) + LOOKM_TEXT_PRIOR]
    assert gold_tercile([2], 30) == "early" and gold_tercile([25], 30) == "late" and gold_tercile([], 5) is None
    assert needle_cov([1, 3], [1, 2, 3]) == 2 / 3 and needle_cov([0], []) is None
    # endpoint: ours beats a losing family; ties SnapKV (SnapKV is reported, not a gate)
    pa = {"ours": [1, 1, 1, 1], "h2o": [0, 0, 0, 0], "fastv": [0, 0, 0, 0], "lookm": [0, 0, 0, 0],
          "random": [0, 0, 0, 0], "trunc": [0, 0, 0, 0], "snapkv": [1, 1, 1, 1]}
    ep = endpoint(pa)
    assert ep["beat_best_family_lb95"] and ep["not_below_family_best_2pp"]
    assert ep["vs_snapkv"]["lb95"] <= 0   # ties SnapKV -> no positive LB95 (co-family, honest)
    pa2 = dict(pa); pa2["h2o"] = [1, 1, 1, 1]
    assert not endpoint(pa2)["beat_best_family_lb95"], "must not 'win' when a query-agnostic member ties"
    print("qselect_kv selftest: OK (maxpool, matched-budget select, chunk-agg, LOOK-M prior, tercile, endpoint)")
    faithfulness_check()


def faithfulness_check():
    """FAITHFULNESS: on tiny synthetic chunk-text run the REAL scorer path with two DIFFERENT questions and
    verify the query-AGNOSTIC members (h2o/fastv/lookm) are INVARIANT to the question while the query-AWARE
    members (ours/snapkv) CHANGE. Proves the family taxonomy is genuine (query-agnostic = no question input;
    query-aware = question drives the score). Uses a tiny random-init GPT2 on CPU (eager attn) — no download."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=256, n_positions=512, n_embd=128, n_layer=4, n_head=8,
                     attn_implementation="eager")
    model = GPT2LMHeadModel(cfg).eval()
    # sharpen attention: a random-init net gives near-uniform softmax (tiny QK dot products), which would make
    # the query-dependence real but invisible at display precision. Scaling the QKV projection widens the
    # attention logits so the query-AWARE scores VISIBLY track the question (the invariance proof is unaffected).
    with torch.no_grad():
        for blk in model.transformer.h:
            blk.attn.c_attn.weight.mul_(6.0)

    def encode(s: str) -> List[int]:
        ids = [min(255, ord(ch)) for ch in s][:400]
        return ids or [32]

    be = TextBackend(model, encode, device="cpu", self_chunk=16, prefill_chunk=32, fastv_layer=2)
    chunks = ["the penguin counted three keys in the drawer",
              "<image>",
              "a distractor sentence about weather and clouds",
              "the fox found two hidden coins near the river"]
    is_text = [True, False, True, True]
    q1 = "how many keys did the penguin count"
    q2 = "where did the fox find the coins"
    s1 = be.family_scores(chunks, q1, is_text)
    s2 = be.family_scores(chunks, q2, is_text)

    def close(a, b, tol=1e-6):
        return all(abs(x - y) <= tol for x, y in zip(a, b))

    def differs(a, b, tol=1e-6):
        return any(abs(x - y) > tol for x, y in zip(a, b))

    def maxdiff(a, b):
        return max((abs(x - y) for x, y in zip(a, b)), default=0.0)

    report = {}
    for k in ("h2o", "fastv", "lookm"):
        inv = close(s1[k], s2[k])
        report[k] = ("INVARIANT" if inv else "CHANGED(!!)")
        assert inv, f"FAITHFULNESS FAIL: query-agnostic '{k}' changed with the question: {s1[k]} vs {s2[k]}"
    for k in ("ours", "snapkv"):
        chg = differs(s1[k], s2[k])
        report[k] = ("CHANGED" if chg else "INVARIANT(!!)")
        assert chg, f"FAITHFULNESS FAIL: query-aware '{k}' did NOT change with the question: {s1[k]}"
    print("qselect_kv FAITHFULNESS-CHECK: OK")
    print("  query-AGNOSTIC (must be INVARIANT: |q1-q2| == 0 exactly; the question is NEVER passed to the model):")
    for k in ("h2o", "fastv", "lookm"):
        print(f"    {k:6s} {report[k]:12s} max|q1-q2|={maxdiff(s1[k], s2[k]):.2e}  q1={_r(s1[k])}")
    print("  query-AWARE   (must CHANGE with the question: |q1-q2| > 0):")
    for k in ("ours", "snapkv"):
        print(f"    {k:6s} {report[k]:12s} max|q1-q2|={maxdiff(s1[k], s2[k]):.2e}")
        print(f"           q1={_r(s1[k])}")
        print(f"           q2={_r(s2[k])}")


def _r(xs):
    return "[" + ", ".join(f"{x:.4f}" for x in xs) + "]"


# ════════════════════════════════════════════════════════════════════════════════════════════════
# BACKENDS — attention capture (generic causal-LM TEXT path; Qwen3-VL VISION path)
# ════════════════════════════════════════════════════════════════════════════════════════════════
# The taxonomy is enforced HERE: the query-agnostic probe (`_self_attn`) NEVER receives the question; the
# query-aware probe (`_q_attn`) does. Every family member's score derives from exactly one of these.

def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


class TextBackend:
    """Text-chunk attention scorer over a generic HF causal LM (Qwen3-VL text-only prefill, no pixel_values;
    or a tiny CPU GPT2 for the faithfulness check). Two probes -> the whole family."""

    def __init__(self, model, encode: Callable[[str], List[int]], device: str = "cuda",
                 self_chunk: int = SELF_ATTN_CHUNK, prefill_chunk: int = PREFILL_CHUNK,
                 fastv_layer: int = FASTV_LAYER):
        self.model = model
        self.encode = encode
        self.device = device
        self.self_chunk = self_chunk
        self.prefill_chunk = prefill_chunk
        self.fastv_layer = fastv_layer

    def _spans(self, chunk_texts: List[str]) -> Tuple[List[int], List[Tuple[int, int]]]:
        ids: List[int] = []; spans = []
        for t in chunk_texts:
            cid = self.encode(t) or self.encode(" ")
            spans.append((len(ids), len(ids) + len(cid))); ids.extend(cid)
        return ids, spans

    def _self_attn(self, ids: List[int]) -> Tuple[List[float], List[float]]:
        """QUERY-AGNOSTIC probe (question NEVER passed). Returns:
          recv  : accumulated attention RECEIVED by each ctx position, summed over every query row/head/layer
                  during the causal prefill = the H2O heavy-hitter score (Zhang et al. 2023 §3, column-sum of
                  the attention matrix accumulated across decode/prefill steps).
          l2    : layer-K (K=fastv_layer) attention FROM the last context token to every position = the FastV
                  ranking signal (Chen et al. 2024, "prune after layer 2 by attention rank"), head-averaged.
        Captured in one chunked pass; each chunk's attention is reduced then freed (peak ~ one chunk's all-layer
        attention, ~10GB at 128K with self_chunk=64 -> smoke-verify at 96GB)."""
        import torch
        n = len(ids)
        recv = torch.zeros(n, dtype=torch.float32)
        l2 = torch.zeros(n, dtype=torch.float32)
        past = None
        L = min(self.fastv_layer, self.model.config.num_hidden_layers - 1) \
            if hasattr(self.model.config, "num_hidden_layers") else self.fastv_layer
        for c in range(0, n, self.self_chunk):
            x = torch.tensor([ids[c:c + self.self_chunk]], device=self.device)
            out = self.model(input_ids=x, past_key_values=past, use_cache=True, output_attentions=True)
            past = out.past_key_values
            k = c + x.shape[1]                     # keys visible so far: positions [0, k)
            for a in out.attentions:               # a: (1, H, q_cur, k)
                recv[:k] += a[0].float().sum(dim=(0, 1)).cpu()      # sum over heads + query rows -> received
            if k >= n:                             # final chunk holds the LAST token's row -> FastV signal
                L = min(L, len(out.attentions) - 1)
                l2[:k] = out.attentions[L][0, :, -1, :k].float().mean(dim=0).cpu()
            del out
        return recv.tolist(), l2.tolist()

    def _q_attn(self, ids: List[int], q_ids: List[int]) -> List[float]:
        """QUERY-AWARE probe. In-place question->context attention: prefill the context (attentions OFF, cheap),
        then forward the appended question and capture question-row attention over the context, head/layer-mean.
        This is the EXACT validated `niah_coverage`/`c1_selector` mechanism (question-last, in-place)."""
        import torch
        n = len(ids)
        past = None
        for c in range(0, n, self.prefill_chunk):
            x = torch.tensor([ids[c:c + self.prefill_chunk]], device=self.device)
            past = self.model(input_ids=x, past_key_values=past, use_cache=True,
                              output_attentions=False).past_key_values
        q = torch.tensor([q_ids], device=self.device)
        out = self.model(input_ids=q, past_key_values=past, use_cache=True, output_attentions=True)
        acc = torch.zeros(n, dtype=torch.float32); nh = 0
        for a in out.attentions:
            acc += a[0, :, :, :n].float().mean(dim=(0, 1)).cpu(); nh += 1
        return (acc / max(nh, 1)).tolist()

    def _q_ids(self, question: str) -> List[int]:
        return self.encode("\n\nQuestion: " + question)

    def family_scores(self, chunk_texts: List[str], question: str, is_text: List[bool],
                      isolated: bool = False) -> Dict[str, List[float]]:
        """Per-chunk score for every family member (aligned to chunk order). See `_self_attn`/`_q_attn` for the
        two probes; the per-scorer aggregation is documented inline below."""
        ids, spans = self._spans(chunk_texts)
        recv, l2 = self._self_attn(ids)                    # query-AGNOSTIC signals
        qa = self._q_attn(ids, self._q_ids(question))      # query-AWARE signal
        # H2O: heavy-hitter = per-chunk max accumulated-received attention (query-agnostic).
        h2o = chunk_agg(recv, spans, "max")
        # FastV: per-chunk max of the layer-2 last-token attention (query-agnostic; native visual-pruner, ported
        #        to the text-token stream — image chunks are their <image> placeholder tokens).
        fastv = chunk_agg(l2, spans, "max")
        # LOOK-M: H2O ranking + text-prior (text preserved over visual); query-agnostic.
        lookm = lookm_from_h2o(h2o, is_text)
        # ours: in-place question->context attention, per-chunk MAX (== niah_coverage). query-AWARE.
        ours = chunk_agg(qa, spans, "max")
        # SnapKV: obs-window (the appended question) attention, 1D max-pool (kernel 13), per-chunk MAX. aware.
        snapkv = chunk_agg(maxpool1d(qa, SNAPKV_POOL), spans, "max")
        out = {"ours": ours, "snapkv": snapkv, "h2o": h2o, "fastv": fastv, "lookm": lookm}
        if isolated:                                       # ABLATION: position-invariant per-chunk (killed m12)
            out["ours_isolated"] = self._isolated(chunk_texts, question)
        return out

    def _isolated(self, chunk_texts: List[str], question: str) -> List[float]:
        """ABLATION (killed by milestone 12 — cov 0.0, slow): score each chunk ALONE (chunk_ids + question),
        position-invariant. Retained only to explain WHERE any residual edge could live (early-gold stratum)."""
        q_ids = self._q_ids(question)
        scores = []
        for t in chunk_texts:
            cid = self.encode(t) or self.encode(" ")
            s = self._q_attn(cid, q_ids)
            scores.append(max(s) if s else 0.0)
        return scores


def load_text_backend():
    """Qwen3-VL-8B eager, text-only prefill (no pixel_values). Returns a TextBackend."""
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(K.MODEL_ID, use_fast=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        K.MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
    tok = proc.tokenizer
    return TextBackend(model, lambda s: tok.encode(s, add_special_tokens=False), device=model.device)


class VisionBackend:
    """Qwen3-VL page-image attention scorer for longdocurl (multimodal cell). Coarse-res single-forward prefill
    (context capped ~TARGET tokens so the eager attention matrix fits — no 128K blow-up); per-PAGE scores over
    image-token runs. Same two-probe taxonomy as TextBackend; FastV/LOOK-M are NATIVE here (they prune/merge
    the visual tokens)."""

    def __init__(self, model, proc, img_tok: int, page_tokens: int = 128, target_total: int = 3500,
                 fastv_layer: int = FASTV_LAYER):
        self.model = model; self.proc = proc; self.img_tok = img_tok
        self.page_tokens = page_tokens; self.target_total = target_total; self.fastv_layer = fastv_layer

    def _coarse(self, path, page_tokens_i):
        from PIL import Image
        side = int((page_tokens_i * 4) ** 0.5) * 28
        im = Image.open(path).convert("RGB"); w, h = im.size
        sc = side / max(w, h)
        if sc < 1.0:
            im = im.resize((max(28, int(w * sc)), max(28, int(h * sc))), Image.LANCZOS)
        return im

    def _encode_pages(self, page_paths):
        import c1_selector as C1
        n = len(page_paths)
        pt = max(32, min(self.page_tokens, self.target_total // max(1, n)))
        imgs = [self._coarse(os.path.join(K.IMAGE_ROOT, p), pt) for p in page_paths]
        content = []
        for i, im in enumerate(imgs):
            content += [{"type": "text", "text": f"Document page {i}: "}, {"type": "image", "image": im},
                        {"type": "text", "text": "\n"}]
        enc = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                            add_generation_prompt=False, return_dict=True,
                                            return_tensors="pt").to(self.model.device)
        ids = enc["input_ids"][0].tolist()
        runs = C1.image_token_runs(ids, self.img_tok)
        assert len(runs) == n, f"runs {len(runs)} != pages {n}"
        return enc, ids, runs

    def family_scores(self, page_paths: List[str], question: str) -> Dict[str, List[float]]:
        import torch
        import c1_selector as C1
        enc, ids, runs = self._encode_pages(page_paths)
        n_ctx = len(ids)
        with torch.no_grad():
            # QUERY-AGNOSTIC self-attention (single forward, coarse ctx is small -> fits)
            o = self.model(**enc, use_cache=True, output_attentions=True)
            recv = torch.zeros(n_ctx, dtype=torch.float32)
            for a in o.attentions:
                recv += a[0].float().sum(dim=(0, 1))[:n_ctx].cpu()
            L = min(self.fastv_layer, len(o.attentions) - 1)
            l2 = o.attentions[L][0, :, -1, :n_ctx].float().mean(dim=0).cpu().tolist()
            past = o.past_key_values; recv = recv.tolist(); del o
            # QUERY-AWARE question->context attention
            q_ids = self.proc.tokenizer.encode("\n\nQuestion: " + question, add_special_tokens=False)
            o2 = self.model(input_ids=torch.tensor([q_ids], device=self.model.device),
                            past_key_values=past, use_cache=True, output_attentions=True)
            acc = torch.zeros(n_ctx, dtype=torch.float32); nh = 0
            for a in o2.attentions:
                acc += a[0, :, :, :n_ctx].float().mean(dim=(0, 1)).cpu(); nh += 1
            qa = (acc / max(nh, 1)).tolist(); del o2
        # per-PAGE aggregation (mean over the page's image-token run — matches the validated c1 aggregation)
        h2o = C1.per_page_scores(recv, runs, "mean")
        fastv = C1.per_page_scores(l2, runs, "mean")
        is_text = [False] * len(runs)                     # every selectable unit is a page image
        lookm = lookm_from_h2o(h2o, is_text)              # all-visual -> falls back to H2O ranking (honest)
        ours = C1.per_page_scores(qa, runs, "mean")
        snapkv = C1.per_page_scores(maxpool1d(qa, SNAPKV_POOL), runs, "mean")
        return {"ours": ours, "snapkv": snapkv, "h2o": h2o, "fastv": fastv, "lookm": lookm}


def load_vision_backend():
    _ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(K.MODEL_ID, use_fast=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        K.MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
    return VisionBackend(model, proc, model.config.image_token_id)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU contests (orchestrator runs these) — counting (text) / reasoning (text, stress) / longdocurl (vision)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _subset(items, smoke, key="length_bucket", order=None):
    if not smoke:
        return items
    by = {}
    for it in items:
        by.setdefault(it[key], []).append(it)
    keys = order or list(by)
    return sum(([by[L][i] for i in range(min(smoke, len(by[L])))] for L in keys if L in by), [])


def contest_text(cell: str, args, reader) -> None:
    """counting / reasoning: text-chunk compression contest at r in BUDGETS. Family scored ONCE per item."""
    import torch
    if cell == "counting":
        pin = json.load(open(N.PIN)); items = _subset(pin["items"], args.smoke, order=list(N.FILES))
        load_raw = lambda it: N._load_raw(it["length_bucket"], it["orig_id"])
        get_q = lambda it, raw: it["question"]; get_ans = lambda it, raw: it["answer"]
        score_fn = lambda o, ans: mmlb_scoring.score_count(o, ans)
        modality = "mixed"
    else:  # reasoning (STRESS cell)
        pin = json.load(open(R.PIN)); items = _subset(pin["items"], args.smoke)
        load_raw = lambda it: R._load(it["length_bucket"], it["orig_id"])
        get_q = lambda it, raw: raw["question"]; get_ans = lambda it, raw: raw["answer"]
        score_fn = lambda o, ans: R.score_reason(o, ans)
        modality = "text"

    be = load_text_backend()
    out_f = open(OUT, "a")
    for it in items:
        raw = load_raw(it)
        ctxs = raw["ctxs"]
        # attach image paths to image-type ctxs (in image_list order) so N.render's <image>-count holds
        img_list = raw.get("image_list", []); ii = 0
        for c in ctxs:
            if c.get("type") == "image":
                c["image"] = img_list[ii] if ii < len(img_list) else None; ii += 1
        texts = [c["text"] for c in ctxs]
        ctoks = [max(1, int(c.get("len", 1))) for c in ctxs]
        is_text = [c.get("type") != "image" for c in ctxs]
        question = get_q(it, raw); answer = get_ans(it, raw)
        needle = [i for i, c in enumerate(ctxs)
                  if any(p["text"].strip() in c["text"] for p in raw["positive_ctxs"])]
        try:
            sc = be.family_scores(texts, question, is_text, isolated=args.isolated_ablation)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  {it['uid']} score-OOM skip", flush=True); continue
        bm = N.bm25_scores(ctxs, question)
        rng = random.Random(0)
        rec = {"cell": cell, "uid": it["uid"], "length_bucket": it["length_bucket"], "answer": answer,
               "n_units": len(ctxs), "n_needle": len(needle), "unit_modality": modality,
               "gold_tercile": gold_tercile(needle, len(ctxs)), "single": {}, "by_r": {}}

        def read(keep):
            txt, im, q, sysp = N.render(ctxs, keep, question)
            return score_fn(reader(txt, im, q, sysp, it["target_tokens"])["output"], answer)

        try:
            rec["single"]["full"] = read(list(range(len(ctxs))))
            rec["single"]["oracle"] = read(needle or [int(sorted(range(len(ctxs)), key=lambda i: -bm[i])[0])])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  {it['uid']} read-OOM skip", flush=True); continue
        for r in BUDGETS:
            keeps = {a: select_budget(sc[a], ctoks, r) for a in sc}
            keeps["random"] = select_budget([rng.random() for _ in ctxs], ctoks, r)
            keeps["trunc"] = select_budget([-i for i in range(len(ctxs))], ctoks, r)   # first chunks
            keeps["retrieval"] = select_budget(bm, ctoks, r)                            # BM25 reference row
            row = {"acc": {}, "realized_tokens": {}, "needle_cov": {}}
            for a, keep in keeps.items():
                try:
                    row["acc"][a] = read(keep)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); row["acc"][a] = None
                row["realized_tokens"][a] = realized_tokens(keep, ctoks)
                row["needle_cov"][a] = needle_cov(keep, needle)
            rec["by_r"][f"{r}"] = row
        out_f.write(json.dumps(rec) + "\n"); out_f.flush()
        g = rec["by_r"][f"{GATE_R}"]["acc"]
        print(f"  {cell[:4]} {it['uid'][:20]:20s} r={GATE_R} ours={g.get('ours')} snap={g.get('snapkv')} "
              f"h2o={g.get('h2o')} fastv={g.get('fastv')} lookm={g.get('lookm')} "
              f"full={rec['single']['full']} ora={rec['single']['oracle']}", flush=True)
    out_f.close()


def contest_longdocurl(args, reader) -> None:
    """longdocurl (vision, retention cell): page-image compression contest at r in BUDGETS."""
    import torch
    pin = json.load(open(K.PIN_FILE))
    items = [it for it in pin["items"] if it.get("dataset") == "longdocurl"]
    items = _subset(items, args.smoke)
    be = load_vision_backend()
    retr = None
    try:
        retr = K.load_retrievers()["docqa"]
    except Exception as e:
        print(f"  [warn] CLIP retriever unavailable ({e}); retrieval reference row skipped", flush=True)
    out_f = open(OUT, "a")
    for it in items:
        pages = it["context_spec"]["page_images"]; n = len(pages)
        needle = list(it["gold"]["gold_page_indices"])
        ptoks = [1] * n                        # equal per-page cost at fixed read res -> r% pages == r% tokens
        try:
            sc = be.family_scores(pages, it["question"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  {it['uid']} score-OOM skip", flush=True); continue
        clip = retr(it) if retr else [0.0] * n
        rng = random.Random(0)
        rec = {"cell": "longdocurl", "uid": it["uid"], "length_bucket": it["length_bucket"],
               "n_units": n, "n_needle": len(needle), "unit_modality": "image",
               "gold_tercile": gold_tercile(needle, n), "single": {}, "by_r": {}}

        def read(keep):
            txt, im, q, sysp = K.render_context(it, keep or [0])
            return mmlb_scoring.score_item("docqa", reader(txt, im, q, sysp, it["target_tokens"])["output"], it)

        try:
            rec["single"]["full"] = read(list(range(n)))
            rec["single"]["oracle"] = read(needle or [0])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  {it['uid']} read-OOM skip", flush=True); continue
        for r in BUDGETS:
            keeps = {a: select_budget(sc[a], ptoks, r) for a in sc}
            keeps["random"] = select_budget([rng.random() for _ in range(n)], ptoks, r)
            keeps["trunc"] = select_budget([-i for i in range(n)], ptoks, r)
            keeps["retrieval"] = select_budget(clip, ptoks, r)
            row = {"acc": {}, "realized_tokens": {}, "needle_cov": {}}
            for a, keep in keeps.items():
                try:
                    row["acc"][a] = read(keep)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); row["acc"][a] = None
                row["realized_tokens"][a] = realized_tokens(keep, ptoks)
                row["needle_cov"][a] = needle_cov(keep, needle)
            rec["by_r"][f"{r}"] = row
        out_f.write(json.dumps(rec) + "\n"); out_f.flush()
        g = rec["by_r"][f"{GATE_R}"]["acc"]
        print(f"  ldu  {it['uid'][:20]:20s} r={GATE_R} ours={g.get('ours')} snap={g.get('snapkv')} "
              f"h2o={g.get('h2o')} fastv={g.get('fastv')} full={rec['single']['full']} "
              f"ora={rec['single']['oracle']}", flush=True)
    out_f.close()


def run(args):
    """GPU entry — serialize on .haste_gpu.lock (ORCHESTRATOR runs this; NOT called during CPU-prep)."""
    made = False
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"qselect_kv {os.getpid()} {time.time()}\n"); made = True
    else:
        print("[warn] .haste_gpu.lock present -- another GPU job? proceeding (single-owner assumed).")
    try:
        open(OUT, "w").close()                 # fresh results file (contests append); ONE run -> ONE verdict
        reader, _ = K.load_reader()
        # "all" runs the two PRIMARY cells + the reasoning STRESS cell in one shot; score_and_route excludes
        # reasoning from the primary gate. Running a single --cell truncates OUT to just that cell.
        cells = ["counting", "longdocurl", "reasoning"] if args.cell == "all" else [args.cell]
        for cell in cells:
            print(f"[qselect_kv] === CONTEST {cell} ===", flush=True)
            if cell in ("counting", "reasoning"):
                contest_text(cell, args, reader)
            elif cell == "longdocurl":
                contest_longdocurl(args, reader)
        score_and_route()
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# SCORING / VERDICT
# ════════════════════════════════════════════════════════════════════════════════════════════════

def score_and_route(path: str = OUT) -> Dict:
    import collections, statistics as st
    rows = [json.loads(l) for l in open(path)]

    def gather(rs, r):
        """per-arm aligned lists (family + reference) at budget fraction r, over rows rs."""
        pa = collections.defaultdict(list)
        for row in rs:
            br = row["by_r"].get(f"{r}")
            if not br:
                continue
            acc = br["acc"]
            for a, v in acc.items():
                if v is not None:
                    pa[a].append(v)
            for ref in ("full", "oracle"):                 # budget-independent, carried per row for alignment
                if row["single"].get(ref) is not None:
                    pa[ref].append(row["single"][ref])
        return pa

    cells = sorted(set(r["cell"] for r in rows))
    summary = {"n": len(rows), "budgets": BUDGETS, "gate_r": GATE_R, "cells": {}}
    all_gate_pass = []
    observed_ge4_any = False
    for cell in cells:
        crows = [r for r in rows if r["cell"] == cell]
        per_r = {}
        for r in BUDGETS:
            pa = gather(crows, r)
            if not pa.get("ours"):
                continue
            per_r[f"{r}"] = {a: round(st.mean(v), 4) for a, v in pa.items() if v}
        # endpoint at the gate budget
        pa_gate = gather(crows, GATE_R)
        ep = endpoint({a: v for a, v in pa_gate.items()}) if pa_gate.get("ours") else None
        # strata: gold-position tercile (early-gold = mechanism)
        strata = {}
        for terc in ("early", "mid", "late"):
            srows = [r for r in crows if r.get("gold_tercile") == terc]
            pa_s = gather(srows, GATE_R)
            if pa_s.get("ours") and len(pa_s["ours"]) >= 3:
                strata[terc] = {"n": len(pa_s["ours"]), "endpoint": endpoint({a: v for a, v in pa_s.items()})}
        # needle coverage at gate budget (mechanism telemetry)
        cov = collections.defaultdict(list)
        for row in crows:
            br = row["by_r"].get(f"{GATE_R}", {})
            for a, v in br.get("needle_cov", {}).items():
                if v is not None:
                    cov[a].append(v)
        summary["cells"][cell] = {
            "modality": crows[0]["unit_modality"] if crows else None,
            "per_r_means": per_r, "endpoint_at_gate": ep,
            "needle_coverage_at_gate": {a: round(st.mean(v), 3) for a, v in cov.items() if v},
            "strata_gold_tercile": strata,
        }
        if ep and cell != "reasoning":                     # reasoning is a STRESS cell, excluded from the gate
            all_gate_pass.append(ep["beat_best_family_lb95"] and ep["not_below_family_best_2pp"])
            if ep["vs_best_family"] and ep["vs_best_family"]["delta"] >= 0.04:
                observed_ge4_any = True
    primary = [c for c in cells if c != "reasoning"]
    gate = bool(primary) and all(all_gate_pass) and observed_ge4_any
    summary["verdict"] = "OURS_BEATS_QUERY_AGNOSTIC_FAMILY" if gate else "NO_WIN_RESCOPE"
    summary["gate_detail"] = {"per_primary_cell_pass": all_gate_pass, "observed_ge4pp_on_>=1_cell": observed_ge4_any,
                              "note": "PROPOSED bar (not frozen). SnapKV reported as co-family (vs_snapkv), never "
                                      "a gate. reasoning-text is a STRESS cell, excluded from the primary gate. "
                                      "WIN -> cross-family (Sol+codex) review + n>=500 confirmatory before headline."}
    json.dump(summary, open(VERDICT, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--cell", default="all", choices=["counting", "longdocurl", "reasoning", "all"])
    ap.add_argument("--isolated-ablation", action="store_true", dest="isolated_ablation",
                    help="also compute the killed position-invariant per-chunk arm (slow; mechanism-contrast)")
    ap.add_argument("--score", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.score:
        score_and_route(args.score); return
    if args.smoke or args.run:
        run(args); return
    ap.error("pass --selftest | --smoke K | --run | --score FILE")


if __name__ == "__main__":
    main()
