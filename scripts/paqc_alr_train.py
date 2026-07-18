#!/usr/bin/env python
"""paqc_alr_train — PAQ-ALR **Phase 2**: mini-training pipeline + Stage-A eval harness.

Protocol (FROZEN, v2): research/design_notes/paqc_ALR_stageA_protocol_2026-07-17.md — §Data (provenance-clean
MP-DocVQA-val; DUDE ABSENT → deferred to full training), §Training masks (curriculum, realized visibility
3-8%), §ALR supervision (template trace + annealed auxiliaries; ANSWER-ONLY control), §Hyperparameters
(QLoRA 4-bit, rank 16/α32/dropout .05, q_proj+o_proj, AdamW, ≤2 LRs, ONE seed), §STAGE-A GATE (6 gates).

ADDITIVE ONLY: imports the VERIFIED scripts/paqc_alr.py (SuffixLoRA + cache discipline; 10/10 identity checks
PASS in research/paq_alr/paqc_alr_identity.json) and the FROZEN scripts/paqc_spike.py primitives READ-ONLY.
Sealed pin research/paqb_fresh_pin.json NEVER read. Never touches .haste_gpu.lock / git (orchestrator owns).

── DESIGN DECISIONS + FLAGS (for the orchestrator) ──────────────────────────────────────────────────────────
F1 TRACE = TEMPLATE-FROM-ANNOTATIONS (no teacher LLM): "Answer: evidence: <page_id>N</page_id> "quote"
   \nanswer: X". Quote = the answer span located in the gold page's OCR (phase-1 tesseract cache); page id =
   1-based index into the unit's page window. A teacher LLM is NOT essential for the mini kill-screen: the
   PRIMARY pass signal is answer-only accuracy and the mini tests CONVERSION, not reasoning-format richness.
   Revisit a teacher only at full-training scale if the template trace under-delivers vs the answer-only control.
F2 ColQwen2-pages FAIRNESS ARM: the cached research/paq_retrieval_scores.json holds ColQwen2 per-page scores
   ONLY for the benchmark cells (longdocurl+mmlongdoc, 160 docs) — NOT for the off-benchmark val docs the
   fairness differential is computed on. A ColQwen2 scoring pass over the val docs is REQUIRED but can run
   OFFLINE (vidore/colqwen2-v1.0 weights + colpali_engine are in the local HF cache) → `--colqwen-scores`.
F3 VISIBILITY BAND: MP-DocVQA units are ≤20 pages, so 3-8% realized visibility is unattainable for
   gold-complete masks on short units (1 full page of a 6-page unit ≈ 17%). Policy: sample v ∈ [3%, 8%],
   FLOOR at the stratum's gold-required fraction; example sampling is weighted toward longer units; the
   realized-visibility histogram is checkpointed for audit. (Matches the protocol's "do NOT overfit exactly 5%".)
F4 MULTI-HOP: MP-DocVQA has single-page gold only → the multi-hop stratum (≈5%, carved proportionally from
   the 25/35/30/10 strata) is COMPOSED from two same-doc queries with distinct gold pages ("Answer both
   parts"). "Second hop initially absent": p(both hops visible) anneals 1.0 → 0.5 over training; absent-hop
   target = evidence line naming the missing page + "answer: not answerable" (trains missing-evidence
   recognition, not hallucination). The protocol's intent here is ambiguous — REVIEW.
F5 PAGE ANCHORS at the mmlongdoc NO-REGRESSION gate: acc(frozen) = the CACHED per-query frozen-PAQ numbers
   (research/paq_results.jsonl, arm 'paq' @ b=0.05 — the shipped baseline, frozen scaffold); acc(adapter) =
   a fresh run on the ANCHORED scaffold (protocol: anchors in training AND eval). The same run also decodes
   adapter-OFF on the anchored cache, so the anchor-only effect is separable from the adapter effect.
F6 QLoRA PRECISION: --train loads the base 4-bit NF4 (bf16 compute) per protocol; --stage-a-eval loads the
   base bf16 via the FROZEN loader (the identity-check configuration) and applies the trained fp32 A/B.
   Standard QLoRA practice; the eval pairing (ON vs OFF, same cache) is internally consistent either way.
F7 GATE-1 vs GATE-4 MASKS: conversion (gate 1) is measured on deterministic GOLD-derived restricted masks
   (gold-fragmented recipe, held-out docs); gate 4 requires ≥50% of THAT gain to survive under frozen PAQ-V0
   masks; the fairness differential (gate 5) uses the V0 masks vs ColQwen2-pages at a MATCHED-or-larger
   token budget (page granularity can only give ColQwen2 MORE tokens — conservative against the PAQ claim).
F8 ANSWER-ONLY CONTROL is trained with L_gen only (no trace → no struct/loc/cons targets): the cleanest
   attribution of "internalized ALR" vs "any adapter + answer SFT". Its Δ on the gold/V0 arms is REPORTED
   (not gated).

USAGE (cwd forced to repo root; ml env):
  --selftest                      CPU: masks, objective math, trace round-trip, verdict math. MUST pass.
  --build-data [--no-stage-images] [--target-examples 2600] [--seed 0] [--min-pages-train 4]
                                  CPU: provenance-clean pool (MP-DocVQA-val + the FETCHED DUDE/MP-DocVQA-train
                                  corpora once paqc_alr_fetch.py --full and a --provenance rerun are done) →
                                  curriculum example plan + eval plan (research/paq_alr/alr_train_data.json)
                                  + staged page JPEGs. MIN_PAGES_TRAIN now 4 (long-doc regime).
  --train --variant {alr,ansonly} --lr {1e-4,3e-4} [--epochs 2] [--resume] [--limit-docs N]
                                  GPU (ORCHESTRATOR): one (variant, lr) run; checkpointed + resumable at doc
                                  granularity (fresh-process-segment friendly).
  --colqwen-scores                GPU (ORCHESTRATOR): ColQwen2 page scores for the eval-plan docs (offline).
  --stage-a-eval --ckpt PATH [--control-ckpt PATH] [--parts arms,mmld] [--limit-docs N]
                                  GPU (ORCHESTRATOR): all Stage-A arms → research/paq_alr/stage_a_eval.json.
  --stage-a-eval --ckpt PATH --parts ldu [--limit-docs N] [--ldu-skip-bare]
                                  GPU (ORCHESTRATOR): the longdocurl DEV MANDATE screen (80 pin docs, 463 q)
                                  at the PIN's target_tokens. Arms: adapter-ON V0@5% / anchored adapter-OFF
                                  V0@5% / bare-frozen paqkv@5% (S.build_full_inputs — the topup path, cross-
                                  checks the cached 0.5315); ColQwen2 = the CACHED retrieval_fresh per-query
                                  accuracy (0.5124; never re-run). RAW decodes retained per arm per query →
                                  research/paq_alr/ldu_screen_raw.jsonl (append/resumable; stage_a_eval.json
                                  is NOT touched when parts==ldu).
  --stage-a-verdict               CPU: the 6 frozen gates via paq.cluster_lb95 → GO/NO-GO.
  --ldu-verdict                   CPU: longdocurl mandate verdict — doc-cluster LB95 for adapter-on − rf
                                  (strict AND format-insensitive), − anchored-off, − bare-frozen; per-arm
                                  means; bare-vs-cached-topup cross-check → research/paq_alr/ldu_verdict.json.
"""
from __future__ import annotations

import argparse
import ast
import collections
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_SCRIPTS)
sys.path.insert(0, _SCRIPTS)

import paqc_alr as A                                   # verified Phase-1: SuffixLoRA, cache fingerprint, OCR cache
import paqc_spike as S                                 # FROZEN scoring/mask/decode path (read-only)
import c1_selector as C1
import kg1_screen as K
import mmlb_scoring

ALR_DIR = A.ALR_DIR
DATA_OUT = f"{ALR_DIR}/alr_train_data.json"
COLQ_SCORES = f"{ALR_DIR}/alr_colqwen_scores.json"
EVAL_OUT = f"{ALR_DIR}/stage_a_eval.json"
VERDICT_OUT = f"{ALR_DIR}/stage_a_verdict.json"
LDU_RAW = f"{ALR_DIR}/ldu_screen_raw.jsonl"            # longdocurl DEV screen: RAW decodes + scores (Sol's ask)
LDU_META = f"{ALR_DIR}/ldu_screen_meta.json"
LDU_VERDICT_OUT = f"{ALR_DIR}/ldu_verdict.json"
CKPT_ROOT = f"{ALR_DIR}/ckpt"
STAGE_SUBDIR = "_alr_mpdocvqa"                         # staged under K.IMAGE_ROOT/_alr_mpdocvqa/<doc>/<sig>/pK.jpg
OCR_CACHE = f"{A.CACHE_DIR}/mpdocvqa_val_pages.jsonl"  # phase-1 tesseract text per val page (927 docs)
CACHED_RESULTS = S.CACHED_RESULTS                      # research/paq_results.jsonl (frozen per-query baselines)
COLQWEN_ID = "vidore/colqwen2-v1.0"

# ── frozen mini-screen hyperparameters (protocol §Hyperparameters) ──
ALLOWED_LRS = (1e-4, 3e-4)                             # FROZEN LR sweep: ≤2 values, declared in advance
SEED = 0                                               # ONE seed for the kill-screen
EPOCHS = 2
ACCUM = 8                                              # grad-accumulation examples per optimizer step
CKPT_EVERY = 5                                          # checkpoint frequency (units) — fresh-process relaunch safe
TRAIN_TARGET_TOKENS = 14336                            # render budget for training docs. MP-DocVQA/DUDE docs are
                                                       # short (2-20p); 32K was overkill AND memory-heavy. 14K keeps
                                                       # full-page fidelity for these docs; OOM valve --target-tokens.
LOC_WEIGHT_DEFAULT = 0.0                                # λ_loc OFF for the mini (codex: answer-only is the PRIMARY
                                                       # signal; L_loc over-regularizes AND its eager full-attention
                                                       # capture over the train context was the 94 GiB OOM). >0 only
                                                       # for FULL training with a memory-efficient L_loc reimpl.
W_ANS = 2.0                                            # L_gen answer-token upweight ("answer upweighted")
LAM_STRUCT = 0.2                                       # protocol v2 annealed targets
LAM_CONS = 0.1
LOC_START, LOC_MAX = 0.1, 0.3                          # λ_loc anneal (protocol: start ≈0.1, ramp to ≤0.4)
LOC_LAYERS = (21,)                                     # attention-KL capture layers (L21 = known retrieval layer;
                                                       # auxiliary ONLY — the L21.H18 lesson: never a pass signal)
VIS_LO, VIS_HI = 0.03, 0.08                            # realized-visibility sampling band
STRATA_W = {"gold_complete": 0.25, "gold_fragmented": 0.35, "paq_noisy": 0.30, "hard_negative": 0.10}
MH_SHARE = 0.05                                        # multi-hop share carved proportionally (F4)
FRAG_LO, FRAG_HI = 0.40, 0.70                          # gold-fragmented: fraction of gold blocks kept
MIN_PAGES_TRAIN, MAX_PAGES = 4, 20                     # unit size for TRAINING examples; eval keeps 2..20.
                                                       # MIN_PAGES_TRAIN=4 = the PROPER long-doc regime, now
                                                       # reachable: the FETCHED DUDE + MP-DocVQA-train pool
                                                       # (scripts/paqc_alr_fetch.py --full, then a
                                                       # --provenance rerun) adds thousands of clean >=4-page
                                                       # docs (DUDE train+val: 1,666 such docs pre-provenance;
                                                       # MP-DocVQA train: 2,453). With only the val pool the
                                                       # old mini behavior needs --min-pages-train 2.
MAX_WINDOW_PAGES = 16                                  # HARD page-count cap per render window. DUDE docs run to
                                                       # 100+ pages; rendering ALL pages blows the total-token
                                                       # budget (a single prefill KV → ~90 GiB OOM). A gold-
                                                       # centered window of ≤16 pages + the per-page pixel cap in
                                                       # build_alr_inputs bounds total context to ≈0.8*
                                                       # target_tokens (~11-13K @ 14336) — the same hard-cap
                                                       # discipline the ≤52K confirm-pin docs used in identity.
MAX_Q_PER_UNIT = 6
MAX_VARIANTS = 3                                        # ≤3 curriculum mask variants per (train unit, query)
EVAL_R = 0.05                                          # frozen PAQ V0 budget at eval (matches the shipped screen)
EVAL_MAX_NEW = 96
NOT_ANSWERABLE = "not answerable"

# ── Stage-A gate constants (protocol §STAGE-A GATE, frozen) ──
GATE_CONVERSION = 0.03
GATE_COLLATERAL = -0.01
GATE_TRANSFER_FRAC = 0.5
GATE_FAIRNESS_DIFF = 0.01
GATE_MMLD_POINT = -0.005
GATE_MMLD_LB95 = -0.01

MPDOCVQA_GLOB = A.MPDOCVQA_VAL_GLOB
IMG_COLS = [f"image_{i}" for i in range(1, 21)]


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 1. PURE — deterministic seeds, split rule, strata, traces (CPU-selftested)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _sha_int(tag: str) -> int:
    return int(hashlib.sha1(tag.encode()).hexdigest(), 16) % (2 ** 31)


def is_val_doc(doc_id: str) -> bool:
    """The manifest's deterministic doc-grouped split rule (provenance_manifest.suggested_split.rule)."""
    return int(hashlib.sha1(("alrsplit:" + doc_id).encode()).hexdigest(), 16) % 100 < 15


def clean_doc_pool(manifest: Dict) -> Tuple[List[str], List[str]]:
    """FULLY-CLEAN pool = kept (provenance-clean) MINUS the PAQ-B ext-dev-pin overlap; split by the manifest
    rule. Returns (train_docs, val_docs), both sorted."""
    clean = [r["doc_id"] for r in manifest["report"]
             if not r["dropped"] and not r["in_paqb_ext_dev_pin"]]
    tr = sorted(d for d in clean if not is_val_doc(d))
    va = sorted(d for d in clean if is_val_doc(d))
    return tr, va


def sample_stratum(rng: random.Random) -> str:
    """25/35/30/10 renormalized by (1-MH_SHARE); multi-hop examples are built separately (F4)."""
    x = rng.random()
    acc = 0.0
    for k, w in STRATA_W.items():
        acc += w
        if x < acc:
            return k
    return "hard_negative"


def sample_visibility(rng: random.Random) -> float:
    return VIS_LO + rng.random() * (VIS_HI - VIS_LO)


def render_trace(page_no_1based: Optional[int], quote: Optional[str], answer: str,
                 second: Optional[Tuple[Optional[int], Optional[str]]] = None,
                 missing_page_1based: Optional[int] = None) -> str:
    """Compact template ALR trace (F1). Continues the 'Answer:' scaffold. Segments are re-tokenized
    separately at train time, so this function defines the STRUCT vs ANSWER boundary: everything up to and
    including 'answer:' is STRUCT; the answer value is ANSWER."""
    lines = []
    if page_no_1based is not None:
        q = f' "{quote}"' if quote else ""
        lines.append(f"evidence: <page_id>{page_no_1based}</page_id>{q}")
    if second is not None:
        p2, q2 = second
        qq = f' "{q2}"' if q2 else ""
        lines.append(f"evidence: <page_id>{p2}</page_id>{qq}")
    if missing_page_1based is not None:
        lines.append(f"evidence: <page_id>{missing_page_1based}</page_id> not visible")
    struct = " " + "\n".join(lines) + "\nanswer:"
    return struct + " " + answer


def trace_struct_answer(page_no_1based, quote, answer, second=None, missing_page_1based=None) -> Tuple[str, str]:
    """(struct_text, answer_text) with struct ending at 'answer:' — the L_struct / L_gen-upweight boundary."""
    full = render_trace(page_no_1based, quote, answer, second, missing_page_1based)
    i = full.rfind("answer:")
    return full[: i + len("answer:")], full[i + len("answer:"):]


def parse_final_answer(text: str) -> str:
    """Extract the answer value from a decode: text after the LAST 'answer:' (trace format), else the whole
    text (plain-answer decodes from the frozen scaffold pass through unchanged)."""
    low = text.lower()
    i = low.rfind("answer:")
    return text[i + len("answer:"):].strip() if i >= 0 else text.strip()


def find_quote(answer: str, page_text: str, max_words: int = 12) -> Optional[str]:
    """Locate the answer in the gold page's OCR; return a short window around it (normalized words)."""
    na, nt = A._norm_text(answer), A._norm_text(page_text)
    if not na or not nt or na not in nt:
        return None
    toks = nt.split()
    a_toks = na.split()
    for i in range(len(toks) - len(a_toks) + 1):
        if toks[i:i + len(a_toks)] == a_toks:
            lo = max(0, i - (max_words - len(a_toks)) // 2)
            return " ".join(toks[lo: lo + max_words])
    return na  # substring hit across token boundary — fall back to the normalized answer itself


def hard_page_rank(question: str, answers: List[str], gold_idx: int, page_texts: List[str], k: int = 3) -> List[int]:
    """Top-k NON-gold pages by word-overlap similarity to the question+answer (the 'similar wrong
    rows/years/pages' pool for the hard-negative stratum). Pure."""
    q = set(A._norm_text(question + " " + " ".join(answers)).split())
    scored = []
    for i, t in enumerate(page_texts):
        if i == gold_idx:
            continue
        w = set(A._norm_text(t or "").split())
        scored.append((len(q & w) / (len(q) + 1e-9), -i, i))
    scored.sort(reverse=True)
    return [i for _, _, i in scored[:k]]


def is_table_layout(question: str, answers: List[str]) -> bool:
    """Heuristic table/layout stratum classifier (gate 3 breadth). FLAG: heuristic — numeric answers or
    table/layout vocabulary in the question."""
    if any(re.fullmatch(r"[\d,.%$ /:-]+", a.strip()) for a in answers if a.strip()):
        return True
    kw = ("table", "row", "column", "total", "year", "chart", "form", "box", "percentage", "percent",
          "value", "amount", "date", "number", "figure", "cell", "top", "bottom", "left", "right", "title")
    ql = question.lower()
    return any(w in ql for w in kw)


def score_mp(pred_text: str, answers: List[str]) -> float:
    """MP-DocVQA scoring: max over acceptable answers of the frozen docqa scorer on the PARSED answer."""
    p = parse_final_answer(pred_text)
    return max((mmlb_scoring.score_docqa("Answer: " + p, a, None) for a in answers if a), default=0.0)


def score_multihop(pred_text: str, answers1: List[str], answers2: List[str]) -> float:
    """Composed two-part examples: both sub-answers must appear (normalized substring)."""
    p = A._norm_text(parse_final_answer(pred_text))
    hit1 = any(A._norm_text(a) and A._norm_text(a) in p for a in answers1)
    hit2 = any(A._norm_text(a) and A._norm_text(a) in p for a in answers2)
    return float(hit1 and hit2)


def ldu_containment(answer, answer_format, pred: str) -> float:
    """Normalized-containment credit: 1.0 iff the normalized gold string occurs verbatim inside the normalized
    prediction (mmlb normalize_answer: lowercase, no punctuation/articles, collapsed whitespace). List format →
    mean over elements. PURE / CPU-selftested."""
    fmt = answer_format or "String"
    if fmt == "List":
        try:
            gt_list = json.loads(answer)
        except (ValueError, TypeError):
            gt_list = [answer]
        if not gt_list:
            return 0.0
        return sum(ldu_containment(str(g), "String", pred) for g in gt_list) / len(gt_list)
    g = mmlb_scoring.normalize_answer(str(answer))
    p = mmlb_scoring.normalize_answer(pred)
    return float(bool(g) and g in p)


def score_ldu(item: Dict, raw_text: str, parse_trace: bool) -> Tuple[float, float]:
    """(strict, relaxed) for one longdocurl decode. STRICT = the frozen mmlb docqa scorer under each arm's
    SHIPPED convention (adapter trace decodes go through parse_final_answer first — exactly the mmld cell;
    frozen plain-answer decodes pass through raw — exactly the topup dec()). RELAXED (Sol: separate
    format-vs-content) = strict FLOORED by normalized-containment on a trace-AND-'Answer:'-tolerant parse of
    the same text; numeric formats are already extraction-based in the strict scorer, so relaxed − strict
    isolates pure FORMAT loss (verbosity / scaffold echo), never content. relaxed ≥ strict ALWAYS."""
    strict = float(mmlb_scoring.score_item(
        "docqa", parse_final_answer(raw_text) if parse_trace else raw_text, item))
    pred = parse_final_answer(raw_text)                              # trace-tolerant (no-op on plain answers)
    pp = mmlb_scoring.parse_output(pred)                             # 'Answer:'-prefix-tolerant
    pred = pp if pp is not None else pred
    relaxed = max(strict, ldu_containment(item["answer"], item.get("answer_format"), pred))
    return strict, relaxed


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 2. PURE — curriculum mask construction over the frozen block partition (CPU-selftested)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def build_mask(ctx_end: int, runs: List[Tuple[int, int]], blocks: List[Dict], gold_pages: List[int],
               spec: Dict, tok_scores: Optional[List[float]] = None, hard_pages: Optional[List[int]] = None,
               curriculum_t: float = 0.0) -> Tuple[List[bool], Dict]:
    """One curriculum mask → (allowed_ctx bool[ctx_end], info). PURE given the block partition.

    spec: {"stratum", "v" (target visibility), "gseed" (gold-subset RNG), "dseed" (distractor RNG)}.
    Realized visibility = selected visual tokens / total visual tokens (spike budget semantics); the
    always-keep scaffold (page anchors included) is free, exactly as in the frozen selection path.
    Evidence-equivalence (L_cons): same (stratum, v, gseed), different dseed ⇒ identical visible-GOLD set.
    """
    stratum = spec["stratum"]
    g_rng = random.Random(spec["gseed"])
    d_rng = random.Random(spec["dseed"])
    total = sum(b["ntok"] for b in blocks)
    gold_set = set(gold_pages)
    gold_blocks = [i for i, b in enumerate(blocks) if b["page"] in gold_set]
    other_blocks = [i for i, b in enumerate(blocks) if b["page"] not in gold_set]
    info = {"stratum": stratum, "visible_gold_pages": sorted(gold_set), "gold_inserted": False}

    if stratum == "paq_noisy":
        assert tok_scores is not None, "paq_noisy needs V0 preview token scores"
        sel = set(S.select_blocks(S.block_scores_from_tokens(tok_scores, blocks), blocks, spec["v"]))
        # curriculum: gold inserted EARLY in training (p: 1 → 0 over the first half)
        if g_rng.random() < max(0.0, 1.0 - 2.0 * curriculum_t):
            sel |= set(gold_blocks)
            info["gold_inserted"] = True
        info["visible_gold_pages"] = sorted({blocks[i]["page"] for i in sel} & gold_set)
    else:
        if stratum == "gold_complete":
            keep_gold = list(gold_blocks)
        elif stratum in ("gold_fragmented", "hard_negative"):
            frac = FRAG_LO + g_rng.random() * (FRAG_HI - FRAG_LO)
            n_keep = max(1, int(round(frac * len(gold_blocks))))
            keep_gold = sorted(g_rng.sample(gold_blocks, n_keep)) if gold_blocks else []
        elif stratum == "multi_hop":
            # both hops' gold pages, complete; the ABSENT-hop variant is handled by the caller passing a
            # reduced gold_pages list (info reflects what is actually visible)
            keep_gold = list(gold_blocks)
        else:
            raise KeyError(stratum)
        sel = set(keep_gold)
        # distractors fill to the target visibility; hard-negative draws from the hard-page pool first
        budget = spec["v"] * total
        used = sum(blocks[i]["ntok"] for i in sel)
        pool = list(other_blocks)
        if stratum == "hard_negative" and hard_pages:
            hard = [i for i in pool if blocks[i]["page"] in set(hard_pages)]
            rest = [i for i in pool if blocks[i]["page"] not in set(hard_pages)]
            d_rng.shuffle(hard); d_rng.shuffle(rest)
            pool = hard + rest
        else:
            d_rng.shuffle(pool)
        for i in pool:
            if used >= budget:
                break
            sel.add(i)
            used += blocks[i]["ntok"]
    allowed = S.allowed_from_blocks(ctx_end, runs, blocks, sorted(sel))
    vis_tok = sum(blocks[i]["ntok"] for i in sel)
    info.update({"n_blocks": len(sel), "visual_tokens": vis_tok,
                 "realized_v": vis_tok / max(1, total), "v_target": spec["v"]})
    return allowed, info


def eval_gold_spec(doc: str, sig: str, qid: str) -> Dict:
    """Deterministic GOLD-restricted eval mask (gate 1): the gold-fragmented recipe, seeds from the query id."""
    return {"stratum": "gold_fragmented", "v": VIS_LO + (_sha_int(f"v:{doc}:{sig}:{qid}") % 1000) / 1000.0
            * (VIS_HI - VIS_LO), "gseed": _sha_int(f"g:{doc}:{sig}:{qid}"), "dseed": _sha_int(f"d:{doc}:{sig}:{qid}")}


def page_window(n_pages: int, must_include: Sequence[int], cap: int = MAX_WINDOW_PAGES,
                seed: int = 0) -> List[int]:
    """Deterministic GOLD-centered page window (≤ cap pages) into a doc's full page list. ALWAYS includes every
    must-include (gold) page that fits; fills the rest with the closest neighbors (context around the evidence),
    seeded tie-break for the far tail. Returns SORTED original page indices. No-op (all pages) when n_pages ≤
    cap. This is the HARD page-count cap that bounds a 100+ page DUDE doc's render (the ~90 GiB prefill OOM).
    Pure / CPU-selftested."""
    must = sorted({p for p in must_include if 0 <= p < n_pages})
    if n_pages <= cap:
        return list(range(n_pages))
    sel = list(must[:cap])                                       # guard: gold set alone must never exceed cap
    sel_set = set(sel)
    rng = random.Random(seed)
    ref = must or [n_pages // 2]                                 # no gold (shouldn't happen in train) → center
    cand = [p for p in range(n_pages) if p not in sel_set]
    cand.sort(key=lambda p: (min(abs(p - g) for g in ref), rng.random()))   # nearest-to-gold first; seeded ties
    for p in cand:
        if len(sel) >= cap:
            break
        sel.append(p)
    return sorted(sel)


def remap_pages(pages: Sequence[int], window: Sequence[int]) -> List[int]:
    """Remap ORIGINAL page indices to positions within the (sorted) render window; drop any not in the window.
    runs/blocks are indexed by RENDER order = sorted(window), so mask gold_pages/hard_pages must use these."""
    pos = {p: j for j, p in enumerate(window)}
    return sorted(pos[p] for p in pages if p in pos)


def colqwen_pages_for_budget(page_scores: List[float], page_ntok: List[int], min_tokens: int) -> List[int]:
    """Top ColQwen2 pages until their visual tokens ≥ min_tokens (≥1 page). Page granularity can only give
    ColQwen2 ≥ the PAQ budget — conservative against the PAQ fairness claim (F7)."""
    order = sorted(range(len(page_scores)), key=lambda i: (-page_scores[i], i))
    out, used = [], 0
    for i in order:
        out.append(i)
        used += page_ntok[i]
        if used >= min_tokens:
            break
    return sorted(out)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 3. PURE — objective math (CPU-selftested)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def anneal_loc(t: float, lo: float = LOC_START, hi: float = LOC_MAX) -> float:
    return lo + (hi - lo) * min(1.0, max(0.0, t))


def token_weights(n_struct: int, n_ans: int, n_eos: int = 1, w_ans: float = W_ANS) -> torch.Tensor:
    """Per-teacher-token L_gen weights: struct 1.0, answer-value w_ans, eos 1.0."""
    return torch.cat([torch.ones(n_struct), torch.full((n_ans,), w_ans), torch.ones(n_eos)])


def weighted_ce(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """logits (G,V) fp32, targets (G,), weights (G,) → weighted mean CE."""
    ce = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    w = weights.to(ce.device, ce.dtype)
    return (ce * w).sum() / w.sum()


def span_ce(logits: torch.Tensor, targets: torch.Tensor, span_mask: torch.Tensor) -> Optional[torch.Tensor]:
    """Mean CE over a token span (L_struct). None if the span is empty."""
    m = span_mask.to(logits.device).bool()
    if not bool(m.any()):
        return None
    ce = torch.nn.functional.cross_entropy(logits[m], targets[m], reduction="mean")
    return ce


def loc_kl(attn: torch.Tensor, gold_vis: torch.Tensor, ctx_vis: torch.Tensor,
           eps: float = 1e-8) -> Optional[torch.Tensor]:
    """L_loc: KL(target || attn) — attn (H, R, K≥ctx) answer-row attention; target = uniform over VISIBLE
    gold-evidence-page positions; attn renormalized over VISIBLE context. None when no gold is visible
    (paq-noisy w/o gold, absent-hop) — the term is SKIPPED, never faked."""
    ctx = ctx_vis.shape[0]
    t_mask = (gold_vis & ctx_vis).float()
    if float(t_mask.sum()) == 0.0:
        return None
    a = attn[..., :ctx].float() * ctx_vis.float()
    a = a / (a.sum(-1, keepdim=True) + eps)
    t = (t_mask / t_mask.sum()).to(a.device)
    kl = (t * ((t + eps).log() - (a + eps).log())).sum(-1)          # (H, R)
    return kl.mean()


def sym_kl(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """L_cons: symmetric KL between two answer-token predictive distributions (G,V)."""
    la = torch.nn.functional.log_softmax(logits_a.float(), dim=-1)
    lb = torch.nn.functional.log_softmax(logits_b.float(), dim=-1)
    kl_ab = torch.nn.functional.kl_div(lb, la, log_target=True, reduction="batchmean")
    kl_ba = torch.nn.functional.kl_div(la, lb, log_target=True, reduction="batchmean")
    return 0.5 * (kl_ab + kl_ba)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 4. PURE — Stage-A verdict math (CPU-selftested)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def stage_a_gates(arms_rows: List[Dict], mmld_rows: List[Dict], n_boot: int = 10000) -> Dict:
    """The 6 frozen gates. arms_rows: {cell,doc_name,gold_on,gold_off,v0_on,v0_off,col_on,col_off,full_on,
    full_off,strata:{table,multipage}}; mmld_rows: {cell,doc_name,adapter_on,frozen_cached[,anchored_off]}.
    Instrument = paq.cluster_lb95 (doc-cluster paired bootstrap; lb95 = 2.5th pct — a conservative one-sided
    97.5% bound, per the frozen convention)."""
    import paq as P
    for r in arms_rows:
        r["d_paq"] = r["v0_on"] - r["v0_off"]
        r["d_col"] = r["col_on"] - r["col_off"]
    conv = P.cluster_lb95(arms_rows, "gold_on", "gold_off", n_boot=n_boot)
    coll = P.cluster_lb95(arms_rows, "full_on", "full_off", n_boot=n_boot)
    v0 = P.cluster_lb95(arms_rows, "v0_on", "v0_off", n_boot=n_boot)
    fair = P.cluster_lb95(arms_rows, "d_paq", "d_col", n_boot=n_boot)

    def _delta(rows, ka, kb):
        return (sum(r[ka] - r[kb] for r in rows) / len(rows)) if rows else 0.0

    strata = {}
    for name in ("table", "multipage"):
        sub = [r for r in arms_rows if r.get("strata", {}).get(name)]
        strata[name] = {"n": len(sub), "delta_gold": _delta(sub, "gold_on", "gold_off")}
    mmld = P.cluster_lb95(mmld_rows, "adapter_on", "frozen_cached", n_boot=n_boot) if mmld_rows else None
    anchor_attr = (P.cluster_lb95(mmld_rows, "anchored_off", "frozen_cached", n_boot=n_boot)
                   if mmld_rows and "anchored_off" in mmld_rows[0] else None)

    g1 = conv["delta"] >= GATE_CONVERSION
    g2 = coll["delta"] >= GATE_COLLATERAL
    g3 = all(s["n"] > 0 and s["delta_gold"] > 0 for s in strata.values())
    g4 = conv["delta"] > 0 and v0["delta"] >= GATE_TRANSFER_FRAC * conv["delta"]
    g5 = (fair["delta"] >= GATE_FAIRNESS_DIFF) and (fair["lb95"] > 0)
    g6 = mmld is not None and (mmld["delta"] >= GATE_MMLD_POINT) and (mmld["lb95"] > GATE_MMLD_LB95)
    gates = {"g1_conversion": {"pass": g1, "delta": conv["delta"], "lb95": conv["lb95"], "bar": GATE_CONVERSION},
             "g2_no_collateral": {"pass": g2, "delta": coll["delta"], "bar": GATE_COLLATERAL},
             "g3_breadth": {"pass": g3, "strata": strata},
             "g4_v0_transfer": {"pass": g4, "delta_v0": v0["delta"], "delta_gold": conv["delta"],
                                "frac": (v0["delta"] / conv["delta"]) if conv["delta"] > 0 else None,
                                "bar": GATE_TRANSFER_FRAC},
             "g5_fairness": {"pass": g5, "diff": fair["delta"], "lb95": fair["lb95"],
                             "bar": GATE_FAIRNESS_DIFF, "d_paq": v0["delta"],
                             "d_col": _delta(arms_rows, "col_on", "col_off")},
             "g6_mmld_no_regression": {"pass": g6, "delta": (mmld or {}).get("delta"),
                                       "lb95": (mmld or {}).get("lb95"),
                                       "bars": [GATE_MMLD_POINT, GATE_MMLD_LB95],
                                       "anchor_only_effect": anchor_attr}}
    return {"verdict": "GO" if all(g["pass"] for g in gates.values()) else "NO-GO", "gates": gates,
            "n_arms_rows": len(arms_rows), "n_mmld_rows": len(mmld_rows)}


def ldu_gates(rows: List[Dict], n_boot: int = 10000) -> Dict:
    """PURE verdict math for the longdocurl DEV MANDATE screen. rows: per-query dicts {cell, doc_name, qi,
    adapter_on[, adapter_on_rx], anchored_off[, anchored_off_rx], bare[, bare_rx], rf, full, oracle
    [, paqkv_cached]}; None/absent = not decoded. Instrument = paq.cluster_lb95 (doc-cluster paired bootstrap;
    lb95 = 2.5th pct — one-sided 97.5% bound). BEAT ⇔ mandate delta > 0 AND lb95 > 0.

    MANDATE (adapter_on − rf): ADVERSARIAL coverage — every row with a cached rf counts; a missing adapter
    decode scores 0 (the frozen screen's 'missing method row → method 0' rule). All other contrasts are
    complete-case. mandate_relaxed CAVEAT: cached ColQwen2 raw text does NOT exist, so the relaxed rescore
    applies to the ADAPTER side only — a format-headroom DIAGNOSTIC (upper bound), NEVER a mandate pass."""
    import paq as P

    def _cc(keys):
        return [r for r in rows if all(r.get(k) is not None for k in keys)]

    def _cmp(sub, a, b, **extra):
        return ({**P.cluster_lb95(sub, a, b, n_boot=n_boot), **extra}) if sub else None

    mrows = [{**r, "adapter_on": r["adapter_on"] if r.get("adapter_on") is not None else 0.0,
              "adapter_on_rx": r["adapter_on_rx"] if r.get("adapter_on_rx") is not None else 0.0}
             for r in rows if r.get("rf") is not None]
    n_imputed = sum(1 for r in rows if r.get("rf") is not None and r.get("adapter_on") is None)
    comparisons = {
        "mandate_strict": _cmp(mrows, "adapter_on", "rf",
                               note="THE mandate test: adapter-on V0@5% − cached ColQwen2 retrieval_fresh"),
        "mandate_relaxed": _cmp(mrows, "adapter_on_rx", "rf",
                                note="DIAGNOSTIC ONLY: relaxed applies to the adapter side; cached rf stays "
                                     "strict (no raw text) — format headroom, not a mandate pass"),
        "beyond_anchors_strict": _cmp(_cc(("adapter_on", "anchored_off")), "adapter_on", "anchored_off",
                                      note="adapter value beyond the page anchors (Sol), same render+mask"),
        "beyond_anchors_relaxed": _cmp(_cc(("adapter_on_rx", "anchored_off_rx")), "adapter_on_rx",
                                       "anchored_off_rx", note="fair: relaxed on BOTH sides"),
        "vs_bare_strict": _cmp(_cc(("adapter_on", "bare")), "adapter_on", "bare",
                               note="vs fresh bare-frozen paqkv@5% (no adapter, no anchors; topup render)"),
        "vs_bare_relaxed": _cmp(_cc(("adapter_on_rx", "bare_rx")), "adapter_on_rx", "bare_rx",
                                note="fair: relaxed on BOTH sides"),
        "vs_bare_cached": _cmp(_cc(("adapter_on", "paqkv_cached")), "adapter_on", "paqkv_cached",
                               note="vs the CACHED topup paqkv@5% per-query accuracy (always available)"),
        "anchors_only": _cmp(_cc(("anchored_off", "bare")), "anchored_off", "bare",
                             note="anchor(+render-cap) effect alone: frozen model, anchored vs topup render"),
    }

    def _mean(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return {"n": len(v), "mean": sum(v) / len(v)} if v else None

    means = {k: _mean(k) for k in ("adapter_on", "adapter_on_rx", "anchored_off", "anchored_off_rx",
                                   "bare", "bare_rx", "paqkv_cached", "rf", "full", "oracle")}
    cc = _cc(("bare", "paqkv_cached"))
    crosscheck = None
    if cc:
        d = [r["bare"] - r["paqkv_cached"] for r in cc]
        crosscheck = {"n": len(cc), "mean_fresh": sum(r["bare"] for r in cc) / len(cc),
                      "mean_cached": sum(r["paqkv_cached"] for r in cc) / len(cc),
                      "mean_abs_diff": sum(abs(x) for x in d) / len(cc),
                      "exact_agree_frac": sum(1 for x in d if abs(x) < 1e-9) / len(cc),
                      "note": "fresh bare-frozen decode vs the cached topup paqkv_0.05 (expected ≈0.5315)"}
    m = comparisons["mandate_strict"]
    beat = m is not None and m["delta"] > 0 and m["lb95"] > 0
    return {"verdict": "BEAT" if beat else "NO-BEAT",
            "n_rows": len(rows), "n_docs": len({r["doc_name"] for r in rows}),
            "n_mandate_rows": len(mrows), "n_adapter_imputed_zero": n_imputed,
            "comparisons": comparisons, "means": means, "crosscheck_bare_vs_cached_topup": crosscheck}


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 5. DATA PIPELINE (--build-data; CPU)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _page_ids(v) -> List[str]:
    return [str(p) for p in (ast.literal_eval(v) if isinstance(v, str) else v)]


def _unit_sig(doc_id: str, page_ids: List[str]) -> str:
    return hashlib.sha1(("|".join([str(doc_id)] + list(page_ids))).encode()).hexdigest()[:12]


def _answers(v) -> List[str]:
    try:
        a = ast.literal_eval(v) if isinstance(v, str) else v
        return [str(x) for x in a if str(x).strip()]
    except Exception:
        return [str(v)] if str(v).strip() else []


def load_ocr_caches() -> Dict[str, Dict]:
    """Merged page-OCR caches: the phase-1 val cache + each fetched source's provenance cache (all keyed by
    the '{doc}_p{orig_page_no}' page-id convention, so one dict serves every unit)."""
    ocr = A._load_cache(OCR_CACHE)
    for src in A.FETCHED_SOURCES.values():
        p = f"{A.CACHE_DIR}/{src['ocr_cache']}"
        if os.path.exists(p):
            ocr.update(A._load_cache(p))
    return ocr


def scan_units_fetched(source_by_doc: Dict[str, str], ocr: Dict[str, Dict],
                       min_pages: int = 2, max_pages: int = MAX_PAGES) -> Tuple[Dict[str, Dict], Dict]:
    """Units from the FETCHED corpora (DUDE + MP-DocVQA train; scripts/paqc_alr_fetch.py), provenance-clean
    docs only (source_by_doc = manifest-kept doc -> source). A unit = one deterministic DISJOINT max_pages
    block of a doc (block w = original doc pages [w*max_pages, (w+1)*max_pages) ∩ [0, count_pages)); each
    query lands in the block containing its gold page, so queries share units (ONE prefill per unit at train
    time, as with the val windows). page_ids follow '{doc}_p{orig_page_no}' (== OCR cache keys == corpus
    page_number). DUDE queries whose evidence was inferred-all-pages (NO real gold; 9,527/21,254 answerable
    train rows) get gold OCR-LOCATED via find_quote over the doc's pages — unlocatable ⇒ DROPPED (counted;
    they would otherwise poison the gold-supervised strata)."""
    stats = {"docs_seen": 0, "q_total": 0, "q_gold_official": 0, "q_gold_ocr_located": 0,
             "q_dropped_no_gold": 0, "q_dropped_window": 0, "by_source": {}}
    units: Dict[str, Dict] = {}
    for src in A.FETCHED_SOURCES:
        if not A.fetched_available(src):
            continue
        qa = A.load_fetched_qa(src)
        n0 = len(units)
        for doc in sorted(qa):
            if source_by_doc.get(doc) != src:
                continue                                             # provenance-dropped / pin-overlap / val-pool
            rec = qa[doc]
            stats["docs_seen"] += 1
            n_total = rec["count_pages"]
            for q in rec["queries"]:
                stats["q_total"] += 1
                if q["gold_pages"]:
                    gold_abs = q["gold_pages"][0]
                    if not (0 <= gold_abs < n_total):
                        stats["q_dropped_window"] += 1
                        continue
                    stats["q_gold_official"] += 1
                else:                                                # DUDE inferred-all-pages → OCR-locate
                    gold_abs = None
                    for p in range(n_total):
                        t = (ocr.get(f"{doc}_p{p}") or {}).get("text", "")
                        if t and find_quote(q["answers"][0], t) is not None:
                            gold_abs = p
                            break
                    if gold_abs is None:
                        stats["q_dropped_no_gold"] += 1
                        continue
                    stats["q_gold_ocr_located"] += 1
                start = (gold_abs // max_pages) * max_pages
                pids = [f"{doc}_p{n}" for n in range(start, min(start + max_pages, n_total))]
                if len(pids) < min_pages:
                    stats["q_dropped_window"] += 1
                    continue
                sig = _unit_sig(doc, pids)
                key = f"{doc}|{sig}"
                u = units.setdefault(key, {"doc": doc, "sig": sig, "page_ids": pids, "n_pages": len(pids),
                                           "queries": [], "source": src, "page_start": start})
                if len(u["queries"]) < MAX_Q_PER_UNIT and not any(
                        x["question"] == q["question"] for x in u["queries"]):
                    u["queries"].append({"qid": q["qid"], "question": q["question"], "answers": q["answers"],
                                         "gold": gold_abs - start,
                                         "gold_pages_all": [p - start for p in q["gold_pages"]
                                                            if start <= p < start + max_pages],
                                         "evidence_inferred": q["evidence_inferred"]})
        stats["by_source"][src] = {"docs": sum(1 for d, s2 in source_by_doc.items() if s2 == src and d in qa),
                                   "units": len(units) - n0}
    return units, stats


def scan_units(clean_docs: set, min_pages: int = 2, max_pages: int = MAX_PAGES) -> Dict[str, Dict]:
    """(doc,sig) → unit {doc, sig, page_ids, n_pages, queries:[{qid,question,answers,gold(0-based)}]} from the
    val parquet QA columns ONLY (no image bytes — fast CPU scan). Clean docs only; gold-valid rows only."""
    import pyarrow.parquet as pq
    units: Dict[str, Dict] = {}
    shards = sorted(glob.glob(MPDOCVQA_GLOB))
    for si, shard in enumerate(shards):
        t = pq.read_table(shard, columns=["questionId", "doc_id", "page_ids", "answer_page_idx",
                                          "question", "answers"])
        d = t.to_pydict()
        for i in range(len(d["doc_id"])):
            doc = str(d["doc_id"][i])
            if doc not in clean_docs:
                continue
            pids = _page_ids(d["page_ids"][i])
            n = len(pids)
            if not (min_pages <= n <= max_pages):
                continue
            try:
                gold = int(d["answer_page_idx"][i])
            except (TypeError, ValueError):
                continue
            if not (0 <= gold < n):
                continue
            ans = _answers(d["answers"][i])
            if not ans:
                continue
            sig = _unit_sig(doc, pids)
            key = f"{doc}|{sig}"
            u = units.setdefault(key, {"doc": doc, "sig": sig, "page_ids": pids, "n_pages": n, "queries": []})
            if len(u["queries"]) < MAX_Q_PER_UNIT and not any(
                    q["question"] == str(d["question"][i]) for q in u["queries"]):
                u["queries"].append({"qid": str(d["questionId"][i]), "question": str(d["question"][i]),
                                     "answers": ans, "gold": gold})
        print(f"  [scan-units] shard {si + 1}/{len(shards)}: {len(units)} clean units so far", flush=True)
    return units


def build_data(target_examples: int = 2600, seed: int = SEED, stage_images: bool = True,
               min_pages_train: int = MIN_PAGES_TRAIN, out_path: str = DATA_OUT) -> Dict:
    """FULLY-CLEAN training docs → curriculum training-example plan + Stage-A eval plan (+ staged page
    JPEGs). Deterministic given seed. Pool = MP-DocVQA-val (local lmms parquet) + every FETCHED source
    (DUDE, MP-DocVQA train) that has provenance-manifest rows — i.e. after scripts/paqc_alr_fetch.py --full
    AND a scripts/paqc_alr.py --provenance rerun."""
    t0 = time.time()
    manifest = json.load(open(A.OUT_PROV))
    train_docs, val_docs = clean_doc_pool(manifest)
    clean = set(train_docs) | set(val_docs)
    src_of = {r["doc_id"]: r.get("source", "mpdocvqa_val") for r in manifest["report"]
              if not r["dropped"] and not r["in_paqb_ext_dev_pin"]}
    for _src in A.FETCHED_SOURCES:
        if A.fetched_available(_src) and not any(v == _src for v in src_of.values()):
            print(f"  [build-data] WARNING: {_src} is fetched but the provenance manifest has NO {_src} rows "
                  f"— rerun scripts/paqc_alr.py --provenance to admit it into the clean pool.", flush=True)
    ocr = load_ocr_caches()                                          # page_id → {text, phash}, all sources
    units = scan_units({d for d in clean if src_of.get(d) == "mpdocvqa_val"})
    f_units, f_stats = scan_units_fetched(src_of, ocr)
    units.update(f_units)
    print(f"  [build-data] fetched units: {len(f_units)} ({f_stats['by_source']}; gold official="
          f"{f_stats['q_gold_official']} ocr-located={f_stats['q_gold_ocr_located']} dropped: "
          f"no-gold={f_stats['q_dropped_no_gold']} window={f_stats['q_dropped_window']})", flush=True)
    rng = random.Random(seed)

    def page_texts(u):
        return [(ocr.get(p) or {}).get("text", "") for p in u["page_ids"]]

    # ── enrich queries: quote (trace) + hard-page rank + strata labels (progress-logged) ──
    all_units = list(units.values())
    for ui, u in enumerate(all_units):
        pts = page_texts(u)
        for q in u["queries"]:
            q["quote"] = find_quote(q["answers"][0], pts[q["gold"]] or "")
            q["hard_pages"] = hard_page_rank(q["question"], q["answers"], q["gold"], pts)
            q["table"] = is_table_layout(q["question"], q["answers"])
        if (ui + 1) % 500 == 0:
            print(f"  [build-data] enriched {ui + 1}/{len(all_units)} units ({time.time() - t0:.0f}s)", flush=True)

    # ── TRAINING examples: DETERMINISTIC terminating construction (no reject-sampling). Every train
    #    (unit,query) gets ≤ MAX_VARIANTS candidate slots; the page-weighting bias (F3, prefer longer units)
    #    is realized by Efraimidis-Spirakis weighted sampling WITHOUT replacement (key = U^(1/n_pages), take
    #    the top n_reg_target keys). Bounded by the candidate pool ⇒ always terminates. If reachable capacity
    #    < target, LOG and proceed with what's available. ──
    train_doc_set = set(train_docs)
    tr_units = sorted((u for u in all_units
                       if u["doc"] in train_doc_set and u["n_pages"] >= min_pages_train),
                      key=lambda u: (u["doc"], u["sig"]))
    n_mh_target = int(round(target_examples * MH_SHARE))
    n_reg_target = target_examples - n_mh_target
    candidates = []                                                  # (es_key, unit, query, variant_k)
    for u in tr_units:
        w = max(1, u["n_pages"])
        for q in u["queries"]:
            for k in range(MAX_VARIANTS):
                es_key = rng.random() ** (1.0 / w)                   # higher n_pages -> key nearer 1 -> preferred
                candidates.append((es_key, u, q, k))
    candidates.sort(key=lambda c: -c[0])
    if len(candidates) < n_reg_target:
        print(f"  [build-data] WARNING: reachable train capacity {len(candidates)} < target {n_reg_target} "
              f"(units={len(tr_units)}, MAX_VARIANTS={MAX_VARIANTS}); proceeding with all available.", flush=True)
    chosen = candidates[:n_reg_target]
    examples: List[Dict] = []
    for _es, u, q, k in chosen:                                      # stratum drawn per example -> 25/35/30/10
        st = sample_stratum(rng)
        key = f"{u['doc']}|{u['sig']}|{q['qid']}"
        ex = {"doc": u["doc"], "sig": u["sig"], "qid": q["qid"], "stratum": st,
              "v": round(sample_visibility(rng), 4),
              "gseed": _sha_int(f"g:{key}:{k}"), "dseed": _sha_int(f"d:{key}:{k}")}
        if st in ("gold_complete", "gold_fragmented"):
            ex["pair_dseed"] = _sha_int(f"p:{key}:{k}")              # L_cons: exactly-evidence-equivalent partner
        examples.append(ex)
        if len(examples) % 500 == 0:
            print(f"  [build-data] built {len(examples)}/{n_reg_target} regular examples", flush=True)
    print(f"  [build-data] regular examples: {len(examples)} (from {len(candidates)} candidate slots)", flush=True)
    # multi-hop: two same-unit queries with DISTINCT gold pages (F4)
    mh_pool = []
    for u in tr_units:
        for i, qa in enumerate(u["queries"]):
            for qb in u["queries"][i + 1:]:
                if qa["gold"] != qb["gold"]:
                    mh_pool.append((u, qa, qb))
    rng.shuffle(mh_pool)
    n_mh = 0
    for u, qa, qb in mh_pool[:n_mh_target]:
        key = f"{u['doc']}|{u['sig']}|{qa['qid']}+{qb['qid']}"
        examples.append({"doc": u["doc"], "sig": u["sig"], "qid": qa["qid"], "qid2": qb["qid"],
                         "stratum": "multi_hop", "v": round(sample_visibility(rng), 4),
                         "gseed": _sha_int(f"g:{key}"), "dseed": _sha_int(f"d:{key}")})
        n_mh += 1
    print(f"  [build-data] multi-hop examples: {n_mh} (from {len(mh_pool)} distinct-gold pairs)", flush=True)
    rng.shuffle(examples)

    # ── EVAL plan: every clean-VAL unit, ≤4 queries; deterministic gold-restricted specs; strata ──
    ev_units = sorted((u for u in units.values() if u["doc"] in set(val_docs)),
                      key=lambda u: (u["doc"], u["sig"]))
    eval_plan = []
    for u in ev_units:
        qs = u["queries"][:4]
        eval_plan.append({"doc": u["doc"], "sig": u["sig"], "n_pages": u["n_pages"],
                          "source": u.get("source", "mpdocvqa_val"),
                          "queries": [{**q, "gold_spec": eval_gold_spec(u["doc"], u["sig"], q["qid"]),
                                       "multipage": u["n_pages"] >= 6} for q in qs]})
    mh_eval = []
    for u in ev_units:
        for i, qa in enumerate(u["queries"]):
            for qb in u["queries"][i + 1:]:
                if qa["gold"] != qb["gold"]:
                    mh_eval.append({"doc": u["doc"], "sig": u["sig"], "qid": qa["qid"], "qid2": qb["qid"]})
    rng.shuffle(mh_eval)
    mh_eval = mh_eval[:40]

    staged = 0
    if stage_images:
        needed_keys = {f"{u['doc']}|{u['sig']}" for u in tr_units} | {f"{u['doc']}|{u['sig']}" for u in ev_units}
        needed = {k: units[k] for k in needed_keys}
        staged = _stage_images({k: u for k, u in needed.items() if "source" not in u})
        staged += _stage_images_fetched({k: u for k, u in needed.items() if "source" in u})
    vis_hist = collections.Counter(f"{ex['v']:.2f}" for ex in examples)
    out = {"meta": {"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": seed,
                    "protocol": "paqc_ALR_stageA_protocol_2026-07-17.md v2 (§Data/§Training masks/§ALR supervision)",
                    "source": "lmms-lab/MP-DocVQA val parquet + fetched data/paq_alr corpora "
                              "(AHS-uni dude-*/mpdocvqa-*; scripts/paqc_alr_fetch.py)",
                    "fetched_scan": f_stats,
                    "provenance": {"n_manifest_docs": manifest["summary"]["n_train_docs"],
                                   "n_provenance_dropped": manifest["summary"]["n_dropped"],
                                   "n_paqb_pin_overlap_dropped": manifest["summary"]["n_kept_in_paqb_ext_dev_pin"],
                                   "n_clean": len(clean)},
                    "split_rule": manifest["suggested_split"]["rule"],
                    "min_pages_train": min_pages_train, "max_variants": MAX_VARIANTS,
                    "target_examples": target_examples,
                    "strata_weights": {**{k: v * (1 - MH_SHARE) for k, v in STRATA_W.items()},
                                       "multi_hop": MH_SHARE},
                    "visibility_band": [VIS_LO, VIS_HI], "flags": ["F1 template trace", "F3 visibility floor",
                                                                   "F4 composed multi-hop"],
                    "n_staged_pages": staged, "seconds": round(time.time() - t0, 1)},
           "split": {"train_docs": train_docs, "val_docs": val_docs},
           "units": {f"{u['doc']}|{u['sig']}": {k: u[k] for k in ("doc", "sig", "page_ids", "n_pages", "queries",
                                                                  "source", "page_start") if k in u}
                     for u in units.values()},
           "examples": examples, "eval_plan": eval_plan, "mh_eval": mh_eval,
           "counts": {"n_clean_docs": len(clean), "n_train_docs": len(train_docs), "n_val_docs": len(val_docs),
                      "n_units": len(units), "n_train_units": len(tr_units), "n_eval_units": len(ev_units),
                      "units_by_source": dict(collections.Counter(u.get("source", "mpdocvqa_val")
                                                                  for u in units.values())),
                      "train_units_by_source": dict(collections.Counter(u.get("source", "mpdocvqa_val")
                                                                        for u in tr_units)),
                      "n_examples": len(examples),
                      "by_stratum": dict(collections.Counter(e["stratum"] for e in examples)),
                      "n_eval_queries": sum(len(u["queries"]) for u in eval_plan), "n_mh_eval": len(mh_eval),
                      "v_hist": dict(sorted(vis_hist.items()))}}
    os.makedirs(ALR_DIR, exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1)
    c = out["counts"]
    print("=" * 100)
    print(f"ALR DATA: clean={c['n_clean_docs']} docs (train={c['n_train_docs']} val={c['n_val_docs']}) | "
          f"units={c['n_units']} (train>= {MIN_PAGES_TRAIN}p: {c['n_train_units']}, eval: {c['n_eval_units']})")
    print(f"  examples={c['n_examples']} by stratum {c['by_stratum']} | eval queries={c['n_eval_queries']} "
          f"mh_eval={c['n_mh_eval']} | staged_pages={staged}")
    print(f"  [written] {out_path}")
    print("=" * 100)
    return out


def _stage_images(needed_units: Dict[str, Dict]) -> int:
    """Extract the needed units' page JPEGs from the parquet image columns to
    K.IMAGE_ROOT/_alr_mpdocvqa/<doc>/<sig>/pK.jpg (ext-dev convention). Resumable (skips existing)."""
    import pyarrow.parquet as pq
    root = os.path.join(K.IMAGE_ROOT, STAGE_SUBDIR)
    t0 = time.time()
    n_written = 0
    todo = {k for k, u in needed_units.items()
            if not all(os.path.exists(os.path.join(root, u["doc"], u["sig"], f"p{j}.jpg"))
                       for j in range(u["n_pages"]))}
    n_todo0 = len(todo)
    already = len(needed_units) - n_todo0
    print(f"  [stage-images] {len(needed_units)} units needed; {already} already staged, {n_todo0} to write",
          flush=True)
    if not todo:
        return 0
    shards = sorted(glob.glob(MPDOCVQA_GLOB))
    for si, shard in enumerate(shards):
        t = pq.read_table(shard, columns=["doc_id", "page_ids"] + IMG_COLS)
        d = t.to_pydict()
        for i in range(len(d["doc_id"])):
            doc = str(d["doc_id"][i])
            pids = _page_ids(d["page_ids"][i])
            key = f"{doc}|{_unit_sig(doc, pids)}"
            if key not in todo:
                continue
            u = needed_units[key]
            os.makedirs(os.path.join(root, doc, u["sig"]), exist_ok=True)
            for j in range(len(pids)):
                p = os.path.join(root, doc, u["sig"], f"p{j}.jpg")
                if os.path.exists(p):
                    continue
                img = d[IMG_COLS[j]][i] if j < len(IMG_COLS) else None
                if img is None or img.get("bytes") is None:
                    break
                with open(p, "wb") as f:
                    f.write(img["bytes"])
                n_written += 1
            todo.discard(key)
        del t, d
        print(f"  [stage-images] shard {si + 1}/{len(shards)}: {n_todo0 - len(todo)}/{n_todo0} units staged, "
              f"{n_written} pages written ({time.time() - t0:.0f}s)", flush=True)
        if not todo:
            break
    if todo:
        print(f"  [stage-images] WARNING: {len(todo)} needed units not found in any shard (skipped)", flush=True)
    return n_written


def _stage_images_fetched(needed_units: Dict[str, Dict]) -> int:
    """Extract fetched-corpus page JPEGs for the needed units to the SAME staging convention
    (K.IMAGE_ROOT/_alr_mpdocvqa/<doc>/<sig>/pK.jpg, K = window-relative page index — unit_item-compatible).
    Streams the data/paq_alr corpus parquets in row batches; resumable (skips already-complete units)."""
    import pyarrow.parquet as pq
    root = os.path.join(K.IMAGE_ROOT, STAGE_SUBDIR)
    t0 = time.time()
    n_written = 0
    per_src: Dict[str, Dict[str, List[Tuple[str, int, int]]]] = {}   # source → doc → [(sig, start, n_pages)]
    n_todo = 0
    for u in needed_units.values():
        if all(os.path.exists(os.path.join(root, u["doc"], u["sig"], f"p{j}.jpg"))
               for j in range(u["n_pages"])):
            continue
        per_src.setdefault(u["source"], {}).setdefault(u["doc"], []).append(
            (u["sig"], u["page_start"], u["n_pages"]))
        n_todo += 1
    print(f"  [stage-fetched] {len(needed_units)} fetched units needed; {len(needed_units) - n_todo} already "
          f"staged, {n_todo} to write", flush=True)
    if not per_src:
        return 0
    for src, by_doc in per_src.items():
        shards = sorted(glob.glob(A.FETCHED_SOURCES[src]["corpus_glob"]))
        for si, f in enumerate(shards):
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=64, columns=["document_id", "page_number", "image"]):
                d = batch.to_pydict()
                for doc, pno, img in zip(d["document_id"], d["page_number"], d["image"]):
                    wins = by_doc.get(str(doc))
                    if not wins or img is None or img.get("bytes") is None:
                        continue
                    pno = int(pno)
                    for sig, start, n in wins:
                        if start <= pno < start + n:
                            p = os.path.join(root, str(doc), sig, f"p{pno - start}.jpg")
                            if not os.path.exists(p):
                                os.makedirs(os.path.dirname(p), exist_ok=True)
                                with open(p, "wb") as fh:
                                    fh.write(img["bytes"])
                                n_written += 1
            print(f"  [stage-fetched] {src} shard {si + 1}/{len(shards)}: {n_written} pages written "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return n_written


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 6. GPU shared — anchored rendering + teacher-forced training/eval forwards
#    (mask/position math mirrors the VERIFIED paqc_alr._tf_adapter_step / frozen restricted_decode)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def render_alr_context(item: Dict, keep_idx: Sequence[int]) -> Tuple[str, List[str], str, str]:
    """K.render_context docqa branch + the protocol's page anchors `<page_id>N</page_id>` (1-based, in the
    always-visible text scaffold, training AND eval). Additive — the frozen renderer is untouched."""
    cs = item["context_spec"]; tpl = K.TEMPLATES["docqa"]
    keep = sorted(set(keep_idx))
    pages = cs["page_images"]
    parts = []
    for i in keep:
        base = tpl["item"].format(doc_id=os.path.basename(os.path.dirname(pages[i])))
        parts.append(base.replace(": <image>", f" <page_id>{i + 1}</page_id>: <image>", 1))
    ctx = "\n\n".join(parts)
    imgs = [os.path.join(K.IMAGE_ROOT, pages[i]) for i in keep]
    q = "Based on Document {d:.15}, answer the following question. ".format(
        d=item.get("doc_name", item["orig_id"])) + item["question"]
    return tpl["user"].format(context=ctx, question=q), imgs, q, tpl["system"]


def coarse_pil(path: str, page_tokens: int):
    """PHYSICALLY downscale a page image to ≈ page_tokens visual tokens (Qwen3VLProcessor IGNORES per-content
    max_pixels — the PROVEN c1_selector.coarse_image path). Qwen3-VL: tokens ≈ (H/28)·(W/28)/4 (2×2 spatial
    merge), so a square page at longest-side S px → S²/(28²·4) tokens; solve S = √(page_tokens·4)·28 and resize
    the longest side to S (DOWNSCALE only). Portrait pages land BELOW page_tokens (upper bound). CPU-testable."""
    from PIL import Image
    side = max(28, int((max(1, page_tokens) * 4) ** 0.5) * 28)
    im = Image.open(path).convert("RGB") if isinstance(path, str) else path.convert("RGB")
    w, h = im.size
    scale = side / max(w, h)
    if scale < 1.0:
        im = im.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.LANCZOS)
    return im


def _split_interleave_pil(text: str, pil_images: List) -> List[Dict]:
    """Like S._split_interleave but embeds already-resized PIL objects (NOT paths+max_pixels), so the physical
    downscale — not the ignored max_pixels — is what bounds the token count."""
    parts = re.split(r"(<image>)", text)
    content, k = [], 0
    for c in parts:
        if c == "<image>":
            content.append({"type": "image", "image": pil_images[k]}); k += 1
        elif c:
            content.append({"type": "text", "text": c})
    assert k == len(pil_images), f"image count mismatch {k} vs {len(pil_images)}"
    return content


def build_alr_inputs(proc, model, item, keep_pages, target_tokens, headroom: float = 0.8,
                     max_ctx_mult: float = 1.05):
    """Anchored render with a HARD total-token cap enforced by PHYSICAL per-page downscaling (the processor
    ignores max_pixels — the ~4K-tokens/page / 36K-ctx / 90 GiB-OOM bug). Per-page budget ≈
    headroom*target/len(keep_pages); an adaptive loop shrinks the resolution further if the realized ctx_end
    still exceeds max_ctx_mult*target (pathological aspect ratios) — guaranteeing ctx_end ≤ ~1.05*target."""
    txt, img_paths, q, sysp = render_alr_context(item, keep_pages)
    n_img = max(1, len(img_paths))
    img_tok = model.config.image_token_id
    page_tokens = max(64, int(headroom * target_tokens) // n_img)
    inputs = None
    for _attempt in range(4):
        pils = [coarse_pil(p, page_tokens) for p in img_paths]
        content = _split_interleave_pil(txt, pils)
        messages = [{"role": "user", "content": content},
                    {"role": "assistant", "content": [{"type": "text", "text": sysp}]}]
        inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                          continue_final_message=True, return_dict=True,
                                          return_tensors="pt").to(model.device)
        ids = inputs["input_ids"][0].tolist()
        runs = C1.image_token_runs(ids, img_tok)
        ctx_end = runs[-1][1] if runs else len(ids)
        if ctx_end <= int(max_ctx_mult * target_tokens) or page_tokens <= 64:
            break
        page_tokens = max(64, int(page_tokens * (max_ctx_mult * target_tokens) / ctx_end * 0.95))  # shrink + retry
    return inputs, sysp


def unit_item(u: Dict, question: str, answer: Optional[str]) -> Dict:
    """A kg1-schema docqa item for a staged ALR unit."""
    return {"task": "docqa", "orig_id": u["doc"], "doc_name": u["doc"], "question": question,
            "answer": answer, "answer_format": None,
            "gold": {"gold_page_indices": []},
            "context_spec": {"n_pages": u["n_pages"],
                             "page_images": [f"{STAGE_SUBDIR}/{u['doc']}/{u['sig']}/p{j}.jpg"
                                             for j in range(u["n_pages"])]}}


def tf_positions(inputs, full_pos, ctx_end: int, G: int):
    """Teacher-forced suffix++teacher positions/mask scaffolding — VERBATIM the verified
    paqc_alr._tf_adapter_step math (identity check 05 proved cache-invariance of this exact path)."""
    dev = inputs["input_ids"].device
    suffix_ids = inputs["input_ids"][:, ctx_end:]
    Ssz = suffix_ids.shape[1]
    lastpos = int(full_pos[0, 0, inputs["input_ids"].shape[1] - 1])
    gen_pos = torch.tensor([[lastpos + 1 + i for i in range(G)]], device=dev).view(1, 1, G).expand(3, 1, G)
    tf_pos = torch.cat([full_pos[:, :, ctx_end:], gen_pos], dim=-1).contiguous()
    return suffix_ids, Ssz, tf_pos


def tf_mask(allowed_ctx: List[bool], ctx_end: int, N: int, dtype, dev):
    allowed_t = torch.tensor(allowed_ctx, dtype=torch.bool, device=dev)
    ctxblk = allowed_t.view(1, 1, 1, ctx_end).expand(1, 1, N, ctx_end)
    causal = torch.tril(torch.ones(N, N, dtype=torch.bool, device=dev)).view(1, 1, N, N)
    return S._add_mask(torch.cat([ctxblk, causal], dim=-1), dtype, dev)


def detach_doc_cache(past):
    """Sever the retained doc KV cache from any autograd graph (in-place reassign to DETACHED tensors).

    THE SHARED-CACHE GRAPH BUG: a GRAD teacher-forced forward makes `layer.keys = cat(doc_kv, suffix_kv)` where
    suffix_kv requires grad (LoRA-adapted q feeds k/v inputs) → the cat carries a grad_fn. `past.crop(ctx_end)`
    then leaves `layer.keys` a *view into that forward's graph*. The single `past` is REUSED across a unit's
    examples, so example 2's forward cats onto example 1's grad-view → the two loss graphs become linked;
    example 2's `.backward()` then walks into example 1's ALREADY-FREED graph → "backward a second time /
    saved tensors freed". Detaching after every crop makes the doc KV a constant leaf (no grad_fn) → each
    example's forward+backward graph is INDEPENDENT. `.detach()` shares storage (no clone) so memory stays flat
    while keeping the cat storage alive via the cache's own reference (never double-freed)."""
    if hasattr(past, "layers"):
        for l in past.layers:
            if getattr(l, "keys", None) is not None:
                l.keys = l.keys.detach()
            if getattr(l, "values", None) is not None:
                l.values = l.values.detach()
    else:
        if getattr(past, "key_cache", None) is not None:
            past.key_cache = [k.detach() if k is not None else k for k in past.key_cache]
            past.value_cache = [v.detach() if v is not None else v for v in past.value_cache]


def tf_teacher_logits(model, inputs, past, full_pos, ctx_end, allowed_ctx, teacher_ids,
                      capture_attn_layers: Optional[Sequence[int]] = None, grad: bool = True):
    """One teacher-forced forward over the retained doc cache under the restricted 4D mask.
    Returns (logits (G,V) fp32 at the teacher positions, captured {layer: attn (H, N, kv)} or {}).
    ALWAYS crops the cache back to ctx_end (the pollution-bug discipline)."""
    dev = model.device; dtype = model.dtype
    G = len(teacher_ids)
    suffix_ids, Ssz, tf_pos = tf_positions(inputs, full_pos, ctx_end, G)
    tf_ids = torch.cat([suffix_ids, torch.tensor([teacher_ids], device=dev)], dim=1)
    N = Ssz + G
    mask = tf_mask(allowed_ctx, ctx_end, N, dtype, dev)
    cap: Dict[int, torch.Tensor] = {}
    handles = []
    if capture_attn_layers:
        mods = S._find_decoder_attn_local(model)
        model.set_attn_implementation("eager")

        def mk(li):
            def hook(module, inp, out):
                for o in (out if isinstance(out, (tuple, list)) else (out,)):
                    if torch.is_tensor(o) and o.dim() == 4:
                        cap[li] = o[0]                                # (H, N, kv) — graph KEPT (loss term)
                        return
            return hook
        handles = [m.register_forward_hook(mk(li)) for li, (_, m) in enumerate(mods)
                   if li in set(capture_attn_layers)]
    try:
        ctxmgr = torch.enable_grad() if grad else torch.no_grad()
        with ctxmgr:
            out = model(input_ids=tf_ids, position_ids=tf_pos, attention_mask=mask,
                        past_key_values=past, use_cache=True)
            logits = out.logits[0, Ssz - 1: Ssz + G - 1].float()      # fp32 copy → own storage, detached from out
            del out                                                   # drop the CausalLMOutput (full logits + past ref)
    finally:
        for h in handles:
            h.remove()
        if capture_attn_layers:
            model.set_attn_implementation("sdpa")
        past.crop(ctx_end)
        detach_doc_cache(past)               # sever the grad-view so the NEXT example's graph is independent
    return logits, cap, Ssz


def gold_visible_vector(ctx_end: int, runs, gold_pages: List[int], allowed_ctx: List[bool], dev) -> Tuple:
    """(gold_vis bool(ctx), ctx_vis bool(ctx)) tensors for L_loc: gold pages' image-token positions; visible
    context per the mask."""
    gv = torch.zeros(ctx_end, dtype=torch.bool)
    for p in gold_pages:
        s, e = runs[p]
        gv[s:min(e, ctx_end)] = True
    cv = torch.tensor(allowed_ctx, dtype=torch.bool)
    return gv.to(dev), cv.to(dev)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 7. TRAINING HARNESS (--train; GPU, ORCHESTRATOR-run)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def load_model_qlora4():
    """QLoRA 4-bit NF4 base, bf16 compute (protocol §Hyperparameters). SDPA; vision tower untouched."""
    S._ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
    proc = AutoProcessor.from_pretrained(K.MODEL_ID, use_fast=True)
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        K.MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa",
        quantization_config=bnb).eval()
    return model, proc


def _teacher_ids(proc, variant: str, q: Dict, mh: Optional[Dict] = None,
                 visible_gold_orig: Optional[set] = None):
    """(teacher_ids, weights, struct_mask). Trace targets per F1/F4; ansonly = answer tokens only (F8).
    Trace `<page_id>N</page_id>` anchors use ORIGINAL 1-based page numbers (matching render_alr_context's
    anchors, which are original-page-based even under windowing). `visible_gold_orig` = set of ORIGINAL page
    indices whose gold is actually visible under the realized mask (drives the multi-hop absent-hop target)."""
    tok = proc.tokenizer
    eos = tok.eos_token_id
    answer = q["answers"][0]
    if variant == "ansonly":
        ids_a = tok.encode(" " + answer, add_special_tokens=False)
        ids = ids_a + [eos]
        return ids, torch.ones(len(ids)), torch.zeros(len(ids), dtype=torch.bool)
    if mh is not None:
        vis = set(visible_gold_orig or ())
        g1, g2 = q["gold"], mh["gold"]
        both = g1 in vis and g2 in vis
        if both:
            struct, ans = trace_struct_answer(g1 + 1, q.get("quote"), f"(1) {answer} (2) {mh['answers'][0]}",
                                              second=(g2 + 1, mh.get("quote")))
        else:
            missing = g2 if g2 not in vis else g1
            struct, ans = trace_struct_answer((g1 if g1 in vis else g2) + 1, None, NOT_ANSWERABLE,
                                              missing_page_1based=missing + 1)
    else:
        struct, ans = trace_struct_answer(q["gold"] + 1, q.get("quote"), answer)
    ids_s = tok.encode(struct, add_special_tokens=False)
    ids_a = tok.encode(ans, add_special_tokens=False)
    ids = ids_s + ids_a + [eos]
    w = token_weights(len(ids_s), len(ids_a))
    sm = torch.cat([torch.ones(len(ids_s), dtype=torch.bool), torch.zeros(len(ids_a) + 1, dtype=torch.bool)])
    return ids, w, sm


def _ckpt_path(variant: str, lr: float) -> str:
    return os.path.join(CKPT_ROOT, f"{variant}_lr{lr:g}")


def _save_ckpt(path: str, lora, opt, state: Dict):
    os.makedirs(path, exist_ok=True)
    torch.save({"A": {k: v.detach().cpu() for k, v in lora.A.items()},
                "B": {k: v.detach().cpu() for k, v in lora.B.items()},
                "opt": opt.state_dict(), "state": state,
                "py_rng": random.getstate(), "torch_rng": torch.get_rng_state()},
               os.path.join(path, "ckpt.pt"))
    json.dump(state, open(os.path.join(path, "state.json"), "w"), indent=1)


def _load_ckpt(path: str, lora, opt) -> Optional[Dict]:
    f = os.path.join(path, "ckpt.pt")
    if not os.path.exists(f):
        return None
    ck = torch.load(f, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for k in lora.A:
            lora.A[k].copy_(ck["A"][k]); lora.B[k].copy_(ck["B"][k])
    if opt is not None and ck.get("opt"):
        opt.load_state_dict(ck["opt"])
    random.setstate(ck["py_rng"]); torch.set_rng_state(ck["torch_rng"])
    return ck["state"]


def train(variant: str, lr: float, epochs: int = EPOCHS, resume: bool = True,
          target_tokens: int = TRAIN_TARGET_TOKENS, accum: int = ACCUM,
          limit_docs: Optional[int] = None, max_examples: Optional[int] = None,
          loc_layers: Sequence[int] = LOC_LAYERS, loc_weight: float = LOC_WEIGHT_DEFAULT,
          max_units: Optional[int] = None):
    """Doc-major mini training: ONE frozen no-grad prefill per doc-unit reused across its masked variants;
    suffix-only teacher-forced steps; cache cropped after every forward. Checkpointed at doc granularity.

    L_gen (answer, upweighted) + L_struct + L_cons on SDPA. L_loc is OFF by default (loc_weight=0): its eager
    full-attention capture over the train context retains a per-layer (H,N,kv) score tensor in the backward
    graph across all decoder layers (LoRA-q feeds every layer's attention) — the 94 GiB OOM. Enable it (>0)
    only for FULL training after a memory-efficient reimplementation (no eager full-attention capture)."""
    assert variant in ("alr", "ansonly"), variant
    assert any(abs(lr - a) < 1e-12 for a in ALLOWED_LRS), f"lr {lr} not in the FROZEN sweep {ALLOWED_LRS}"
    if not os.path.exists(".haste_gpu.lock"):
        print("[note] .haste_gpu.lock absent — orchestrator owns GPU locking; this script never touches it.")
    data = json.load(open(DATA_OUT))
    units = data["units"]
    examples = data["examples"]
    if max_examples:
        examples = examples[:max_examples]
    by_unit: Dict[str, List[Dict]] = collections.defaultdict(list)
    for ex in examples:
        by_unit[f"{ex['doc']}|{ex['sig']}"].append(ex)
    unit_keys = sorted(by_unit)
    if limit_docs:
        unit_keys = unit_keys[:limit_docs]
    total_examples = sum(len(by_unit[k]) for k in unit_keys) * epochs

    model, proc = load_model_qlora4()
    img_tok = model.config.image_token_id
    lora = A.SuffixLoRA(model).attach()
    opt = torch.optim.AdamW(lora.parameters(), lr=lr)
    ckpt_dir = _ckpt_path(variant, lr)
    state = (_load_ckpt(ckpt_dir, lora, opt) if resume else None) or \
        {"variant": variant, "lr": lr, "epoch": 0, "unit_ptr": 0, "global_ex": 0,
         "losses": [], "vis_hist": {}, "n_loc_skipped": 0, "seed": SEED}
    print(f"[train] variant={variant} lr={lr:g} units={len(unit_keys)} examples/epoch="
          f"{total_examples // max(1, epochs)} resume@epoch={state['epoch']} unit_ptr={state['unit_ptr']}",
          flush=True)

    units_this_seg = 0                                              # units processed THIS process invocation
    for epoch in range(state["epoch"], epochs):
        order = list(unit_keys)
        random.Random(1000 + epoch).shuffle(order)
        for ui in range(state["unit_ptr"], len(order)):
            key = order[ui]
            u = units[key]
            exs = list(by_unit[key])
            random.Random(_sha_int(f"exorder:{key}:{epoch}")).shuffle(exs)
            t_doc = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            # ── HARD page-count cap: a gold-centered window covering EVERY example's gold page(s) for this
            #    unit (≤ MAX_WINDOW_PAGES). Bounds a 100+ page DUDE doc's render (the ~90 GiB prefill OOM). ──
            unit_gold = set()
            for e in exs:
                unit_gold.add(next(qq for qq in u["queries"] if qq["qid"] == e["qid"])["gold"])
                if e.get("qid2"):
                    unit_gold.add(next(qq for qq in u["queries"] if qq["qid"] == e["qid2"])["gold"])
            window = page_window(u["n_pages"], unit_gold, MAX_WINDOW_PAGES, seed=_sha_int(f"win:{key}"))
            # ── ONE prefill per unit (frozen no-grad forward; adapter structurally inactive on prefill) ──
            q0 = u["queries"][0]
            item0 = unit_item(u, q0["question"], q0["answers"][0])
            inputs0 = past = None
            try:
                inputs0, _ = build_alr_inputs(proc, model, item0, window, target_tokens)
                ids0 = inputs0["input_ids"][0].tolist()
                runs = C1.image_token_runs(ids0, img_tok)
                ctx_end = runs[-1][1]
                blocks = S.stripe_blocks(runs, S.BLOCK)
                fp0 = S.full_positions(model, inputs0, img_tok)
                lora.enabled = False
                past = S.prefill_context(model, inputs0, fp0, ctx_end)
                detach_doc_cache(past)                               # belt: doc KV is a CONSTANT leaf for all examples
            except Exception as e:                                   # noqa: BLE001 — one bad/oversize doc must
                del inputs0, item0, past                             # not kill a long unattended run
                torch.cuda.empty_cache()
                print(f"  [train] SKIP oversize doc {key} pages={u['n_pages']} window={len(window)} "
                      f"({'OOM' if A._is_oom(e) else 'ERR'}: {str(e)[:80]})", flush=True)
                state.update({"epoch": epoch, "unit_ptr": ui + 1}); units_this_seg += 1
                if max_units and units_this_seg >= max_units:
                    _save_ckpt(ckpt_dir, lora, opt, state); return
                continue
            del inputs0, item0                                       # LEAK FIX: free the doc pixel_values + ids
            torch.cuda.empty_cache()                                 # right after prefill (KV is in `past` now)
            n_step = 0
            for ex in exs:
                curriculum_t = state["global_ex"] / max(1, total_examples)
                q = next(qq for qq in u["queries"] if qq["qid"] == ex["qid"])
                mh = (next(qq for qq in u["queries"] if qq["qid"] == ex["qid2"])
                      if ex.get("qid2") else None)
                if mh is not None:
                    question = f"Answer both parts. (1) {q['question']} (2) {mh['question']}"
                    gold_orig = [q["gold"], mh["gold"]]
                    if random.Random(ex["gseed"] + int(curriculum_t * 1e6)).random() < 0.5 * curriculum_t:
                        gold_orig = [q["gold"]]                       # second hop ABSENT (F4 anneal 1.0→0.5)
                else:
                    question = q["question"]
                    gold_orig = [q["gold"]]
                gold_win = remap_pages(gold_orig, window)             # ORIGINAL page idx → render-order (mask) idx
                hard_win = remap_pages(q.get("hard_pages", []), window)
                item = unit_item(u, question, q["answers"][0])
                inputs, _ = build_alr_inputs(proc, model, item, window, target_tokens)
                if inputs["input_ids"][0].tolist()[:ctx_end] != ids0[:ctx_end]:
                    print(f"  [train] {key} q{ex['qid']}: ctx prefix NOT query-stable — SKIP", flush=True)
                    del inputs; continue
                fp = S.full_positions(model, inputs, img_tok)
                # LEAK FIX: the suffix-only teacher-forced forward reads ONLY inputs['input_ids'][ctx_end:] +
                # the retained `past` (doc images already prefilled). The per-example render's doc pixel_values
                # are never used again → drop the big GPU tensor now (leaves input_ids/grid_thw for indexing).
                if "pixel_values" in inputs:
                    del inputs["pixel_values"]
                tok_scores = None
                if ex["stratum"] == "paq_noisy":
                    lora.enabled = False                              # frozen-V0 mask: base attention, no adapter
                    tok_scores = S.preview_tok_scores(model, proc, past, ctx_end, fp, question, scorer="v0")
                allowed, info = build_mask(ctx_end, runs, blocks, gold_win, ex, tok_scores=tok_scores,
                                           hard_pages=hard_win, curriculum_t=curriculum_t)
                state["vis_hist"][f"{info['realized_v']:.2f}"] = \
                    state["vis_hist"].get(f"{info['realized_v']:.2f}", 0) + 1
                visible_gold_orig = {window[j] for j in info["visible_gold_pages"]}   # render idx → ORIGINAL page
                teacher_ids, w, struct_m = _teacher_ids(proc, variant, q, mh=mh,
                                                        visible_gold_orig=visible_gold_orig)
                lam_loc = (anneal_loc(curriculum_t, min(LOC_START, loc_weight), loc_weight)
                           if (variant == "alr" and loc_weight > 0) else 0.0)
                cap_layers = loc_layers if lam_loc > 0 else None      # None => SDPA, no eager capture (mini default)
                lora.enabled = True; lora.ctx_end = ctx_end; lora.train()
                logits, cap, Ssz = tf_teacher_logits(model, inputs, past, fp, ctx_end, allowed, teacher_ids,
                                                     capture_attn_layers=cap_layers, grad=True)
                tgt = torch.tensor(teacher_ids, device=logits.device)
                loss = weighted_ce(logits, tgt, w)
                terms = {"gen": float(loss)}
                if variant == "alr":
                    ls = span_ce(logits, tgt, struct_m)
                    if ls is not None:
                        loss = loss + LAM_STRUCT * ls; terms["struct"] = float(ls)
                    if cap:
                        vis_gold = [p for p in gold_win if p in set(info["visible_gold_pages"])]
                        gv, cv = gold_visible_vector(ctx_end, runs, vis_gold, allowed, logits.device)
                        # attention rows that PREDICT teacher tokens = positions [Ssz-1, Ssz+G-1) (same slice
                        # as the CE logits); restrict to ANSWER rows (~struct_m). Auxiliary term (annealed;
                        # NEVER a pass signal — the L21.H18 lesson).
                        am_cpu = (~struct_m).cpu()
                        Gt = len(teacher_ids)
                        kls = [loc_kl(cap[li][:, Ssz - 1: Ssz + Gt - 1, :][:, am_cpu, :], gv, cv) for li in cap]
                        kls = [x for x in kls if x is not None]
                        if kls:
                            lloc = torch.stack(kls).mean()
                            loss = loss + lam_loc * lloc; terms["loc"] = float(lloc)
                        else:
                            state["n_loc_skipped"] += 1
                    if ex.get("pair_dseed") is not None:
                        allowed_b, info_b = build_mask(ctx_end, runs, blocks, gold_win,
                                                       {**ex, "dseed": ex["pair_dseed"]},
                                                       hard_pages=hard_win, curriculum_t=curriculum_t)
                        assert info_b["visible_gold_pages"] == info["visible_gold_pages"]  # EXACT equivalence
                        logits_b, _, _ = tf_teacher_logits(model, inputs, past, fp, ctx_end, allowed_b,
                                                           teacher_ids, grad=True)
                        am = ~struct_m
                        lc = sym_kl(logits[am], logits_b[am])
                        loss = loss + LAM_CONS * lc; terms["cons"] = float(lc)
                        del logits_b
                (loss / accum).backward()                              # frees THIS example's graph
                n_step += 1
                state["global_ex"] += 1
                state["losses"].append({"e": epoch, "t": round(curriculum_t, 4), **{k: round(v, 4)
                                                                                   for k, v in terms.items()}})
                if n_step % accum == 0:
                    opt.step(); opt.zero_grad(set_to_none=True)
                del logits, loss, cap, inputs, fp                     # drop ALL per-example GPU tensors
                torch.cuda.empty_cache()                              # between examples: no graph retained here
            if n_step % accum:
                opt.step(); opt.zero_grad(set_to_none=True)
            lora.eval(); lora.enabled = False
            del past, fp0                                            # inputs0/item0 already freed after prefill
            torch.cuda.empty_cache()
            state.update({"epoch": epoch, "unit_ptr": ui + 1})
            units_this_seg += 1
            alloc = pk = 0.0
            if torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated() / 2 ** 30       # LIVE after cleanup — must be FLAT across units
                pk = torch.cuda.max_memory_allocated() / 2 ** 30      # per-unit peak (reset at unit start)
            # checkpoint every ≤5 units so a fresh-process relaunch always makes progress (belt-and-suspenders)
            if (ui + 1) % CKPT_EVERY == 0 or ui + 1 == len(order):
                _save_ckpt(ckpt_dir, lora, opt, state)
            recent = state["losses"][-64:] or [{"gen": 0.0}]
            print(f"  [train e{epoch}] unit {ui + 1}/{len(order)} (seg {units_this_seg}) "
                  f"pages={u['n_pages']}→win{len(window)} ctx={ctx_end} | "
                  f"gen={sum(x['gen'] for x in recent) / len(recent):.3f} | "
                  f"mem live={alloc:.2f} GiB peak={pk:.2f} GiB ({time.time() - t_doc:.0f}s/unit)", flush=True)
            if max_units and units_this_seg >= max_units:
                _save_ckpt(ckpt_dir, lora, opt, state)
                print(f"[train] --max-units {max_units} reached (unit_ptr={ui + 1}); checkpointed + EXIT for a "
                      f"fresh-process relaunch (resume continues from here).", flush=True)
                return
        state.update({"epoch": epoch + 1, "unit_ptr": 0})
        _save_ckpt(ckpt_dir, lora, opt, state)
    _save_ckpt(ckpt_dir, lora, opt, state)
    print(f"[train] DONE variant={variant} lr={lr:g} → {ckpt_dir} (examples seen: {state['global_ex']}; "
          f"loc-skipped: {state['n_loc_skipped']})", flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 8. ColQwen2 scoring pass for the fairness arm (--colqwen-scores; GPU, OFFLINE — F2)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def colqwen_scores(limit_docs: Optional[int] = None, out_path: str = COLQ_SCORES):
    """ColQwen2 page scores for every eval-plan (doc,query): pages embedded once per unit. Mirrors
    paq_retrieval_arms Phase A. Writes {unit_key: {qid: [score per page]}}.

    NOTE: forces IPv4 but does NOT force HF offline — ColQwen2 weights may not be fully cached, so this step
    needs IPv4-ONLINE (the orchestrator unsets HF_HUB_OFFLINE for it). No internal offline pin here."""
    S._ipv4()
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    from PIL import Image
    data = json.load(open(DATA_OUT))
    cq = ColQwen2.from_pretrained(COLQWEN_ID, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    cqp = ColQwen2Processor.from_pretrained(COLQWEN_ID)
    out = {}
    plan = data["eval_plan"][:limit_docs] if limit_docs else data["eval_plan"]
    for u in plan:
        key = f"{u['doc']}|{u['sig']}"
        paths = [os.path.join(K.IMAGE_ROOT, STAGE_SUBDIR, u["doc"], u["sig"], f"p{j}.jpg")
                 for j in range(u["n_pages"])]
        imgs = [Image.open(p).convert("RGB") for p in paths]
        with torch.no_grad():
            pe = []
            for im in imgs:
                b = cqp.process_images([im]).to(cq.device)
                pe.append(cq(**b).to(torch.float32))
            perq = {}
            for q in u["queries"]:
                qb = cqp.process_queries([q["question"]]).to(cq.device)
                qe = cq(**qb).to(torch.float32)
                perq[q["qid"]] = [float(cqp.score_multi_vector(qe, p)[0][0]) for p in pe]
        out[key] = perq
        torch.cuda.empty_cache()
        print(f"  [colqwen] {key} pages={u['n_pages']} q={len(perq)}", flush=True)
    json.dump({"model": COLQWEN_ID, "scores": out}, open(out_path, "w"))
    print(f"[colqwen] {len(out)} units → {out_path}", flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 9. STAGE-A EVAL (--stage-a-eval; GPU, ORCHESTRATOR-run)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _load_adapter_for_eval(model, ckpt_path: str):
    lora = A.SuffixLoRA(model).attach()
    st = _load_ckpt(os.path.dirname(ckpt_path) if ckpt_path.endswith(".pt") else ckpt_path, lora, None)
    assert st is not None, f"no checkpoint under {ckpt_path}"
    lora.eval(); lora.enabled = False
    return lora, st


def _decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, lora, on: bool, max_new=EVAL_MAX_NEW):
    lora.enabled = on
    lora.ctx_end = ctx_end
    res = S.restricted_decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, max_new=max_new)
    lora.enabled = False
    return res["text"]


def stage_a_eval(ckpt: str, control_ckpt: Optional[str] = None, parts: Sequence[str] = ("arms", "mmld"),
                 limit_docs: Optional[int] = None, target_tokens: int = TRAIN_TARGET_TOKENS,
                 r: float = EVAL_R, out_path: str = EVAL_OUT, ldu_run_bare: bool = True):
    """All Stage-A arms on the bf16 base (frozen loader — the identity-check configuration, F6).

    arms (off-benchmark doc-grouped val): per query, ONE anchored prefill; decodes ON+OFF under
      gold-restricted / frozen-V0 / ColQwen2-pages(budget-matched) / full masks (+ control-adapter gold/v0).
    mmld (gate 6): confirm-pin mmlongdoc docs; adapter-ON under frozen V0 @ r; acc(frozen) = the CACHED
      shipped per-query baseline (F5) + an anchored adapter-OFF decode for anchor-effect attribution.
    ldu (THE MANDATE screen): confirm-pin longdocurl DEV docs (all 80) at the PIN's target_tokens; raw
      decodes retained → LDU_RAW; stage_a_eval.json is written ONLY when arms/mmld also ran."""
    if not os.path.exists(".haste_gpu.lock"):
        print("[note] .haste_gpu.lock absent — orchestrator owns GPU locking; this script never touches it.")
    data = json.load(open(DATA_OUT))
    model, proc = S.load_model_sdpa()
    img_tok = model.config.image_token_id
    eset = S.eos_ids(model)
    lora, lstate = _load_adapter_for_eval(model, ckpt)
    ctrl = None
    if control_ckpt:
        # control shares the model; swap weights in/out of the SAME SuffixLoRA (one hook chain only)
        ctrl = torch.load(os.path.join(control_ckpt, "ckpt.pt"), map_location="cpu", weights_only=False)
    out = {"meta": {"ckpt": ckpt, "ckpt_state": {k: lstate[k] for k in ("variant", "lr", "epoch", "global_ex")},
                    "control_ckpt": control_ckpt, "r": r, "target_tokens": target_tokens,
                    "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
           "arms_rows": [], "mmld_rows": []}

    def _swap_to(ck):
        with torch.no_grad():
            for k in lora.A:
                lora.A[k].copy_(ck["A"][k].to(lora.A[k].device)); lora.B[k].copy_(ck["B"][k].to(lora.B[k].device))

    if "arms" in parts:
        colq = json.load(open(COLQ_SCORES))["scores"] if os.path.exists(COLQ_SCORES) else None
        assert colq is not None, "fairness arm needs --colqwen-scores first (F2)"
        plan = data["eval_plan"][:limit_docs] if limit_docs else data["eval_plan"]
        for u in plan:
            key = f"{u['doc']}|{u['sig']}"
            uu = data["units"][key]
            t0 = time.time()
            # HARD page cap: gold-centered window covering every eval query's gold page (same as train)
            unit_gold = {q["gold"] for q in u["queries"]}
            window = page_window(u["n_pages"], unit_gold, MAX_WINDOW_PAGES, seed=_sha_int(f"win:{key}"))
            q0 = u["queries"][0]
            item0 = unit_item(uu, q0["question"], q0["answers"][0])
            inputs0 = past = None
            try:
                inputs0, _ = build_alr_inputs(proc, model, item0, window, target_tokens)
                ids0 = inputs0["input_ids"][0].tolist()
                runs = C1.image_token_runs(ids0, img_tok)
                ctx_end = runs[-1][1]
                blocks = S.stripe_blocks(runs, S.BLOCK)
                fp0 = S.full_positions(model, inputs0, img_tok)
                lora.enabled = False
                past = S.prefill_context(model, inputs0, fp0, ctx_end)
            except Exception as e:                                   # noqa: BLE001 — skip a bad/oversize doc
                del inputs0, item0, past
                torch.cuda.empty_cache()
                print(f"  [arms] SKIP {key} pages={u['n_pages']} window={len(window)} "
                      f"({'OOM' if A._is_oom(e) else 'ERR'})", flush=True)
                continue
            page_ntok = [e - s for s, e in runs]
            del inputs0, item0                                       # LEAK FIX (same as train): free doc pixels
            torch.cuda.empty_cache()
            for q in u["queries"]:
                item = unit_item(uu, q["question"], q["answers"][0])
                inputs, _ = build_alr_inputs(proc, model, item, window, target_tokens)
                if inputs["input_ids"][0].tolist()[:ctx_end] != ids0[:ctx_end]:
                    del inputs; continue
                fp = S.full_positions(model, inputs, img_tok)
                if "pixel_values" in inputs:                          # decode uses only input_ids[ctx_end:] + past
                    del inputs["pixel_values"]
                gold_win = remap_pages([q["gold"]], window)           # ORIGINAL page idx → render-order (mask) idx
                # gold-restricted (gate 1) — deterministic spec
                g_allowed, g_info = build_mask(ctx_end, runs, blocks, gold_win, q["gold_spec"])
                # frozen V0 (gates 4+5) — base attention preview, adapter OFF
                toks = S.preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer="v0")
                sel = S.select_blocks(S.block_scores_from_tokens(toks, blocks), blocks, r)
                v_allowed = S.allowed_from_blocks(ctx_end, runs, blocks, sel)
                v_ntok = sum(blocks[i]["ntok"] for i in sel)
                # ColQwen2 pages at ≥ the V0 realized budget (gate 5); map full-page scores → window render order
                cscores_full = colq.get(key, {}).get(q["qid"])
                cscores = [cscores_full[p] for p in window] if cscores_full else None
                c_pages = colqwen_pages_for_budget(cscores, page_ntok, v_ntok) if cscores else []
                c_allowed = S.allowed_from_pages(ctx_end, runs, c_pages) if c_pages else v_allowed
                f_allowed = [True] * ctx_end
                row = {"cell": "alr_val", "doc_name": u["doc"], "qid": q["qid"],
                       "strata": {"table": bool(q.get("table")), "multipage": bool(q.get("multipage"))},
                       "v0_ntok": v_ntok, "col_ntok": sum(page_ntok[i] for i in c_pages),
                       "gold_realized_v": g_info["realized_v"]}
                for tag, allowed in (("gold", g_allowed), ("v0", v_allowed), ("col", c_allowed),
                                     ("full", f_allowed)):
                    row[f"{tag}_on"] = score_mp(_decode(model, proc, inputs, past, fp, ctx_end, allowed,
                                                        eset, lora, True), q["answers"])
                    row[f"{tag}_off"] = score_mp(_decode(model, proc, inputs, past, fp, ctx_end, allowed,
                                                         eset, lora, False), q["answers"])
                if ctrl is not None:
                    main_ck = torch.load(os.path.join(ckpt, "ckpt.pt"), map_location="cpu", weights_only=False)
                    _swap_to(ctrl)
                    row["gold_ctrl"] = score_mp(_decode(model, proc, inputs, past, fp, ctx_end, g_allowed,
                                                        eset, lora, True), q["answers"])
                    row["v0_ctrl"] = score_mp(_decode(model, proc, inputs, past, fp, ctx_end, v_allowed,
                                                      eset, lora, True), q["answers"])
                    _swap_to(main_ck)
                out["arms_rows"].append(row)
                del inputs, fp
                torch.cuda.empty_cache()
            del past, fp0
            torch.cuda.empty_cache()
            print(f"  [arms] {key} q={len(u['queries'])} ({time.time() - t0:.0f}s)", flush=True)
            json.dump(out, open(out_path, "w"))                       # resumable-ish: partial results persisted

    if "mmld" in parts:
        cached = _cached_frozen_mmld()
        pin = json.load(open(S.CONFIRM_PIN))
        docs = [d for d in pin["docs"] if d["cell"] == "mmlongdoc"]
        if limit_docs:
            docs = docs[:limit_docs]
        for doc in docs:
            t0 = time.time()
            # NO windowing here: the mmld NO-REGRESSION gate compares against the CACHED frozen `paq` baseline,
            # which was rendered over ALL pages at the pin's target_tokens (the shipped config; ran in identity).
            q0 = doc["queries"][0]
            item0 = S._item_for_query(doc, q0)
            inputs0 = past = None
            try:
                inputs0, _ = build_alr_inputs(proc, model, item0, list(range(doc["n_pages"])),
                                              doc["target_tokens"])
                ids0 = inputs0["input_ids"][0].tolist()
                runs = C1.image_token_runs(ids0, img_tok)
                ctx_end = runs[-1][1]
                blocks = S.stripe_blocks(runs, S.BLOCK)
                fp0 = S.full_positions(model, inputs0, img_tok)
                lora.enabled = False
                past = S.prefill_context(model, inputs0, fp0, ctx_end)
            except Exception as e:                                   # noqa: BLE001 — defensive; frozen render fits
                del inputs0, item0, past
                torch.cuda.empty_cache()
                print(f"  [mmld] SKIP {doc['doc_name'][:16]} n_pages={doc['n_pages']} "
                      f"({'OOM' if A._is_oom(e) else 'ERR'})", flush=True)
                continue
            del inputs0, item0                                       # LEAK FIX (same as train): free doc pixels
            torch.cuda.empty_cache()
            for qi, q in enumerate(doc["queries"]):
                fro = cached.get((doc["doc_name"], str(qi)))
                if fro is None:
                    continue
                item = S._item_for_query(doc, q)
                inputs, _ = build_alr_inputs(proc, model, item, list(range(doc["n_pages"])),
                                             doc["target_tokens"])
                if inputs["input_ids"][0].tolist()[:ctx_end] != ids0[:ctx_end]:
                    del inputs; continue
                fp = S.full_positions(model, inputs, img_tok)
                if "pixel_values" in inputs:                          # decode uses only input_ids[ctx_end:] + past
                    del inputs["pixel_values"]
                toks = S.preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer="v0")
                sel = S.select_blocks(S.block_scores_from_tokens(toks, blocks), blocks, r)
                allowed = S.allowed_from_blocks(ctx_end, runs, blocks, sel)
                on_txt = _decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, lora, True,
                                 max_new=S.GEN_MAX_NEW)
                off_txt = _decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, lora, False,
                                  max_new=S.GEN_MAX_NEW)
                out["mmld_rows"].append(
                    {"cell": "mmlongdoc", "doc_name": doc["doc_name"], "qi": qi,
                     "adapter_on": mmlb_scoring.score_item("docqa", parse_final_answer(on_txt), item),
                     "anchored_off": mmlb_scoring.score_item("docqa", off_txt, item),
                     "frozen_cached": fro})
                del inputs, fp
                torch.cuda.empty_cache()
            del past, fp0
            torch.cuda.empty_cache()
            print(f"  [mmld] {doc['doc_name'][:16]} q={len(doc['queries'])} ({time.time() - t0:.0f}s)",
                  flush=True)
            json.dump(out, open(out_path, "w"))

    if "ldu" in parts:
        ldu_screen(model, proc, lora, eset, img_tok, r=r, limit_docs=limit_docs, run_bare=ldu_run_bare,
                   ckpt_state=out["meta"]["ckpt_state"])

    if "arms" in parts or "mmld" in parts:                            # NEVER clobber the Stage-A results
        json.dump(out, open(out_path, "w"), indent=1)                 # from a parts=ldu-only run
        print(f"[stage-a-eval] arms_rows={len(out['arms_rows'])} mmld_rows={len(out['mmld_rows'])} → {out_path}")
    return out


def _cached_frozen_mmld(budget: str = "0.05") -> Dict[Tuple[str, str], float]:
    """The shipped frozen-PAQ per-query mmlongdoc baseline from research/paq_results.jsonl (F5)."""
    out = {}
    with open(CACHED_RESULTS) as f:
        for line in f:
            r = json.loads(line)
            if r.get("cell") != "mmlongdoc":
                continue
            acc = r.get("by_b", {}).get(budget, {}).get("acc", {})
            if "paq" in acc:
                out[(r["doc_name"], str(r["qi"]))] = float(acc["paq"])
    return out


def _cached_ldu_baselines(budget: str = "0.05") -> Dict[Tuple[str, int], Dict]:
    """Per-query CACHED longdocurl DEV baselines. (doc_name, qi) → {rf, full, oracle[, paqkv_cached]}.
    rf = ColQwen2-pages retrieval_fresh @5% from research/paq_results.jsonl (THE mandate baseline, mean
    ≈0.5124; NEVER re-run — only its per-page scores, not its raw decodes, are cached); full/oracle = the
    cached refs; paqkv_cached = the 80-doc topup's bare frozen paqkv@5% (research/paqc_topup_results.jsonl,
    mean ≈0.5315). Read-only."""
    out: Dict[Tuple[str, int], Dict] = {}
    with open(CACHED_RESULTS) as f:
        for line in f:
            r = json.loads(line)
            if r.get("cell") != "longdocurl":
                continue
            acc = r.get("by_b", {}).get(budget, {}).get("acc", {})
            out[(r["doc_name"], int(r["qi"]))] = {
                "rf": float(acc["retrieval_fresh"]) if "retrieval_fresh" in acc else None,
                "full": r.get("single", {}).get("full"), "oracle": r.get("single", {}).get("oracle")}
    if os.path.exists(S.TOPUP_OUT):
        with open(S.TOPUP_OUT) as f:
            for line in f:
                r = json.loads(line)
                if r.get("cell") != "longdocurl":
                    continue
                out.setdefault((r["doc"], int(r["qi"])), {})["paqkv_cached"] = r.get("paqkv_0.05")
    return out


def _ldu_row(doc: Dict, qi: int, q: Dict, cached: Dict, r: float, skip: Optional[str] = None) -> Dict:
    cb = cached.get((doc["doc_name"], qi), {})
    row = {"cell": "longdocurl", "doc_name": doc["doc_name"], "qi": qi, "qid": q.get("id"),
           "question": q["question"], "answer": q["answer"], "answer_format": q.get("answer_format"),
           "n_pages": doc["n_pages"], "target_tokens": doc["target_tokens"], "r": r, "scorer": "v0",
           "rf": cb.get("rf"), "full": cb.get("full"), "oracle": cb.get("oracle"),
           "paqkv_cached": cb.get("paqkv_cached")}
    if skip:
        row["skip"] = skip
    return row


def ldu_screen(model, proc, lora, eset, img_tok, r: float = EVAL_R, limit_docs: Optional[int] = None,
               run_bare: bool = True, out_raw: str = LDU_RAW, ckpt_state: Optional[Dict] = None):
    """The longdocurl DEV MANDATE screen. Per pin doc (NO windowing — all pages, the PIN's own target_tokens,
    NOT the 14K training render, so scores are comparable to the cached ColQwen2/paqkv baselines):

    phase A — ANCHORED render (build_alr_inputs; hard-capped ≈1.05×target): ONE prefill; per query the frozen
      V0 below-page selection @ r, then adapter-ON (the deployable PAQ-ALR) and adapter-OFF (the honest
      anchors-only control — Sol: the adapter's value must be measured BEYOND the anchors) decodes.
    phase B — BARE FROZEN render (S.build_full_inputs — byte-identical to the topup path, ctx may exceed
      target since the processor ignores max_pixels): ONE prefill; per query V0 @ r + one frozen decode
      (no adapter, no anchors) — the fresh cross-check against the cached topup paqkv@5% (≈0.5315).

    RENDER NOTE (conservative for the mandate): phase-A pages are physically downscaled to the target cap
    while the cached rf/paqkv baselines and phase B render LARGER (median ctx 81K vs ≤69K) — resolution
    asymmetry can only DISADVANTAGE the adapter arms. Raw decoded text is RETAINED per arm per query →
    out_raw (append; resume skips fully-written docs). stage_a_eval.json is never written here."""
    cached = _cached_ldu_baselines()
    pin = json.load(open(S.CONFIRM_PIN))
    docs = [d for d in pin["docs"] if d["cell"] == "longdocurl"]
    if limit_docs:
        docs = docs[:limit_docs]
    done = set()
    if os.path.exists(out_raw):
        for line in open(out_raw):
            try:
                rr = json.loads(line)
                done.add((rr["doc_name"], int(rr["qi"])))
            except (ValueError, KeyError):
                pass
    json.dump({"ckpt_state": ckpt_state, "r": r, "run_bare": run_bare, "n_docs": len(docs),
               "n_done_rows": len(done), "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "baselines": "rf/full/oracle cached (paq_results.jsonl); paqkv_cached (paqc_topup_results.jsonl)"},
              open(LDU_META, "w"), indent=1)
    raw_f = open(out_raw, "a")
    for doc in docs:
        dn = doc["doc_name"]
        todo = [qi for qi in range(len(doc["queries"])) if (dn, qi) not in done]
        if not todo:
            print(f"  [ldu] skip done {dn[:16]}", flush=True)
            continue
        t0 = time.time()
        rows: Dict[int, Dict] = {}
        q0 = doc["queries"][0]
        # ── phase A: ANCHORED prefill + adapter-ON / anchored-OFF decodes ──
        item0 = inputs0 = past = None
        try:
            item0 = S._item_for_query(doc, q0)
            inputs0, _ = build_alr_inputs(proc, model, item0, list(range(doc["n_pages"])),
                                          doc["target_tokens"])
            ids0 = inputs0["input_ids"][0].tolist()
            runs = C1.image_token_runs(ids0, img_tok)
            ctx_end = runs[-1][1]
            blocks = S.stripe_blocks(runs, S.BLOCK)
            fp0 = S.full_positions(model, inputs0, img_tok)
            lora.enabled = False
            past = S.prefill_context(model, inputs0, fp0, ctx_end)
        except Exception as e:                                       # noqa: BLE001 — RECORDED, never silent
            del inputs0, item0, past
            torch.cuda.empty_cache()
            print(f"  [ldu] ANCH-SKIP {dn[:16]} n_pages={doc['n_pages']} "
                  f"({'OOM' if A._is_oom(e) else 'ERR'})", flush=True)
            for qi in todo:                                          # skip rows keep the doc COUNTED (mandate
                rows[qi] = _ldu_row(doc, qi, doc["queries"][qi], cached, r,  # imputes adapter_on = 0)
                                    skip="anchored-prefill")
            for qi in sorted(rows):
                raw_f.write(json.dumps(rows[qi]) + "\n")
            raw_f.flush()
            continue
        del inputs0, item0                                           # LEAK FIX (as mmld): free doc pixels
        torch.cuda.empty_cache()
        for qi in todo:
            q = doc["queries"][qi]
            row = _ldu_row(doc, qi, q, cached, r)
            item = S._item_for_query(doc, q)
            inputs, _ = build_alr_inputs(proc, model, item, list(range(doc["n_pages"])),
                                         doc["target_tokens"])
            if inputs["input_ids"][0].tolist()[:ctx_end] != ids0[:ctx_end]:
                del inputs
                row["skip"] = "anchored-prefix-mismatch"
                rows[qi] = row
                continue
            fp = S.full_positions(model, inputs, img_tok)
            if "pixel_values" in inputs:                              # decode uses only input_ids[ctx_end:] + past
                del inputs["pixel_values"]
            try:
                toks = S.preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer="v0")
                sel = S.select_blocks(S.block_scores_from_tokens(toks, blocks), blocks, r)
                allowed = S.allowed_from_blocks(ctx_end, runs, blocks, sel)
                on_txt = _decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, lora, True,
                                 max_new=S.GEN_MAX_NEW)
                off_txt = _decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, lora, False,
                                  max_new=S.GEN_MAX_NEW)
            except torch.cuda.OutOfMemoryError:                       # RECORDED per-query skip, run survives
                torch.cuda.empty_cache()
                print(f"  [ldu] DECODE-OOM {dn[:14]} q{qi} (anchored)", flush=True)
                row["skip"] = "anchored-decode-oom"
                rows[qi] = row
                del inputs, fp
                continue
            row.update({"anch_ctx_end": ctx_end, "anch_vis_sel": sum(blocks[i]["ntok"] for i in sel),
                        "raw_adapter_on": on_txt, "raw_anchored_off": off_txt})
            row["adapter_on"], row["adapter_on_rx"] = score_ldu(item, on_txt, parse_trace=True)
            row["anchored_off"], row["anchored_off_rx"] = score_ldu(item, off_txt, parse_trace=False)
            rows[qi] = row
            del inputs, fp
            torch.cuda.empty_cache()
        del past, fp0
        torch.cuda.empty_cache()
        # ── phase B: BARE FROZEN prefill (the topup render) + one frozen decode per query ──
        if run_bare:
            item0 = inputs0 = past = None
            try:
                item0 = S._item_for_query(doc, q0)
                inputs0, _ = S.build_full_inputs(proc, model, item0, list(range(doc["n_pages"])),
                                                 doc["target_tokens"])
                ids0f = inputs0["input_ids"][0].tolist()
                runsf = C1.image_token_runs(ids0f, img_tok)
                ctxf = runsf[-1][1]
                blocksf = S.stripe_blocks(runsf, S.BLOCK)
                fp0 = S.full_positions(model, inputs0, img_tok)
                lora.enabled = False
                past = S.prefill_context(model, inputs0, fp0, ctxf)
            except Exception as e:                                   # noqa: BLE001 — bare arm lost, RECORDED
                del inputs0, item0, past
                past = None
                torch.cuda.empty_cache()
                print(f"  [ldu] BARE-SKIP {dn[:16]} n_pages={doc['n_pages']} "
                      f"({'OOM' if A._is_oom(e) else 'ERR'})", flush=True)
                for qi in todo:
                    rows.setdefault(qi, _ldu_row(doc, qi, doc["queries"][qi], cached, r))
                    rows[qi]["skip_bare"] = "bare-prefill"
            if past is not None:
                del inputs0, item0
                torch.cuda.empty_cache()
                for qi in todo:
                    q = doc["queries"][qi]
                    row = rows.setdefault(qi, _ldu_row(doc, qi, q, cached, r))
                    item = S._item_for_query(doc, q)
                    inputs, _ = S.build_full_inputs(proc, model, item, list(range(doc["n_pages"])),
                                                    doc["target_tokens"])
                    if inputs["input_ids"][0].tolist()[:ctxf] != ids0f[:ctxf]:
                        del inputs
                        row["skip_bare"] = "bare-prefix-mismatch"
                        continue
                    fp = S.full_positions(model, inputs, img_tok)
                    if "pixel_values" in inputs:
                        del inputs["pixel_values"]
                    try:
                        toks = S.preview_tok_scores(model, proc, past, ctxf, fp, q["question"], scorer="v0")
                        self_sel = S.select_blocks(S.block_scores_from_tokens(toks, blocksf), blocksf, r)
                        allowed = S.allowed_from_blocks(ctxf, runsf, blocksf, self_sel)
                        bare_txt = _decode(model, proc, inputs, past, fp, ctxf, allowed, eset, lora, False,
                                           max_new=S.GEN_MAX_NEW)
                    except torch.cuda.OutOfMemoryError:               # RECORDED per-query skip, run survives
                        torch.cuda.empty_cache()
                        print(f"  [ldu] DECODE-OOM {dn[:14]} q{qi} (bare)", flush=True)
                        row["skip_bare"] = "bare-decode-oom"
                        del inputs, fp
                        continue
                    row.update({"bare_ctx_end": ctxf,
                                "bare_vis_sel": sum(blocksf[i]["ntok"] for i in self_sel),
                                "raw_bare": bare_txt})
                    row["bare"], row["bare_rx"] = score_ldu(item, bare_txt, parse_trace=False)
                    del inputs, fp
                    torch.cuda.empty_cache()
                del past, fp0
                torch.cuda.empty_cache()
        for qi in sorted(rows):
            raw_f.write(json.dumps(rows[qi]) + "\n")
        raw_f.flush()
        print(f"  [ldu] {dn[:16]:16s} q={len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    raw_f.close()
    print(f"[ldu] raw decodes + scores → {out_raw}")


def ldu_verdict(raw_path: str = LDU_RAW, out_path: str = LDU_VERDICT_OUT, n_boot: int = 10000) -> Dict:
    """CPU: the longdocurl mandate verdict over the retained raw rows (dedup last-wins per (doc, qi))."""
    assert os.path.exists(raw_path), f"run --stage-a-eval --parts ldu first ({raw_path} missing)"
    dedup: Dict[Tuple[str, int], Dict] = {}
    with open(raw_path) as f:
        for line in f:
            try:
                r = json.loads(line)
                dedup[(r["doc_name"], int(r["qi"]))] = r
            except (ValueError, KeyError):
                continue
    rows = [dedup[k] for k in sorted(dedup)]
    res = ldu_gates(rows, n_boot=n_boot)
    total = len(_cached_ldu_baselines())
    res["coverage"] = {"n_rows": len(rows), "n_cell_queries": total, "complete": len(rows) >= total}
    res["meta"] = {"raw": raw_path, "n_boot": n_boot, "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "render_note": "adapter arms render at the PIN target cap (≤~1.05×65536); cached rf/paqkv "
                                  "and the fresh bare arm render LARGER (topup ctx median 81K) — the "
                                  "asymmetry is conservative AGAINST the adapter",
                   "relaxed_note": "mandate_relaxed is adapter-side-only (no cached rf raw text) — "
                                   "format-headroom diagnostic, never a mandate pass"}
    json.dump(res, open(out_path, "w"), indent=1)
    print("=" * 100)
    for name, c in res["comparisons"].items():
        if c is None:
            print(f"  LDU {name:24s} —— (no complete-case rows)")
        else:
            print(f"  LDU {name:24s} delta={c['delta']:+.4f} lb95={c['lb95']:+.4f} ub95={c['ub95']:+.4f} "
                  f"n_docs={c['n_docs']} n_q={c['n_q']}")
    if res["crosscheck_bare_vs_cached_topup"]:
        print(f"  CROSSCHECK bare-vs-cached-topup {res['crosscheck_bare_vs_cached_topup']}")
    print(f"  MEANS { {k: (None if v is None else round(v['mean'], 4)) for k, v in res['means'].items()} }")
    if not res["coverage"]["complete"]:
        print(f"  WARNING: PARTIAL coverage {res['coverage']['n_rows']}/{res['coverage']['n_cell_queries']} "
              f"queries — the mandate verdict below is NOT final")
    m = res["comparisons"]["mandate_strict"]
    print(f"LDU MANDATE (adapter-on − ColQwen2 rf, strict): "
          f"{'delta=%+.4f lb95=%+.4f' % (m['delta'], m['lb95']) if m else 'NO ROWS'}"
          f" → {res['verdict']}{'' if res['coverage']['complete'] else ' [PARTIAL]'}   [written] {out_path}")
    print("=" * 100)
    return res


def stage_a_verdict(eval_path: str = EVAL_OUT, out_path: str = VERDICT_OUT, n_boot: int = 10000) -> Dict:
    ev = json.load(open(eval_path))
    res = stage_a_gates(ev["arms_rows"], ev["mmld_rows"], n_boot=n_boot)
    ctrl_rows = [r for r in ev["arms_rows"] if "gold_ctrl" in r]
    if ctrl_rows:
        res["control_attribution"] = {
            "n": len(ctrl_rows),
            "delta_gold_ctrl": sum(r["gold_ctrl"] - r["gold_off"] for r in ctrl_rows) / len(ctrl_rows),
            "delta_v0_ctrl": sum(r["v0_ctrl"] - r["v0_off"] for r in ctrl_rows) / len(ctrl_rows),
            "note": "answer-only control (F8): reported, NOT gated — attributes ALR-trace vs plain-SFT gain"}
    res["meta"] = {"eval": eval_path, "eval_meta": ev.get("meta"), "n_boot": n_boot,
                   "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(res, open(out_path, "w"), indent=1)
    print("=" * 100)
    for name, g in res["gates"].items():
        print(f"  GATE {name:24s} {'PASS' if g['pass'] else 'FAIL'}  "
              f"{ {k: v for k, v in g.items() if k not in ('pass', 'strata')} }")
    if "control_attribution" in res:
        print(f"  CONTROL {res['control_attribution']}")
    print(f"STAGE-A VERDICT: {res['verdict']}   [written] {out_path}")
    print("=" * 100)
    return res


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 10. CPU SELFTEST
# ════════════════════════════════════════════════════════════════════════════════════════════════

def selftest():
    torch.manual_seed(0)
    # ── frozen hyperparameter discipline ──
    assert len(ALLOWED_LRS) <= 2, "LR sweep must be ≤2 values (frozen in advance)"
    assert abs(sum(STRATA_W.values()) - 1.0) < 1e-9
    assert anneal_loc(0.0) == LOC_START and anneal_loc(1.0) == LOC_MAX and anneal_loc(2.0) == LOC_MAX
    assert LOC_MAX <= 0.4, "protocol v2: λ_loc ramps to ≤0.4"

    # ── split rule ≡ manifest suggestion; clean pool = kept − pin-overlap ──
    manifest = json.load(open(A.OUT_PROV))
    tr, va = clean_doc_pool(manifest)
    sug = set(manifest["suggested_split"]["val_docs"])
    assert set(va) <= sug, "clean-val must be a subset of the manifest's suggested val docs"
    assert all(is_val_doc(d) for d in va) and not any(is_val_doc(d) for d in tr)
    kept = {r["doc_id"] for r in manifest["report"] if not r["dropped"]}
    pin = {r["doc_id"] for r in manifest["report"] if not r["dropped"] and r["in_paqb_ext_dev_pin"]}
    drop = {r["doc_id"] for r in manifest["report"] if r["dropped"]}
    pool = set(tr) | set(va)
    assert pool == kept - pin and not (pool & drop) and not (pool & pin)
    assert len(pool) == manifest["summary"]["n_kept"] - manifest["summary"]["n_kept_in_paqb_ext_dev_pin"]

    # ── trace round-trip + struct/answer boundary + multi-hop / absent-hop variants ──
    st_, an_ = trace_struct_answer(3, "total revenue 4.2 million", "4.2 million")
    assert "<page_id>3</page_id>" in st_ and st_.endswith("answer:") and an_ == " 4.2 million"
    assert parse_final_answer(st_ + an_) == "4.2 million"
    assert parse_final_answer(" 42") == "42"                          # ansonly decode passthrough
    full_mh = render_trace(1, "a", "(1) x (2) y", second=(4, "b"))
    assert "<page_id>1</page_id>" in full_mh and "<page_id>4</page_id>" in full_mh
    ab = render_trace(2, None, NOT_ANSWERABLE, missing_page_1based=5)
    assert "<page_id>5</page_id> not visible" in ab and parse_final_answer(ab) == NOT_ANSWERABLE
    q = find_quote("4.2 million", "Total revenue for FY75 was 4.2 million dollars, per the table.")
    assert q is not None and "4 2 million" in q
    assert find_quote("zebra", "no such thing here at all") is None
    hp = hard_page_rank("total revenue 1975", ["4.2"], 1, ["irrelevant words", "gold page", "revenue 1975 table",
                                                          "total revenue 1976 figures"])
    assert 1 not in hp and hp[0] in (2, 3)
    assert is_table_layout("What is the total in the table?", ["abc"])
    assert is_table_layout("What is it?", ["42%"])
    assert not is_table_layout("Who wrote the letter?", ["John Smith"])
    assert score_mp("evidence: <page_id>2</page_id>\nanswer: The Robin", ["THE ROBIN"]) == 1.0
    assert score_mp(" The Robin", ["THE ROBIN", "robin"]) == 1.0
    assert score_multihop("answer: (1) alpha (2) beta", ["alpha"], ["beta"]) == 1.0
    assert score_multihop("answer: (1) alpha (2) gamma", ["alpha"], ["beta"]) == 0.0

    # ── curriculum masks over a toy block partition (4 pages × 16 tok, scaffold between) ──
    runs = [(10, 26), (30, 46), (50, 66), (70, 86)]
    ctx_end = 100
    blocks = S.stripe_blocks(runs, 8)                                # 8 blocks of 8 tokens, page-aligned
    total = sum(b["ntok"] for b in blocks)
    spec = {"stratum": "gold_complete", "v": 0.30, "gseed": 1, "dseed": 2}
    al, info = build_mask(ctx_end, runs, blocks, [1], spec)
    assert all(al[j] for j in range(30, 46)), "gold_complete: ALL gold-page positions visible"
    assert all(al[j] for j in list(range(0, 10)) + list(range(26, 30)) + list(range(86, 100))), "scaffold free"
    assert info["visible_gold_pages"] == [1] and info["realized_v"] >= 2 * 8 / total
    al2, _ = build_mask(ctx_end, runs, blocks, [1], spec)
    assert al2 == al, "deterministic"
    # gold_fragmented: proper subset of gold blocks; evidence-equivalent pair shares the EXACT gold subset
    fspec = {"stratum": "gold_fragmented", "v": 0.05, "gseed": 7, "dseed": 8}
    alf, inf_f = build_mask(ctx_end, runs, blocks, [1], fspec)
    gold_vis = [j for j in range(30, 46) if alf[j]]
    assert 0 < len(gold_vis) < 16, "fragmented gold must be a proper nonempty subset"
    alp, inf_p = build_mask(ctx_end, runs, blocks, [1], {**fspec, "dseed": 999})
    assert [j for j in range(30, 46) if alp[j]] == gold_vis, "pair: EXACTLY evidence-equivalent"
    assert inf_p["visible_gold_pages"] == inf_f["visible_gold_pages"]
    # hard_negative: distractors drawn from the hard pool first
    hspec = {"stratum": "hard_negative", "v": 0.6, "gseed": 3, "dseed": 4}
    alh, inf_h = build_mask(ctx_end, runs, blocks, [1], hspec, hard_pages=[3])
    assert any(alh[j] for j in range(70, 86)), "hard page 3 blocks must appear among distractors"
    # paq_noisy: V0 top-block selection; gold inserted at t=0, NOT at t=1 (deterministic seeds here)
    toks = [0.0] * ctx_end
    for j in range(50, 66):
        toks[j] = 1.0                                                # V0 loves page 2; gold is page 1
    nspec = {"stratum": "paq_noisy", "v": 0.25, "gseed": 5, "dseed": 6}
    aln0, inf0 = build_mask(ctx_end, runs, blocks, [1], nspec, tok_scores=toks, curriculum_t=0.0)
    assert inf0["gold_inserted"] and 1 in inf0["visible_gold_pages"]
    aln1, inf1 = build_mask(ctx_end, runs, blocks, [1], nspec, tok_scores=toks, curriculum_t=1.0)
    assert not inf1["gold_inserted"] and inf1["visible_gold_pages"] == []
    assert any(aln1[j] for j in range(50, 66)), "V0-selected page-2 blocks visible"
    # multi-hop: both hops visible when both gold pages passed; caller-reduced list → absent hop reflected
    alm, infm = build_mask(ctx_end, runs, blocks, [0, 2], {"stratum": "multi_hop", "v": 0.05,
                                                           "gseed": 9, "dseed": 10})
    assert infm["visible_gold_pages"] == [0, 2]
    _, infm1 = build_mask(ctx_end, runs, blocks, [0], {"stratum": "multi_hop", "v": 0.05,
                                                       "gseed": 9, "dseed": 10})
    assert infm1["visible_gold_pages"] == [0]
    # visibility floor semantics (F3): tiny v cannot evict gold
    altiny, inftiny = build_mask(ctx_end, runs, blocks, [1], {"stratum": "gold_complete", "v": 0.01,
                                                              "gseed": 1, "dseed": 2})
    assert all(altiny[j] for j in range(30, 46)) and inftiny["realized_v"] >= 16 / total
    # ColQwen2 budget matching: ≥ the PAQ token budget, ≥1 page, deterministic ties
    assert colqwen_pages_for_budget([0.1, 0.9, 0.5], [16, 16, 16], 20) == [1, 2]
    assert colqwen_pages_for_budget([0.9, 0.1, 0.1], [16, 16, 16], 1) == [0]

    # ── HARD page-count cap: page_window (the ~90 GiB DUDE-prefill OOM fix) ──
    assert page_window(10, [3], cap=16) == list(range(10))          # n_pages ≤ cap → no-op (all pages)
    w120 = page_window(120, [50, 100], cap=16, seed=7)              # 120-page doc → ≤16 pages, gold RETAINED
    assert len(w120) == 16 and 50 in w120 and 100 in w120
    assert sorted(w120) == w120                                     # sorted original indices
    assert page_window(120, [50, 100], cap=16, seed=7) == w120      # deterministic (seeded)
    assert all(abs(50 - p) <= 16 or abs(100 - p) <= 16 for p in w120)  # gold-CENTERED (neighbors, not scattered)
    wbig = page_window(400, list(range(20)), cap=16, seed=0)        # gold set > cap → truncate to cap, still ≤cap
    assert len(wbig) == 16 and set(wbig) <= set(range(20))
    w0 = page_window(300, [], cap=16, seed=1)                      # no gold (degenerate) → still bounded ≤ cap
    assert len(w0) == 16
    # remap_pages: ORIGINAL page idx → render-order (sorted-window) index; drops out-of-window pages
    win = [2, 5, 9, 40]
    assert remap_pages([5, 40], win) == [1, 3] and remap_pages([9], win) == [2]
    assert remap_pages([7, 5], win) == [1]                          # 7 not in window → dropped; 5 → pos 1
    assert remap_pages([], win) == []
    # a windowed render keeps the gold page's render-order index consistent for the mask
    win2 = page_window(120, [50, 100], cap=16, seed=7)
    assert remap_pages([50], win2) == [win2.index(50)]

    # ── PHYSICAL per-page downscale to the token budget (the processor ignores max_pixels → 36K-ctx OOM) ──
    from PIL import Image
    pt = 900
    side = int((pt * 4) ** 0.5) * 28
    big = coarse_pil(Image.new("RGB", (3000, 4000)), pt)            # oversize scan → downscaled
    bw, bh = big.size
    assert max(bw, bh) <= side                                      # longest side capped
    assert (bh // 28) * (bw // 28) / 4 <= pt * 1.02                 # implied Qwen3-VL tokens ≤ budget
    assert coarse_pil(Image.new("RGB", (400, 500)), pt).size == (400, 500)   # small image NOT upscaled
    # a 9-page doc @ 14336 lands ≈ headroom*target (not 4000 tok/page); per-page budget shrinks with page count
    for n_pages, tgt in ((9, 14336), (16, 14336)):
        ptok = max(64, int(0.8 * tgt) // n_pages)
        s = int((ptok * 4) ** 0.5) * 28
        assert (s // 28) ** 2 / 4 * n_pages <= 1.05 * tgt           # total ≤ ~target (was 36K for 9 pages)
    # PIL interleave: one image entry per <image>, order preserved
    c = _split_interleave_pil("x <image> y <image> z", [big, big])
    assert sum(1 for e in c if e["type"] == "image") == 2 and c[0]["type"] == "text"

    # ── objective math on toy tensors ──
    G, V = 6, 11
    logits = torch.randn(G, V)
    tgt = torch.randint(0, V, (G,))
    w = token_weights(3, 2)                                          # 3 struct + 2 answer + 1 eos
    assert w.tolist() == [1.0, 1.0, 1.0, W_ANS, W_ANS, 1.0]
    ce_w = weighted_ce(logits, tgt, w)
    ce_u = weighted_ce(logits, tgt, torch.ones(G))
    assert ce_w.shape == () and ce_w.item() > 0 and abs(ce_u.item() - torch.nn.functional.cross_entropy(
        logits, tgt).item()) < 1e-5
    hot = logits.clone(); hot[3] = -10.0; hot[3, tgt[3]] = 10.0      # improving an ANSWER token moves w-CE more
    d_w = weighted_ce(logits, tgt, w) - weighted_ce(hot, tgt, w)
    d_u = weighted_ce(logits, tgt, torch.ones(G)) - weighted_ce(hot, tgt, torch.ones(G))
    assert d_w.item() > d_u.item() > 0
    sm = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.bool)
    assert span_ce(logits, tgt, sm) is not None and span_ce(logits, tgt, torch.zeros(G, dtype=torch.bool)) is None
    # L_loc: 0 when attention == uniform-over-visible-gold; >0 when it looks elsewhere; None when gold hidden
    ctx = 20
    gv = torch.zeros(ctx, dtype=torch.bool); gv[5:10] = True
    cv = torch.ones(ctx, dtype=torch.bool)
    perfect = torch.zeros(2, 3, ctx); perfect[..., 5:10] = 0.2
    assert loc_kl(perfect, gv, cv).item() < 1e-4
    wrong = torch.zeros(2, 3, ctx); wrong[..., 15:20] = 0.2
    assert loc_kl(wrong, gv, cv).item() > 1.0
    assert loc_kl(wrong, gv, torch.zeros(ctx, dtype=torch.bool)) is None   # nothing visible → skip
    assert loc_kl(wrong, torch.zeros(ctx, dtype=torch.bool), cv) is None   # no gold → skip (never faked)
    # mask-aware renormalization: attention on gold[8:10] is WRONG vs full gold[5:10], but PERFECT once
    # gold[5:8] is hidden (target support renormalizes to the visible gold only)
    attn810 = torch.zeros(2, 3, ctx); attn810[..., 8:10] = 0.5
    cv2 = cv.clone(); cv2[5:8] = False
    assert loc_kl(attn810, gv, cv).item() > loc_kl(attn810, gv, cv2).item()
    assert loc_kl(attn810, gv, cv2).item() < 1e-4
    # L_cons: symmetric, zero iff identical
    la, lb = torch.randn(4, V), torch.randn(4, V)
    assert sym_kl(la, la).item() < 1e-6
    s_ab, s_ba = sym_kl(la, lb).item(), sym_kl(lb, la).item()
    assert s_ab > 0 and abs(s_ab - s_ba) < 1e-5

    # ── SHARED-CACHE GRAPH INDEPENDENCE (the multi-example double-backward bug), CPU repro on a real
    #    DynamicCache: ≥3 examples reuse ONE prefilled cache, each a grad forward+backward, accum=2. ──
    from transformers.cache_utils import DynamicCache

    def _keys(c):
        return c.layers[0].keys if hasattr(c, "layers") else c.key_cache[0]

    def _run_unit(detach_after_crop: bool):
        torch.manual_seed(0)
        Wp = torch.nn.Parameter(torch.randn(4, 4))                  # stand-in for the ONLY trainable (LoRA A/B)
        opt_t = torch.optim.SGD([Wp], lr=0.1)
        cache = DynamicCache()
        with torch.no_grad():                                       # prefill: doc KV as no-grad leaves
            cache.update(torch.randn(1, 1, 6, 4), torch.randn(1, 1, 6, 4), 0)
        detach_doc_cache(cache)
        n_steps, grads = 0, []
        for step in range(3):                                       # 3 examples share the ONE cache
            newk = torch.randn(1, 1, 2, 4) @ Wp                     # suffix KV depends on the trainable
            cache.update(newk, newk, 0)                             # cat(doc, suffix) → keys carries grad_fn
            (( _keys(cache) ** 2).sum() / 2).backward()             # per-example backward, NO retain_graph
            grads.append(Wp.grad is not None and float(Wp.grad.abs().sum()) > 0)
            n_steps += 1
            if n_steps % 2 == 0:                                    # accum=2 optimizer step
                opt_t.step(); opt_t.zero_grad(set_to_none=True)
            cache.crop(6)
            if detach_after_crop:
                detach_doc_cache(cache)                             # THE FIX
        return grads

    # WITH the fix → each example's graph is independent; grads accumulate across all 3 examples
    assert all(_run_unit(detach_after_crop=True)), "detach_doc_cache must keep per-example graphs independent"
    # WITHOUT the fix → example 2 walks into example 1's freed graph → the reported RuntimeError
    _raised = False
    try:
        _run_unit(detach_after_crop=False)
    except RuntimeError:
        _raised = True
    assert _raised, "shared-cache reuse WITHOUT detach must raise the double-backward RuntimeError"

    # ── Stage-A verdict math on synthetic rows (small n_boot; degenerate-variance-safe) ──
    def rows_go():
        rr = []
        for d in range(30):
            for qi in range(2):
                base = 0.4 if d % 2 else 0.5
                rr.append({"cell": "alr_val", "doc_name": f"d{d}", "qid": f"q{qi}",
                           "gold_on": base + 0.06, "gold_off": base, "v0_on": base + 0.05, "v0_off": base,
                           "col_on": base + 0.01, "col_off": base, "full_on": base, "full_off": base,
                           "strata": {"table": d % 2 == 0, "multipage": d % 3 == 0}})
        return rr

    def mrows(delta=0.0):
        return [{"cell": "mmlongdoc", "doc_name": f"m{d}", "qi": qi, "adapter_on": 0.5 + delta,
                 "frozen_cached": 0.5, "anchored_off": 0.5} for d in range(20) for qi in range(2)]

    res = stage_a_gates(rows_go(), mrows(0.0), n_boot=400)
    assert res["verdict"] == "GO", res
    # each gate individually flipped → NO-GO
    r1 = rows_go()
    for r in r1:
        r["gold_on"] = r["gold_off"] + 0.01                          # conversion below +0.03
    assert stage_a_gates(r1, mrows(), n_boot=400)["gates"]["g1_conversion"]["pass"] is False
    r2 = rows_go()
    for r in r2:
        r["full_on"] = r["full_off"] - 0.05                          # collateral on clean reading
    assert stage_a_gates(r2, mrows(), n_boot=400)["gates"]["g2_no_collateral"]["pass"] is False
    r3 = rows_go()
    for r in r3:
        if r["strata"]["table"]:
            r["gold_on"] = r["gold_off"]                             # table stratum flat → breadth fails
    assert stage_a_gates(r3, mrows(), n_boot=400)["gates"]["g3_breadth"]["pass"] is False
    r4 = rows_go()
    for r in r4:
        r["v0_on"] = r["v0_off"] + 0.01                              # V0 keeps <50% of the gold-mask gain
    g4 = stage_a_gates(r4, mrows(), n_boot=400)["gates"]["g4_v0_transfer"]
    assert g4["pass"] is False and g4["frac"] is not None and g4["frac"] < 0.5
    r5 = rows_go()
    for r in r5:
        r["col_on"] = r["col_off"] + 0.05                            # gain transfers to ColQwen2 pages → wrapper
    assert stage_a_gates(r5, mrows(), n_boot=400)["gates"]["g5_fairness"]["pass"] is False
    assert stage_a_gates(rows_go(), mrows(-0.05), n_boot=400)["gates"]["g6_mmld_no_regression"]["pass"] is False
    assert stage_a_gates(rows_go(), mrows(-0.05), n_boot=400)["verdict"] == "NO-GO"

    # ── terminating example construction: bounded candidate pool, capacity-shortfall path ──
    rng_t = random.Random(0)
    tr_u = [{"doc": "d", "sig": "s", "n_pages": 5, "queries": [{"qid": "q0"}, {"qid": "q1"}]}]  # 2q × 3 slots = 6
    cand = [(rng_t.random() ** (1.0 / max(1, u["n_pages"])), u, q, k)
            for u in tr_u for q in u["queries"] for k in range(MAX_VARIANTS)]
    assert len(cand) == 6                                            # bounded: never spins
    cand.sort(key=lambda c: -c[0])
    assert len(cand[:100]) == 6, "capacity < target must take ALL available, not loop"
    # ES weighting biases toward higher n_pages (probabilistic; check the expected selection over trials)
    hi, lo = {"n_pages": 20}, {"n_pages": 2}
    wins = sum((random.Random(s).random() ** (1.0 / 20)) > (random.Random(s + 7).random() ** (1.0 / 2))
               for s in range(400))
    assert wins > 200, "higher-page units should be preferred more often than not"

    # ── LDU screen: format-insensitive rescore (relaxed ≥ strict; content errors NEVER rescued) ──
    it_s = {"task": "docqa", "answer": "North America", "answer_format": "String"}
    tr_raw = 'evidence: <page_id>2</page_id> "digital sales"\nanswer: The region was North America'
    st_s, rx_s = score_ldu(it_s, tr_raw, parse_trace=True)
    assert 0.0 < st_s < 1.0 and rx_s == 1.0                          # verbose String: F1 < 1, containment = 1
    assert score_ldu(it_s, "Answer: North America", parse_trace=False) == (1.0, 1.0)   # clean: relaxed == strict
    assert score_ldu(it_s, "Answer: Europe", parse_trace=False) == (0.0, 0.0)          # wrong content: no rescue
    it_i = {"task": "docqa", "answer": "42", "answer_format": "Integer"}
    assert score_ldu(it_i, "answer: roughly 42 million units", parse_trace=True) == (1.0, 1.0)  # extraction-based
    assert score_ldu(it_i, "answer: roughly 41", parse_trace=True) == (0.0, 0.0)
    it_l = {"task": "docqa", "answer": json.dumps(["alpha beta", "9"]), "answer_format": "List"}
    assert score_ldu(it_l, "answer: we saw alpha beta and also 9 cases", parse_trace=True)[1] == 1.0
    assert ldu_containment("North America", "String", "The North America region.") == 1.0  # case/punct/articles
    assert ldu_containment("North America", "String", "america north") == 0.0
    for raw_ in (tr_raw, "Answer: North America", "Answer: Europe", "answer: 42", ""):
        a_, b_ = score_ldu(it_s, raw_, parse_trace=True)
        assert b_ >= a_, "relaxed must NEVER fall below strict"

    # ── LDU cached baselines: the 80-doc / 463-query longdocurl DEV cell, the frozen mandate numbers ──
    cb = _cached_ldu_baselines()
    assert len(cb) == 463 and len({dn for dn, _ in cb}) == 80
    assert all(v.get("rf") is not None and v.get("full") is not None and v.get("oracle") is not None
               and v.get("paqkv_cached") is not None for v in cb.values())
    assert abs(sum(v["rf"] for v in cb.values()) / len(cb) - 0.5124) < 5e-4          # ColQwen2 rf (mandate)
    assert abs(sum(v["paqkv_cached"] for v in cb.values()) / len(cb) - 0.5315) < 5e-4  # topup paqkv@5%

    # ── LDU verdict math on synthetic rows (BEAT flip, adversarial imputation, complete-case, crosscheck) ──
    def lrows(d_rf=0.10, d_anch=0.05, d_bare=0.08):
        rr = []
        for di in range(24):
            base = 0.3 if di % 2 else 0.5
            for qi in range(2):
                rr.append({"cell": "longdocurl", "doc_name": f"L{di}", "qi": qi,
                           "adapter_on": base + d_rf, "adapter_on_rx": base + d_rf + 0.02,
                           "anchored_off": base + d_rf - d_anch, "anchored_off_rx": base + d_rf - d_anch,
                           "bare": base + d_rf - d_bare, "bare_rx": base + d_rf - d_bare,
                           "paqkv_cached": base + d_rf - d_bare, "rf": base,
                           "full": base + 0.03, "oracle": base + 0.1})
        return rr

    gl = ldu_gates(lrows(), n_boot=400)
    assert gl["verdict"] == "BEAT" and gl["comparisons"]["mandate_strict"]["lb95"] > 0
    assert abs(gl["comparisons"]["mandate_strict"]["delta"] - 0.10) < 1e-9
    assert abs(gl["comparisons"]["mandate_relaxed"]["delta"] - 0.12) < 1e-9          # adapter-side headroom
    assert abs(gl["comparisons"]["beyond_anchors_strict"]["delta"] - 0.05) < 1e-9
    assert abs(gl["comparisons"]["vs_bare_strict"]["delta"] - 0.08) < 1e-9
    assert abs(gl["comparisons"]["vs_bare_cached"]["delta"] - 0.08) < 1e-9
    assert abs(gl["comparisons"]["anchors_only"]["delta"] - 0.03) < 1e-9
    assert gl["crosscheck_bare_vs_cached_topup"]["exact_agree_frac"] == 1.0
    assert gl["means"]["rf"]["n"] == 48 and abs(gl["means"]["oracle"]["mean"] - 0.5) < 1e-9
    assert ldu_gates(lrows(d_rf=-0.05), n_boot=400)["verdict"] == "NO-BEAT"
    ri = lrows()
    ri[0] = {k: (None if k in ("adapter_on", "adapter_on_rx", "anchored_off", "anchored_off_rx",
                               "bare", "bare_rx") else v) for k, v in ri[0].items()}
    gi = ldu_gates(ri, n_boot=400)
    assert gi["n_adapter_imputed_zero"] == 1
    assert gi["comparisons"]["mandate_strict"]["n_q"] == len(ri)                     # imputed 0, still COUNTED
    assert gi["comparisons"]["beyond_anchors_strict"]["n_q"] == len(ri) - 1          # complete-case drops it
    assert gi["comparisons"]["mandate_strict"]["delta"] < gl["comparisons"]["mandate_strict"]["delta"]

    # ── deterministic eval specs + seeds ──
    s1, s2 = eval_gold_spec("d", "s", "q1"), eval_gold_spec("d", "s", "q1")
    assert s1 == s2 and VIS_LO <= s1["v"] <= VIS_HI
    assert eval_gold_spec("d", "s", "q2") != s1
    assert _sha_int("a") == _sha_int("a") != _sha_int("b")
    assert _unit_sig("d", ["p1", "p2"]) != _unit_sig("d", ["p1"])

    # ── anchored renderer: anchors in the ALWAYS-VISIBLE scaffold, one per page, image count preserved ──
    fake = {"doc": "docx", "sig": "sig0", "n_pages": 3, "page_ids": ["a", "b", "c"],
            "queries": []}
    item = unit_item(fake, "What?", "x")
    txt, imgs, _q, sysp = render_alr_context(item, [0, 1, 2])
    assert txt.count("<image>") == 3 and len(imgs) == 3 and sysp == "Answer:"
    for n in (1, 2, 3):
        assert f"<page_id>{n}</page_id>" in txt
    txt2, imgs2, _, _ = render_alr_context(item, [2])
    assert txt2.count("<image>") == 1 and "<page_id>3</page_id>" in txt2 and "<page_id>1</page_id>" not in txt2

    print("paqc_alr_train selftest: OK (split/clean-pool vs manifest; trace round-trip + struct boundary + "
          "multi-hop/absent-hop; quote/hard-neg/table heuristics; all 5 curriculum masks + evidence-equivalent "
          "pairs + gold-insert anneal + visibility floor; HARD page-window cap [120p→≤16, gold-centered, "
          "deterministic] + remap_pages; PHYSICAL per-page downscale to token budget + PIL interleave; "
          "ColQwen2 budget match; weighted-CE/span-CE/loc-KL/sym-KL + anneal; shared-cache graph independence "
          "[3-example unit, accum=2; raises WITHOUT detach]; all 6 Stage-A gates GO/NO-GO flips; LDU relaxed "
          "rescore [containment floor, never below strict, no content rescue] + cached 80-doc baselines "
          "[rf≈0.5124, paqkv≈0.5315] + ldu_gates BEAT/NO-BEAT + adversarial imputation + crosscheck; "
          "deterministic specs; anchored renderer)")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# driver — never touches .haste_gpu.lock; never reads the sealed research/paqb_fresh_pin.json
# ════════════════════════════════════════════════════════════════════════════════════════════════

def main():
    os.chdir(_REPO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build-data", action="store_true", dest="build_data")
    ap.add_argument("--no-stage-images", action="store_true", dest="no_stage")
    ap.add_argument("--target-examples", type=int, default=2600, dest="target_examples")
    ap.add_argument("--min-pages-train", type=int, default=MIN_PAGES_TRAIN, dest="min_pages_train",
                    help="min n_pages for a TRAIN unit (default 4 = long-doc regime over the fetched "
                         "DUDE+MP-DocVQA-train pool; use 2 to reproduce the old val-only mini corpus)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--variant", choices=("alr", "ansonly"), default="alr")
    ap.add_argument("--lr", type=float, default=ALLOWED_LRS[0])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--no-resume", action="store_true", dest="no_resume")
    ap.add_argument("--target-tokens", type=int, default=TRAIN_TARGET_TOKENS, dest="target_tokens")
    ap.add_argument("--loc-weight", type=float, default=LOC_WEIGHT_DEFAULT, dest="loc_weight",
                    help="λ_loc anneal ceiling; 0 (default) = L_loc OFF for the mini (SDPA, no eager capture). "
                         ">0 needs a memory-efficient L_loc reimpl (FULL training only).")
    ap.add_argument("--max-examples", type=int, default=None, dest="max_examples")
    ap.add_argument("--max-units", type=int, default=None, dest="max_units",
                    help="checkpoint + EXIT after N units THIS process (fresh-process-segment safeguard); "
                         "--resume continues from the last unit")
    ap.add_argument("--limit-docs", type=int, default=None, dest="limit_docs")
    ap.add_argument("--colqwen-scores", action="store_true", dest="colqwen")
    ap.add_argument("--stage-a-eval", action="store_true", dest="stage_a_eval")
    ap.add_argument("--ckpt", type=str, default=_ckpt_path("alr", ALLOWED_LRS[0]))
    ap.add_argument("--control-ckpt", type=str, default=None, dest="control_ckpt")
    ap.add_argument("--parts", type=str, default="arms,mmld",
                    help="stage-a-eval parts: arms,mmld,ldu (ldu = the longdocurl DEV mandate screen; "
                         "writes ONLY research/paq_alr/ldu_screen_raw.jsonl, never stage_a_eval.json)")
    ap.add_argument("--ldu-skip-bare", action="store_true", dest="ldu_skip_bare",
                    help="ldu: skip the fresh bare-frozen phase-B decodes (halves prefills; the verdict then "
                         "uses ONLY the cached topup paqkv per-query accuracy for the bare comparison)")
    ap.add_argument("--stage-a-verdict", action="store_true", dest="stage_a_verdict")
    ap.add_argument("--ldu-verdict", action="store_true", dest="ldu_verdict")
    ap.add_argument("--n-boot", type=int, default=10000, dest="n_boot")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.build_data:
        build_data(target_examples=args.target_examples, seed=args.seed, stage_images=not args.no_stage,
                   min_pages_train=args.min_pages_train); return
    if args.train:
        train(args.variant, args.lr, epochs=args.epochs, resume=not args.no_resume,
              target_tokens=args.target_tokens, limit_docs=args.limit_docs,
              max_examples=args.max_examples, loc_weight=args.loc_weight,
              max_units=args.max_units); return
    if args.colqwen:
        colqwen_scores(limit_docs=args.limit_docs); return
    if args.stage_a_eval:
        stage_a_eval(args.ckpt, control_ckpt=args.control_ckpt, parts=tuple(args.parts.split(",")),
                     limit_docs=args.limit_docs, target_tokens=args.target_tokens,
                     ldu_run_bare=not args.ldu_skip_bare); return
    if args.stage_a_verdict:
        stage_a_verdict(n_boot=args.n_boot); return
    if args.ldu_verdict:
        ldu_verdict(n_boot=args.n_boot); return
    ap.error("pass --selftest | --build-data | --train | --colqwen-scores | --stage-a-eval | "
             "--stage-a-verdict | --ldu-verdict")


if __name__ == "__main__":
    main()
