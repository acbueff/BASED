#!/usr/bin/env python3
"""Official RULER-compatible evaluation for HASTE — PAPER-GRADE writer.

Implements four RULER task categories using official task definitions
(Hsieh et al., 2024, "RULER: What's the Real Context Size of Your
Long-Context Language Models?"):

  1. Single NIAH (S-NIAH): One needle, retrieve value
  2. Multi-key NIAH (MK-NIAH): Multiple needles with different keys, query one
  3. Multi-value NIAH (MV-NIAH): One key with multiple values, retrieve all
  4. Variable tracking (VT): Chain of variable assignments

Uses official RULER needle template format:
  "The special magic {city_name} number is: {number}."

Evaluation: generation-based string matching, not first-token logits.
Conditions tested: truncation, full, haste, snapkv, bm25, sbert, llmlingua

Artifact contract (REV_2026-06-22_06 BLOCKERs; mirrors scripts/eval_selector_panel_w1.py):
  - a flat `per_trial` array (one record per task/condition/seed/trial, stable trial_index
    so paired tests align) — see evaluation/paper_artifact.py
  - a DEC9-complete `_meta` provenance stamp
  - `--out` with no-clobber by default (`--force` to overwrite)
  - ALL aggregates derived from the saved per_trial array (never a discarded `scores` list)

The 18K input cap that silently truncated full-context / SnapKV is lifted: `--max-input-tokens`
defaults to 0 (no cap). Any cap is recorded per-trial (`input_capped`, `n_input_tokens`) so a
"32K" run can never be silently 18K (REV_2026-06-22_06 §6, O4).

Usage:
    python scripts/eval_ruler_official.py --out paper_results_ruler_official.json
    python scripts/eval_ruler_official.py --context-lengths 16384,32768 --conditions full,haste
    python scripts/eval_ruler_official.py --smoke          # tiny: 1 seed, n=1, 4K only
"""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.paper_artifact import (
    git_commit, now_iso, resolve_out_path, write_artifact, rederive_check,
)

HASTE_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda"
DTYPE = torch.bfloat16
BASE_MODEL_ID = os.environ.get("HASTE_BASE_MODEL", "Qwen/Qwen2.5-1.5B")  # HASTE_BASE_MODEL override (3B probe); unset -> 1.5B
PG19_DATASET_ID = "emozilla/pg19"
PG19_SPLIT = "test"          # eval split (leak-free per F17; train scripts use `train`)
PG19_BACKGROUND = "pg19"     # RULER runs a single background; BABILong is the dual-background writer
CHUNK_SIZE = 2048

# Official RULER city-type needle keys (from the RULER paper/repo)
RULER_CITY_NAMES = [
    "Pittsburgh", "New York", "San Francisco", "Chicago", "Seattle",
    "Phoenix", "Dallas", "Houston", "Denver", "Boston",
    "Atlanta", "Miami", "Detroit", "Minneapolis", "Portland",
    "Philadelphia", "Nashville", "Austin", "Cincinnati", "Milwaukee",
]

# Variable names for variable tracking task
VAR_NAMES = [f"V{i}" for i in range(1, 21)]

DEFAULT_CONTEXT_LENGTHS = [4096, 8192, 16384]
DEFAULT_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]
DEFAULT_MAX_EXAMPLES = 20
DEFAULT_TASKS = "s_niah,mk_niah,mv_niah,vt"
DEFAULT_CONDITIONS = "truncation,full,haste"
DEFAULT_SEEDS = [42, 137, 2024]

# M1 (DEC15): boundary-overlap selection. When > 0, the SELECTION scoring window for chunk c is
# left-extended by this many tokens into chunk c-1, so a needle straddling the c-1/c boundary (whose
# answer's leading token sits at the start of chunk c with no in-chunk left context) is scored WITH that
# context and survives top-k. forward_chunk still processes the C-token chunk (state/gist); merge_buffer
# dedups overlap-region positions. Default 0 = byte-identical to the pre-M1 path.
SELECTION_OVERLAP = 0

# ── O16 dissociation cue (REQ T3-1): the M0-isolation probe ──────────────────────────────────────
# A within-chunk COMPRESSIBLE long-range cue = a random 5-digit number stated ONCE (intro) then REPEATED
# verbatim ~DISSOC_D_TARGET tokens later in the SAME 2048-chunk. The SECOND occurrence is long-range
# predictable (induction over the intro) ⇒ surprise_local HIGH, surprise_full LOW ⇒ TIE SHOULD rank it.
# The needle VALUE is a random number stated ONCE ⇒ incompressible ⇒ surprise_local≈surprise_full ⇒
# TIE≈0. Same template / length / number-type / haystack-competition → the dissociation varies ONLY
# compressibility (single vs repeated). d ∈ (W_max=256, CHUNK_SIZE). M0 attribution is LICENSED only if
# (cue FIRES) ∧ (value does NOT) — the conjunction is evaluated in analyze_surprise_probe.py.
DISSOCIATION = False
DISSOC_D_TARGET = 512        # intro→repeat distance (tokens): > the swept W_max=256, < CHUNK_SIZE
DISSOC_MARGIN = 16           # keep the whole block off the 2048-chunk edges

# M1 (DEC15): HASTE position scheme. "inherited_rope" = default; "compact" (n_sink=0) is the verified
# documented-NULL ablation arm (bit-identical to inherited_rope → must reproduce the overlap=0 result).
HASTE_POSITION_SCHEME = "inherited_rope"

# M2 (DEC15 / C3): contiguous block selection. None = legacy flat top-k (byte-identical to the
# pre-M2 path → F21/O11/M1 reproduce). An int (64) runs the `block`/`learned-block` arm: the
# selector's EXISTING per-token logits are mean-pooled into 64-token blocks (no retrain), top-4
# blocks (= max_retained//64) kept, and the re-encode runs under the F18-safe block-causal mask.
HASTE_BLOCK_SIZE = None
HASTE_SCORER_CKPT = None   # M3a (H1): override the learned scorer ckpt (e.g. generic-downstream headline); None = clean.pt
HASTE_STRATEGY = "learned" # Direction B (Arm A): TokenRetainer strategy. "learned" = the M3a path (loads a
                           # scorer ckpt). "surprise" = label-free per-chunk BASE-forward NTP loss (no scorer);
                           # mirrors --scorer-ckpt as the Arm-A invocation knob (REQ R3-7).
HASTE_TIE_W = 128          # O16 (REQ T2-4): banded-local window W for strategy="tie". FROZEN at 128 for the
                           # headline; the {64,256} band-robustness guard is swept in the Step-1 probe. W is
                           # NOT NIAH-tuned (a convenience recency-window proxy; positive claims scoped to it).

# M1 (DEC15): artifact milestone tag (e.g. "M1") — set via --milestone so EVERY arm (incl. overlap0) is
# stamped and the verifier's fail-closed M1 checks run on each. None for ordinary RULER runs.
MILESTONE = None

# Budgets (recorded in `_meta`)
HASTE_K_RETAINED = 256
HASTE_STATE_TOKENS = 64
HASTE_REENCODE_LAYERS = 14
SNAPKV_BUDGET = 2048
SNAPKV_WINDOW = 64
RETRIEVAL_TOP_K = 3
RETRIEVAL_CHUNK_SIZE = 512
LLMLINGUA_TARGET_TOKEN = 2048

# ── PG19 haystack loading ──

def load_pg19_docs(tokenizer, num_docs=30, min_token_len=20000):
    """Load PG19 docs as token-id lists, each with >= min_token_len tokens.

    `min_token_len` MUST be >= the largest requested context length (+ needle/query margin) so a
    32K row is never silently built from a shorter document (REV_2026-06-23_01 F1). Fails closed if
    fewer than `num_docs` long-enough documents are found.
    """
    import socket
    _orig = socket.getaddrinfo
    def _ipv4(host, port, family=0, type=0, proto=0, flags=0):
        return _orig(host, port, socket.AF_INET, type, proto, flags)
    socket.getaddrinfo = _ipv4

    from datasets import load_dataset
    ds = load_dataset(PG19_DATASET_ID, split=PG19_SPLIT, streaming=True)
    docs = []
    scanned = 0
    for example in ds:
        scanned += 1
        # Cheap char prefilter (~3-4 chars/token) before the expensive tokenize.
        if len(example["text"]) < min_token_len * 3:
            continue
        ids = tokenizer.encode(example["text"], add_special_tokens=False)
        if len(ids) >= min_token_len:
            docs.append(ids)
        if len(docs) >= num_docs:
            break
        if scanned > 5000:
            break

    socket.getaddrinfo = _orig
    if len(docs) < num_docs:
        raise RuntimeError(
            f"FAIL-CLOSED: found only {len(docs)}/{num_docs} PG19 docs with >= {min_token_len} "
            f"tokens (need them so context lengths up to the 32K request are genuine, not truncated)")
    return docs


def build_haystack(docs, target_len, rng):
    """Build a haystack of exactly target_len tokens from PG19 documents.

    Returns (haystack_ids, doc_idx, start). Fails closed if the drawn doc is shorter than the
    target (the loader guarantees it is not — this guards against a regression in that guarantee).
    """
    doc_idx = int(rng.integers(len(docs)))
    doc = docs[doc_idx]
    if len(doc) < target_len:
        raise RuntimeError(f"FAIL-CLOSED: doc {doc_idx} has {len(doc)} tokens < target {target_len}")
    start = int(rng.integers(max(1, len(doc) - target_len)))
    return list(doc[start:start + target_len]), doc_idx, start


# ── Official RULER data generation ──
# Each trial carries `selection` (doc_idx + start) so the haystack draw is reproducible from
# the JSON alone given (dataset_id, split, seed).

def _value_span_in_needle(tokenizer, city, needle_abs_start, needle_ids):
    """Absolute token span of the VALUE within a needle 'The special magic {city} number is: {V}.'
    (REQ R3-11 answer-token atomic event: the gold value tokens). The value occupies the needle
    tokens AFTER the shared prefix 'The special magic {city} number is: '. Robust to BPE boundary
    merges: only trusts the prefix length if encode(prefix) is an exact prefix of needle_ids; else
    falls back to the whole needle span (recorded so the analyzer can see the fallback). Returns
    ([start, end], exact_bool)."""
    prefix = f"The special magic {city} number is: "
    plen = len(tokenizer.encode(prefix, add_special_tokens=False))
    pref_ids = tokenizer.encode(prefix, add_special_tokens=False)
    exact = (plen < len(needle_ids) and list(needle_ids[:plen]) == list(pref_ids))
    start = needle_abs_start + (plen if exact else 0)
    return [int(start), int(needle_abs_start + len(needle_ids))], bool(exact)


def _cue_sentence(cue_city, cue_number):
    """The dissociation cue sentence — the SAME template as a needle so the ONLY difference between the
    cue's value and the real needle's value is compressibility (the cue value is REPEATED; T3-1)."""
    return f"The special magic {cue_city} number is: {cue_number}."


def _pick_cue(rng, exclude_cities, exclude_numbers):
    """Pick a cue (city, number) DISTINCT from every needle's city/number (so the cue never collides with
    the queried needle). Returns (cue_city:str, cue_number:str)."""
    cands = [c for c in RULER_CITY_NAMES if c not in set(exclude_cities)]
    cue_city = str(cands[rng.integers(len(cands))]) if cands else str(RULER_CITY_NAMES[rng.integers(len(RULER_CITY_NAMES))])
    cue_number = str(rng.integers(10000, 99999))
    while cue_number in set(exclude_numbers):
        cue_number = str(rng.integers(10000, 99999))
    return cue_city, cue_number


def _build_cue_block(tokenizer, gap_prose_ids):
    """Return the GAP token list sizing a cue block so the intro→repeat distance ≈ DISSOC_D_TARGET.
    (The intro/cue sentences are encoded by the caller; d = len(cue_ids) + len(gap) by construction,
    so gap_len = DISSOC_D_TARGET − len(cue_ids).)"""
    return list(gap_prose_ids)


def _chunk_aligned_insert(haystack, block, ctx_len, rng, depth, exclude_spans=()):
    """Insert `block` into `haystack` so the WHOLE block lies inside ONE 2048-chunk of the FINAL
    (post-insert) context, near relative `depth`, fully inside [0, ctx_len), and WITHOUT splitting any
    span in `exclude_spans` (existing needle spans, abs coords in `haystack`). Returns (full, p) with the
    block at final positions [p, p+len(block)). Fail-closed (RuntimeError) if it cannot place the block.
    The chunk grid is fixed at multiples of CHUNK_SIZE in the FINAL sequence; insertion at index p shifts
    only tokens at >= p, so the block occupies [p, p+L) and `p % CHUNK_SIZE + L <= CHUNK_SIZE` ⇒ no straddle."""
    L = len(block)
    if L > CHUNK_SIZE - 2 * DISSOC_MARGIN:
        raise RuntimeError(f"dissociation block ({L}) too long for one {CHUNK_SIZE}-chunk")
    n_full = ctx_len // CHUNK_SIZE
    if n_full < 2:
        raise RuntimeError(f"ctx_len {ctx_len} too small for a chunk-aligned dissociation cue")
    o_hi = CHUNK_SIZE - L - DISSOC_MARGIN

    def _ok(p):
        if p + L > ctx_len or p > len(haystack):
            return False
        # not strictly inside any needle (would split it); a needle at >= p shifts cleanly.
        for s, e in exclude_spans:
            if s < p < e:
                return False
        return True

    k = min(max(1, int(round(depth * (n_full - 1)))), n_full - 1)
    while k >= 1:
        for _ in range(64):                                  # bounded retries per candidate chunk
            o = int(rng.integers(DISSOC_MARGIN, o_hi + 1))
            p = k * CHUNK_SIZE + o
            if _ok(p):
                full = list(haystack[:p]) + list(block) + list(haystack[p:])
                assert (p // CHUNK_SIZE) == ((p + L - 1) // CHUNK_SIZE), "block straddles a chunk boundary"
                return full, p
        k -= 1
    raise RuntimeError("could not place a chunk-aligned dissociation block within ctx_len")


def _dissociation_block_spans(tokenizer, cue_city, cue_number, gap_ids, needle_city=None, needle_ids=None):
    """Build a dissociation block = INTRO + GAP + CUE [+ NEEDLE] and return
    (block, (cue_value_span_rel, cue_exact), (needle_value_span_rel, needle_exact)|None, d). All spans are
    RELATIVE to block start. INTRO==CUE=='The special magic {cue_city} number is: {cue_number}.'; d =
    intro-value→cue-value distance (= len(cue_ids)+len(gap) by construction). The needle, if given, is
    appended (s_niah: cue-value and needle-value land adjacent ⇒ matched depth)."""
    cue_sent = _cue_sentence(cue_city, cue_number)
    cue_ids = tokenizer.encode(cue_sent, add_special_tokens=False)
    intro_vspan, _ = _value_span_in_needle(tokenizer, cue_city, 0, cue_ids)      # within the intro
    cue_off = len(cue_ids) + len(gap_ids)
    cue_vspan_rel, cue_exact = _value_span_in_needle(tokenizer, cue_city, cue_off, cue_ids)
    block = list(cue_ids) + list(gap_ids) + list(cue_ids)
    needle_ret = None
    if needle_ids is not None:
        needle_off = len(block)
        block = block + list(needle_ids)
        nvs, nex = _value_span_in_needle(tokenizer, needle_city, needle_off, needle_ids)
        needle_ret = (nvs, nex)
    d = cue_vspan_rel[0] - intro_vspan[0]
    return block, (cue_vspan_rel, cue_exact), needle_ret, int(d)


def generate_s_niah(docs, tokenizer, rng, ctx_len, depth, n):
    """Single NIAH: one needle, retrieve its value."""
    trials = []
    for _ in range(n):
        city = RULER_CITY_NAMES[rng.integers(len(RULER_CITY_NAMES))]
        number = str(rng.integers(10000, 99999))

        needle = f"The special magic {city} number is: {number}."
        query = (f"What is the special magic {city} number? "
                 f"The special magic {city} number is: ")

        needle_ids = tokenizer.encode(needle, add_special_tokens=False)
        query_ids = tokenizer.encode(query, add_special_tokens=False)

        haystack, doc_idx, start = build_haystack(docs, ctx_len, rng)

        if DISSOCIATION:
            # O16 (T3-1): co-inject a COMPRESSIBLE cue (random number stated then REPEATED d apart in the
            # SAME chunk) as ONE block INTRO+GAP+CUE+NEEDLE — cue-value and needle-value land adjacent
            # (matched depth/length/competition); the ONLY difference is the cue value is repeated.
            cue_city, cue_number = _pick_cue(rng, [city], {number})
            cue_ids = tokenizer.encode(_cue_sentence(cue_city, cue_number), add_special_tokens=False)
            gap_len = max(1, DISSOC_D_TARGET - len(cue_ids))
            mid = len(haystack) // 3
            gap_ids = _build_cue_block(tokenizer, haystack[mid:mid + gap_len])
            block, (cue_vrel, cue_exact), needle_ret, d = _dissociation_block_spans(
                tokenizer, cue_city, cue_number, gap_ids, needle_city=city, needle_ids=needle_ids)
            assert 256 < d < CHUNK_SIZE, f"dissociation d={d} not in (256, {CHUNK_SIZE})"
            val_vrel, val_exact = needle_ret
            # FAIL-CLOSED (red-team SPAN-EXACT): a BPE-boundary fallback (exact=False) inflates the value
            # span to the WHOLE needle sentence, making the incompressible value span as large/templated as
            # the compressible cue span → confounds the dissociation (varies more than compressibility).
            # The dissociation requires BOTH spans to be exactly the random-number token(s).
            assert cue_exact and val_exact, (
                f"dissociation tokenization not exact (cue_exact={cue_exact}, val_exact={val_exact}); "
                f"re-draw — the value/cue span must be precisely the number, not the whole sentence.")
            full_pre, p = _chunk_aligned_insert(haystack, block, ctx_len, rng, depth)
            full_ids = full_pre[:ctx_len] + query_ids
            cue_vspan = [p + cue_vrel[0], p + cue_vrel[1]]
            val_vspan = [p + val_vrel[0], p + val_vrel[1]]
            needle_off = len(block) - len(needle_ids)
            needle_span_abs = [p + needle_off, p + needle_off + len(needle_ids)]
            # fail-closed: cue + value survive truncation AND sit in the SAME 2048-chunk (else d-blindness
            # confounds M0 — the chunk's per-chunk TIE forward must see the cue intro AND the cue repeat).
            assert val_vspan[1] <= ctx_len and cue_vspan[1] <= ctx_len, "dissociation spans truncated"
            assert (cue_vspan[0] // CHUNK_SIZE) == (val_vspan[0] // CHUNK_SIZE), "cue/value not co-chunked"
            assert (p // CHUNK_SIZE) == ((p + len(block) - 1) // CHUNK_SIZE), "cue intro/repeat not co-chunked"
            trials.append({
                "full_ids": full_ids, "query_ids": query_ids,
                "ctx_len": ctx_len, "depth": depth, "answers": [number],
                "task": "s_niah",
                "meta": {"city": city, "number": number,
                         "dissociation": {"cue_city": cue_city, "cue_number": cue_number, "d": d}},
                "selection": {"doc_idx": doc_idx, "doc_start": start, "insert_pos": p,
                              "needle_span": needle_span_abs,
                              "answer_value_spans": [val_vspan], "answer_value_exact": [val_exact],
                              # T3-1: the COMPRESSIBLE cue value span (the SECOND, repeated occurrence).
                              "answer_cue_spans": [cue_vspan], "answer_cue_exact": [cue_exact],
                              "cue_meta": {"cue_city": cue_city, "cue_number": cue_number, "d": int(d),
                                           "block_start": int(p), "block_len": int(len(block))}},
            })
            continue

        insert_pos = int(depth * (len(haystack) - len(needle_ids)))
        insert_pos = max(1, min(insert_pos, len(haystack) - len(needle_ids) - 1))

        full_ids = haystack[:insert_pos] + needle_ids + haystack[insert_pos:]
        full_ids = full_ids[:ctx_len] + query_ids
        _vspan, _vexact = _value_span_in_needle(tokenizer, city, insert_pos, needle_ids)

        trials.append({
            "full_ids": full_ids, "query_ids": query_ids,
            "ctx_len": ctx_len, "depth": depth, "answers": [number],
            "task": "s_niah",
            "meta": {"city": city, "number": number},
            "selection": {"doc_idx": doc_idx, "doc_start": start, "insert_pos": insert_pos,
                          # M2/R5: needle's ABSOLUTE span in the (post-truncation, pre-query) context,
                          # for the own-64-block-boundary-bisection KILL check (analyze_m2_block.py).
                          "needle_span": [insert_pos, insert_pos + len(needle_ids)],
                          # R3-11 probe: the gold VALUE token span(s) + exact/fallback flag (code r2 NIT:
                          # a high fallback rate would silently depress P_probe; the analyzer logs it).
                          "answer_value_spans": [_vspan], "answer_value_exact": [_vexact]},
        })
    return trials


def generate_mk_niah(docs, tokenizer, rng, ctx_len, num_keys, n):
    """Multi-key NIAH: multiple needles with different city keys, query one."""
    trials = []
    for _ in range(n):
        cities = list(rng.choice(RULER_CITY_NAMES, size=num_keys, replace=False))
        numbers = [str(rng.integers(10000, 99999)) for _ in range(num_keys)]
        target_idx = int(rng.integers(num_keys))

        needles = [f"The special magic {c} number is: {nm}."
                   for c, nm in zip(cities, numbers)]
        needle_id_lists = [tokenizer.encode(nd, add_special_tokens=False) for nd in needles]

        haystack, doc_idx, start = build_haystack(docs, ctx_len, rng)
        # Track each needle's start as a MARKER object so that re-insertions of later needles
        # (which mutate haystack length to the LEFT) shift earlier markers automatically: we
        # record the insertion index and re-derive the final position by counting tokens before it.
        # Simpler + exact: insert, then recover absolute spans by scanning for each needle's id-run.
        needle_starts = []  # absolute start index in the (pre-truncation) haystack, per needle i
        for i, n_ids in enumerate(needle_id_lists):
            d = (i + 1) / (num_keys + 1)
            pos = int(d * (len(haystack) - len(n_ids)))
            pos = max(1, pos)
            # shift any already-recorded start at or after `pos` by the inserted length
            needle_starts = [s + len(n_ids) if s >= pos else s for s in needle_starts]
            needle_starts.append(pos)
            haystack = haystack[:pos] + n_ids + haystack[pos:]

        haystack = haystack[:ctx_len]  # truncation to the FINAL context frame

        # R3-4: record ALL k needle spans in the FINAL POST-TRUNCATION coordinate frame.
        # A needle survives truncation iff its full [start, end) lies within [0, ctx_len).
        needle_spans = []
        target_survives = True
        for i, n_ids in enumerate(needle_id_lists):
            s = needle_starts[i]
            e = s + len(n_ids)
            if e <= ctx_len:
                needle_spans.append([int(s), int(e)])
            else:
                # This needle was (partially) truncated. The harness asserts the TARGET survives;
                # a truncated non-target is logged (its span omitted from the list).
                needle_spans.append(None)
                if i == target_idx:
                    target_survives = False
        # Fail-closed: the queried (target) needle MUST survive truncation, else the trial is invalid.
        assert target_survives, (
            f"FAIL-CLOSED: mk_niah target needle {target_idx} truncated out of the {ctx_len}-token "
            f"context (start={needle_starts[target_idx]}, len={len(needle_id_lists[target_idx])}).")
        # Non-target truncations are surfaced (skip/log) but do not invalidate the trial.
        truncated_nontarget = [i for i, sp in enumerate(needle_spans) if sp is None]
        kept_spans = [sp for sp in needle_spans if sp is not None]

        target_city = cities[target_idx]
        query = (f"What is the special magic {target_city} number? "
                 f"The special magic {target_city} number is: ")
        query_ids = tokenizer.encode(query, add_special_tokens=False)
        full_ids = haystack + query_ids
        _mk_vspan = _value_span_in_needle(
            tokenizer, target_city, needle_spans[target_idx][0], needle_id_lists[target_idx])

        trials.append({
            "full_ids": full_ids, "query_ids": query_ids,
            "ctx_len": ctx_len, "depth": -1, "answers": [numbers[target_idx]],
            "task": "mk_niah",
            # cities/numbers (ALL keys, index-aligned to needle_spans_per_key) enable the Tier-B mk de-id
            # transform (deid_mk_niah_trial) to rebuild every surviving needle. Additive metadata.
            "meta": {"num_keys": num_keys, "target_city": str(target_city),
                     "target_idx": target_idx,
                     "cities": [str(c) for c in cities], "numbers": list(numbers)},
            "selection": {
                "doc_idx": doc_idx, "doc_start": start,
                # R3-4: all-k (start,end) in the post-truncation frame; None for truncated needles.
                "needle_spans": kept_spans,
                "needle_spans_per_key": needle_spans,
                "target_idx": target_idx,
                "truncated_nontarget": truncated_nontarget,
                # R3-11 probe: the gold VALUE token span of the QUERIED (target) needle only (+ exact flag).
                "answer_value_spans": [_mk_vspan[0]],
                "answer_value_exact": [_mk_vspan[1]],
            },
        })
    return trials


def generate_mv_niah(docs, tokenizer, rng, ctx_len, num_values, n):
    """Multi-value NIAH: one key with multiple values, retrieve all (recall metric)."""
    trials = []
    for _ in range(n):
        city = RULER_CITY_NAMES[rng.integers(len(RULER_CITY_NAMES))]
        numbers = [str(rng.integers(10000, 99999)) for _ in range(num_values)]

        needles = [f"The special magic {city} number is: {num}." for num in numbers]
        needle_id_lists = [tokenizer.encode(nd, add_special_tokens=False) for nd in needles]

        haystack, doc_idx, start = build_haystack(docs, ctx_len, rng)
        # Track each needle's start; a later insertion to the LEFT shifts earlier starts (mirror mk).
        needle_starts = []
        for i, n_ids in enumerate(needle_id_lists):
            d = (i + 1) / (num_values + 1)
            pos = int(d * (len(haystack) - len(n_ids)))
            pos = max(1, pos)
            needle_starts = [s + len(n_ids) if s >= pos else s for s in needle_starts]
            needle_starts.append(pos)
            haystack = haystack[:pos] + n_ids + haystack[pos:]

        cue_record = None
        if DISSOCIATION:
            # O16 (T3-1): co-inject a COMPRESSIBLE cue (number stated then REPEATED d apart, SAME chunk)
            # as a separate block, chunk-aligned, WITHOUT splitting any value needle; shift needle starts
            # at/after the insertion. Cue uses a city/number distinct from the queried key's values.
            cue_city, cue_number = _pick_cue(rng, [city], set(numbers))
            cue_ids = tokenizer.encode(_cue_sentence(cue_city, cue_number), add_special_tokens=False)
            gap_len = max(1, DISSOC_D_TARGET - len(cue_ids))
            mid = len(haystack) // 5
            gap_ids = _build_cue_block(tokenizer, haystack[mid:mid + gap_len])
            block, (cue_vrel, cue_exact), _, d = _dissociation_block_spans(
                tokenizer, cue_city, cue_number, gap_ids)
            assert 256 < d < CHUNK_SIZE, f"dissociation d={d} not in (256,{CHUNK_SIZE})"
            # FAIL-CLOSED (red-team SPAN-EXACT): the cue value span must be exactly the number token(s).
            assert cue_exact, f"mv dissociation cue tokenization not exact (cue_exact={cue_exact}); re-draw."
            exclude = [(s, s + len(needle_id_lists[i])) for i, s in enumerate(needle_starts)]
            haystack, p = _chunk_aligned_insert(haystack, block, ctx_len, rng, depth=0.5, exclude_spans=exclude)
            needle_starts = [s + len(block) if s >= p else s for s in needle_starts]
            cue_vspan = [p + cue_vrel[0], p + cue_vrel[1]]
            cue_record = {"spans": [cue_vspan], "exact": [cue_exact],
                          "meta": {"cue_city": cue_city, "cue_number": cue_number, "d": int(d),
                                   "block_start": int(p), "block_len": int(len(block))}}

        haystack = haystack[:ctx_len]

        # R3-11 probe: one VALUE span per SURVIVING value (full [start,end) within ctx_len) in the
        # FINAL post-truncation frame; all values are queried (mv recall → union-recall over values).
        # needle_spans/needle_values (surviving, index-aligned) enable the Tier-B mv de-id transform
        # (deid_mv_niah_trial) to rebuild each surviving needle. Additive metadata.
        value_spans, value_exact = [], []
        mv_needle_spans, mv_needle_values = [], []
        for i, n_ids in enumerate(needle_id_lists):
            s = needle_starts[i]
            e = s + len(n_ids)
            if e <= ctx_len:
                _vs, _ve = _value_span_in_needle(tokenizer, city, s, n_ids)
                value_spans.append(_vs)
                value_exact.append(_ve)
                mv_needle_spans.append([int(s), int(e)])
                mv_needle_values.append(numbers[i])
        if DISSOCIATION:
            # the cue must survive truncation + sit in ONE chunk (verified in _chunk_aligned_insert).
            assert cue_record["spans"][0][1] <= ctx_len, "mv dissociation cue truncated"
            # FAIL-CLOSED (red-team MV-CUE-CORRUPTION): the cue insertion shifts needles; if it truncates
            # ALL values the trial is not probe-able (empty answer_value_spans) and the dissociation's
            # value side is undefined. Require >=1 surviving value (union-recall is well-posed over the
            # survivors) AND exact tokenization on every survivor (matched to the cue). The survivor count
            # is recorded for transparency (at the 16-32K D1 cells the ~538-tok shift keeps all 4).
            assert len(value_spans) >= 1, (
                "mv dissociation: ALL values truncated by the cue insertion — value side ill-posed; re-draw.")
            assert all(value_exact), f"mv dissociation value tokenization not exact: {value_exact}; re-draw."
            cue_record["meta"]["n_values_survived"] = len(value_spans)
            cue_record["meta"]["n_values_total"] = num_values

        query = (f"What are all the special magic {city} numbers? "
                 f"List them separated by commas: ")
        query_ids = tokenizer.encode(query, add_special_tokens=False)
        full_ids = haystack + query_ids

        sel = {"doc_idx": doc_idx, "doc_start": start,
               # R3-11 probe: per-value gold VALUE spans (used for union-recall@top-256) + exact flags.
               "answer_value_spans": value_spans, "answer_value_exact": value_exact,
               "needle_spans": mv_needle_spans, "needle_values": mv_needle_values}
        meta = {"num_values": num_values, "city": city}
        if cue_record is not None:
            sel["answer_cue_spans"] = cue_record["spans"]
            sel["answer_cue_exact"] = cue_record["exact"]
            sel["cue_meta"] = cue_record["meta"]
            meta["dissociation"] = {k: cue_record["meta"][k] for k in ("cue_city", "cue_number", "d")}
        trials.append({
            "full_ids": full_ids, "query_ids": query_ids,
            "ctx_len": ctx_len, "depth": -1, "answers": numbers,
            "task": "mv_niah",
            "meta": meta,
            "selection": sel,
        })
    return trials


def generate_vt(docs, tokenizer, rng, ctx_len, chain_len, n):
    """Variable tracking: chain of variable assignments; query the last variable's value."""
    trials = []
    for _ in range(n):
        seed_value = str(rng.integers(10000, 99999))
        var_names = list(rng.choice(VAR_NAMES, size=chain_len, replace=False))

        statements = [f"VAR {var_names[0]} = {seed_value}"]
        for i in range(1, chain_len):
            statements.append(f"VAR {var_names[i]} = {var_names[i-1]}")

        stmt_id_lists = [tokenizer.encode(s, add_special_tokens=False) for s in statements]

        haystack, doc_idx, start = build_haystack(docs, ctx_len, rng)
        for i, s_ids in enumerate(stmt_id_lists):
            d = (i + 1) / (chain_len + 1)
            pos = int(d * (len(haystack) - len(s_ids)))
            pos = max(1, pos)
            haystack = haystack[:pos] + s_ids + haystack[pos:]
        haystack = haystack[:ctx_len]

        target_var = var_names[-1]
        query = (f"What is the value of {target_var}? "
                 f"The value of {target_var} is: ")
        query_ids = tokenizer.encode(query, add_special_tokens=False)
        full_ids = haystack + query_ids

        trials.append({
            "full_ids": full_ids, "query_ids": query_ids,
            "ctx_len": ctx_len, "depth": -1, "answers": [seed_value],
            "task": "vt",
            "meta": {"chain_len": chain_len, "target_var": str(target_var),
                     # E0/A8: all chain variable names (the needle-blind FLOOR arm strips them from the query).
                     "var_names": [str(v) for v in var_names]},
            "selection": {"doc_idx": doc_idx, "doc_start": start},
        })
    return trials


# ── E0/A8 (DEC20) trial-level transforms: RT-8c de-id capacity control + the vt needle-blind FLOOR arm ──

def deid_s_niah_trial(trial, tokenizer):
    """RT-8c capacity control (D6): rebuild an s_niah trial with the needle TEMPLATE replaced by a generic,
    differently-shaped carrier AND the {city} key stripped from BOTH the needle and the query, using the
    CPU-tested pure transforms in evaluation/deid_capacity.py. A head then cannot pass by key-matching NOR by
    recognizing the magic-number sentence SHAPE. Returns (deid_trial, valid); valid=False (fail-closed, D6-3)
    if the value did not survive the de-id -> the assembler marks that cell non-diagnostic. s_niah ONLY: with
    multiple identically-templated needles (mk/mv) the {city} key is the disambiguator, so stripping it makes
    retrieval ill-defined (mirrors eval_m3b_a1's s_niah-only de-id)."""
    from evaluation.deid_capacity import deid_query as _dq, deid_needle as _dn
    assert trial["task"] == "s_niah", "deid_s_niah_trial is s_niah-only (mk/mv de-id ill-defined)"
    m = trial["meta"]
    city, number = m["city"], m["number"]
    orig_needle = f"The special magic {city} number is: {number}."
    orig_query = f"What is the special magic {city} number? The special magic {city} number is: "
    deid_ntext, ok = _dn(orig_needle, city, number)               # generic carrier, key dropped, value kept
    deid_qtext = _dq(orig_query, city)                            # key -> "the marked location"
    deid_nids = tokenizer.encode(deid_ntext, add_special_tokens=False)
    deid_qids = tokenizer.encode(deid_qtext, add_special_tokens=False)
    q_ids = trial["query_ids"]
    ctx = trial["full_ids"][:len(trial["full_ids"]) - len(q_ids)]  # haystack+needle (pre-query)
    s, e = trial["selection"]["needle_span"]
    new_ctx = ctx[:s] + deid_nids + ctx[e:]                       # swap the needle tokens for the de-id carrier
    t = {**trial, "full_ids": new_ctx + deid_qids, "query_ids": deid_qids}
    t["selection"] = {**trial["selection"], "needle_span": [s, s + len(deid_nids)]}
    t["meta"] = {**m, "deid": True, "deid_valid": bool(ok)}
    return t, bool(ok)


def _replace_needle_spans(ctx, span_newids):
    """Replace multiple non-overlapping [s,e) spans in `ctx` with new token-id lists, ascending order.
    `span_newids`: list of ((s, e), new_ids). Returns (new_ctx, new_spans) with new_spans[i] = the i-th
    replacement's [start, end) in the REBUILT frame (lengths may differ, later spans shift)."""
    out, new_spans, prev = [], [], 0
    for (s, e), nid in span_newids:
        assert s >= prev, f"_replace_needle_spans: spans must be ascending/non-overlapping (s={s} < prev={prev})"
        out.extend(ctx[prev:s])
        ns = len(out)
        out.extend(nid)
        new_spans.append([ns, ns + len(nid)])
        prev = e
    out.extend(ctx[prev:])
    return out, new_spans


def _value_span_in_carrier(tokenizer, prefix_text, carrier_abs_start, carrier_ids):
    """Absolute VALUE token span within a de-id carrier whose text is `prefix_text` + value(+'.').
    Mirrors _value_span_in_needle's exact-prefix trick; falls back to the whole carrier (exact=False)."""
    pref_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    plen = len(pref_ids)
    exact = (plen < len(carrier_ids) and list(carrier_ids[:plen]) == list(pref_ids))
    start = carrier_abs_start + (plen if exact else 0)
    return [int(start), int(carrier_abs_start + len(carrier_ids))], bool(exact)


def deid_mk_niah_trial(trial, tokenizer):
    """Tier-B mk_niah de-id (haste_v2_aaai_strengthening_directions §4): replace EVERY surviving needle
    'The special magic {city} number is: {num}.' with the template-stripped, KEY-KEEPING carrier
    (deid_mk_carrier — with multiple keys the {city} is the disambiguator, so it must survive; what is
    stripped is the 'special magic … number' SENTENCE SHAPE) and rewrite the query via deid_mk_query.
    Returns (deid_trial, valid); valid = AND over surviving needles' carrier ok flags (fail-closed, D6-3)."""
    from evaluation.deid_capacity import deid_mk_carrier as _dmc, deid_mk_query as _dmq
    assert trial["task"] == "mk_niah", "deid_mk_niah_trial is mk_niah-only"
    m, sel = trial["meta"], trial["selection"]
    cities, numbers = m.get("cities"), m.get("numbers")
    if not cities or not numbers:
        raise SystemExit("mk de-id requires meta.cities/numbers (regenerate trials — additive meta added "
                         "with the Tier-B de-id extension); this trial predates it.")
    per_key = sel["needle_spans_per_key"]                 # None for truncated non-targets
    target_idx = sel["target_idx"]
    q_ids = trial["query_ids"]
    ctx = trial["full_ids"][:len(trial["full_ids"]) - len(q_ids)]
    surv = sorted((i for i, sp in enumerate(per_key) if sp is not None), key=lambda i: per_key[i][0])
    span_newids, oks, carrier_by_i = [], [], {}
    for i in surv:
        ctext, ok = _dmc(cities[i], numbers[i])
        nid = tokenizer.encode(ctext, add_special_tokens=False)
        span_newids.append((tuple(per_key[i]), nid))
        oks.append(bool(ok))
        carrier_by_i[i] = ctext
    new_ctx, new_spans = _replace_needle_spans(ctx, span_newids)
    new_per_key = list(per_key)
    for j, i in enumerate(surv):
        new_per_key[i] = new_spans[j]
    tgt_span = new_per_key[target_idx]
    assert tgt_span is not None, "mk de-id: the queried target needle must survive (generator fail-closed)"
    vspan, vexact = _value_span_in_carrier(
        tokenizer, f"Filed under the {cities[target_idx]} marker: ", tgt_span[0],
        tokenizer.encode(carrier_by_i[target_idx], add_special_tokens=False))
    deid_qids = tokenizer.encode(_dmq(cities[target_idx]), add_special_tokens=False)
    valid = all(oks)
    t = {**trial, "full_ids": new_ctx + deid_qids, "query_ids": deid_qids}
    t["selection"] = {**sel, "needle_spans": [sp for sp in new_per_key if sp is not None],
                      "needle_spans_per_key": new_per_key,
                      "answer_value_spans": [vspan], "answer_value_exact": [vexact]}
    t["meta"] = {**m, "deid": True, "deid_valid": bool(valid)}
    return t, bool(valid)


def deid_mv_niah_trial(trial, tokenizer):
    """Tier-B mv_niah de-id (r2 FIX, REV_2026-07-03_tierb-result__fable): KEY-KEEPING sentence-shape strip.
    Replace every 'The special magic {city} number is: {num}.' with 'Filed under the {city} marker: {num}.'
    (deid_mk_carrier) and rewrite the list query via deid_mv_query_keep(city). The prior KEY-STRIPPING carrier
    (deid_needle -> all values become the identical 'Noted at the marked location: {v}.') destroyed the
    value<->key association and COLLAPSED the full-context ceiling (mv full 0.27->0.07/0.23->0.08), confounding
    the cell (the drop measured a broken task, not the selector). Keeping the {city} key preserves the
    association (as mk already does by task necessity) while still stripping the 'special magic … number'
    TEMPLATE. Returns (deid_trial, valid); valid = AND over surviving needles' ok flags (fail-closed, D6-3)."""
    from evaluation.deid_capacity import deid_mk_carrier as _dmc, deid_mv_query_keep as _dmvq
    assert trial["task"] == "mv_niah", "deid_mv_niah_trial is mv_niah-only"
    m, sel = trial["meta"], trial["selection"]
    city = m["city"]
    spans, values = sel.get("needle_spans"), sel.get("needle_values")
    if not spans or not values:
        raise SystemExit("mv de-id requires selection.needle_spans/needle_values (regenerate trials — "
                         "additive metadata added with the Tier-B de-id extension); this trial predates it.")
    q_ids = trial["query_ids"]
    ctx = trial["full_ids"][:len(trial["full_ids"]) - len(q_ids)]
    order = sorted(range(len(spans)), key=lambda j: spans[j][0])
    prefix = f"Filed under the {city} marker: "               # key-keeping carrier prefix (for the value span)
    span_newids, oks, texts = [], [], []
    for j in order:
        ctext, ok = _dmc(city, values[j])                     # 'Filed under the {city} marker: {value}.'
        span_newids.append((tuple(spans[j]), tokenizer.encode(ctext, add_special_tokens=False)))
        oks.append(bool(ok))
        texts.append(ctext)
    new_ctx, new_spans = _replace_needle_spans(ctx, span_newids)
    vspans, vexacts = [], []
    for k, j in enumerate(order):
        vs, ve = _value_span_in_carrier(tokenizer, prefix, new_spans[k][0],
                                        tokenizer.encode(texts[k], add_special_tokens=False))
        vspans.append(vs)
        vexacts.append(ve)
    deid_qids = tokenizer.encode(_dmvq(city), add_special_tokens=False)
    valid = all(oks)
    t = {**trial, "full_ids": new_ctx + deid_qids, "query_ids": deid_qids}
    t["selection"] = {**sel, "needle_spans": new_spans, "needle_values": [values[j] for j in order],
                      "answer_value_spans": vspans, "answer_value_exact": vexacts}
    t["meta"] = {**m, "deid": True, "deid_valid": bool(valid)}
    return t, bool(valid)


DEID_TASKS = ("s_niah", "mk_niah", "mv_niah")


def deid_trial_any(trial, tokenizer):
    """Dispatch the per-task de-id transform (Tier-B: s_niah key+template strip; mk template-strip
    key-keeping; mv key+template strip). vt is EXCLUDED (its de-id is the separate needle-blind FLOOR arm)."""
    task = trial["task"]
    if task == "s_niah":
        return deid_s_niah_trial(trial, tokenizer)
    if task == "mk_niah":
        return deid_mk_niah_trial(trial, tokenizer)
    if task == "mv_niah":
        return deid_mv_niah_trial(trial, tokenizer)
    raise SystemExit(f"--deid supports tasks {DEID_TASKS} (vt uses --vt-needle-blind); got {task!r}")


def vt_needle_blind_trial(trial, tokenizer):
    """The vt transfer-WIN FLOOR arm (D6): rebuild the vt query with ALL chain variable names stripped so the
    selector is query-BLIND on vt (the floor the A8 vt WIN must beat, the e0_a8 W1-kill tier). Uses
    evaluation/deid_capacity.vt_needle_blind_query. vt ONLY."""
    from evaluation.deid_capacity import vt_needle_blind_query as _vnb
    assert trial["task"] == "vt", "vt_needle_blind_trial is vt-only"
    m = trial["meta"]
    var_names = m.get("var_names") or [m["target_var"]]
    tv = m["target_var"]
    orig_query = f"What is the value of {tv}? The value of {tv} is: "
    blind_qids = tokenizer.encode(_vnb(orig_query, var_names), add_special_tokens=False)
    q_ids = trial["query_ids"]
    ctx = trial["full_ids"][:len(trial["full_ids"]) - len(q_ids)]
    t = {**trial, "full_ids": ctx + blind_qids, "query_ids": blind_qids}
    t["meta"] = {**m, "vt_needle_blind": True}
    return t


# ── Scoring ──

def score_exact(generated_text, answers):
    """Exact match: check if generated text starts with any answer."""
    gen = generated_text.strip()
    return 1.0 if any(gen.startswith(ans) for ans in answers) else 0.0


def score_recall(generated_text, answers):
    """Recall: fraction of answer values found in generated text."""
    gen = generated_text.strip()
    found = sum(1 for a in answers if a in gen)
    return found / len(answers) if answers else 0.0


def score_trial(trial, generated_text):
    if trial["task"] == "mv_niah":
        return score_recall(generated_text, trial["answers"])
    return score_exact(generated_text, trial["answers"])


# ── Generation helpers ──
# `logits_to_keep=1`: only the final-position logits are needed for greedy decoding, so we never
# materialize the [1, ctx_len, vocab] logits tensor — that is the ~10 GB spike that, together
# with the (now-lifted) 18K cap, made a real 32K prefill look infeasible.

@torch.no_grad()
def generate_greedy(model, input_ids, max_new_tokens=32, eos_token_id=None):
    ids = input_ids.to(DEVICE)
    past = None
    generated = []
    for _ in range(max_new_tokens):
        if past is None:
            out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        else:
            out = model(input_ids=ids[:, -1:], past_key_values=past, use_cache=True,
                        logits_to_keep=1)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        generated.append(next_tok.item())
        ids = torch.cat([ids, next_tok.unsqueeze(0)], dim=1)
        if eos_token_id and next_tok.item() == eos_token_id:
            break
    return generated


@torch.no_grad()
def generate_from_embeds(model, inputs_embeds, attention_mask, position_ids,
                         max_new_tokens=32, eos_token_id=None):
    out = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                position_ids=position_ids, use_cache=True, logits_to_keep=1)
    past = out.past_key_values
    next_tok = out.logits[:, -1, :].argmax(dim=-1)
    generated = [next_tok.item()]

    embed_layer = model.get_input_embeddings()
    seq_len = inputs_embeds.shape[1]

    for _ in range(max_new_tokens - 1):
        new_embed = embed_layer(next_tok.unsqueeze(0))
        new_pos = torch.tensor([[seq_len + len(generated) - 1]], device=DEVICE)
        new_mask = torch.ones(1, seq_len + len(generated), device=DEVICE,
                              dtype=attention_mask.dtype)
        out = model(inputs_embeds=new_embed, attention_mask=new_mask,
                    position_ids=new_pos, past_key_values=past, use_cache=True,
                    logits_to_keep=1)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        generated.append(next_tok.item())
        if eos_token_id and next_tok.item() == eos_token_id:
            break
    return generated


# ── Condition evaluators ──
# Every evaluator returns a list aligned with `trials`, one dict per trial:
#   {"prediction": <decoded text>, "n_input_tokens": <tokens actually fed to the model>,
#    "input_capped": <bool, only when --max-input-tokens truncated a full-context input>}
# The score and provenance record are assembled centrally in main(), so scoring lives in
# exactly one place and aggregates derive from the saved array.

def _cap(ids, max_input_tokens):
    """Apply --max-input-tokens (0 = no cap). Returns (ids, capped_bool)."""
    if max_input_tokens and len(ids) > max_input_tokens:
        return ids[:max_input_tokens], True
    return ids, False


def run_truncation(model, tokenizer, trials, max_gen=32):
    out = []
    for trial in trials:
        ids = trial["full_ids"]
        if len(ids) > CHUNK_SIZE:
            ids = ids[-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
        out.append({"prediction": pred, "n_input_tokens": len(ids)})
    return out


def run_full_context(model, tokenizer, trials, max_gen=32, max_input_tokens=0):
    out = []
    for trial in trials:
        ids, capped = _cap(trial["full_ids"], max_input_tokens)
        input_ids = torch.tensor([ids], device=DEVICE)
        try:
            gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pred = ""
        out.append({"prediction": pred, "n_input_tokens": len(ids), "input_capped": capped})
    return out


def run_bm25(model, tokenizer, trials, max_gen=32, top_k=RETRIEVAL_TOP_K,
             chunk_size=RETRIEVAL_CHUNK_SIZE):
    from rank_bm25 import BM25Okapi
    out = []
    for trial in trials:
        ctx_ids = trial["full_ids"][:-len(trial["query_ids"])]
        query_text = tokenizer.decode(trial["query_ids"], skip_special_tokens=True)

        all_chunks = []
        for i in range(0, len(ctx_ids), chunk_size):
            all_chunks.append(tokenizer.decode(ctx_ids[i:i + chunk_size],
                                               skip_special_tokens=True))

        if not all_chunks or not query_text.strip():
            out.append({"prediction": "", "n_input_tokens": 0})
            continue

        tokenized_corpus = [c.lower().split() for c in all_chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query_text.lower().split())
        top_idx = np.argsort(scores)[-top_k:][::-1]
        retrieved = " ".join(all_chunks[i] for i in top_idx)

        prompt = retrieved + " " + query_text
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > CHUNK_SIZE:
            ids = ids[-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
        out.append({"prediction": pred, "n_input_tokens": len(ids)})
    return out


def run_sbert(model, tokenizer, trials, max_gen=32, top_k=RETRIEVAL_TOP_K,
              chunk_size=RETRIEVAL_CHUNK_SIZE):
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    out = []
    for trial in trials:
        ctx_ids = trial["full_ids"][:-len(trial["query_ids"])]
        query_text = tokenizer.decode(trial["query_ids"], skip_special_tokens=True)

        all_chunks = []
        for i in range(0, len(ctx_ids), chunk_size):
            all_chunks.append(tokenizer.decode(ctx_ids[i:i + chunk_size],
                                               skip_special_tokens=True))

        if not all_chunks or not query_text.strip():
            out.append({"prediction": "", "n_input_tokens": 0})
            continue

        q_emb = sbert.encode([query_text], convert_to_tensor=True)
        c_emb = sbert.encode(all_chunks, convert_to_tensor=True, batch_size=32)
        sims = torch.nn.functional.cosine_similarity(q_emb, c_emb).cpu().numpy()
        top_idx = np.argsort(sims)[-top_k:][::-1]
        retrieved = " ".join(all_chunks[i] for i in top_idx)

        prompt = retrieved + " " + query_text
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > CHUNK_SIZE:
            ids = ids[-CHUNK_SIZE:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
        out.append({"prediction": pred, "n_input_tokens": len(ids)})
    return out


def run_snapkv(model, tokenizer, trials, max_gen=32, budget=SNAPKV_BUDGET,
               window=SNAPKV_WINDOW, max_input_tokens=0):
    out = []
    for trial in trials:
        ids, capped = _cap(trial["full_ids"], max_input_tokens)
        input_ids = torch.tensor([ids], device=DEVICE)
        orig_len = len(ids)
        try:
            with torch.no_grad():
                res = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
                past = res.past_key_values
                if orig_len > budget:
                    pruned = prune_kv(model, past, budget, window, orig_len)
                    next_tok = res.logits[:, -1, :].argmax(dim=-1)
                    gen = [next_tok.item()]
                    past = pruned
                    cur_pos = orig_len
                    for _ in range(max_gen - 1):
                        pos_ids = torch.tensor([[cur_pos]], device=DEVICE)
                        out2 = model(input_ids=next_tok.unsqueeze(0), past_key_values=past,
                                     use_cache=True, position_ids=pos_ids, logits_to_keep=1)
                        past = out2.past_key_values
                        next_tok = out2.logits[:, -1, :].argmax(dim=-1)
                        gen.append(next_tok.item())
                        cur_pos += 1
                        if next_tok.item() == tokenizer.eos_token_id:
                            break
                else:
                    gen = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
                pred = tokenizer.decode(gen, skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pred = ""
        out.append({"prediction": pred, "n_input_tokens": orig_len, "input_capped": capped})
    return out


def prune_kv(model, past_kv, budget, window, seq_len):
    from transformers.cache_utils import DynamicCache
    is_dynamic = isinstance(past_kv, DynamicCache)
    num_layers = len(past_kv.layers) if is_dynamic else len(past_kv)

    prefix_len = seq_len - window
    if prefix_len <= 0 or prefix_len <= budget:
        return past_kv

    new_cache = DynamicCache()
    for layer_idx in range(num_layers):
        if is_dynamic:
            k = past_kv.layers[layer_idx].keys
            v = past_kv.layers[layer_idx].values
        else:
            k, v = past_kv[layer_idx]

        prefix_v = v[:, :, :prefix_len, :]
        v_norms = prefix_v.norm(dim=-1).mean(dim=1).squeeze(0)
        _, top_idx = v_norms.topk(min(budget, prefix_len), sorted=True)
        top_idx_sorted = top_idx.sort().values

        keep_idx = torch.cat([top_idx_sorted,
                              torch.arange(prefix_len, seq_len, device=k.device)])
        new_cache.update(k[:, :, keep_idx, :], v[:, :, keep_idx, :], layer_idx)
    return new_cache


def run_llmlingua(compressor, model, tokenizer, trials, max_gen=32,
                  target_token=LLMLINGUA_TARGET_TOKEN):
    out = []
    for trial in trials:
        ctx_ids = trial["full_ids"][:-len(trial["query_ids"])]
        ctx_text = tokenizer.decode(ctx_ids, skip_special_tokens=True)
        query_text = tokenizer.decode(trial["query_ids"], skip_special_tokens=True)

        seg_len = 512
        segments = [ctx_text[i:i+seg_len] for i in range(0, len(ctx_text), seg_len)]
        try:
            compressed = compressor.compress_prompt(
                context=segments, question=query_text, target_token=target_token,
                condition_in_question="after_condition", use_sentence_level_filter=False,
            )
            compressed_ctx = compressed["compressed_prompt"]
            if compressed_ctx.endswith(query_text):
                compressed_ctx = compressed_ctx[:-len(query_text)].strip()
        except Exception:
            compressed_ctx = ctx_text[:3000]

        prompt = compressed_ctx + " " + query_text
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > 4096:
            ids = ids[-4096:]
        input_ids = torch.tensor([ids], device=DEVICE)
        gen_ids = generate_greedy(model, input_ids, max_gen, tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
        out.append({"prediction": pred, "n_input_tokens": len(ids)})
    return out


def run_haste(haste_model, tokenizer, trials, max_gen=32):
    has_retainer = (hasattr(haste_model, 'token_retainer')
                    and haste_model.token_retainer is not None)
    # R3-4: oracle strategies require the all-k needle spans threaded from the trial. Fail-closed
    # if an oracle strategy is requested but a trial carries no spans (a perfect-selection oracle
    # cannot run without its gold spans).
    is_oracle = has_retainer and haste_model.token_retainer.strategy == "oracle"
    # E0/A8 (DEC20): query-AWARE selection. If the learned scorer is query-conditioned (the A1/A8 head,
    # query_mode='query'), pool a per-trial h_q from the trial's query tokens (the SAME extraction path the
    # chunk hidden states use, mirroring eval_selector_swap.pool_query_hidden) and thread it into
    # score_and_select. A query-BLIND scorer (clean.pt / generic / surprise / tie) reports query_mode='none'
    # and IGNORES h_q, so this branch is a no-op there -> the F21/O11/M1/M3a/F31/F32/F33 arms reproduce
    # byte-identically. (compute_learned_scores RAISES for a query-aware scorer with h_q=None, so a query-aware
    # ckpt run through the OLD run_haste would have crashed — this closes that gap.)
    _scorer = getattr(haste_model.token_retainer, "learned_scorer", None) if has_retainer else None
    _query_mode = getattr(_scorer, "query_mode", "none")
    out = []
    for trial in trials:
        full_ids = trial["full_ids"]
        seq_tensor = torch.tensor(full_ids, dtype=torch.long, device=DEVICE).unsqueeze(0)
        seq_len = seq_tensor.shape[1]

        # Per-trial query state h_q for the query-aware head (constant across chunks; pooled once).
        query_hidden = None
        if _query_mode != "none":
            q_ids = trial.get("query_ids")
            if not q_ids:
                raise RuntimeError("FAIL-CLOSED: query-aware scorer (query_mode='query') but the trial "
                                   "carries no query_ids to pool h_q from (A8 eval prerequisite).")
            with torch.no_grad():
                _qh = haste_model._extract_hidden_states(
                    torch.tensor([q_ids], dtype=torch.long, device=DEVICE))
            query_hidden = _qh.mean(dim=1, keepdim=True)   # (1,1,D)

        # All-k needle spans (post-truncation, abs positions). None for non-NIAH / single-needle.
        needle_spans = None
        target_idx = None
        if is_oracle:
            sel = trial.get("selection", {})
            needle_spans = sel.get("needle_spans")
            target_idx = sel.get("target_idx")
            if not needle_spans:
                raise RuntimeError(
                    "FAIL-CLOSED: oracle strategy requested but trial carries no "
                    "selection.needle_spans (R3-4 instrumentation prerequisite).")

        state = haste_model.init_state(1, DEVICE)
        ret_ids = ret_pos = ret_sc = None
        num_prefix = max(0, (seq_len - CHUNK_SIZE) // CHUNK_SIZE)
        block_log = []   # per-chunk (chunk_idx, n_blocks_kept) for the oracle-block diagnostic

        for c in range(num_prefix):
            chunk = seq_tensor[:, c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]
            logits, state, loss_mask = haste_model.forward_chunk(
                chunk, state, chunk_idx=c,
                retained_ids=ret_ids, retained_positions=ret_pos,
            )
            if has_retainer:
                needs_h = haste_model.token_retainer.strategy in (
                    "learned", "recon_error", "state_dissim", "span_recon",
                    "leverage", "passage_anomaly",
                )
                # M1 boundary-overlap: extract hidden states over a LEFT-overlapped window so the chunk's
                # leading tokens (a boundary-straddling needle's answer, which otherwise has no in-chunk left
                # context) are contextualized by the prior chunk's tail (the needle key), then SELECT only the
                # chunk-proper tokens (abs positions >= c*C) using their now-contextualized states. This fixes
                # the bisection with ZERO per-chunk selection-pressure dilution (still pick from C tokens, not
                # C+overlap) and keeps selected positions disjoint across chunks (no overlap-region re-pick →
                # merge_buffer dedup is a pure safety no-op). forward_chunk above already processed the chunk
                # for state/gist. Valid only for hidden-state strategies (logits/loss_mask are chunk-local).
                if is_oracle:
                    # R3-4 oracle-block: mark EVERY span; the oracle strategy asserts retained ⊇
                    # ∪ all-k in-chunk spans (true perfect selection). In the block path, GUARANTEE
                    # the TARGET needle's block(s) first (target_idx known), then fill the remaining
                    # of the (per-chunk) block budget by mass tie-break; log block-count-per-chunk.
                    ni, np_, ns, kept = _oracle_select_chunk(
                        haste_model.token_retainer, chunk, c * CHUNK_SIZE,
                        needle_spans, trial["selection"].get("needle_spans_per_key"),
                        target_idx)
                    block_log.append((c, kept))
                elif SELECTION_OVERLAP > 0 and needs_h and c > 0:
                    assert chunk.shape[0] == 1, f"M1 overlap path is batch_size==1 only; got {chunk.shape[0]}"
                    overlap_len = min(SELECTION_OVERLAP, c * CHUNK_SIZE)
                    win_start = c * CHUNK_SIZE - overlap_len
                    score_win = seq_tensor[:, win_start:(c + 1) * CHUNK_SIZE]
                    # Score chunk-proper tokens at their NATIVE positions [0..C-1] (the trained/non-overlap
                    # distribution) by offsetting the window's RoPE positions by -overlap_len; the left-overlap
                    # context tokens sit at [-overlap_len..-1]. This gives left context WITHOUT a +overlap_len
                    # position shift on the scored tokens (removes the position-OOD confound, code-review r2).
                    win_pos = torch.arange(score_win.shape[1], device=score_win.device) - overlap_len
                    ch_win = haste_model._extract_hidden_states(score_win, position_ids=win_pos)
                    ch = ch_win[:, overlap_len:, :]      # contextualized states for the chunk-proper tokens
                    ni, np_, ns = haste_model.token_retainer.score_and_select(
                        chunk, chunk_start_pos=c * CHUNK_SIZE,
                        hidden_states=ch, state=state, query_hidden=query_hidden,
                    )
                else:
                    ch = haste_model._extract_hidden_states(chunk) if needs_h else None
                    sel_logits, sel_loss_mask = logits, loss_mask
                    tie_scores = None
                    if haste_model.token_retainer.strategy == "surprise":
                        # R3-7: surprise = per-chunk BASE forward (no accumulated HASTE state, LoRA off),
                        # so the selection signal == the §A.4-gated signal. The state-conditioned
                        # forward_chunk logits above drive ONLY the gist/state update, never surprise.
                        from models.retention import base_forward_logits
                        sel_logits = base_forward_logits(haste_model.base_model, chunk)
                        sel_loss_mask = torch.ones_like(chunk, dtype=loss_mask.dtype)
                    elif haste_model.token_retainer.strategy == "tie":
                        # O16 (REQ T2-2): TIE = surprise_local − surprise_full, the long-range-dependency
                        # selector. TWO per-chunk BASE forwards (no HASTE state, LoRA off): the full-left
                        # term (= the surprise full term) and the width-W banded-local term, differenced +
                        # i<W zeroed by base_forward_tie. The SAME function the miner calls (run_tie_mine)
                        # → eval-path TIE == miner-path TIE (alignment test, ε=1e-4). W frozen = HASTE_TIE_W.
                        from models.retention import base_forward_tie
                        tie_scores = base_forward_tie(haste_model.base_model, chunk, HASTE_TIE_W)
                    ni, np_, ns = haste_model.token_retainer.score_and_select(
                        chunk, chunk_start_pos=c * CHUNK_SIZE,
                        logits=sel_logits, loss_mask=sel_loss_mask,
                        hidden_states=ch, state=state, tie_scores=tie_scores,
                        query_hidden=query_hidden,
                    )
                ret_ids, ret_pos, ret_sc = haste_model.token_retainer.merge_buffer(
                    ret_ids, ret_pos, ret_sc, ni, np_, ns,
                )

        last_start = num_prefix * CHUNK_SIZE
        last_chunk = seq_tensor[:, last_start:]
        B, C_last = last_chunk.shape

        injected_state = haste_model.position.apply_position_embedding(state)
        state_pos = haste_model.position.assign_positions(
            batch_size=1, chunk_idx=num_prefix, chunk_size=C_last, device=DEVICE)

        chunk_embeds = haste_model._get_chunk_embeds(last_chunk)
        chunk_mask = torch.ones(1, C_last, device=DEVICE, dtype=torch.long)
        chunk_start = haste_model.position.get_chunk_start_position(num_prefix, C_last)
        chunk_pos = torch.arange(chunk_start, chunk_start + C_last, device=DEVICE).unsqueeze(0)

        retained_embeds = None
        if ret_ids is not None and ret_ids.shape[1] > 0:
            # Thread ret_pos so the M2 block-band re-encode (reencode_block_size set) derives block
            # ids from ABSOLUTE positions; no-op (dense causal) when reencode_block_size is None.
            retained_embeds = haste_model._reencode_retained(
                ret_ids, HASTE_REENCODE_LAYERS, retained_positions=ret_pos)

        # Honor the gist-off control (O10(c)): "fact_only_remove" physically removes the
        # gist state at READOUT, mirroring forward_chunk:428-437. Without this, the manual
        # readout always injects the full gist, so gist-on and gist-off produce bit-identical
        # predictions (the no-op toggle bug found 2026-06-24). The fact (retained-token) lane
        # and the query chunk are unaffected — only the soft-token gist lane is dropped.
        remove_gist = (getattr(haste_model, "_memory_dropout_mode", None) == "fact_only_remove")
        if remove_gist:
            inject_kwargs = dict(
                state_tokens=torch.zeros(B, 0, injected_state.shape[-1],
                                         device=DEVICE, dtype=injected_state.dtype),
                chunk_embeds=chunk_embeds,
                chunk_attention_mask=chunk_mask, chunk_position_ids=chunk_pos,
                state_position_ids=torch.zeros(B, 0, device=DEVICE, dtype=state_pos.dtype),
            )
        else:
            inject_kwargs = dict(
                state_tokens=injected_state, chunk_embeds=chunk_embeds,
                chunk_attention_mask=chunk_mask, chunk_position_ids=chunk_pos,
                state_position_ids=state_pos,
            )
        if retained_embeds is not None:
            inject_kwargs["retained_embeds"] = retained_embeds
            inject_kwargs["retained_position_ids"] = ret_pos

        model_inputs = haste_model.injector.prepare_inputs(**inject_kwargs)
        model_inputs.pop("_loss_mask", None)
        model_inputs.pop("_kv_injection", None)

        gen_ids = generate_from_embeds(
            haste_model.base_model, model_inputs["inputs_embeds"],
            model_inputs["attention_mask"], model_inputs["position_ids"],
            max_new_tokens=max_gen, eos_token_id=tokenizer.eos_token_id,
        )
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True)
        rec = {"prediction": pred, "n_input_tokens": seq_len}
        if is_oracle:
            rec["oracle_block_log"] = block_log   # [(chunk_idx, n_blocks_kept), ...]
        # Log the final retained ABSOLUTE positions (the top-256 the read sees). Used by
        # analyze_m2_block.py (own-64-block-boundary-bisection KILL check, block arm) AND by the
        # R3-1 precision-at-length probe (Direction B: is the gold VALUE span ⊆ retained top-256?).
        # Recorded for EVERY HASTE arm (cheap, <=256 ints/trial) so the surprise/needle/generic arms
        # are all probe-able; the block-boundary check still only fires when block selection is active.
        if ret_pos is not None and ret_pos.shape[1] > 0:
            rec["retained_positions"] = ret_pos[0].tolist()
        out.append(rec)
    return out


def _oracle_select_chunk(retainer, chunk, chunk_start_pos, needle_spans,
                         needle_spans_per_key, target_idx):
    """Oracle selection for one chunk (R3-4), with the block-path 4-block cap that GUARANTEES the
    target needle's block(s) first.

    Token path (block_size None): the retainer's oracle marks every span (scores=10.0) and asserts
    retained ⊇ ∪ in-chunk spans (true perfect selection). Block path (block_size set): blocks the
    target needle intersects are guaranteed first; remaining per-chunk block budget filled by mass
    tie-break (block needle-mass = #needle tokens in block, then mean score). Returns
    (ids, positions, scores, n_blocks_kept).
    """
    spans = [tuple(sp) for sp in (needle_spans or [])]
    if retainer.block_size is None:
        ni, np_, ns = retainer.score_and_select(
            chunk, chunk_start_pos=chunk_start_pos, needle_positions=spans)
        return ni, np_, ns, 0

    # Block path: build per-token oracle scores, then enforce the target-first 4-block cap.
    bs = retainer.block_size
    B, C = chunk.shape
    device = chunk.device
    n_blocks = max(1, (retainer.max_retained // 2) // bs)   # per-chunk block budget

    # Per-block needle mass (count of marked needle tokens) + a stable mean-score proxy (=1 if any
    # needle token, so block ranking prefers needle-bearing blocks; ties by block id).
    # The TARGET needle's block(s) are guaranteed regardless of mass tie-break.
    target_span = None
    if (needle_spans_per_key is not None and target_idx is not None
            and target_idx < len(needle_spans_per_key)):
        target_span = needle_spans_per_key[target_idx]

    # collect (abs positions) of all needle tokens that land in this chunk
    chunk_lo, chunk_hi = chunk_start_pos, chunk_start_pos + C
    block_mass = {}     # block_id -> needle-token count in this chunk
    target_blocks = set()
    for i, sp in enumerate(spans):
        s, e = sp
        lo, hi = max(s, chunk_lo), min(e, chunk_hi)
        for p in range(lo, hi):
            b = p // bs
            block_mass[b] = block_mass.get(b, 0) + 1
    if target_span is not None:
        s, e = target_span
        lo, hi = max(s, chunk_lo), min(e, chunk_hi)
        for p in range(lo, hi):
            target_blocks.add(p // bs)

    # Guarantee target blocks first, then fill by mass (desc), then block id (asc) for determinism.
    guaranteed = sorted(target_blocks)
    remaining = sorted((b for b in block_mass if b not in target_blocks),
                       key=lambda b: (-block_mass[b], b))
    keep_blocks = (guaranteed + remaining)[:n_blocks]

    # Build flat selection from the kept blocks: every token of each kept block that lies in this
    # chunk AND is a needle token (mass-bearing) — but to honor "retain ∪ spans" we keep ALL needle
    # tokens of kept blocks. (Non-needle filler in a kept block is irrelevant to the manifold check.)
    keep_positions = []
    for b in keep_blocks:
        b_lo, b_hi = b * bs, (b + 1) * bs
        for sp in spans:
            s, e = sp
            lo, hi = max(s, b_lo, chunk_lo), min(e, b_hi, chunk_hi)
            keep_positions.extend(range(lo, hi))
    keep_positions = sorted(set(keep_positions))

    if not keep_positions:
        empty = chunk[:, :0]
        return empty, empty.long(), empty.float(), 0

    rel = torch.tensor([p - chunk_start_pos for p in keep_positions],
                       dtype=torch.long, device=device)
    sel_ids = chunk[:, rel]
    sel_pos = torch.tensor([keep_positions], dtype=torch.long, device=device)
    sel_sc = torch.full((1, len(keep_positions)), 10.0, dtype=torch.float, device=device)
    return sel_ids, sel_pos, sel_sc, len(keep_blocks)


# ── HASTE model loading ──

def load_haste(base_model, device, tokenizer):
    from models.haste_model import HASTEModel
    from models.retention import TokenRetainer, LearnedTokenScorer
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=4, lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_config)

    haste = HASTEModel(
        base_model=peft_model, encoder_type="mean_pool",
        accumulator_type="neural_memory", injector_type="prepend_hybrid",
        position_scheme=HASTE_POSITION_SCHEME, num_state_tokens=HASTE_STATE_TOKENS,
        chunk_size=CHUNK_SIZE, extraction_layer="final",
    )
    haste.reencode_retained = True
    haste.reencode_layers = HASTE_REENCODE_LAYERS
    haste.reencode_full_context = True
    # M2 (C3): gate the F18-safe block-band re-encode mask on the same --block-size knob as the
    # selector's block pooling. None ⇒ dense causal re-encode (unchanged → F21/O11/M1 reproduce).
    haste.reencode_block_size = HASTE_BLOCK_SIZE

    # Direction B (Arm A): a non-"learned" strategy (e.g. "surprise") is label-free and loads NO scorer
    # ckpt — the selection signal is computed from the chunk directly (REQ R3-7). The "learned" path is
    # the M3a scorer path below.
    clean_path = HASTE_ROOT / "checkpoints" / "learned_token_scorer_clean.pt"
    if HASTE_STRATEGY != "learned":
        retainer = TokenRetainer(max_retained=HASTE_K_RETAINED, strategy=HASTE_STRATEGY,
                                 block_size=HASTE_BLOCK_SIZE)
        retainer._tokenizer = tokenizer
        # no learned_scorer: surprise/ner/etc. score from logits / input_ids directly
    else:
        # M3a (H1 ablation ladder): --scorer-ckpt swaps the learned scorer (e.g. the generic-downstream
        # headline selector) for the needle-supervised clean.pt. O11 GUARD: a generic/headline override must
        # NOT be byte-identical to clean.pt (that would forge a generic arm by loading the needle scorer).
        if HASTE_SCORER_CKPT:
            scorer_path = Path(HASTE_SCORER_CKPT)
            if not scorer_path.is_absolute():
                scorer_path = HASTE_ROOT / "checkpoints" / HASTE_SCORER_CKPT
            import hashlib
            _sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
            if scorer_path.resolve() != clean_path.resolve() and clean_path.exists() \
               and _sha(scorer_path) == _sha(clean_path):
                raise SystemExit(
                    f"O11 REFUSING: --scorer-ckpt '{HASTE_SCORER_CKPT}' is byte-identical to the needle "
                    f"clean.pt — a generic/headline arm loading the needle scorer would forge the result.")
        else:
            scorer_path = clean_path
        # Construct with the arch IMPLIED by the state_dict (M3b T3-4, single source of truth
        # LearnedTokenScorer.from_state_dict): A1 (3073) / surprise (1537) load right; clean.pt round-trips.
        _sd = torch.load(scorer_path, map_location="cpu", weights_only=True)
        # dim from the loaded base (3B probe: 2048; 1.5B: 1536) — not hardcoded (HASTE_BASE_MODEL)
        scorer = LearnedTokenScorer.from_state_dict(_sd, hidden_dim=base_model.config.hidden_size, bottleneck=256)
        scorer = scorer.to(device=device, dtype=DTYPE).eval()

        retainer = TokenRetainer(max_retained=HASTE_K_RETAINED, strategy="learned",
                                 block_size=HASTE_BLOCK_SIZE)
        retainer._tokenizer = tokenizer
        retainer.learned_scorer = scorer
    haste.token_retainer = retainer

    haste.enable_two_lane(use_type_embeddings=True, use_gist_gate=True)

    ckpt_path = HASTE_ROOT / "checkpoints" / "two_lane_lora_r4.pt"
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    missing, unexpected = haste.load_state_dict(state_dict, strict=False)
    print(f"  HASTE loaded: {len(state_dict)} keys, {len(missing)} missing")

    haste = haste.to(device=device, dtype=DTYPE)
    haste.eval()
    return haste


# ── Main ──

TASK_SPECS = {
    "s_niah":  {"name": "Single NIAH",      "max_gen": 16, "metric": "exact_match"},
    "mk_niah": {"name": "Multi-key NIAH",   "max_gen": 16, "metric": "exact_match", "num_keys": 4},
    "mv_niah": {"name": "Multi-value NIAH", "max_gen": 64, "metric": "recall",      "num_values": 4},
    "vt":      {"name": "Variable Tracking", "max_gen": 16, "metric": "exact_match", "chain_len": 5},
}

BASE_CONDS = ("truncation", "full", "bm25", "sbert", "snapkv")


def generate_all_trials(tasks, context_lengths, max_examples, docs, tokenizer, seed):
    """Deterministic trial set for one seed. trial_index is the position within (task, seed)."""
    rng = np.random.default_rng(seed)
    all_trials = {}
    for task in tasks:
        spec = TASK_SPECS[task]
        task_trials = []
        for ctx_len in context_lengths:
            if task == "s_niah":
                for depth in DEFAULT_DEPTHS:
                    task_trials.extend(generate_s_niah(
                        docs, tokenizer, rng, ctx_len, depth,
                        n=max_examples // len(DEFAULT_DEPTHS) or 1))
            elif task == "mk_niah":
                task_trials.extend(generate_mk_niah(
                    docs, tokenizer, rng, ctx_len, spec.get("num_keys", 4), n=max_examples))
            elif task == "mv_niah":
                task_trials.extend(generate_mv_niah(
                    docs, tokenizer, rng, ctx_len, spec.get("num_values", 4), n=max_examples))
            elif task == "vt":
                task_trials.extend(generate_vt(
                    docs, tokenizer, rng, ctx_len, spec.get("chain_len", 5), n=max_examples))
        for idx, t in enumerate(task_trials):
            t["trial_index"] = idx
            # Fail-closed: the CONSTRUCTED context must actually reach ctx_len, so a `ctx_len=32768`
            # row can never silently carry a shorter haystack (REV_2026-06-23_01 F1). The runtime
            # --max-input-tokens cap is separate and recorded per-trial as input_capped.
            ctx_portion = len(t["full_ids"]) - len(t["query_ids"])
            if ctx_portion < t["ctx_len"]:
                raise RuntimeError(
                    f"FAIL-CLOSED: {task} trial {idx} built {ctx_portion} context tokens "
                    f"< requested ctx_len {t['ctx_len']}")
        all_trials[task] = task_trials
    return all_trials


def make_records(trials, evaluator_out, task, condition, metric, seed):
    """Assemble per-trial provenance records from trials + an evaluator's aligned output."""
    records = []
    for trial, eo in zip(trials, evaluator_out):
        pred = eo["prediction"]
        rec = {
            "trial_index": trial["trial_index"],
            "task": task,
            "condition": condition,
            "ctx_len": trial["ctx_len"],
            "depth": trial["depth"],
            "task_params": trial["meta"],
            "gold": trial["answers"],
            "prediction": pred,
            "score": score_trial(trial, pred),
            "metric": metric,
            "corpus": {
                "dataset_id": PG19_DATASET_ID, "split": PG19_SPLIT,
                "background": PG19_BACKGROUND,
                "doc_id": trial["selection"]["doc_idx"],
                "selection_key": trial["selection"],
            },
            "seed": seed,
            "n_input_tokens": eo.get("n_input_tokens"),
        }
        if "input_capped" in eo:
            rec["input_capped"] = eo["input_capped"]
        # M2/R5: pass through the block-arm retained positions + oracle block log for analyze_m2_block.py
        # (own-64-block-boundary-bisection check; oracle-block per-needle diagnostic). needle_span is
        # ALSO surfaced TOP-LEVEL (it lives under corpus.selection_key) so the analyzer's flat lookup
        # finds it; the boundary check needs BOTH needle_span AND retained_positions (so it is
        # "instrumented" only for the block arm, which logs retained_positions).
        if isinstance(trial.get("selection"), dict) and "needle_span" in trial["selection"]:
            rec["needle_span"] = trial["selection"]["needle_span"]
        # R3-11 probe: surface the gold VALUE span(s) top-level (also under corpus.selection_key) so the
        # precision-at-length analyzer's flat lookup finds them alongside retained_positions.
        if isinstance(trial.get("selection"), dict) and "answer_value_spans" in trial["selection"]:
            rec["answer_value_spans"] = trial["selection"]["answer_value_spans"]
            rec["answer_value_exact"] = trial["selection"].get("answer_value_exact")
        # O16 (T3-1) double-dissociation: surface the COMPRESSIBLE cue value span(s) + meta top-level so
        # analyze_surprise_probe.py measures P_TIE(cue ∈ top-256) alongside P_TIE(value ∈ top-256).
        if isinstance(trial.get("selection"), dict) and "answer_cue_spans" in trial["selection"]:
            rec["answer_cue_spans"] = trial["selection"]["answer_cue_spans"]
            rec["answer_cue_exact"] = trial["selection"].get("answer_cue_exact")
            rec["cue_meta"] = trial["selection"].get("cue_meta")
        if "retained_positions" in eo:
            rec["retained_positions"] = eo["retained_positions"]
        if "oracle_block_log" in eo:
            rec["oracle_block_log"] = eo["oracle_block_log"]
        # E0/A8 (RT-8c): surface the de-id validity (D6-3; the assembler ANDs it per cell -> a cell whose
        # de-id LOST the answer is non-diagnostic) + the vt needle-blind FLOOR-arm tag.
        if isinstance(trial.get("meta"), dict) and trial["meta"].get("deid"):
            rec["deid"] = True
            rec["deid_valid"] = bool(trial["meta"].get("deid_valid", True))
        if isinstance(trial.get("meta"), dict) and trial["meta"].get("vt_needle_blind"):
            rec["vt_needle_blind"] = True
        records.append(rec)
    return records


def _block_size_arg(v):
    """argparse type for --block-size: 'none'/'' ⇒ None (legacy arm); else a positive int (block arm)."""
    if v is None or str(v).strip().lower() in ("none", ""):
        return None
    iv = int(v)
    if iv <= 0:
        raise argparse.ArgumentTypeError(f"--block-size must be a positive int or 'none', got {v}")
    return iv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-examples", type=int, default=DEFAULT_MAX_EXAMPLES)
    p.add_argument("--tasks", type=str, default=DEFAULT_TASKS)
    p.add_argument("--conditions", type=str, default=DEFAULT_CONDITIONS)
    p.add_argument("--context-lengths", type=str,
                   default=",".join(str(c) for c in DEFAULT_CONTEXT_LENGTHS))
    p.add_argument("--seeds", type=str, default=",".join(map(str, DEFAULT_SEEDS)),
                   help="comma list of trial-sampling seeds (>=3 for paper-grade)")
    p.add_argument("--max-input-tokens", type=int, default=0,
                   help="cap full-context/SnapKV inputs (0 = no cap; 18K cap is lifted). "
                        "Any cap is recorded per-trial as input_capped so 32K is never silently 18K.")
    p.add_argument("--num-docs", type=int, default=30)
    p.add_argument("--selection-overlap", type=int, default=0,
                   help="M1 (DEC15): left-extend the HASTE selection window by N tokens into the prior "
                        "chunk so a boundary-straddling needle is scored with context (0 = pre-M1 path).")
    p.add_argument("--block-size", type=_block_size_arg, default=None,
                   help="M2 (DEC15 / C3): contiguous block selection. '64' runs the block/learned-block "
                        "arm (mean-pool the EXISTING learned logits into 64-tok blocks, top-4, F18-safe "
                        "block-causal re-encode); 'none' (default) is the legacy flat top-k arm "
                        "(byte-identical to the pre-M2 path → F21/O11/M1 reproduce).")
    p.add_argument("--position-scheme", type=str, default="inherited_rope",
                   help="M1 (DEC15): HASTE position scheme; 'compact' (n_sink=0) is the documented-null arm.")
    p.add_argument("--milestone", type=str, default=None,
                   help="tag the artifact's _meta.milestone (e.g. 'M1') so verify_paper_artifact runs the "
                        "milestone stamp checks on EVERY arm incl. the overlap0 baseline (methods r2).")
    p.add_argument("--scorer-ckpt", type=str, default=None,
                   help="M3a (H1): override the learned scorer ckpt for the haste arm (e.g. "
                        "learned_token_scorer_downstream_s137.pt = the generic-headline arm). Default = the "
                        "needle-supervised clean.pt. O11 guard refuses a generic override byte-identical to clean.pt.")
    p.add_argument("--strategy", type=str, default="learned",
                   help="Direction B (Arm A): TokenRetainer selection strategy. 'learned' (default) = the M3a "
                        "scorer path; 'surprise' = label-free per-chunk BASE-forward NTP loss (no scorer ckpt); "
                        "'tie' = O16 label-free long-range-dependency signal surprise_local−surprise_full "
                        "(double base-forward per chunk, window --tie-window). "
                        "Mutually exclusive with --scorer-ckpt for non-learned strategies (REQ R3-7).")
    p.add_argument("--tie-window", type=int, default=128,
                   help="O16 (REQ T2-4): banded-local window W for --strategy tie. FROZEN at 128 for the "
                        "headline; the {64,256} band guard is swept in the Step-1 probe (not NIAH-tuned).")
    p.add_argument("--dissociation", action="store_true",
                   help="O16 (REQ T3-1): co-inject a COMPRESSIBLE within-chunk long-range cue (a random "
                        "number stated then REPEATED d∈(256,2048) apart in the SAME chunk) into each "
                        "s_niah/mv_niah haystack at matched depth/length. Records answer_cue_spans so the "
                        "probe analyzer can check the double dissociation (cue FIRES ∧ value does NOT → M0).")
    p.add_argument("--deid", action="store_true",
                   help="E0/A8 (DEC20 / RT-8c) + Tier-B (haste_v2_aaai_strengthening_directions §4): the de-id "
                        "CAPACITY-control arm — rebuild each s_niah/mk_niah/mv_niah trial with the needle "
                        "TEMPLATE stripped (evaluation/deid_capacity.py). s_niah/mv also strip the {city} key; "
                        "mk KEEPS keys (the disambiguator — task necessity, disclosed). Applies to EVERY "
                        "--conditions arm on the SAME trials, so full/oracle rows under --deid are the Tier-B "
                        "calibration rows. Records per-trial deid_valid; paired by trial_index.")
    p.add_argument("--vt-needle-blind", action="store_true",
                   help="E0/A8 (DEC20): the vt transfer-WIN FLOOR arm — rebuild each vt query with ALL variable "
                        "names stripped (query-blind). vt ONLY. The floor the A8 vt WIN must beat (W1-kill tier).")
    p.add_argument("--out", type=str, default="paper_results_ruler_official.json")
    p.add_argument("--force", action="store_true", help="overwrite the output file if it exists")
    p.add_argument("--smoke", action="store_true",
                   help="tiny: 1 seed, max-examples=1, 4K only, conditions truncation,full,haste")
    args = p.parse_args()
    global SELECTION_OVERLAP, HASTE_POSITION_SCHEME, MILESTONE, HASTE_BLOCK_SIZE, HASTE_SCORER_CKPT, HASTE_STRATEGY, HASTE_TIE_W, DISSOCIATION
    SELECTION_OVERLAP = args.selection_overlap
    HASTE_POSITION_SCHEME = args.position_scheme
    HASTE_BLOCK_SIZE = args.block_size
    HASTE_SCORER_CKPT = args.scorer_ckpt
    HASTE_STRATEGY = args.strategy
    HASTE_TIE_W = int(args.tie_window)
    DISSOCIATION = bool(args.dissociation)
    if HASTE_STRATEGY != "learned" and HASTE_SCORER_CKPT:
        raise SystemExit(
            f"--scorer-ckpt is meaningless with --strategy {HASTE_STRATEGY} (no learned scorer is loaded).")
    if HASTE_STRATEGY == "tie" and HASTE_TIE_W <= 0:
        raise SystemExit(f"--tie-window must be a positive int for --strategy tie; got {HASTE_TIE_W}.")
    # FAIL-CLOSED (red-team E1): the M1 boundary-overlap path is for hidden-state strategies only and
    # cannot compute the per-chunk TIE double-forward, so it does NOT thread tie_scores. tie is excluded
    # from `needs_h` (so it never takes the overlap branch), but guard explicitly against a future change.
    if HASTE_STRATEGY == "tie" and SELECTION_OVERLAP > 0:
        raise SystemExit("--strategy tie is incompatible with --selection-overlap > 0 (the overlap path "
                         "does not compute tie_scores); run TIE without selection-overlap.")
    # M1/M2 arm self-identification: explicit --milestone marks ALL arms (incl. overlap0) so the verifier's
    # fail-closed stamp check runs on each; fall back to auto-detect for non-flagged M1/M2-shaped runs.
    MILESTONE = args.milestone or (
        "M2" if HASTE_BLOCK_SIZE is not None else
        "M1" if (SELECTION_OVERLAP > 0 or HASTE_POSITION_SCHEME != "inherited_rope") else
        "O16" if HASTE_STRATEGY == "tie" else None)   # O16: TIE label-free arm (red-team E2)

    if args.smoke:
        args.seeds = "42"
        args.max_examples = 1
        args.context_lengths = "4096"
        if args.conditions == DEFAULT_CONDITIONS:
            args.conditions = "truncation,full,haste"
        if args.out == "paper_results_ruler_official.json":
            args.out = "paper_results_ruler_official_SMOKE.json"

    tasks = [t for t in args.tasks.split(",") if t.strip()]
    conditions = [c for c in args.conditions.split(",") if c.strip()]
    context_lengths = [int(c) for c in args.context_lengths.split(",")]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    out_path = resolve_out_path(args.out, args.force)   # no-clobber before any GPU work

    print("RULER Official-Compatible Evaluation (paper-grade)")
    print(f"Tasks: {tasks}  Conditions: {conditions}")
    print(f"Context lengths: {context_lengths}  Seeds: {seeds}")
    print(f"Examples per (task, ctx_len): {args.max_examples}  max_input_tokens: "
          f"{args.max_input_tokens or 'uncapped'}")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    # Docs must be long enough for the LARGEST requested context (+margin for needles/query) so a
    # 32K row is genuinely 32K (REV_2026-06-23_01 F1).
    min_doc_tokens = max(context_lengths) + 512
    print(f"\nLoading PG19 haystack docs (>= {min_doc_tokens} tokens each)...")
    docs = load_pg19_docs(tokenizer, num_docs=args.num_docs, min_token_len=min_doc_tokens)
    print(f"  Loaded {len(docs)} documents")

    trials_by_seed = {s: generate_all_trials(tasks, context_lengths, args.max_examples,
                                             docs, tokenizer, s) for s in seeds}

    # E0/A8 (DEC20 / RT-8c): apply the de-id CAPACITY-control transform / the vt needle-blind FLOOR transform.
    # Post-hoc trial->trial (after generate_all_trials' fail-closed ctx_len check) so the delicate generator /
    # dissociation logic is untouched. Pairing to the standard arm holds by trial_index (same seed/index).
    if args.deid and args.vt_needle_blind:
        raise SystemExit("--deid and --vt-needle-blind are mutually exclusive (different arms).")
    if args.deid:
        bad = [t for t in tasks if t not in DEID_TASKS]
        if bad:
            raise SystemExit(f"--deid supports tasks {DEID_TASKS} (Tier-B: s_niah key+template strip; mk "
                             f"template-strip key-keeping; mv key+template strip; vt uses --vt-needle-blind); "
                             f"got {tasks}.")
        if DISSOCIATION:
            raise SystemExit("--deid is incompatible with --dissociation (the de-id rebuild does not "
                             "re-derive the dissociation cue spans).")
        for s in seeds:
            for task in tasks:
                deid_trials = []
                for t in trials_by_seed[s][task]:
                    dt, _ok = deid_trial_any(t, tokenizer)
                    deid_trials.append(dt)
                trials_by_seed[s][task] = deid_trials
        print(f"  [E0/A8+Tier-B] --deid: {','.join(tasks)} needles/queries de-identified "
              f"(RT-8c template-strip; mk keeps keys by task necessity, disclosed).")
    if args.vt_needle_blind:
        if set(tasks) != {"vt"}:
            raise SystemExit(f"--vt-needle-blind is vt-only; got tasks {tasks}. Run with --tasks vt.")
        for s in seeds:
            trials_by_seed[s]["vt"] = [vt_needle_blind_trial(t, tokenizer)
                                       for t in trials_by_seed[s]["vt"]]
        print("  [E0/A8] --vt-needle-blind: vt queries stripped of variable names (query-blind FLOOR arm).")

    for s in seeds:
        for task in tasks:
            print(f"  seed {s} / {task}: {len(trials_by_seed[s][task])} trials")

    per_trial = []          # flat source of truth
    backends = {}           # per-condition attn_implementation
    t_start = time.time()

    # ── Base-model conditions ──
    base_conds = [c for c in conditions if c in BASE_CONDS]
    if base_conds:
        print("\nLoading base model (sdpa)...")
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        model.eval()
        for cond in base_conds:
            backends[cond] = "sdpa"
        for s in seeds:
            for task in tasks:
                spec = TASK_SPECS[task]
                trials = trials_by_seed[s][task]
                mg = spec["max_gen"]
                for cond in base_conds:
                    print(f"\n  seed {s} / {task}/{cond} ({len(trials)} trials)...")
                    t0 = time.time()
                    if cond == "truncation":
                        eo = run_truncation(model, tokenizer, trials, mg)
                    elif cond == "full":
                        eo = run_full_context(model, tokenizer, trials, mg, args.max_input_tokens)
                    elif cond == "bm25":
                        eo = run_bm25(model, tokenizer, trials, mg)
                    elif cond == "sbert":
                        eo = run_sbert(model, tokenizer, trials, mg)
                    elif cond == "snapkv":
                        eo = run_snapkv(model, tokenizer, trials, mg,
                                        max_input_tokens=args.max_input_tokens)
                    recs = make_records(trials, eo, task, cond, spec["metric"], s)
                    per_trial.extend(recs)
                    print(f"    {spec['metric']}={np.mean([r['score'] for r in recs]):.3f} "
                          f"({time.time() - t0:.1f}s)")
        del model
        torch.cuda.empty_cache()

    # ── LLMLingua ──
    if "llmlingua" in conditions:
        print("\nLoading LLMLingua...")
        from llmlingua import PromptCompressor
        compressor = PromptCompressor(model_name=BASE_MODEL_ID, device_map="cuda")
        model_ll = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        model_ll.eval()
        backends["llmlingua"] = "sdpa"
        for s in seeds:
            for task in tasks:
                spec = TASK_SPECS[task]
                trials = trials_by_seed[s][task]
                print(f"\n  seed {s} / {task}/llmlingua ({len(trials)} trials)...")
                eo = run_llmlingua(compressor, model_ll, tokenizer, trials, spec["max_gen"])
                per_trial.extend(make_records(trials, eo, task, "llmlingua", spec["metric"], s))
        del model_ll, compressor
        torch.cuda.empty_cache()

    # ── HASTE ──
    if "haste" in conditions or "haste_gist_off" in conditions:
        print("\nLoading HASTE LoRA r4 (sdpa)...")
        haste_base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        haste_base.eval()
        haste_model = load_haste(haste_base, DEVICE, tokenizer)
        # gist-on=None (canonical); gist-off="fact_only_remove" (gist lane removed) — O10(c) control toggle.
        for cond, dropout in (("haste", None), ("haste_gist_off", "fact_only_remove")):
            if cond not in conditions:
                continue
            backends[cond] = "sdpa"
            haste_model.set_memory_dropout(dropout)
            for s in seeds:
                for task in tasks:
                    spec = TASK_SPECS[task]
                    trials = trials_by_seed[s][task]
                    print(f"\n  seed {s} / {task}/{cond} ({len(trials)} trials)...")
                    t0 = time.time()
                    eo = run_haste(haste_model, tokenizer, trials, spec["max_gen"])
                    recs = make_records(trials, eo, task, cond, spec["metric"], s)
                    per_trial.extend(recs)
                    print(f"    {spec['metric']}={np.mean([r['score'] for r in recs]):.3f} "
                          f"({time.time() - t0:.1f}s)")
        haste_model.set_memory_dropout(None)
        del haste_model, haste_base
        torch.cuda.empty_cache()

    # ── Provenance + write (aggregates DERIVED from per_trial inside write_artifact) ──
    meta = {
        "experiment": "RULER official-compatible (Hsieh et al., 2024), HASTE paper-grade",
        "git_commit": git_commit(),
        "timestamp": now_iso(),
        "base_model": BASE_MODEL_ID,
        "precision": "bfloat16",
        "backends": backends,
        "seeds": seeds,
        "trial_generator": "scripts/eval_ruler_official.py:generate_all_trials "
                           "(numpy default_rng, official RULER templates)",
        "corpus": {"dataset_id": PG19_DATASET_ID, "split": PG19_SPLIT,
                   "background": PG19_BACKGROUND, "min_doc_tokens": min_doc_tokens,
                   "num_docs": len(docs)},
        "budgets": {
            "haste_k_retained": HASTE_K_RETAINED, "haste_state_tokens": HASTE_STATE_TOKENS,
            "haste_reencode_layers": HASTE_REENCODE_LAYERS,
            "snapkv_budget": SNAPKV_BUDGET, "snapkv_window": SNAPKV_WINDOW,
            "bm25_top_k": RETRIEVAL_TOP_K, "bm25_chunk_size": RETRIEVAL_CHUNK_SIZE,
            "sbert_top_k": RETRIEVAL_TOP_K, "sbert_chunk_size": RETRIEVAL_CHUNK_SIZE,
            "sbert_model": "all-MiniLM-L6-v2",
            "llmlingua_target_token": LLMLINGUA_TARGET_TOKEN,
            "truncation_window": CHUNK_SIZE, "chunk_size": CHUNK_SIZE,
            "max_input_tokens": args.max_input_tokens or None,
            "haste_selection_overlap": SELECTION_OVERLAP,   # M1 (DEC15): 0 = pre-M1 path
            "haste_position_scheme": HASTE_POSITION_SCHEME, # M1 (DEC15): compact = documented-null arm
            "haste_block_size": HASTE_BLOCK_SIZE,           # M2 (DEC15/C3): None = legacy flat top-k
            "haste_scorer_ckpt": HASTE_SCORER_CKPT,         # M3a (H1): None = needle clean.pt; else generic-headline arm
            "haste_strategy": HASTE_STRATEGY,               # Direction B / O16: learned | surprise | tie | ...
            "haste_tie_window": (HASTE_TIE_W if HASTE_STRATEGY == "tie" else None),  # O16 (T2-4): banded-local W, frozen 128
        },
        "milestone": MILESTONE,
        # O16 (T3-1): the FROZEN dissociation-cue construction + a content hash of the spec (the per-trial
        # cue numbers are random; the hash fingerprints the CONSTRUCTION METHOD, recorded pre-GPU).
        "dissociation": ({
            "enabled": True,
            "cue_construction": ("INTRO+GAP+CUE block: a random 5-digit number stated once (intro) then "
                                 "REPEATED verbatim ~d tokens later in the SAME 2048-chunk; cue value = the "
                                 "SECOND occurrence (compressible via induction). Needle value = a random "
                                 "5-digit number stated ONCE (incompressible). Same template/length/"
                                 "number-type/haystack-competition → varies ONLY compressibility."),
            "d_target": DISSOC_D_TARGET, "margin": DISSOC_MARGIN, "chunk_size": CHUNK_SIZE,
            "tasks": [t for t in tasks if t in ("s_niah", "mv_niah")],
            "spec_sha256": hashlib.sha256(
                f"INTRO+GAP+CUE|d={DISSOC_D_TARGET}|margin={DISSOC_MARGIN}|chunk={CHUNK_SIZE}|"
                f"template=The special magic {{city}} number is: {{number}}.|"
                f"cue=repeated-random-5digit|value=single-random-5digit|"
                f"d_range=(256,{CHUNK_SIZE})|co-chunked".encode("utf-8")).hexdigest(),
        } if DISSOCIATION else {"enabled": False}),
        "checkpoints": {
            "haste_lora": str(HASTE_ROOT / "checkpoints" / "two_lane_lora_r4.pt"),
            "learned_scorer": str((HASTE_ROOT / "checkpoints" / HASTE_SCORER_CKPT) if HASTE_SCORER_CKPT
                                   else (HASTE_ROOT / "checkpoints" / "learned_token_scorer_clean.pt")),
        } if ("haste" in conditions or "haste_gist_off" in conditions) else {"none": "no learned checkpoint in this condition set"},
        "cli_args": vars(args),
        "tasks": {t: TASK_SPECS[t]["name"] for t in tasks},
        "context_lengths": context_lengths,
        "note": "Official RULER templates. Aggregates derived from per_trial; "
                "18K input cap lifted (REV_2026-06-22_06 §6).",
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    payload = write_artifact(out_path, per_trial, meta, group_keys=("ctx_len",))
    ok, problems = rederive_check(payload)
    print(f"\nSaved {out_path}")
    print(f"per_trial records: {len(per_trial)}  "
          f"re-derivation check: {'OK' if ok else 'FAILED: ' + str(problems)}")

    print("\n" + "=" * 72 + "\nRULER OFFICIAL-COMPATIBLE RESULTS (derived)\n" + "=" * 72)
    for key in sorted(payload["results"]):
        r = payload["results"][key]
        print(f"  {key:<22} mean={r['mean']:.3f}  n={r['n']}  metric={r['metric']}")


if __name__ == "__main__":
    main()
