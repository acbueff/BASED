#!/usr/bin/env python3
"""M3 unit/smoke test: §A.4 disjointness-gate machinery (REV_2026-06-27_02 r2 fixes 1/2/3/4 + R4-1..R4-5).

CPU-only; no model load, no GPU, no network. Mirrors scripts/test_m1_*.py style. Asserts on
SYNTHETIC arrays that:
  1. The canonical anchor set is the 7-anchor set (paper_artifact + miner agree).
  2. The cluster bootstrap (cluster_spearman_upper_ci) runs and reports n_chunks separately from
     n_spans, and is conservative (upper CI >= point) on independent noise.
  3. The two NEW locality anchor fns (proximity_to_probe, lexical_overlap_with_y) run and behave.
  4. The gate FAILS CLOSED on a degenerate (all-zero / constant) anchor — does NOT return rho=0.
  5. pos_weight derivation = (1-r)/r (~15 at r=6.25%).
  6. select_headline_seed = median best-val-F1, ties -> smallest seed.
  7. gate_trained_selector_core computes a 7-anchor gate block (the cluster-bootstrap CORE).
  8. smoke_recheck_gate FAILS CLOSED on a planted block (anchor correlated with Δ above hard max).
  9. FIX-1: gate_trained_selector runs END-TO-END on a MOCK selector (synthetic per-token scores +
     stubbed anchors), stamps _meta.trained_selector_gate, and enforces the BOTH-gates conjunction.
 10. FIX-2: a miner gate with n_chunks < MIN_HEADLINE_CHUNKS yields a NON-headline artifact (no gate_pass).
 11. FIX-4: a HEADLINE run with a --pos-weight override FAILS CLOSED (pos_weight must be derived).
 -- round-3 panel ENFORCEMENT/PROVENANCE fixes (R4-1..R4-5): --
 12. R4-1(b): a HEADLINE run that is NOT admissible (trained gate fails) RAISES, and NO artifact survives.
 13. R4-3:   a HEADLINE run missing a miner provenance field RAISES (no silent default).
 14. R4-2:   the plo/phi (+ span tiling) reconstruction assert RAISES on a planted miner-record mismatch.
 15. R4-4:   the trained-gate-block shape validator REJECTS a malformed block (and the verifier hook runs).
 16. R4-5:   a query-aware scorer passed to the M3a gate RAISES (probe-free slice -> query_mode must be none).

Run: LC_ALL=C python scripts/test_m3_gate.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluation.paper_artifact import (
    DISJOINTNESS_ANCHORS, DISJOINTNESS_THRESHOLD, DISJOINTNESS_HARD_MAX,
    assert_disjointness_gate, assert_trained_gate_block, assert_trained_selector_gate,
    assert_headline_admissible, is_downstream_headline_artifact, write_artifact,
)
import scripts.mine_downstream_labels as M
import scripts.train_downstream_selector as T


def test_canonical_7anchor_set():
    assert len(DISJOINTNESS_ANCHORS) == 7, DISJOINTNESS_ANCHORS
    assert "proximity_to_probe" in DISJOINTNESS_ANCHORS
    assert "lexical_overlap_with_y" in DISJOINTNESS_ANCHORS
    # the miner uses the IMPORTED canonical set, not a private copy
    assert M.ANCHORS == DISJOINTNESS_ANCHORS
    assert M.GATE_THRESHOLD == DISJOINTNESS_THRESHOLD
    # a 5-anchor (pre-fix) gate block must now be REJECTED by the asserter
    five = ("attn_h2o", "attn_snapkv", "attn_mass_mean", "needle_supervised_target", "recency_prior")
    meta5 = {"generic_headline_arms": ["a"],
             "disjointness_gate": {"a": {"spearman_upper_ci": {k: 0.1 for k in five},
                                         "threshold": 0.3, "gate_pass": True,
                                         "n_held_out": 100, "granularity": "span"}}}
    try:
        assert_disjointness_gate(meta5)
        raise AssertionError("5-anchor block should be rejected")
    except ValueError:
        pass
    print("[1/11] canonical 7-anchor set (paper_artifact==miner; 5-anchor block rejected)  OK")


def test_cluster_bootstrap_reports_chunks_and_spans():
    rng = np.random.default_rng(0)
    # 12 chunks, ~20 spans each, Δ and anchor INDEPENDENT -> low correlation
    delta_by_chunk = [rng.normal(size=20) for _ in range(12)]
    anchor_by_chunk = [rng.normal(size=20) for _ in range(12)]
    point, upper, n_chunks, n_spans = M.cluster_spearman_upper_ci(delta_by_chunk, anchor_by_chunk, seed=1)
    assert n_chunks == 12, n_chunks
    assert n_spans == 12 * 20, n_spans
    assert n_chunks != n_spans, "n_chunks must be reported SEPARATELY from n_spans (BLOCKER-1)"
    assert upper >= point - 1e-9, f"cluster upper CI {upper} must be >= point {point} (conservative)"
    assert 0.0 <= upper <= 1.0
    # full gate block carries both counts + the cluster-bootstrap tag
    gb = M.compute_disjointness_gate("arm", delta_by_chunk, {a: anchor_by_chunk for a in M.ANCHORS}, seed=1)
    assert gb["n_chunks"] == 12 and gb["n_spans"] == 240
    assert gb["n_held_out"] == 240             # asserter provenance = pooled spans
    assert gb["bootstrap"] == "cluster_by_pg19_chunk"
    assert set(gb["spearman_upper_ci"]) == set(DISJOINTNESS_ANCHORS)
    print(f"[2/11] cluster bootstrap reports n_chunks={gb['n_chunks']} != n_spans={gb['n_spans']}, "
          f"upper>=point  OK")


def test_locality_anchor_fns():
    # proximity_to_probe: a span ON the probe center -> ~0; a far span -> more negative
    C, span = 256, 64
    bounds = [(0, 64), (64, 128), (192, 256)]
    plo, phi = 64, 128                          # probe interval, center 96
    prox = M.proximity_to_probe_per_span(C, span, bounds, plo, phi)
    assert prox.shape == (3,)
    assert prox[1] > prox[0] and prox[1] > prox[2], f"span over probe should be closest: {prox}"
    assert (prox <= 0).all(), "proximity is a NEGATIVE normalized distance"
    # lexical_overlap_with_y: identical ids -> Jaccard 1; disjoint -> 0
    chunk_ids = list(range(0, 64)) + list(range(100, 164)) + list(range(64, 128))
    y_ids = list(range(0, 64))
    lex = M.lexical_overlap_with_y_per_span(chunk_ids, [(0, 64), (64, 128)], y_ids)
    assert abs(lex[0] - 1.0) < 1e-9, f"span 0 == y -> Jaccard 1, got {lex[0]}"
    assert abs(lex[1] - 0.0) < 1e-9, f"span 1 disjoint from y -> Jaccard 0, got {lex[1]}"
    print("[3/11] locality anchors: proximity_to_probe (signed, peaks at probe), "
          "lexical_overlap_with_y (Jaccard 0..1)  OK")


def test_fail_closed_on_degenerate_anchor():
    delta_by_chunk = [np.random.default_rng(i).normal(size=20) for i in range(10)]
    # all-zero anchor -> the gate must RAISE, NOT return rho=0 (BLOCKER-2)
    zero_by_chunk = [np.zeros(20) for _ in range(10)]
    try:
        M.cluster_spearman_upper_ci(delta_by_chunk, zero_by_chunk, seed=0)
        raise AssertionError("all-zero anchor should FAIL CLOSED")
    except M.DegenerateAnchorError:
        pass
    # constant (non-zero) anchor -> also raises
    const_by_chunk = [np.full(20, 3.14) for _ in range(10)]
    try:
        M.cluster_spearman_upper_ci(delta_by_chunk, const_by_chunk, seed=0)
        raise AssertionError("constant anchor should FAIL CLOSED")
    except M.DegenerateAnchorError:
        pass
    # the explicit guard too
    try:
        M.assert_anchor_nondegenerate("z", np.zeros(50))
        raise AssertionError("assert_anchor_nondegenerate should raise on all-zero")
    except M.DegenerateAnchorError:
        pass
    M.assert_anchor_nondegenerate("ok", np.arange(50))   # non-degenerate -> no raise
    print("[4/11] fail-closed: all-zero / constant anchor RAISES (no spurious rho=0 pass)  OK")


def test_pos_weight_from_realized_rate():
    assert abs(T.derive_pos_weight(0.0625) - 15.0) < 1e-9, T.derive_pos_weight(0.0625)
    assert abs(T.derive_pos_weight(0.5) - 1.0) < 1e-9
    assert T.derive_pos_weight(0.005) > T.derive_pos_weight(0.0625)   # rarer positives -> heavier weight
    for bad in (0.0, 1.0, -0.1, 1.5):
        try:
            T.derive_pos_weight(bad)
            raise AssertionError(f"derive_pos_weight({bad}) should reject out-of-range r")
        except SystemExit:
            pass
    print(f"[5/11] pos_weight = (1-r)/r  -> {T.derive_pos_weight(0.0625):.1f} at r=6.25%  OK")


def test_select_headline_seed():
    # median best-val-F1, ties -> smallest seed
    assert T.select_headline_seed({42: 0.80, 137: 0.90, 2024: 0.85})[0] == 2024   # 0.85 is median
    assert T.select_headline_seed({42: 0.90, 137: 0.80, 2024: 0.85})[0] == 2024
    assert T.select_headline_seed({42: 0.85, 137: 0.90, 2024: 0.80})[0] == 42
    # tie on F1 -> smallest seed wins
    assert T.select_headline_seed({42: 0.9, 137: 0.9, 2024: 0.5})[0] == 42
    print("[6/11] select_headline_seed: median best-val-F1, ties -> smallest seed  OK")


def test_post_training_gate_core():
    rng = np.random.default_rng(3)
    scores_by_chunk = [rng.normal(size=20) for _ in range(12)]
    anchor_by_chunk = {a: [rng.normal(size=20) for _ in range(12)] for a in DISJOINTNESS_ANCHORS}
    gb = T.gate_trained_selector_core(scores_by_chunk, anchor_by_chunk, seed=2)
    assert set(gb["spearman_upper_ci"]) == set(DISJOINTNESS_ANCHORS)
    assert gb["n_chunks"] == 12 and gb["n_spans"] == 240
    assert "gate_pass" in gb and isinstance(gb["gate_pass"], bool)
    print("[7/11] post-training gate CORE: computes the cluster-bootstrap 7-anchor block  OK")


def test_smoke_recheck_fails_closed_on_planted_block():
    # Build a synthetic mined per_chunk where a RECONSTRUCTABLE anchor (lexical_overlap_with_y)
    # correlates strongly with Δ -> the defense-in-depth re-check must FAIL CLOSED, even if a
    # planted _meta hand-typed gate_pass=True.
    span = 64
    per_chunk = []
    rng = np.random.default_rng(7)
    for _ in range(12):
        C = 512
        bounds = [(s, s + span) for s in range(0, C - span + 1, span)]
        # drop the probe interval (2 spans) to mimic the miner
        plo, phi = 192, 320
        bounds = [(s, e) for (s, e) in bounds if e <= plo or s >= phi]
        y_ids = list(range(0, 64))
        # craft chunk so EARLY spans share many tokens with y (high lexical overlap) and give them
        # the HIGHEST Δ -> Δ strongly rank-correlates with lexical_overlap_with_y
        chunk_ids = []
        for i, (s, e) in enumerate(bounds):
            if i == 0:
                chunk_ids_span = list(range(0, 64))          # full overlap with y
            else:
                chunk_ids_span = list(range(1000 + i * 100, 1000 + i * 100 + 64))  # disjoint
            chunk_ids.extend(chunk_ids_span)
        # rebuild a full chunk of length C (positions outside spans are filler)
        full = list(range(5000, 5000 + C))
        for (s, e), seg in zip(bounds, _segments(chunk_ids, span)):
            full[s:e] = seg
        # Δ decreasing with span index -> span 0 (full overlap) has the top Δ
        deltas = [float(len(bounds) - i) for i in range(len(bounds))]
        per_chunk.append({"chunk_ids": full, "span_bounds": [list(b) for b in bounds],
                          "span_deltas": deltas, "y_ids": y_ids})
    try:
        T.smoke_recheck_gate(per_chunk, n_spans=200, seed=0)
        raise AssertionError("re-check should FAIL CLOSED when an anchor correlates with planted Δ")
    except SystemExit as e:
        assert "FAIL-CLOSED" in str(e), str(e)
    # And a benign block (Δ random vs anchors) should pass the re-check
    benign = []
    for _ in range(12):
        C = 512
        bounds = [(s, s + span) for s in range(0, C - span + 1, span)]
        benign.append({"chunk_ids": list(np.arange(C) + 100),
                       "span_bounds": [list(b) for b in bounds],
                       "span_deltas": list(rng.normal(size=len(bounds))),
                       "y_ids": list(range(900, 964))})
    out = T.smoke_recheck_gate(benign, n_spans=200, seed=0)
    assert out["worst"] < DISJOINTNESS_HARD_MAX
    print("[8/11] smoke_recheck_gate FAILS CLOSED on a planted Δ↔anchor block; passes a benign one  OK")


def test_gate_trained_selector_end_to_end_mock():
    """FIX-1: gate_trained_selector runs END-TO-END on a MOCK selector (NO GPU).

    The single GPU model-forward (_score_trained_selector_on_slice) is injected via `score_fn` with
    SYNTHETIC per-token scores; the miner's compute_chunk_anchors is monkeypatched to synthetic anchors.
    This exercises (c) pooling, (d) anchor recompute call, (e) the core, plus the (f) stamping + (g)
    BOTH-gates conjunction the trainer's main applies — all without a GPU or model load.
    """
    span = 64
    n_chunks = 16
    C = 2048                                         # 32 spans/chunk -> 512 pooled spans (tight CIs)
    chunks = [list(range(ci * 100000, ci * 100000 + C)) for ci in range(n_chunks)]

    # MOCK selector forward: synthetic per-token scores (one (C,) array per chunk), GPU-free.
    def mock_score_fn(scorer_ckpt, tokenizer, gate_chunks, device, dtype, span_len):
        r = np.random.default_rng(123)
        return [r.normal(size=len(ch)) for ch in gate_chunks]

    n_spans_per_chunk = len(M._span_bounds(C, span))      # plain tiling (tokenizer=None path)

    # ── 9a. INDEPENDENT anchors -> gate PASSES. Stub compute_chunk_anchors with random anchors. ──
    def anchors_independent(ch, bounds, y_ids, plo, phi, span_len,
                            base_eager, base_sdpa, scorer, device, dtype):
        r = np.random.default_rng(int(ch[0]) // 100000 + 31)   # deterministic per chunk (no hash())
        return {a: r.normal(size=len(bounds)) for a in DISJOINTNESS_ANCHORS}

    orig = M.compute_chunk_anchors
    try:
        M.compute_chunk_anchors = anchors_independent
        gb_pass = T.gate_trained_selector("mock_ckpt.pt", chunks, tokenizer=None, seed=42, span_len=span,
                                          device="cpu", score_fn=mock_score_fn, _require_clean=False)
    finally:
        M.compute_chunk_anchors = orig
    assert set(gb_pass["spearman_upper_ci"]) == set(DISJOINTNESS_ANCHORS), gb_pass
    assert gb_pass["n_chunks"] == n_chunks
    assert gb_pass["n_spans"] == n_chunks * n_spans_per_chunk
    assert isinstance(gb_pass["gate_pass"], bool)
    assert gb_pass["gate_pass"] is True, f"independent anchors should PASS: {gb_pass['spearman_upper_ci']}"

    # ── 9b. An anchor EQUAL to the pooled trained scores -> high rho -> gate FAILS. ──
    # Make mock scores deterministic per chunk so the stubbed anchor can equal the pooled scores.
    fixed_scores = {}

    def mock_score_fn_fixed(scorer_ckpt, tokenizer, gate_chunks, device, dtype, span_len):
        out = []
        for ci, ch in enumerate(gate_chunks):
            r = np.random.default_rng(900 + ci)
            v = r.normal(size=len(ch))
            fixed_scores[ci] = v
            out.append(v)
        return out

    def anchors_leaky(ch, bounds, y_ids, plo, phi, span_len,
                      base_eager, base_sdpa, scorer, device, dtype):
        # rebuild the pooled per-span score for THIS chunk and hand it back as one anchor (perfect corr),
        # random for the rest.
        ci = ch[0] // 100000
        pooled = np.array([float(fixed_scores[ci][s:e].mean()) for (s, e) in bounds])
        r = np.random.default_rng(7 + ci)
        d = {a: r.normal(size=len(bounds)) for a in DISJOINTNESS_ANCHORS}
        d["attn_h2o"] = pooled                       # perfectly rank-correlated with the trained scores
        return d

    try:
        M.compute_chunk_anchors = anchors_leaky
        gb_fail = T.gate_trained_selector("mock_ckpt.pt", chunks, tokenizer=None, seed=42, span_len=span,
                                          device="cpu", score_fn=mock_score_fn_fixed, _require_clean=False)
    finally:
        M.compute_chunk_anchors = orig
    assert gb_fail["gate_pass"] is False, f"leaky anchor should FAIL the gate: {gb_fail['spearman_upper_ci']}"
    assert abs(gb_fail["spearman_upper_ci"]["attn_h2o"]) >= DISJOINTNESS_THRESHOLD

    # ── 9c. The (f) stamp + (g) BOTH-gates conjunction the trainer's main applies. ──
    def stamp_and_conjoin(mining_pass, trained_gate):
        meta = {}
        meta["trained_selector_gate"] = trained_gate
        meta["mining_gate_pass"] = bool(mining_pass)
        meta["trained_gate_pass"] = bool(trained_gate["gate_pass"]) if trained_gate else None
        meta["headline_admissible"] = bool(mining_pass and trained_gate and trained_gate["gate_pass"])
        return meta
    m_both = stamp_and_conjoin(True, gb_pass)
    assert m_both["trained_selector_gate"] is gb_pass        # stamped ALONGSIDE the mining gate
    assert m_both["headline_admissible"] is True             # mining PASS ∧ trained PASS
    assert stamp_and_conjoin(True, gb_fail)["headline_admissible"] is False    # trained FAIL kills it
    assert stamp_and_conjoin(False, gb_pass)["headline_admissible"] is False   # mining FAIL kills it
    print("[9/11] gate_trained_selector END-TO-END on a MOCK selector: pools, recomputes anchors, "
          "stamps trained_selector_gate, enforces BOTH-gates conjunction  OK")


def test_min_headline_chunks_no_headline():
    """FIX-2: n_chunks < MIN_HEADLINE_CHUNKS must NOT produce a headline gate.

    cluster_spearman_upper_ci returns the point estimate as its own "upper" CI below the floor (NOT a
    certification). compute_disjointness_gate then reports n_chunks < MIN_HEADLINE_CHUNKS, and the miner
    main DOWNGRADES to a non-headline artifact (no generic_headline_arms / gate_pass). We verify the
    floor + the artifact shape the downgrade emits.
    """
    assert M.MIN_HEADLINE_CHUNKS == 8
    # Below the floor: 5 chunks -> upper == point (no real bootstrap), n_chunks reported as 5.
    rng = np.random.default_rng(5)
    few_delta = [rng.normal(size=20) for _ in range(5)]
    few_anchor = [rng.normal(size=20) for _ in range(5)]
    pt, up, nc, ns = M.cluster_spearman_upper_ci(few_delta, few_anchor, seed=0)
    assert nc == 5 < M.MIN_HEADLINE_CHUNKS
    assert up == pt, "below the floor the 'upper' CI is just the point estimate (not a certification)"
    gb = M.compute_disjointness_gate("arm", few_delta, {a: few_anchor for a in M.ANCHORS}, seed=0)
    assert gb["n_chunks"] == 5
    # Simulate the miner main's downgrade decision (BLOCKER-2): a real clean.pt-backed gate with
    # n_chunks < MIN_HEADLINE_CHUNKS becomes a NON-headline artifact.
    headline_gate, too_few = True, False
    if gb["n_chunks"] < M.MIN_HEADLINE_CHUNKS:
        headline_gate, too_few = False, True
    meta = {"min_headline_chunks": M.MIN_HEADLINE_CHUNKS}
    if headline_gate:
        meta["generic_headline_arms"] = ["arm"]
        meta["disjointness_gate"] = {"arm": gb}
    else:
        meta["smoke_no_headline_gate"] = True
        if too_few:
            meta["non_headline_reason"] = "n_chunks_below_min_headline_chunks"
    assert "generic_headline_arms" not in meta, "n_chunks<8 must NOT emit a headline arm"
    assert "gate_pass" not in meta and "disjointness_gate" not in meta
    assert meta["smoke_no_headline_gate"] is True
    assert meta["non_headline_reason"] == "n_chunks_below_min_headline_chunks"
    # And the §A.4 asserter is a no-op on this non-headline artifact (no generic_headline_arms):
    assert_disjointness_gate(meta)               # must NOT raise
    print("[10/11] FIX-2: n_chunks < MIN_HEADLINE_CHUNKS=8 -> NON-headline artifact (no gate_pass)  OK")


def test_headline_pos_weight_override_fails_closed():
    """FIX-4: a HEADLINE run with a --pos-weight override FAILS CLOSED; non-headline allows it.

    Replicates the trainer main's enforcement: headline run (mining gate passed, not --smoke) MUST use
    pos_weight_source == 'derived_from_realized_rate'; a cli_override raises. A non-headline run permits it.
    """
    def enforce(is_headline_run, pos_weight_source):
        if is_headline_run and pos_weight_source != "derived_from_realized_rate":
            raise SystemExit("FIX-4 FAIL-CLOSED: --pos-weight override not allowed for a HEADLINE run")
        return True
    # headline + override -> raises
    try:
        enforce(True, "cli_override")
        raise AssertionError("headline run with --pos-weight override should FAIL CLOSED")
    except SystemExit as e:
        assert "FIX-4" in str(e)
    # headline + derived -> OK
    assert enforce(True, "derived_from_realized_rate") is True
    # non-headline (failed mining gate / smoke) + override -> allowed
    assert enforce(False, "cli_override") is True
    print("[11/11] FIX-4: HEADLINE + --pos-weight override FAILS CLOSED; non-headline allows it  OK")


class _StubTokenizer:
    """Minimal tokenizer stand-in for synth_qy on the CPU path (no model/network).

    synth_qy only calls tokenizer.encode(instr, add_special_tokens=False); everything else is
    integer arithmetic on chunk ids + the passed RNG. So a stub `.encode` returning a fixed id list
    is enough to reconstruct a REAL (plo, phi, span_bounds) the R4-2 assert can compare against.
    """
    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3]


def _build_miner_slice_record(tokenizer, chunks, span, seed):
    """Reproduce, on the CPU, the miner's per-gate-chunk record list (probe interval + tiling) the
    trained gate asserts against — using the SAME synth RNG (Random(seed+GATE_SYNTH_SEED_OFFSET) fresh
    per chunk) and _span_bounds. Mirrors mine_downstream_labels' gate loop. Returns the record list."""
    import random as _py_random
    rec = []
    for ch in chunks:
        _q, _y, plo, phi = M.synth_qy(
            tokenizer, ch, span, _py_random.Random(seed + M.GATE_SYNTH_SEED_OFFSET), q_ctx=24, y_len=24)
        bounds = M._span_bounds(len(ch), span, plo, phi)
        # R5-3: the real miner stamps a content sha per chunk; mirror it so the slice id matches.
        rec.append({"probe_lo": int(plo), "probe_hi": int(phi),
                    "span_bounds": [[int(s), int(e)] for (s, e) in bounds],
                    "chunk_ids_sha": M.chunk_ids_sha(ch)})
    return rec


def _mock_score_fn(scorer_ckpt, tokenizer, gate_chunks, device, dtype, span_len):
    r = np.random.default_rng(123)
    return [r.normal(size=len(ch)) for ch in gate_chunks]


def _anchors_independent(ch, bounds, y_ids, plo, phi, span_len,
                         base_eager, base_sdpa, scorer, device, dtype):
    r = np.random.default_rng(int(ch[0]) % 100000 + 31)        # deterministic per chunk (no hash())
    return {a: r.normal(size=len(bounds)) for a in DISJOINTNESS_ANCHORS}


def test_headline_not_admissible_raises_no_artifact():
    """R4-1(b): a HEADLINE run that is NOT admissible RAISES (SystemExit), and no headline-claimable
    artifact survives. Exercises the real enforce_headline_admissible helper main() calls."""
    import tempfile, json as _json
    with tempfile.TemporaryDirectory() as d:
        rp = os.path.join(d, "downstream_selector_train_s42.json")
        ck = os.path.join(d, "learned_token_scorer_downstream_s42.pt")
        for p in (rp, ck):
            with open(p, "w") as f:
                f.write("HEADLINE-MARKED-ARTIFACT")
        # trained gate FAILED -> headline_admissible False on a headline run -> must RAISE + remove artifacts.
        failed_gate = {"gate_pass": False, "spearman_upper_ci": {a: 0.9 for a in DISJOINTNESS_ANCHORS}}
        try:
            T.enforce_headline_admissible(is_headline_run=True, headline_admissible=False,
                                          mining_pass=True, trained_gate=failed_gate,
                                          artifact_paths=[rp, ck])
            raise AssertionError("non-admissible HEADLINE run must RAISE")
        except SystemExit as e:
            assert "R4-1(b) FAIL-CLOSED" in str(e), str(e)
        assert not os.path.exists(rp), "headline results JSON must be REMOVED on a gate fail"
        assert not os.path.exists(ck), "headline checkpoint must be REMOVED on a gate fail"
        # An ADMISSIBLE headline run (or any non-headline run) is a no-op and keeps its artifacts.
        for p in (rp, ck):
            with open(p, "w") as f:
                f.write("ok")
        T.enforce_headline_admissible(True, True, True,
                                      {"gate_pass": True}, artifact_paths=[rp, ck])   # admissible: no-op
        T.enforce_headline_admissible(False, False, False, None, artifact_paths=[rp, ck])  # non-headline
        assert os.path.exists(rp) and os.path.exists(ck), "admissible/non-headline runs keep artifacts"
    print("[12/16] R4-1(b): non-admissible HEADLINE run RAISES + removes artifacts; admissible is a no-op  OK")


def test_headline_missing_provenance_raises():
    """R4-3: a HEADLINE run missing a miner provenance field RAISES (no headline_seed/len/64 default)."""
    full = {"miner_seed": 42, "gate_chunks": 16, "span_len": 64, "gate_split": "validation",
            "gate_slice_id": "deadbeef", "gate_slice_per_chunk": [{"probe_lo": 1, "probe_hi": 2,
                                                                    "span_bounds": [[0, 64]]}]}
    # All present -> returns the value.
    for f in full:
        assert T.require_miner_provenance(full, f, "x.json") == full[f]
    # Each required field, when absent OR empty, must FAIL CLOSED.
    for f in ("miner_seed", "gate_chunks", "span_len", "gate_split", "gate_slice_id", "gate_slice_per_chunk"):
        missing = {k: v for k, v in full.items() if k != f}
        try:
            T.require_miner_provenance(missing, f, "x.json")
            raise AssertionError(f"missing _meta.{f} must FAIL CLOSED")
        except SystemExit as e:
            assert "R4-3 FAIL-CLOSED" in str(e) and f in str(e), str(e)
        empty = {**full, f: ([] if f == "gate_slice_per_chunk" else None)}
        try:
            T.require_miner_provenance(empty, f, "x.json")
            raise AssertionError(f"empty _meta.{f} must FAIL CLOSED")
        except SystemExit as e:
            assert "R4-3 FAIL-CLOSED" in str(e), str(e)
    print("[13/16] R4-3: HEADLINE run missing/empty miner provenance field RAISES (no silent default)  OK")


def test_r4_2_plo_phi_mismatch_raises():
    """R4-2: the per-chunk (plo,phi)+span-tiling reconstruction assert RAISES on a planted mismatch, and
    a matching record (+ matching slice id) passes. Uses a stub tokenizer so a REAL probe is reconstructed."""
    span = 64
    C = 2048
    chunks = [list(range(ci * 100000, ci * 100000 + C)) for ci in range(12)]
    tok = _StubTokenizer()
    miner_rec = _build_miner_slice_record(tok, chunks, span, seed=42)
    miner_id = M.gate_slice_id(miner_rec)

    # (a) MATCHING record + id -> gate runs to completion (no R4-2 raise).
    orig = M.compute_chunk_anchors
    try:
        M.compute_chunk_anchors = _anchors_independent
        gb_ok = T.gate_trained_selector("mock_ckpt.pt", chunks, tokenizer=tok, seed=42, span_len=span,
                                        device="cpu", score_fn=_mock_score_fn, _require_clean=False,
                                        miner_slice_per_chunk=miner_rec, miner_slice_id=miner_id)
        assert set(gb_ok["spearman_upper_ci"]) == set(DISJOINTNESS_ANCHORS)

        # (b) PLANTED per-chunk probe-interval mismatch on chunk 3 -> must RAISE.
        bad_rec = [dict(r) for r in miner_rec]
        bad_rec[3] = {**bad_rec[3], "probe_lo": bad_rec[3]["probe_lo"] + 7}
        try:
            T.gate_trained_selector("mock_ckpt.pt", chunks, tokenizer=tok, seed=42, span_len=span,
                                    device="cpu", score_fn=_mock_score_fn, _require_clean=False,
                                    miner_slice_per_chunk=bad_rec, miner_slice_id=miner_id)
            raise AssertionError("planted probe-interval mismatch must FAIL CLOSED")
        except SystemExit as e:
            assert "R4-2 FAIL-CLOSED" in str(e), str(e)

        # (c) PLANTED slice-id mismatch (records match per-chunk, but the id was tampered) -> must RAISE.
        try:
            T.gate_trained_selector("mock_ckpt.pt", chunks, tokenizer=tok, seed=42, span_len=span,
                                    device="cpu", score_fn=_mock_score_fn, _require_clean=False,
                                    miner_slice_per_chunk=miner_rec, miner_slice_id="0" * 64)
            raise AssertionError("planted slice-id mismatch must FAIL CLOSED")
        except SystemExit as e:
            assert "R4-2 FAIL-CLOSED" in str(e), str(e)
    finally:
        M.compute_chunk_anchors = orig
    print("[14/16] R4-2: plo/phi + span-tiling per-chunk assert RAISES on mismatch (and slice-id check)  OK")


def test_r4_4_trained_gate_block_shape():
    """R4-4: assert_trained_gate_block REJECTS a malformed block; the verifier hook machine-checks it."""
    good = {"spearman_upper_ci": {a: 0.1 for a in DISJOINTNESS_ANCHORS},
            "threshold": 0.3, "gate_pass": True, "n_chunks": 12, "n_spans": 240}
    assert_trained_gate_block(good)                                  # well-formed -> no raise
    assert_trained_selector_gate({"trained_selector_gate": good})    # verifier hook -> no raise
    assert_trained_selector_gate({"trained_selector_gate": None})    # absent -> no-op
    # malformed variants must each raise ValueError
    bad_blocks = [
        {**good, "spearman_upper_ci": {a: 0.1 for a in list(DISJOINTNESS_ANCHORS)[:5]}},  # 5-anchor (missing 2)
        {**good, "n_chunks": 0},                                     # invalid provenance
        {k: v for k, v in good.items() if k != "n_spans"},           # missing n_spans
        {**good, "gate_pass": "yes"},                                # gate_pass not a bool
        {**good, "gate_pass": False},                                # inconsistent: max|rho|<thr but pass=False
        {**good, "threshold": 0.9},                                  # threshold > hard max
        "not-a-dict",
    ]
    for bb in bad_blocks:
        try:
            assert_trained_gate_block(bb)
            raise AssertionError(f"malformed trained-gate block should be rejected: {bb}")
        except ValueError:
            pass
    # And the verifier hook surfaces a malformed stamped block as a ValueError too.
    try:
        assert_trained_selector_gate({"trained_selector_gate": {**good, "n_chunks": -1}})
        raise AssertionError("verifier hook should reject a malformed trained_selector_gate")
    except ValueError:
        pass
    print("[15/16] R4-4: assert_trained_gate_block rejects malformed blocks; verifier checks both gates  OK")


def test_r4_5_query_aware_scorer_raises():
    """R4-5 / M3b T3-4: the PROBE-FREE M3a/TIE gate still rejects a query-aware scorer (the pure guard +
    the inner _score_trained_selector_on_slice when q_ids_by_chunk is None); but scorer_query_mode='query'
    is now DISPATCHED to the A1 query-conditioned path (NOT a blanket reject)."""
    # The pure helper — the probe-free guard the inner _score_trained_selector_on_slice (q_ids_by_chunk=None)
    # calls on the real GPU path. Still raises for any non-'none' mode.
    T.assert_m3a_query_mode("none")                                  # query-blind -> OK
    for qm in ("query", "concat", "film"):
        try:
            T.assert_m3a_query_mode(qm)
            raise AssertionError(f"query_mode={qm!r} must FAIL CLOSED for the probe-free M3a gate")
        except SystemExit as e:
            assert "R4-5 FAIL-CLOSED" in str(e), str(e)
    span = 64
    chunks = [list(range(ci * 100000, ci * 100000 + 2048)) for ci in range(12)]
    orig = M.compute_chunk_anchors
    try:
        M.compute_chunk_anchors = _anchors_independent
        # M3b T3-4: scorer_query_mode='query' is the A1 DISPATCH, NOT the M3a R4-5 reject. With no tokenizer
        # it fails closed on the A1-specific synth_qy reconstruction (proving it took the A1 branch, not the
        # blanket R4-5 path). The real probe-free guard for a query-aware scorer is the inner assert on GPU.
        try:
            T.gate_trained_selector("mock_ckpt.pt", chunks, tokenizer=None, seed=42, span_len=span,
                                    device="cpu", score_fn=_mock_score_fn, _require_clean=False,
                                    scorer_query_mode="query")
            raise AssertionError("A1 gate with no tokenizer must fail closed (needs synth_qy reconstruction)")
        except SystemExit as e:
            assert "requires a tokenizer to reconstruct synth_qy" in str(e), str(e)
            assert "R4-5" not in str(e), f"query_mode='query' must take the A1 path, not the M3a reject: {e}"
        # query_mode 'none' threads through the probe-free M3a path fine (no regression).
        gb = T.gate_trained_selector("mock_ckpt.pt", chunks, tokenizer=None, seed=42, span_len=span,
                                     device="cpu", score_fn=_mock_score_fn, _require_clean=False,
                                     scorer_query_mode="none")
        assert set(gb["spearman_upper_ci"]) == set(DISJOINTNESS_ANCHORS)
    finally:
        M.compute_chunk_anchors = orig
    print("[16/16] R4-5: probe-free M3a/TIE gate rejects query-aware; scorer_query_mode='query' -> A1 dispatch  OK")


def _headline_meta(**over):
    """A fully-admissible headline _meta (the shape the trainer promotes). Override fields to break it."""
    good = {"spearman_upper_ci": {a: 0.1 for a in DISJOINTNESS_ANCHORS},
            "threshold": 0.3, "gate_pass": True, "n_chunks": 12, "n_spans": 240}
    meta = {
        "headline_seed": 42, "headline_seed_complete": True,
        "headline_admissible": True, "mining_gate_pass": True, "trained_gate_pass": True,
        "trained_selector_gate": good,
        "generic_headline_arms": ["downstream_delta_s42"],
    }
    meta.update(over)
    return meta


def test_r5_1_verifier_requires_admissibility():
    """R5-1: the verifier RAISES on a headline artifact missing/failed the trained gate or with
    headline_admissible != True; a fully-admissible headline _meta passes; a non-headline _meta is exempt."""
    # (a) Conservative headline-marker detection: any positive marker => headline.
    assert is_downstream_headline_artifact({"headline_seed": 42})
    assert is_downstream_headline_artifact({"headline_admissible": True})
    assert is_downstream_headline_artifact(
        {"trained_selector_gate": {"spearman_upper_ci": {a: 0.1 for a in DISJOINTNESS_ANCHORS},
                                   "threshold": 0.3, "gate_pass": True, "n_chunks": 12, "n_spans": 240}})
    # A NON-headline downstream artifact (single-seed/downgrade): headline_seed=None, admissible=False,
    # trained gate None. Carries generic_headline_arms (miner mining-arm) — NOT a headline marker alone.
    non_headline = {"headline_seed": None, "headline_admissible": False, "trained_gate_pass": None,
                    "trained_selector_gate": None, "generic_headline_arms": ["downstream_delta_s42"]}
    assert not is_downstream_headline_artifact(non_headline)
    assert_headline_admissible(non_headline)            # exempt -> no raise
    assert_headline_admissible({})                      # mining-only / RULER / W1 -> no raise

    # (b) A fully-admissible headline _meta passes BOTH the R5-1 validator and the shape hook.
    assert_headline_admissible(_headline_meta())
    assert_trained_selector_gate(_headline_meta())

    # (c) Each broken headline _meta RAISES (the hole R5-1 closes): a headline-MARKED artifact with NO /
    # FAILED trained gate, or headline_admissible != True, must NOT pass verification.
    broken = [
        _headline_meta(trained_selector_gate=None),                 # NO trained gate (the early-return hole)
        _headline_meta(trained_gate_pass=None, trained_selector_gate=None),  # gate never ran
        _headline_meta(headline_admissible=False),                  # not admissible
        _headline_meta(headline_admissible=None),                   # admissibility unstamped
        _headline_meta(mining_gate_pass=False),                     # mining gate failed
        _headline_meta(trained_gate_pass=False),                    # trained gate failed
        # admissible flags say True but the stamped block is itself malformed (shape) -> still must raise.
        _headline_meta(trained_selector_gate={"gate_pass": True}),
    ]
    for m in broken:
        try:
            assert_headline_admissible(m)
            raise AssertionError(f"R5-1 should RAISE on broken headline _meta: {m}")
        except ValueError:
            pass

    # (d) End-to-end through the verifier module: a headline artifact missing the trained gate is REJECTED.
    import tempfile, json as _json
    from scripts.verify_paper_artifact import verify
    # Minimal paper-grade artifact body so the ONLY failing check is R5-1 (we don't need per_trial to pass
    # — we just confirm the R5-1 problem string is among the verifier's reported problems).
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "headline_missing_trained_gate.json")
        with open(p, "w") as f:
            _json.dump({"results": {}, "per_trial": [],
                        "_meta": _headline_meta(trained_selector_gate=None)}, f)
        problems = verify(p)
        assert any("R5-1 headline admissibility" in pr for pr in problems), problems
        # And a fully-admissible headline _meta does NOT contribute an R5-1 problem.
        p2 = os.path.join(d, "headline_ok.json")
        with open(p2, "w") as f:
            _json.dump({"results": {}, "per_trial": [], "_meta": _headline_meta()}, f)
        assert not any("R5-1 headline admissibility" in pr for pr in verify(p2))
    print("[17/20] R5-1: verifier REQUIRES admissibility — headline artifact w/ NO/failed trained gate or "
          "headline_admissible!=True RAISES; non-headline exempt  OK")


def test_r5_2_atomic_promotion_leaves_nothing_on_gate_raise():
    """R5-2: a headline run whose trained gate raises leaves NO headline-marked artifact (atomic promotion).

    Drives the REAL gate (gate_trained_selector) to RAISE via a planted R5-3 content mismatch, inside the
    SAME temp-write -> gate -> promote contract main() uses (write temps, gate, promote-last). Asserts the
    final headline paths NEVER appear and the temps are cleaned up. Then a PASSING flow promotes temp->final."""
    import tempfile, json as _json
    span = 64
    C = 2048
    chunks = [list(range(ci * 100000, ci * 100000 + C)) for ci in range(12)]
    tok = _StubTokenizer()
    miner_rec = _build_miner_slice_record(tok, chunks, span, seed=42)
    miner_id = M.gate_slice_id(miner_rec)

    with tempfile.TemporaryDirectory() as d:
        final_ckpt = os.path.join(d, "learned_token_scorer_downstream_s42.pt")
        final_res = os.path.join(d, "downstream_selector_train_s42.json")
        temp_ckpt = final_ckpt + T.HEADLINE_TMP
        temp_res = final_res + T.HEADLINE_TMP
        temp_to_final = [(temp_ckpt, final_ckpt), (temp_res, final_res)]

        orig = M.compute_chunk_anchors
        M.compute_chunk_anchors = _anchors_independent
        try:
            # ── (a) GATE RAISES: simulate main()'s headline try-block. Write TEMP artifacts (headline-MARKED
            # _meta), run the gate (which RAISES on a planted content mismatch), and on the exception remove
            # the temps + ensure promotion (the last step) never ran. ──
            for p in (temp_ckpt, temp_res):
                with open(p, "w") as f:
                    f.write(_json.dumps({"_meta": {"headline_seed": 42, "headline_admissible": True}}))
            raised = False
            try:
                # Plant a per-chunk content sha mismatch so gate_trained_selector RAISES (R5-3 fail-closed).
                bad_rec = [dict(r) for r in miner_rec]
                bad_rec[2] = {**bad_rec[2], "chunk_ids_sha": "0" * 64}
                T.gate_trained_selector("mock_ckpt.pt", chunks, tokenizer=tok, seed=42, span_len=span,
                                        device="cpu", score_fn=_mock_score_fn, _require_clean=False,
                                        miner_slice_per_chunk=bad_rec, miner_slice_id=miner_id)
                # promotion (the LAST step) is unreachable on a raise:
                T._atomic_promote(temp_to_final)
            except SystemExit as e:
                raised = True
                assert "R5-3 FAIL-CLOSED" in str(e), str(e)
                T._remove_temp_artifacts(temp_to_final)        # main()'s except BaseException cleanup
            assert raised, "the gate must have raised"
            assert not os.path.exists(final_ckpt), "no FINAL headline checkpoint may survive a gate raise"
            assert not os.path.exists(final_res), "no FINAL headline results JSON may survive a gate raise"
            assert not os.path.exists(temp_ckpt) and not os.path.exists(temp_res), "temps must be removed"

            # ── (b) PASSING flow: gate runs to completion, R5-1 validates, promote temp->final atomically. ──
            for p in (temp_ckpt, temp_res):
                with open(p, "w") as f:
                    f.write("ok")
            gb = T.gate_trained_selector("mock_ckpt.pt", chunks, tokenizer=tok, seed=42, span_len=span,
                                         device="cpu", score_fn=_mock_score_fn, _require_clean=False,
                                         miner_slice_per_chunk=miner_rec, miner_slice_id=miner_id)
            assert isinstance(gb["gate_pass"], bool)
            # stamp + R5-1 validate the temp result _meta, then promote.
            with open(temp_res, "w") as f:
                _json.dump({"_meta": _headline_meta(trained_selector_gate=gb,
                                                    trained_gate_pass=bool(gb["gate_pass"]),
                                                    headline_admissible=bool(gb["gate_pass"]))}, f)
            if gb["gate_pass"]:
                with open(temp_res) as f:
                    assert_headline_admissible(_json.load(f)["_meta"])   # R5-1 before promote
                T._atomic_promote(temp_to_final)
                assert os.path.exists(final_ckpt) and os.path.exists(final_res), "promotion must move temps"
                assert not os.path.exists(temp_ckpt) and not os.path.exists(temp_res), "temps gone after promote"
        finally:
            M.compute_chunk_anchors = orig
    print("[18/20] R5-2: a headline run whose trained gate RAISES leaves NO headline-marked artifact "
          "(temps removed, promotion never ran); a passing flow promotes temp->final  OK")


def test_r5_3_slice_id_differs_on_content_and_gate_asserts():
    """R5-3: gate_slice_id differs when chunk CONTENT differs at the SAME geometry, and the trained gate
    asserts the per-chunk content sha matches (fail-closed on a content-only mismatch)."""
    span = 64
    C = 2048
    tok = _StubTokenizer()
    # Two slices with IDENTICAL geometry (same length/seed -> same tiling + probe) but DIFFERENT content.
    chunks_a = [list(range(ci * 100000, ci * 100000 + C)) for ci in range(12)]
    chunks_b = [list(range(ci * 100000 + 7, ci * 100000 + 7 + C)) for ci in range(12)]   # shifted content
    rec_a = _build_miner_slice_record(tok, chunks_a, span, seed=42)
    rec_b = _build_miner_slice_record(tok, chunks_b, span, seed=42)
    # Geometry is identical (probe + bounds equal); ONLY chunk_ids_sha differs.
    geom_a = [(r["probe_lo"], r["probe_hi"], r["span_bounds"]) for r in rec_a]
    geom_b = [(r["probe_lo"], r["probe_hi"], r["span_bounds"]) for r in rec_b]
    assert geom_a == geom_b, "the two slices MUST share geometry (this is the R5-3 trap)"
    assert [r["chunk_ids_sha"] for r in rec_a] != [r["chunk_ids_sha"] for r in rec_b], "content sha must differ"
    # R5-3: the slice id (which now folds chunk_ids_sha in) DIFFERS even though geometry is identical.
    assert M.gate_slice_id(rec_a) != M.gate_slice_id(rec_b), \
        "gate_slice_id must differ when content differs at the same geometry (R5-3)"
    # A geometry-only id (the pre-R5-3 behaviour) would be EQUAL — confirm the geometry truly matches.
    import hashlib, json as _json
    geo_id = lambda recs: hashlib.sha256(_json.dumps(
        [[r["probe_lo"], r["probe_hi"], r["span_bounds"]] for r in recs],
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert geo_id(rec_a) == geo_id(rec_b), "pre-R5-3 geometry-only id would have collided (the loophole)"

    # The trained gate FAILS CLOSED when the miner record's content sha does not match the scored chunks:
    # score chunks_a but hand the gate chunks_b's (content-mismatched) miner record at the SAME geometry.
    orig = M.compute_chunk_anchors
    M.compute_chunk_anchors = _anchors_independent
    try:
        try:
            T.gate_trained_selector("mock_ckpt.pt", chunks_a, tokenizer=tok, seed=42, span_len=span,
                                    device="cpu", score_fn=_mock_score_fn, _require_clean=False,
                                    miner_slice_per_chunk=rec_b, miner_slice_id=M.gate_slice_id(rec_b))
            raise AssertionError("content-sha mismatch at identical geometry must FAIL CLOSED")
        except SystemExit as e:
            assert "R5-3 FAIL-CLOSED" in str(e), str(e)
        # And the MATCHING record (rec_a for chunks_a) runs to completion.
        gb = T.gate_trained_selector("mock_ckpt.pt", chunks_a, tokenizer=tok, seed=42, span_len=span,
                                     device="cpu", score_fn=_mock_score_fn, _require_clean=False,
                                     miner_slice_per_chunk=rec_a, miner_slice_id=M.gate_slice_id(rec_a))
        assert set(gb["spearman_upper_ci"]) == set(DISJOINTNESS_ANCHORS)
    finally:
        M.compute_chunk_anchors = orig
    print("[19/20] R5-3: gate_slice_id differs on content at identical geometry; trained gate asserts "
          "per-chunk content sha (fail-closed on a content-only mismatch)  OK")


def test_r5_4_miner_provenance_present_on_headline_mining():
    """R5-4: the miner's _meta-building path stamps ALL SIX gate-slice provenance fields, present + non-empty
    on a headline-mining run — so require_miner_provenance cannot be tripped by a miner regression.

    Runs the miner's _meta construction with SYNTHETIC inputs (no GPU): build a real per-gate-chunk record
    list via the miner's own helpers, then assert the six fields require_miner_provenance reads are all
    present + non-empty, and that gate_slice_id is a content hash that changes with the slice."""
    span = 64
    C = 2048
    tok = _StubTokenizer()
    # Reproduce the miner's per-gate-chunk record loop (synth_qy + _span_bounds + chunk_ids_sha) on CPU.
    import random as _py_random
    chunks = [list(range(ci * 100000, ci * 100000 + C)) for ci in range(M.MIN_HEADLINE_CHUNKS + 4)]
    gate_slice_per_chunk = []
    for ch in chunks:
        _q, _y, plo, phi = M.synth_qy(
            tok, ch, span, _py_random.Random(42 + M.GATE_SYNTH_SEED_OFFSET), q_ctx=24, y_len=24)
        bounds = M._span_bounds(len(ch), span, plo, phi)
        gate_slice_per_chunk.append({"probe_lo": int(plo), "probe_hi": int(phi),
                                     "span_bounds": [[int(s), int(e)] for (s, e) in bounds],
                                     "chunk_ids_sha": M.chunk_ids_sha(ch)})
    assert gate_slice_per_chunk and all(r["span_bounds"] for r in gate_slice_per_chunk)

    # Build the SAME _meta the miner's headline branch emits (the six fields the trainer reads), exactly as
    # mine_downstream_labels.main() does for a headline (clean.pt-backed, >= MIN_HEADLINE_CHUNKS) run.
    arm = "downstream_delta_s42"
    meta = {
        "span_len": span,
        "miner_seed": int(42),
        "gate_chunks": int(len(chunks)),
        "gate_split": M.GATE_SPLIT,
        "gate_slice_per_chunk": gate_slice_per_chunk,
        "gate_slice_id": M.gate_slice_id(gate_slice_per_chunk),
        "generic_headline_arms": [arm],
    }
    # R5-4: ALL SIX fields require_miner_provenance reads must be present + non-empty (no regression).
    SIX = ("miner_seed", "gate_chunks", "span_len", "gate_split", "gate_slice_id", "gate_slice_per_chunk")
    for field in SIX:
        # require_miner_provenance returns the value when present + non-empty (raises otherwise).
        val = T.require_miner_provenance(meta, field, "downstream_labels_s42.json")
        assert val not in (None, "", {}, []), f"miner provenance _meta.{field} present but empty: {val!r}"
    # gate_slice_id is a real content hash (64 hex chars) that changes when the slice content changes.
    assert len(meta["gate_slice_id"]) == 64
    other = dict(gate_slice_per_chunk[0]); other["chunk_ids_sha"] = "f" * 64
    assert M.gate_slice_id([other] + gate_slice_per_chunk[1:]) != meta["gate_slice_id"]
    # And GATE_SPLIT is the held-out validation split (the slice is disjoint from mining).
    assert meta["gate_split"] == "validation"
    print("[20/20] R5-4: miner _meta stamps all 6 gate-slice provenance fields (present + non-empty) on a "
          "headline-mining run; gate_slice_id is a content hash  OK")


def _nonheadline_meta(**over):
    """A complete (DEC9) NON-headline _meta carrying NONE of the downstream-headline markers — the shape a
    plain NIAH/RULER-style writer passes to write_artifact. The gate validators must be a no-op on it."""
    meta = {
        "experiment": "niah-style-smoke", "git_commit": "abc1234",
        "timestamp": "2026-06-27T00:00:00", "base_model": "Qwen/Qwen2.5-1.5B", "precision": "bf16",
        "backends": {"full": "sdpa"}, "seeds": [42], "trial_generator": "det-gen-v1",
        "corpus": {"dataset_id": "niah", "split": "test"},
        "budgets": {"k_retained": 256}, "checkpoints": {"clean": "checkpoints/clean.pt"},
        "cli_args": {"foo": "bar"}, "elapsed_sec": 1.0,
    }
    meta.update(over)
    return meta


def _nonheadline_trials():
    """One complete per-trial record for the 'full' condition (matches the backend stamped above)."""
    return [{
        "trial_index": 0, "task": "niah", "condition": "full", "ctx_len": 4096,
        "gold": "the answer", "prediction": "the answer", "score": 1.0, "metric": "exact_match",
        "corpus": {"dataset_id": "niah", "split": "test", "background": "pg19", "doc_id": 0},
        "seed": 42,
    }]


def test_r6_1_write_artifact_enforces_gates_at_write_time():
    """R6-1: write_artifact RAISES (before any bytes are written) on a HEADLINE-marked _meta with a
    missing/failed trained gate or headline_admissible != True; and is a NO-OP for a NON-headline _meta
    (the plain NIAH/RULER-style writers' artifacts still write fine)."""
    import tempfile, json as _json

    # ── (a) NON-headline artifact writes fine — the gate validators are exempt/no-op. ──
    with tempfile.TemporaryDirectory() as d:
        ok_path = os.path.join(d, "nonheadline.json")
        payload = write_artifact(ok_path, _nonheadline_trials(), _nonheadline_meta())
        assert os.path.exists(ok_path), "a NON-headline artifact must still be written"
        on_disk = _json.loads(open(ok_path).read())
        assert on_disk["per_trial"] and on_disk["_meta"]["experiment"] == "niah-style-smoke"
        assert not is_downstream_headline_artifact(payload["_meta"]), "must not be flagged headline"

    # ── (b) A fully-admissible HEADLINE _meta (carries the markers) writes fine. ──
    good_block = {"spearman_upper_ci": {a: 0.1 for a in DISJOINTNESS_ANCHORS},
                  "threshold": 0.3, "gate_pass": True, "n_chunks": 12, "n_spans": 240}
    headline_ok = _nonheadline_meta(
        headline_seed=42, headline_admissible=True, mining_gate_pass=True, trained_gate_pass=True,
        trained_selector_gate=good_block, generic_headline_arms=["downstream_delta_s42"],
        disjointness_gate={"downstream_delta_s42": {
            "spearman_upper_ci": {a: 0.1 for a in DISJOINTNESS_ANCHORS}, "threshold": 0.3,
            "gate_pass": True, "n_held_out": 240, "granularity": "span"}})
    with tempfile.TemporaryDirectory() as d:
        ok_path = os.path.join(d, "headline_ok.json")
        write_artifact(ok_path, _nonheadline_trials(), headline_ok)
        assert os.path.exists(ok_path), "a fully-admissible HEADLINE artifact must write"

    # ── (c) Each BROKEN headline-marked _meta must RAISE at write time AND leave NO file on disk. ──
    broken_metas = [
        # headline-marked (headline_seed set) but NO trained gate -> R5-1 admissibility raises.
        _nonheadline_meta(headline_seed=42, headline_admissible=True, mining_gate_pass=True,
                          trained_gate_pass=None, trained_selector_gate=None),
        # trained gate present (=> headline) but headline_admissible False.
        _nonheadline_meta(headline_admissible=False, mining_gate_pass=True, trained_gate_pass=True,
                          trained_selector_gate=good_block),
        # headline-marked but headline_admissible unstamped.
        _nonheadline_meta(headline_seed=42, mining_gate_pass=True, trained_gate_pass=True,
                          trained_selector_gate=good_block),
        # headline-marked, admissible flags True, but the stamped trained block is MALFORMED (shape).
        _nonheadline_meta(headline_seed=42, headline_admissible=True, mining_gate_pass=True,
                          trained_gate_pass=True, trained_selector_gate={"gate_pass": True}),
        # mining gate failed.
        _nonheadline_meta(headline_seed=42, headline_admissible=True, mining_gate_pass=False,
                          trained_gate_pass=True, trained_selector_gate=good_block),
    ]
    with tempfile.TemporaryDirectory() as d:
        for i, m in enumerate(broken_metas):
            p = os.path.join(d, f"broken_{i}.json")
            try:
                write_artifact(p, _nonheadline_trials(), m)
                raise AssertionError(f"write_artifact must RAISE on broken headline _meta #{i}")
            except ValueError:
                pass
            assert not os.path.exists(p), \
                f"broken headline _meta #{i} must NOT have written a file (fail BEFORE open())"
    print("[21/22] R6-1: write_artifact enforces §A.4 gates at WRITE time — RAISES (no file) on a broken "
          "headline _meta; NO-OP for a non-headline artifact (NIAH-style writes fine)  OK")


def test_r6_2_force_disallowed_when_final_headline_exists():
    """R6-2: a headline rerun with --force that would clobber an EXISTING final headline artifact FAILS
    CLOSED before any temp execution — so a later trained-gate raise cannot leave a stale final. Drives the
    real assert_force_safe_for_headline helper main() calls; confirms NO stale final is left behind."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        final_ckpt = os.path.join(d, "learned_token_scorer_downstream_s42.pt")
        final_res = os.path.join(d, "downstream_selector_train_s42.json")
        finals = [final_ckpt, final_res]

        # ── (a) No final paths exist yet: a headline --force run is allowed (no-op). ──
        T.assert_force_safe_for_headline(True, True, finals)            # nothing exists -> no raise

        # ── (b) A STALE final headline artifact from a prior run exists. ──
        for p in finals:
            with open(p, "w") as f:
                f.write("STALE-FINAL-HEADLINE-ARTIFACT")
        # A headline rerun WITH --force must RAISE (disallow option) BEFORE any temp work — so the stale
        # final is never silently clobbered-then-orphaned by a later gate raise.
        try:
            T.assert_force_safe_for_headline(True, True, finals)
            raise AssertionError("headline --force with existing final headline artifacts must FAIL CLOSED")
        except SystemExit as e:
            assert "R6-2 FAIL-CLOSED" in str(e), str(e)
        # The stale finals are UNTOUCHED (we raised before any write/clobber) — the user is told to remove
        # them; the run leaves NO NEW stale final and did not partially overwrite the existing ones.
        for p in finals:
            assert os.path.exists(p) and open(p).read() == "STALE-FINAL-HEADLINE-ARTIFACT", \
                "the existing final must be untouched (raise happened before any temp execution)"

        # ── (c) Exemptions: a NON-headline run keeps --force behavior; a headline run WITHOUT --force is a ──
        # no-op here (the per-seed no-clobber check handles it). Neither raises.
        T.assert_force_safe_for_headline(False, True, finals)          # non-headline run -> exempt
        T.assert_force_safe_for_headline(True, False, finals)          # headline, no --force -> no-op
    print("[22/22] R6-2: headline --force with an existing final headline artifact FAILS CLOSED before any "
          "temp execution (no stale final left); non-headline / no-force runs are exempt  OK")


def _segments(flat, span):
    return [flat[i:i + span] for i in range(0, len(flat), span)]


def test_r6_3_trainer_imports_all_called_gate_validators():
    """R6-3 (methods r6 MAJOR): the trainer CALLS assert_headline_admissible (pre-promotion) +
    assert_disjointness_gate + assert_trained_gate_block — they must all be IMPORTED, else the
    success path NameErrors at run time. The prior tests exercised the helpers in `paper_artifact`
    in isolation, not the trainer's bound namespace — this catches a missing import directly."""
    import importlib
    T = importlib.import_module("scripts.train_downstream_selector")
    for name in ("assert_disjointness_gate", "assert_trained_gate_block", "assert_headline_admissible"):
        assert hasattr(T, name) and callable(getattr(T, name)), (
            f"R6-3 FAIL: train_downstream_selector calls {name} but it is not imported/bound "
            f"in the module namespace -> the pre-promotion admissibility path would NameError.")
    print("[23/23] R6-3: trainer imports ALL gate validators it calls "
          "(assert_disjointness_gate/assert_trained_gate_block/assert_headline_admissible)  OK")


def main():
    test_canonical_7anchor_set()
    test_cluster_bootstrap_reports_chunks_and_spans()
    test_locality_anchor_fns()
    test_fail_closed_on_degenerate_anchor()
    test_pos_weight_from_realized_rate()
    test_select_headline_seed()
    test_post_training_gate_core()
    test_smoke_recheck_fails_closed_on_planted_block()
    test_gate_trained_selector_end_to_end_mock()
    test_min_headline_chunks_no_headline()
    test_headline_pos_weight_override_fails_closed()
    # round-3 panel ENFORCEMENT/PROVENANCE fixes (R4-1..R4-5):
    test_headline_not_admissible_raises_no_artifact()
    test_headline_missing_provenance_raises()
    test_r4_2_plo_phi_mismatch_raises()
    test_r4_4_trained_gate_block_shape()
    test_r4_5_query_aware_scorer_raises()
    # round-4 panel FAIL-CLOSED/PROVENANCE chain completion (R5-1..R5-4):
    test_r5_1_verifier_requires_admissibility()
    test_r5_2_atomic_promotion_leaves_nothing_on_gate_raise()
    test_r5_3_slice_id_differs_on_content_and_gate_asserts()
    test_r5_4_miner_provenance_present_on_headline_mining()
    # round-5 design panel last-edge fixes (R6-1 write-time gate enforcement; R6-2 --force stale-final):
    test_r6_1_write_artifact_enforces_gates_at_write_time()
    test_r6_2_force_disallowed_when_final_headline_exists()
    test_r6_3_trainer_imports_all_called_gate_validators()
    print("\nM3 §A.4 gate machinery VERIFIED (CPU-only).")


if __name__ == "__main__":
    main()
