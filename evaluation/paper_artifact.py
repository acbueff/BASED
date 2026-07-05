"""Paper-grade artifact writer + provenance contract — shared by every eval writer.

This factors out the ratified W1 selector-panel contract
(`scripts/eval_selector_panel_w1.py`) so the RULER, LV-Eval, and BABILong writers emit the
SAME shape instead of each re-implementing it (per `research/benchmark_harness_rebuild_task.md`,
"reuse the W1 writer/`_meta` helper rather than re-implementing it").

The contract (every paper-grade JSON must be reproducible from the JSON alone):
  1. a flat `per_trial` array — one record per (task, condition, trial), carrying a stable
     trial_index so paired statistical tests can align conditions trial-for-trial.
  2. a DEC9-complete `_meta` provenance stamp.
  3. `--out <path>` with NO-CLOBBER by default (`--force` to overwrite); never silently
     overwrite a fixed filename.
  4. ALL aggregates DERIVED from the saved `per_trial` array (never from a discarded local
     `scores` list) — `aggregate_scores` is the single derivation path.

The validators FAIL CLOSED: a writer that omits a required field raises *before* anything is
written, so an incomplete artifact can never reach disk and be mistaken for paper-grade.
"""

import json
import os
import subprocess
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── The contract ────────────────────────────────────────────────────────────

# Mandatory `_meta` keys. A writer may add more; it may never omit these.
REQUIRED_META_FIELDS = (
    "experiment",        # human label
    "git_commit",        # short hash of the code that produced the artifact
    "timestamp",         # ISO local time
    "base_model",        # e.g. Qwen/Qwen2.5-1.5B
    "precision",         # bf16 / fp16
    "backends",          # {condition: attn_implementation}  (per-condition backend)
    "seeds",             # list[int] — trial-sampling seeds
    "trial_generator",   # identity string of the deterministic generator
    "corpus",            # {dataset_id, split, ...}; benchmarks add background label
    "budgets",           # {k_retained, state_tokens, snapkv, bm25, sbert, llmlingua, ...}
    "checkpoints",       # {name: path}
    "cli_args",          # vars(args)
    "elapsed_sec",
)

# Mandatory per-trial keys. `corpus` carries dataset_id/split/(background)/doc-or-selection-key.
REQUIRED_TRIAL_FIELDS = (
    "trial_index",  # stable index — aligns conditions for paired tests
    "task",
    "condition",    # method/condition name (full, truncation, haste, snapkv, bm25, ...)
    "ctx_len",
    "gold",         # gold answer(s)
    "prediction",   # decoded model output
    "score",        # scalar score
    "metric",       # metric name (exact_match, recall, kpr, ...)
    "corpus",       # {dataset_id, split, background?, doc_id|selection_key}
    "seed",
)


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            stderr=subprocess.DEVNULL,
        ).decode().strip() or "unknown"
    except Exception:
        return "unknown"


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def resolve_out_path(out, force, root=ROOT):
    """No-clobber resolution. Returns an absolute path or raises SystemExit if it exists."""
    path = out if os.path.isabs(out) else os.path.join(root, out)
    if os.path.exists(path) and not force:
        raise SystemExit(f"output exists: {path} — pass --force to overwrite")
    return path


# Nested provenance the validators enforce (not just top-level presence — REV_2026-06-23_01 F3).
REQUIRED_CORPUS_FIELDS = ("dataset_id", "split", "background")  # + doc_id OR selection_key
# Per-method budget keys that MUST be stamped when that condition is present.
CONDITION_BUDGET_KEY = {
    "haste": "haste_k_retained", "snapkv": "snapkv_budget",
    "bm25": "bm25_top_k", "sbert": "sbert_top_k", "llmlingua": "llmlingua_target_token",
}

# ── §A.4 disjointness gate (DEC15 / the F28 trap) ────────────────────────────
# A generic-supervised HEADLINE selector target must be mechanistically disjoint from
# attention-voting (F28's target was Spearman 0.917 with attn_h2o → an uninformative
# replication). The training JSON logs the rank-correlation of the target against each
# anchor (upper CI bound, conservative direction); the gate PASSES only if every anchor is
# below threshold. Enforced here so "H* earned = (gate_pass ∧ H1 ∧ H2)" is machine-checkable
# and a non-passing generic arm can never silently support a headline / H* verdict.
# Anchor set (expanded per REV_2026-06-26_01 methods/code/methods-opus): the two named
# attention heuristics, an aggregate attention-mass proxy, the needle-supervised selector's
# own per-token target, and a recency prior — so the gate bounds the attention-voting *class*,
# not just two specific baselines.
#
# REV_2026-06-27_02 methods-opus MAJOR-2 added two LOCALITY anchors. The downstream-likelihood
# target Δ_i = log p(y|span_i,q) − log p(y|∅,q) is loaded BY CONSTRUCTION with a local-continuation
# bias (spans lexically/topically close to the q/y probe raise p(y) regardless of attention or needle
# supervision). A "generic" win driven by that artifact is mechanistically disjoint from BOTH attention
# voting and needle supervision — it would PASS the old 5-anchor gate yet is not the lever DEC15 wants
# to earn. The two added anchors make the gate catch the construction-by-design artifact:
#   proximity_to_probe   = −|span_center − probe_center| / C   (per-span; probe = the q/y region center)
#   lexical_overlap_with_y = token-set Jaccard(span_ids, y_ids)  (per-span)
DISJOINTNESS_ANCHORS = (
    "attn_h2o", "attn_snapkv", "attn_mass_mean",
    "needle_supervised_target", "recency_prior",
    "proximity_to_probe", "lexical_overlap_with_y",
)
DISJOINTNESS_THRESHOLD = 0.3        # headline-admissible; rho in [0.3, 0.5) => INDETERMINATE for headline
DISJOINTNESS_HARD_MAX = 0.5         # rho >= 0.5 vs any anchor => fail (F28-cousin)


def assert_disjointness_gate(meta):
    """Fail closed if a generic-HEADLINE arm lacks a passing §A.4 disjointness-gate stamp.

    No-op when `_meta.generic_headline_arms` is absent/empty (the gate is only applicable to
    generic-supervised headline targets — needle-supervised / label-free / oracle arms do not
    trigger it). When present, every listed arm must carry, under `_meta.disjointness_gate[arm]`:
      - `spearman_upper_ci`: {anchor: rho}  covering every DISJOINTNESS_ANCHORS entry,
      - `threshold`: float (<= DISJOINTNESS_HARD_MAX),
      - `gate_pass`: bool, consistent with (max|rho| over anchors < threshold),
      - `n_held_out`, `granularity`  (provenance: sample size + token/span/block granularity).
    """
    arms = meta.get("generic_headline_arms") or []
    if not arms:
        return
    gate = meta.get("disjointness_gate")
    if not isinstance(gate, dict):
        raise ValueError("§A.4: generic_headline_arms present but _meta.disjointness_gate missing/!dict")
    for arm in arms:
        g = gate.get(arm)
        if not isinstance(g, dict):
            raise ValueError(f"§A.4: disjointness_gate missing/!dict entry for generic arm '{arm}'")
        for prov in ("n_held_out", "granularity"):
            if not g.get(prov):
                raise ValueError(f"§A.4[{arm}]: missing gate provenance '{prov}'")
        sp = g.get("spearman_upper_ci")
        if not isinstance(sp, dict):
            raise ValueError(f"§A.4[{arm}]: spearman_upper_ci block missing/!dict")
        missing = [a for a in DISJOINTNESS_ANCHORS if a not in sp]
        if missing:
            raise ValueError(f"§A.4[{arm}]: spearman_upper_ci missing anchors {missing}")
        thr = float(g.get("threshold", DISJOINTNESS_THRESHOLD))
        if thr > DISJOINTNESS_HARD_MAX:
            raise ValueError(f"§A.4[{arm}]: threshold {thr} > hard max {DISJOINTNESS_HARD_MAX}")
        worst = max(abs(float(sp[a])) for a in DISJOINTNESS_ANCHORS)
        derived_pass = worst < thr
        if bool(g.get("gate_pass")) != derived_pass:
            raise ValueError(
                f"§A.4[{arm}]: gate_pass={g.get('gate_pass')} inconsistent with max|rho|={worst:.3f} "
                f"vs threshold {thr} (derived pass={derived_pass})")


def assert_trained_gate_block(block, arm=None):
    """Shape-validate a POST-TRAINING trained-selector §A.4 gate block (R4-4 / round-3 panel).

    The mining-Δ gate certifies the LABEL; `_meta.trained_selector_gate` certifies the TRAINED selector
    that drives retention. The two are stamped side-by-side and the verifier must machine-check BOTH. This
    validates the trained block has the SAME required keys the disjointness gate enforces — per-anchor
    `spearman_upper_ci` (all 7 anchors), `threshold` (<= hard max), `gate_pass` consistent with
    max|rho| < threshold, and the cluster-bootstrap provenance `n_chunks` + `n_spans` — and FAILS CLOSED
    (ValueError) on any malformed/inconsistent block. Raises a clear error if `block` is not a dict.
    """
    tag = f"[{arm}]" if arm else ""
    if not isinstance(block, dict):
        raise ValueError(f"trained_selector_gate{tag}: block missing/!dict")
    sp = block.get("spearman_upper_ci")
    if not isinstance(sp, dict):
        raise ValueError(f"trained_selector_gate{tag}: spearman_upper_ci block missing/!dict")
    missing = [a for a in DISJOINTNESS_ANCHORS if a not in sp]
    if missing:
        raise ValueError(f"trained_selector_gate{tag}: spearman_upper_ci missing anchors {missing}")
    for prov in ("n_chunks", "n_spans"):
        v = block.get(prov)
        if not isinstance(v, int) or v <= 0:
            raise ValueError(f"trained_selector_gate{tag}: missing/invalid provenance '{prov}' ({v!r})")
    if "gate_pass" not in block or not isinstance(block["gate_pass"], bool):
        raise ValueError(f"trained_selector_gate{tag}: gate_pass missing or not a bool")
    thr = float(block.get("threshold", DISJOINTNESS_THRESHOLD))
    if thr > DISJOINTNESS_HARD_MAX:
        raise ValueError(f"trained_selector_gate{tag}: threshold {thr} > hard max {DISJOINTNESS_HARD_MAX}")
    worst = max(abs(float(sp[a])) for a in DISJOINTNESS_ANCHORS)
    derived_pass = worst < thr
    if bool(block["gate_pass"]) != derived_pass:
        raise ValueError(
            f"trained_selector_gate{tag}: gate_pass={block['gate_pass']} inconsistent with "
            f"max|rho|={worst:.3f} vs threshold {thr} (derived pass={derived_pass})")


def assert_trained_selector_gate(meta):
    """Verifier hook (R4-4): if `_meta.trained_selector_gate` is present (a headline M3a artifact stamps
    it alongside `disjointness_gate`), machine-check its SHAPE. No-op when absent/None (non-headline /
    mining-only artifacts). The verifier calls BOTH this and `assert_disjointness_gate`."""
    block = meta.get("trained_selector_gate")
    if block is None:
        return
    assert_trained_gate_block(block, arm=meta.get("headline_seed") or "trained_selector")


# ── R5-1: a headline artifact REQUIRES admissibility (not shape-check-if-present) ────────────────
# assert_trained_selector_gate above returns early when `trained_selector_gate` is None, so a headline
# artifact that NEVER ran (or whose run FAILED) the trained gate would pass verification on a vacuous
# stamp. This validator closes that hole: a DOWNSTREAM-GENERIC HEADLINE artifact (one declaring a frozen
# headline seed / admissibility / a trained-selector-gate stamp) must carry the FULL passing chain or
# verification RAISES. A non-headline artifact (single-seed/downgrade/smoke/mining-only) is exempt — but
# it must NOT carry a headline marker while declaring a non-pass, which `is_downstream_headline_artifact`
# detects conservatively (any positive marker => headline).

def is_downstream_headline_artifact(meta):
    """Conservative HEADLINE-marker detection (R5-1).

    The downstream-generic trainer stamps a *frozen* headline seed (`_meta.headline_seed` non-None, set
    only once all 3 seeds are trained), an admissibility flag (`_meta.headline_admissible`), and a
    post-training trained-selector gate (`_meta.trained_selector_gate`). A NON-headline downstream artifact
    (single-seed/downgrade/smoke) leaves all three at their non-headline values
    (headline_seed=None, headline_admissible=False, trained_selector_gate=None) — it still carries
    `generic_headline_arms` (the miner's mining-arm declaration), so that field ALONE is NOT a headline
    marker. We treat the artifact as a HEADLINE artifact if ANY of the definitive markers is positively
    present:
      - `_meta.headline_seed` is not None (a definitive frozen headline seed), OR
      - `_meta.headline_admissible` is True, OR
      - `_meta.trained_selector_gate` is present (a non-None dict).
    Conservative by design: if a positive marker is present we REQUIRE the gates (R5-1). A purely
    mining-only / RULER / W1 artifact carries none of these and is exempt.
    """
    if not isinstance(meta, dict):
        return False
    if meta.get("headline_seed") is not None:
        return True
    if meta.get("headline_admissible") is True:
        return True
    if isinstance(meta.get("trained_selector_gate"), dict):
        return True
    return False


def assert_headline_admissible(meta):
    """R5-1 FAIL-CLOSED headline-admissibility validator — called by the verifier AND by the trainer
    BEFORE promoting a headline artifact.

    If `_meta` declares a downstream-generic HEADLINE arm (see `is_downstream_headline_artifact`),
    verification RAISES (ValueError) unless ALL of the following hold:
      - `_meta.headline_admissible is True`,
      - `_meta.mining_gate_pass is True`,
      - `_meta.trained_gate_pass is True`,
      - `_meta.trained_selector_gate` is a present, shape-valid block (assert_trained_gate_block).
    A non-headline artifact is exempt (no-op). Conservative: a non-headline artifact that nonetheless
    carries a positive headline marker is treated AS headline and must satisfy the full chain.

    DEC20 / RT-3 (the discipline shift): an OPENLY-SUPERVISED leg (A8) makes NO label-free claim, so the
    §A.4 disjointness gate is DESCRIPTIVE (Δρ provenance), NOT the admissibility kill. Such an artifact is
    EXEMPT from the fail-closed §A.4 chain, but MUST (a) declare it makes no label-free claim (so the
    carve-out is not exploitable — §A.4 still binds any label-free claim, DEC15 symmetric clause) and
    (b) still carry the DESCRIPTIVE trained-selector Δρ block. The label-free path is UNCHANGED
    (openly_supervised is absent/False for every existing/label-free artifact).
    """
    if meta.get("openly_supervised") is True:
        if meta.get("label_free_claim") is True:
            raise ValueError(
                "DEC20: an openly_supervised artifact must NOT also claim label-free — §A.4 binds any "
                "label-free claim (DEC15 symmetric clause). Set _meta.label_free_claim=False.")
        block = meta.get("trained_selector_gate")
        if not isinstance(block, dict):
            raise ValueError(
                "DEC20: an openly_supervised headline must still carry the DESCRIPTIVE "
                "_meta.trained_selector_gate (Δρ provenance), even though gate_pass is not a kill.")
        assert_trained_gate_block(block, arm=meta.get("headline_seed") or "openly_supervised")
        return
    if not is_downstream_headline_artifact(meta):
        return
    if meta.get("headline_admissible") is not True:
        raise ValueError(
            "R5-1: headline artifact must declare _meta.headline_admissible is True; "
            f"got {meta.get('headline_admissible')!r}")
    if meta.get("mining_gate_pass") is not True:
        raise ValueError(
            "R5-1: headline artifact must declare _meta.mining_gate_pass is True; "
            f"got {meta.get('mining_gate_pass')!r}")
    if meta.get("trained_gate_pass") is not True:
        raise ValueError(
            "R5-1: headline artifact must declare _meta.trained_gate_pass is True; "
            f"got {meta.get('trained_gate_pass')!r}")
    block = meta.get("trained_selector_gate")
    if not isinstance(block, dict):
        raise ValueError(
            "R5-1: headline artifact must carry a present _meta.trained_selector_gate block; "
            f"got {type(block).__name__}")
    assert_trained_gate_block(block, arm=meta.get("headline_seed") or "trained_selector")


def assert_meta_complete(meta, extra_required=()):
    """Fail closed if any required `_meta` field is missing/empty, or `backends` is malformed."""
    req = tuple(REQUIRED_META_FIELDS) + tuple(extra_required)
    missing = [f for f in req if f not in meta or meta[f] in (None, "", {}, [])]
    if missing:
        raise ValueError(
            f"_meta incomplete (DEC9 provenance contract): missing/empty {missing}")
    backends = meta["backends"]
    if not isinstance(backends, dict) or not all(isinstance(v, str) and v for v in backends.values()):
        raise ValueError("_meta.backends must map each condition to a non-empty backend string")
    if not isinstance(meta["budgets"], dict):
        raise ValueError("_meta.budgets must be an object")


def _assert_trial_corpus(i, corpus):
    """Each per-trial corpus must carry dataset_id, split, background, and a doc_id OR selection key."""
    if not isinstance(corpus, dict):
        raise ValueError(f"per_trial[{i}].corpus must be an object")
    miss = [k for k in REQUIRED_CORPUS_FIELDS if not corpus.get(k)]
    if miss:
        raise ValueError(f"per_trial[{i}].corpus missing/empty {miss}")
    has_doc = corpus.get("doc_id") is not None          # 0 is a valid doc index — test presence
    if not (has_doc or corpus.get("selection_key")):
        raise ValueError(f"per_trial[{i}].corpus needs a doc_id or a deterministic selection_key")


def assert_trials_complete(per_trial, extra_required=()):
    """Fail closed if the per-trial array is empty, a record lacks a field, or a corpus is incomplete."""
    if not per_trial:
        raise ValueError("per_trial array is empty — nothing to persist")
    req = tuple(REQUIRED_TRIAL_FIELDS) + tuple(extra_required)
    for i, rec in enumerate(per_trial):
        missing = [f for f in req if f not in rec]
        if missing:
            raise ValueError(f"per_trial[{i}] (task={rec.get('task')}, "
                             f"cond={rec.get('condition')}) missing fields {missing}")
        _assert_trial_corpus(i, rec["corpus"])


def assert_provenance_coverage(per_trial, meta):
    """Every emitted condition must have a stamped backend and its method-specific budget."""
    conditions = {r["condition"] for r in per_trial}
    backends, budgets = meta.get("backends", {}), meta.get("budgets", {})
    for c in sorted(conditions):
        if c not in backends:
            raise ValueError(f"_meta.backends does not stamp a backend for emitted condition '{c}'")
        bk = CONDITION_BUDGET_KEY.get(c)
        if bk and bk not in budgets:
            raise ValueError(f"_meta.budgets missing '{bk}' for emitted condition '{c}'")


def aggregate_scores(per_trial, group_keys=("ctx_len",)):
    """Derive aggregates from the saved per-trial records — the ONLY derivation path.

    Returns {mean, n, metric, by_<key>: {value: mean}} for each requested group key.
    Aggregates are always computed here from `per_trial` so the saved summary cannot
    drift from the saved array (the F19/DEC10 overwrite-and-mismatch artifact).
    """
    scores = [float(r["score"]) for r in per_trial]
    metrics = {r["metric"] for r in per_trial}
    out = {
        "mean": float(np.mean(scores)) if scores else 0.0,
        "n": len(scores),
        "metric": sorted(metrics)[0] if len(metrics) == 1 else sorted(metrics),
    }
    for gk in group_keys:
        groups = {}
        for r in per_trial:
            groups.setdefault(r[gk], []).append(float(r["score"]))
        out[f"by_{gk}"] = {str(k): round(float(np.mean(v)), 6)
                           for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}
    return out


def build_results(per_trial, group_keys=("ctx_len",)):
    """Group the flat per-trial array into {`task/condition`: aggregate} rows, all derived."""
    results = {}
    keyed = {}
    for r in per_trial:
        keyed.setdefault(f"{r['task']}/{r['condition']}", []).append(r)
    for key, recs in keyed.items():
        results[key] = aggregate_scores(recs, group_keys=group_keys)
    return results


def write_artifact(out_path, per_trial, meta, *, group_keys=("ctx_len",),
                   meta_extra_required=(), trial_extra_required=(), extra_top_level=None):
    """Validate (fail-closed) then write the paper-grade artifact.

    Layout: {"results": <derived aggregates>, "per_trial": <flat source of truth>,
             "_meta": <provenance>, **extra_top_level}.
    """
    # Record the grouping so the artifact is self-describing — the verifier reads this rather than
    # guessing which by_* subgroups should exist (REV_2026-06-23_01 F2 follow-through).
    meta = {**meta, "aggregate_group_keys": list(group_keys)}
    assert_trials_complete(per_trial, trial_extra_required)
    assert_meta_complete(meta, meta_extra_required)
    assert_provenance_coverage(per_trial, meta)
    # R6-1 (round-5 design panel): enforce the §A.4 gate validators at WRITE time, BEFORE any bytes hit
    # disk — the SAME three asserters verify_paper_artifact runs, called on the SAME `_meta` object. This
    # closes the fail-open edge where a HEADLINE-marked artifact reached disk and could be mistaken for
    # paper-grade until a later `verify_paper_artifact` pass rejected it. All three are no-ops/exempt for a
    # NON-headline artifact (`is_downstream_headline_artifact` false — i.e. NIAH/RULER/LV-Eval/BABILong/W1
    # and any artifact carrying none of the downstream-headline markers), so the many shared callers of
    # write_artifact are unaffected; only a headline-marked downstream artifact triggers the requirement,
    # and a missing/failed gate RAISES here before `open(out_path, "w")`.
    assert_disjointness_gate(meta)
    assert_trained_selector_gate(meta)
    assert_headline_admissible(meta)
    results = build_results(per_trial, group_keys=group_keys)
    payload = {"results": results, "per_trial": per_trial, "_meta": meta}
    if extra_top_level:
        payload.update(extra_top_level)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def _diff_aggregate(key, saved, agg, atol):
    """Compare one saved aggregate against the re-derived one — mean, n, metric, and EVERY by_*."""
    out = []
    if not isinstance(saved, dict):
        return [f"{key}: saved aggregate is not an object"]
    if abs(float(saved.get("mean", float("nan"))) - agg["mean"]) > atol:
        out.append(f"{key}.mean: saved {saved.get('mean')} != re-derived {agg['mean']}")
    if saved.get("n") != agg["n"]:
        out.append(f"{key}.n: saved {saved.get('n')} != re-derived {agg['n']}")
    if saved.get("metric") != agg["metric"]:
        out.append(f"{key}.metric: saved {saved.get('metric')} != re-derived {agg['metric']}")
    for bk, bv in agg.items():
        if not bk.startswith("by_"):
            continue
        sv = saved.get(bk)
        if not isinstance(sv, dict):
            out.append(f"{key}.{bk}: missing or not an object in saved")
            continue
        for g, m in bv.items():
            if g not in sv:
                out.append(f"{key}.{bk}[{g}]: missing in saved")
            elif abs(float(sv[g]) - float(m)) > atol:
                out.append(f"{key}.{bk}[{g}]: saved {sv[g]} != re-derived {m}")
        for g in sv:
            if g not in bv:
                out.append(f"{key}.{bk}[{g}]: in saved but not re-derivable from per_trial")
    # Reject any stale/extra top-level field in the saved aggregate: the only legitimate keys are
    # exactly those the re-derivation produces (REV_2026-06-23_01__r2 F2). A leftover `by_*` from an
    # earlier grouping, or any hand-added field, must not pass silently.
    extra = set(saved) - set(agg)
    for k in sorted(extra):
        out.append(f"{key}.{k}: stale/extra field in saved not produced by re-derivation")
    return out


def rederive_check(payload, group_keys=("ctx_len",), atol=1e-9):
    """Verify every saved aggregate re-derives from the saved per_trial array.

    Compares the FULL aggregate object — `mean`, `n`, `metric`, and every `by_*` subgroup — so a
    stale/corrupted subgroup field cannot pass (REV_2026-06-23_01 F2). Returns (ok, problems).
    """
    if "per_trial" not in payload:
        return False, ["no per_trial array in artifact"]
    recomputed = build_results(payload["per_trial"], group_keys=group_keys)
    saved = payload.get("results", {})
    problems = []
    for key, agg in recomputed.items():
        if key not in saved:
            problems.append(f"{key}: present in per_trial but missing from results")
            continue
        problems.extend(_diff_aggregate(key, saved[key], agg, atol))
    for key in saved:
        if key not in recomputed:
            problems.append(f"{key}: in results but no per_trial records back it")
    return (len(problems) == 0), problems
