"""m1_alive_probe — M1-alive FROZEN-FEATURE separability probe (BASED-MM de-risk #1, AQ-6-adjacent).

THE QUESTION (handoff §3.0.1): does a FROZEN Qwen2.5-VL-7B's per-window representation LINEARLY carry
query-conditioned event-PRESENT vs event-ABSENT? This adjudicates the D1 fork and the cross-family
codex red-team's #1 challenge ("the recall<->false-emission coupling is a DECODER/calibration artifact,
not a representational wall — you measured the wrong knob"):
  * HIGH held-out AUC  -> the features CARRY the signal -> the D1 wall is the DECODER (production), NOT
    the representation -> M1 TALLYFLOW's by-construction additive readout is the LIVE method shot.
  * CHANCE AUC         -> the wall is REPRESENTATIONAL -> M1 dead; pivot the cell (scale / new task).

DESIGN (paired, video-matched, query-matched — the F36/O13 wrong-query discipline is built in):
  For each 505 question Q_r on video V that has a same-video, label-disjoint, span-disjoint partner Q_o
  (exactly the machine-exact decoy pairing of countledger_sft_eval.build_decoy_windows), one TRIPLE:
    present (y=1): (V, first gold span of Q_r, ask Q_r)   -- Q_r's event OCCURS in these frames
    absent  (y=0): (V, a gold span of Q_o,     ask Q_r)   -- Q_r's event is ABSENT (== the CP-A' decoy)
    wrong-q (ctrl): (V, first gold span of Q_r, ask Q_o)  -- SAME present frames, WRONG question ->
                    Q_o's event is absent here, so a QUERY-CONDITIONED 'present' signal must score this
                    ABSENT. A query-INVARIANT 'is-this-an-eventful-window' detector would score it
                    PRESENT -> that separates event-vs-not, not WHICH event -> M1 would double-count.
  Both present and absent are event-FUL, same video, same question text -> the ONLY thing that differs is
  whether the queried event is in the frames. Present vs wrong-q share the exact FRAMES and differ only
  in the QUESTION -> isolates query-conditioning.

FEATURE: one FROZEN forward per window (output_hidden_states=True, NO generation). Per layer we pool
(a) the mean over VISUAL tokens (primary; the M1 'per-segment perceiver feature') and (b) the last-token
hidden state (secondary; the decoder-facing summary).

PROBE: L2 logistic regression in a fold-safe StandardScaler->PCA->LogReg pipeline, GROUP-K-fold by
video_id (no video leaks across folds), pooled out-of-fold ROC AUC PER LAYER. Headline = best-layer OOF
AUC (visual-mean). Controls: (1) a label-PERMUTATION null with the SAME max-over-layers selection applied
under the null (guards the multiple-layer selection); (2) a random-Gaussian-feature floor (instrument
sanity, must be ~0.5); (3) the wrong-query gap (query-conditioning).

Split: `--extract` (GPU; writes the pooled-features npz) then `--score` (CPU; npz -> AUC + verdict).
`--selftest` touches NO torch/model/network — it tests the triple construction, the pooling, the
scoring machinery (synthetic separable vs random), and the frozen ORDERED verdict tree.

Run:  cd scripts
  CPU:  /home/andbu/miniconda3/envs/ml/bin/python m1_alive_probe.py --selftest
  GPU:  ... m1_alive_probe.py --extract --out research/m1_alive_features.npz
  CPU:  ... m1_alive_probe.py --score --features research/m1_alive_features.npz --out research/m1_alive_result.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import mm_common as MC

# ─────────────────────────── FROZEN verdict thresholds (pre-registered; see m1_alive_frozen_meta.json) ───
T_ALIVE_AUC = 0.80        # best-layer OOF AUC at/above this = features linearly carry present/absent
T_ALIVE_MARGIN = 0.10     # ...AND at least this far above the permutation-null 95th percentile
T_DEAD_AUC = 0.60         # best-layer OOF AUC at/below this (or ~at the null) = representational wall
T_WRONGQ_GAP = 0.15       # present-meanprob - wrongq-meanprob at/above this = query-CONDITIONED
T_WRONGQ_ABS = 0.50       # ...AND wrongq mean prob below this (wrong-query windows read as ABSENT)
T_RANDFEAT_MAX = 0.62     # random-feature best-layer AUC above this = instrument leak -> INVALID
T_NULL_P95_MAX = 0.68     # permutation-null p95 above this = broken CV/label structure -> INVALID

ALIVE = "M1_ALIVE_DECODER_WALL"           # -> fund M1 (features carry the signal; decoder is the wall)
DEAD = "M1_DEAD_REPRESENTATIONAL_WALL"    # -> pivot the cell (scale / new task)
INDET = "INDETERMINATE_HUMAN"             # -> middle band OR high-but-query-invariant -> human call
INVALID = "INVALID_INSTRUMENT"            # -> control/sanity failed; do not read the headline

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


# ───────────────────────────── triple construction (CPU-real; mirrors build_decoy_windows) ──────────
def build_probe_triples(rows: Sequence[dict]) -> List[dict]:
    """One present/absent/wrong-query triple per 505 question that has a valid same-video decoy partner.

    Mirrors countledger_sft_eval.build_decoy_windows EXACTLY (same label-disjoint content-stem test, same
    conservative span-overlap test, at-most-one partner per question, same de-dup) so the ABSENT arm here
    is precisely the CP-A' decoy set — and additionally records the PRESENT span (Q_r's first concrete
    gold span) and the WRONG question (the partner Q_o's text). Uses the validated primitives from the
    eval module (imported lazily; that import pulls torch)."""
    from countledger_sft_eval import _content_stems, _spans_overlap  # noqa: WPS433 (lazy; torch-heavy pkg)
    from loong_common import norm_title as _norm

    by_video: Dict[object, List[dict]] = {}
    for r in rows:
        vid = r.get("video_id")
        if vid is None:
            continue
        by_video.setdefault(vid, []).append(r)

    triples: List[dict] = []
    for r in rows:
        vid = r.get("video_id")
        if vid is None:
            continue
        e_stems = _content_stems(r.get("question", ""))
        s_q = list(r.get("spans") or [])
        pres_span = next((s for s in s_q if s and s[0] is not None), None)  # a CONCRETE present window
        if not e_stems or pres_span is None:
            continue
        made = False
        for other in by_video.get(vid, []):
            if made:
                break
            if other is r:
                continue
            if e_stems & _content_stems(other.get("question", "")):      # (i) label-disjoint events
                continue
            for s_prime in (other.get("spans") or []):
                if s_prime[0] is None or _spans_overlap(s_prime, s_q):    # (ii) E-absent (disjoint) window
                    continue
                triples.append({
                    "video_id": vid, "video_url": r.get("video_url"), "youtube_id": r.get("youtube_id"),
                    "q_present": r.get("question", ""), "span_present": tuple(pres_span),
                    "span_absent": tuple(s_prime), "q_wrong": other.get("question", ""),
                    "present_qid": r.get("question_id"), "other_qid": other.get("question_id"),
                })
                made = True
                break
    seen, uniq = set(), []
    for t in triples:
        k = (t["video_id"], t["span_present"], t["span_absent"], _norm(t["q_present"]), _norm(t["q_wrong"]))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(t)
    return uniq


def _win_key(vid, span, question) -> Tuple:
    from loong_common import norm_title as _norm
    return (vid, (float(span[0]), None if span[1] is None else float(span[1])), _norm(question))


def unique_windows(triples: Sequence[dict]) -> List[dict]:
    """The distinct (video, span, question) windows to run the frozen forward on (present+absent share no
    key with wrong-q since the question differs; present/wrong-q share frames but not the question)."""
    seen, out = {}, []
    for t in triples:
        for role, span, q in (("present", t["span_present"], t["q_present"]),
                              ("absent", t["span_absent"], t["q_present"]),
                              ("wrongq", t["span_present"], t["q_wrong"])):
            k = _win_key(t["video_id"], span, q)
            if k in seen:
                continue
            seen[k] = True
            out.append({"key": k, "video_id": t["video_id"], "video_url": t["video_url"],
                        "youtube_id": t["youtube_id"], "span": (float(span[0]),
                        None if span[1] is None else float(span[1])), "question": q, "role_hint": role})
    return out


# ─────────────────────────────────────── pooling (CPU-real, torch-free) ─────────────────────────────
def pool_hidden_states(hidden_states, input_ids, image_token_id: int,
                       video_token_id: Optional[int] = None) -> Dict[str, np.ndarray]:
    """(L+1) per-layer states (each (seq, d)) + input_ids (seq,) -> {'visual_mean': (L+1, d),
    'last': (L+1, d)} as fp32 numpy. Visual mask = input_ids in {image_token_id, video_token_id}. If NO
    visual token is found (id mismatch), fall back to the all-token mean and flag via 'n_visual'==0 so the
    caller records the degradation. Accepts numpy or torch tensors (converts via np.asarray)."""
    ids = np.asarray(input_ids).reshape(-1)
    vis = (ids == image_token_id)
    if video_token_id is not None:
        vis = vis | (ids == video_token_id)
    n_visual = int(vis.sum())
    vmean, last = [], []
    for h in hidden_states:
        H = np.asarray(h, dtype=np.float32)
        if H.ndim == 3:                        # (1, seq, d) -> (seq, d)
            H = H[0]
        pool_rows = H[vis] if n_visual > 0 else H
        vmean.append(pool_rows.mean(axis=0))
        last.append(H[-1])
    return {"visual_mean": np.stack(vmean).astype(np.float32),
            "last": np.stack(last).astype(np.float32), "n_visual": n_visual}


# ───────────────────────────────────────── scoring (CPU; sklearn) ───────────────────────────────────
def _pipeline(pca_dim: int, seed: int):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    return Pipeline([("sc", StandardScaler()),
                     ("pca", PCA(n_components=pca_dim, random_state=seed)),
                     ("lr", LogisticRegression(C=1.0, max_iter=2000))])


def _oof_auc_impl(X: np.ndarray, y: np.ndarray, groups: np.ndarray, pca_dim: int,
                  n_splits: int, seed: int) -> float:
    """Pooled out-of-fold ROC AUC under GROUP-K-fold by `groups` (video). PCA dim is clamped to the data."""
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    ng = len(np.unique(groups))
    k = int(max(2, min(n_splits, ng)))
    dim = int(max(2, min(pca_dim, X.shape[1], X.shape[0] - X.shape[0] // k - 1)))
    proba = cross_val_predict(_pipeline(dim, seed), X, y, groups=groups,
                              cv=GroupKFold(n_splits=k), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba))


def per_layer_auc(feats_pos: np.ndarray, feats_neg: np.ndarray, groups_pos: np.ndarray,
                  groups_neg: np.ndarray, pca_dim: int = 128, n_splits: int = 5,
                  seed: int = 0) -> List[float]:
    """feats_* : (N, L+1, d). Returns per-layer pooled OOF AUC (present=1 vs absent=0)."""
    y = np.concatenate([np.ones(len(feats_pos)), np.zeros(len(feats_neg))]).astype(int)
    g = np.concatenate([groups_pos, groups_neg])
    aucs = []
    for L in range(feats_pos.shape[1]):
        X = np.concatenate([feats_pos[:, L, :], feats_neg[:, L, :]], axis=0).astype(np.float64)
        aucs.append(_oof_auc_impl(X, y, g, pca_dim, n_splits, seed))
    return aucs


def permutation_null(feats_pos: np.ndarray, feats_neg: np.ndarray, groups_pos: np.ndarray,
                     groups_neg: np.ndarray, B: int, pca_dim: int, n_splits: int,
                     seed: int) -> np.ndarray:
    """Max-over-layers OOF AUC under B label permutations (shuffle y, keep X/groups). Returns (B,) of the
    per-permutation BEST-layer AUC — the honest null for the max-over-layers selection."""
    rng = MC.get_rng(seed)
    y = np.concatenate([np.ones(len(feats_pos)), np.zeros(len(feats_neg))]).astype(int)
    g = np.concatenate([groups_pos, groups_neg])
    Xall = np.concatenate([feats_pos, feats_neg], axis=0).astype(np.float64)   # (N, L+1, d)
    out = np.empty(B, dtype=np.float64)
    for b in range(B):
        yp = rng.permutation(y)
        best = 0.0
        for L in range(Xall.shape[1]):
            best = max(best, _oof_auc_impl(Xall[:, L, :], yp, g, pca_dim, n_splits, seed + b + 1))
        out[b] = best
        if (b + 1) % 20 == 0:
            print(f"[m1-alive] perm-null {b + 1}/{B} (running p95={np.percentile(out[:b + 1], 95):.3f})",
                  flush=True)
    return out


def wrong_query_gap(feats_pos: np.ndarray, feats_neg: np.ndarray, feats_wrongq: np.ndarray,
                    groups_pos: np.ndarray, groups_neg: np.ndarray, best_layer: int,
                    pca_dim: int, n_splits: int, seed: int) -> Dict[str, float]:
    """Fit the best-layer pipeline (present vs absent) OOF for the present mean prob, and refit on ALL
    present+absent to score the held-out wrong-query windows. Gap = present_meanprob - wrongq_meanprob."""
    from sklearn.model_selection import GroupKFold, cross_val_predict
    y = np.concatenate([np.ones(len(feats_pos)), np.zeros(len(feats_neg))]).astype(int)
    g = np.concatenate([groups_pos, groups_neg])
    X = np.concatenate([feats_pos[:, best_layer, :], feats_neg[:, best_layer, :]], axis=0).astype(np.float64)
    ng = len(np.unique(g))
    k = int(max(2, min(n_splits, ng)))
    dim = int(max(2, min(pca_dim, X.shape[1], X.shape[0] - X.shape[0] // k - 1)))
    proba = cross_val_predict(_pipeline(dim, seed), X, y, groups=g,
                              cv=GroupKFold(n_splits=k), method="predict_proba")[:, 1]
    present_mp = float(proba[y == 1].mean())
    absent_mp = float(proba[y == 0].mean())
    pipe = _pipeline(dim, seed).fit(X, y)
    wq = pipe.predict_proba(feats_wrongq[:, best_layer, :].astype(np.float64))[:, 1]
    wrongq_mp = float(wq.mean())
    return {"present_meanprob": present_mp, "absent_meanprob": absent_mp,
            "wrongq_meanprob": wrongq_mp, "gap_present_minus_wrongq": present_mp - wrongq_mp}


def random_feature_auc(n_pos: int, n_neg: int, d: int, groups_pos: np.ndarray, groups_neg: np.ndarray,
                       n_layers: int, pca_dim: int, n_splits: int, seed: int) -> float:
    """Instrument sanity: Gaussian random features (same shape, same group-CV, same max-over-layers
    selection) MUST give ~0.5. A materially-higher value means the CV/group structure leaks the label."""
    rng = MC.get_rng(seed + 777)
    fp = rng.standard_normal((n_pos, n_layers, d)).astype(np.float32)
    fn = rng.standard_normal((n_neg, n_layers, d)).astype(np.float32)
    return float(max(per_layer_auc(fp, fn, groups_pos, groups_neg, pca_dim, n_splits, seed)))


# ─────────────────────────────────── the FROZEN ordered verdict tree ────────────────────────────────
def m1_alive_verdict(m: Dict[str, float]) -> Dict[str, object]:
    """Ordered, fail-closed. m needs: best_auc, null_p95, random_feature_auc, wrongq_gap, wrongq_meanprob."""
    best = float(m["best_auc"])
    null_p95 = float(m["null_p95"])
    randf = float(m["random_feature_auc"])
    gap = float(m["wrongq_gap"])
    wq = float(m["wrongq_meanprob"])
    query_conditioned = (gap >= T_WRONGQ_GAP) and (wq < T_WRONGQ_ABS)

    # 0. instrument sanity (a leak or broken CV makes the headline unreadable)
    if randf > T_RANDFEAT_MAX:
        return {"verdict": INVALID, "reason": f"random-feature AUC {randf:.3f} > {T_RANDFEAT_MAX} (leak)",
                "query_conditioned": query_conditioned}
    if null_p95 > T_NULL_P95_MAX:
        return {"verdict": INVALID, "reason": f"permutation-null p95 {null_p95:.3f} > {T_NULL_P95_MAX}",
                "query_conditioned": query_conditioned}
    # 1. DEAD — at/below the dead bar, or not above the max-selection null
    if best <= T_DEAD_AUC or best <= null_p95 + 0.02:
        return {"verdict": DEAD, "reason": f"best-layer AUC {best:.3f} <= {T_DEAD_AUC} or ~null "
                f"(p95 {null_p95:.3f})", "query_conditioned": query_conditioned}
    # 2. ALIVE — clears the alive bar AND the null margin AND is query-conditioned
    if best >= T_ALIVE_AUC and best >= null_p95 + T_ALIVE_MARGIN:
        if query_conditioned:
            return {"verdict": ALIVE, "reason": f"best-layer AUC {best:.3f} >= {T_ALIVE_AUC} and "
                    f">= null_p95+{T_ALIVE_MARGIN}; query-conditioned (gap {gap:.3f}, wrongq {wq:.3f})",
                    "query_conditioned": True}
        return {"verdict": INDET, "reason": f"AUC {best:.3f} clears the alive bar but is QUERY-INVARIANT "
                f"(gap {gap:.3f} < {T_WRONGQ_GAP} or wrongq {wq:.3f} >= {T_WRONGQ_ABS}) — separates "
                "eventful-vs-not, not WHICH event (M1 double-count risk)", "query_conditioned": False}
    # 3. middle band -> human
    return {"verdict": INDET, "reason": f"best-layer AUC {best:.3f} in the middle band "
            f"({T_DEAD_AUC}, {T_ALIVE_AUC}) / margin — human call", "query_conditioned": query_conditioned}


# ─────────────────────────────────────── GPU extraction (lazy torch) ────────────────────────────────
def extract_features(out_npz: str, model_id: str = DEFAULT_MODEL, max_frames: int = 12,
                     tag: str = "_probe", smoke_k: int = 0) -> Dict[str, object]:
    """Load the FROZEN base, build triples on the pinned 505, run ONE forward per unique window
    (output_hidden_states, no generation), pool visual-mean + last per layer, save the npz."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    import torch
    import countledger_probe as P
    import countledger_probe_gpu as PG
    import ledger_v_gpu as LG
    from countledger_sft_eval import _load_505_rows_and_null

    P._ipv4()
    rows, _rbq, _assign, _cfg = _load_505_rows_and_null()
    triples = build_probe_triples(rows)
    if smoke_k:
        triples = triples[:smoke_k]
    wins = unique_windows(triples)
    print(f"[m1-alive] {len(rows)} rows -> {len(triples)} triples -> {len(wins)} unique windows", flush=True)

    model, proc = PG.load_qwen(model_id)
    img_tok = int(getattr(model.config, "image_token_id", 151655))
    vid_tok = getattr(model.config, "video_token_id", None)
    vid_tok = int(vid_tok) if vid_tok is not None else None

    feats: Dict[Tuple, Dict[str, np.ndarray]] = {}
    n_dead, n_novis = 0, 0
    for i, w in enumerate(wins):
        vid = LG.youtube_id(w["video_url"])
        a, b = w["span"]
        if vid is None or a is None:
            n_dead += 1
            continue
        path = LG.download_section(vid, w["video_url"], a, b, tag=tag)
        if not path:
            n_dead += 1
            continue
        frames = LG.decode_frames(path, max_frames)
        if not frames:
            n_dead += 1
            continue
        prompt = PG._prompt_for("standard", a, b, w["question"], "")
        content = [{"type": "image", "image": im} for im in frames] + [{"type": "text", "text": prompt}]
        text = proc.apply_chat_template([{"role": "user", "content": content}],
                                        tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=frames, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True, use_cache=False)
        hs = [h.detach().float().cpu().numpy()[0] for h in out.hidden_states]
        pooled = pool_hidden_states(hs, inputs["input_ids"][0].cpu().numpy(), img_tok, vid_tok)
        if pooled["n_visual"] == 0:
            n_novis += 1
        feats[w["key"]] = {"visual_mean": pooled["visual_mean"].astype(np.float16),
                           "last": pooled["last"].astype(np.float16)}
        del out, inputs
        if (i + 1) % 50 == 0:
            torch.cuda.empty_cache()
            print(f"[m1-alive] extracted {i + 1}/{len(wins)} (dead {n_dead}, no-visual {n_novis})", flush=True)

    # assemble aligned present/absent/wrongq arrays over triples where ALL THREE windows decoded
    def _get(vid, span, q, pool):
        f = feats.get(_win_key(vid, span, q))
        return None if f is None else f[pool]

    kept, P_vm, A_vm, W_vm, P_lt, A_lt, W_lt, groups = [], [], [], [], [], [], [], []
    for t in triples:
        pv = _get(t["video_id"], t["span_present"], t["q_present"], "visual_mean")
        av = _get(t["video_id"], t["span_absent"], t["q_present"], "visual_mean")
        wv = _get(t["video_id"], t["span_present"], t["q_wrong"], "visual_mean")
        pl = _get(t["video_id"], t["span_present"], t["q_present"], "last")
        al = _get(t["video_id"], t["span_absent"], t["q_present"], "last")
        wl = _get(t["video_id"], t["span_present"], t["q_wrong"], "last")
        if any(x is None for x in (pv, av, wv, pl, al, wl)):
            continue
        P_vm.append(pv); A_vm.append(av); W_vm.append(wv)
        P_lt.append(pl); A_lt.append(al); W_lt.append(wl)
        groups.append(int(t["video_id"]))
        kept.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in t.items()})

    arrs = dict(
        present_visual_mean=np.asarray(P_vm, dtype=np.float16), absent_visual_mean=np.asarray(A_vm, dtype=np.float16),
        wrongq_visual_mean=np.asarray(W_vm, dtype=np.float16), present_last=np.asarray(P_lt, dtype=np.float16),
        absent_last=np.asarray(A_lt, dtype=np.float16), wrongq_last=np.asarray(W_lt, dtype=np.float16),
        groups=np.asarray(groups, dtype=np.int64),
    )
    meta = {"model_id": model_id, "max_frames": max_frames, "n_rows": len(rows), "n_triples": len(triples),
            "n_unique_windows": len(wins), "n_windows_decoded": len(feats), "n_windows_dead": n_dead,
            "n_windows_no_visual": n_novis, "n_kept_triples": len(kept),
            "image_token_id": img_tok, "video_token_id": vid_tok, "smoke_k": smoke_k}
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)) or ".", exist_ok=True)
    np.savez_compressed(out_npz, meta=json.dumps(meta), triples=json.dumps(kept), **arrs)
    print(f"[m1-alive] wrote {out_npz}: kept {len(kept)}/{len(triples)} full triples "
          f"({len(feats)}/{len(wins)} windows decoded, {n_dead} dead, {n_novis} no-visual)", flush=True)
    return meta


# ───────────────────────────────────────────── scoring driver ───────────────────────────────────────
def score(features_npz: str, out_json: str, pooling: str = "visual_mean", B: int = 200,
          pca_dim: int = 128, n_splits: int = 5, seed: int = 0) -> Dict[str, object]:
    z = np.load(features_npz, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    groups = z["groups"]
    fp = z[f"present_{pooling}"].astype(np.float32)
    fn = z[f"absent_{pooling}"].astype(np.float32)
    fw = z[f"wrongq_{pooling}"].astype(np.float32)
    n = len(fp)
    print(f"[m1-alive] scoring {pooling}: n_triples={n}, layers={fp.shape[1]}, d={fp.shape[2]}, "
          f"videos={len(np.unique(groups))}", flush=True)

    aucs = per_layer_auc(fp, fn, groups, groups, pca_dim, n_splits, seed)
    best_layer = int(np.argmax(aucs))
    best_auc = float(aucs[best_layer])
    print(f"[m1-alive] per-layer AUC: best L{best_layer}={best_auc:.3f}; computing perm-null (B={B})...",
          flush=True)
    null = permutation_null(fp, fn, groups, groups, B, pca_dim, n_splits, seed)
    null_p95 = float(np.percentile(null, 95))
    null_mean = float(null.mean())
    wq = wrong_query_gap(fp, fn, fw, groups, groups, best_layer, pca_dim, n_splits, seed)
    randf = random_feature_auc(n, n, fp.shape[2], groups, groups, fp.shape[1], pca_dim, n_splits, seed)

    m = {"best_auc": best_auc, "best_layer": best_layer, "null_p95": null_p95, "null_mean": null_mean,
         "random_feature_auc": randf, "wrongq_gap": wq["gap_present_minus_wrongq"],
         "wrongq_meanprob": wq["wrongq_meanprob"], "present_meanprob": wq["present_meanprob"],
         "absent_meanprob": wq["absent_meanprob"]}
    v = m1_alive_verdict(m)
    result = {"probe": "m1_alive_frozen_feature_separability", "pooling": pooling, "features_npz": features_npz,
              "extract_meta": meta, "per_layer_auc": [round(a, 4) for a in aucs],
              "metrics": {k: round(x, 4) if isinstance(x, float) else x for k, x in m.items()},
              "controls": {"permutation_null_B": B, "null_mean": round(null_mean, 4),
                           "null_p95": round(null_p95, 4), "random_feature_auc": round(randf, 4),
                           "wrong_query": {k: round(x, 4) for k, x in wq.items()}},
              "thresholds": {"T_ALIVE_AUC": T_ALIVE_AUC, "T_ALIVE_MARGIN": T_ALIVE_MARGIN,
                             "T_DEAD_AUC": T_DEAD_AUC, "T_WRONGQ_GAP": T_WRONGQ_GAP,
                             "T_WRONGQ_ABS": T_WRONGQ_ABS, "T_RANDFEAT_MAX": T_RANDFEAT_MAX,
                             "T_NULL_P95_MAX": T_NULL_P95_MAX},
              "verdict": v}
    print(f"[m1-alive] VERDICT={v['verdict']} :: {v['reason']}", flush=True)
    print(f"[m1-alive] best-layer AUC={best_auc:.3f} (L{best_layer}) null(mean/p95)={null_mean:.3f}/"
          f"{null_p95:.3f} randfeat={randf:.3f} wrongq_gap={wq['gap_present_minus_wrongq']:.3f} "
          f"present_mp={wq['present_meanprob']:.3f} wrongq_mp={wq['wrongq_meanprob']:.3f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[m1-alive] wrote -> {out_json}", flush=True)
    return result


# ────────────────────────────────────────────── selftests ───────────────────────────────────────────
def _fixture_rows() -> List[dict]:
    # video 7: two label-disjoint, span-disjoint counting Qs -> a valid triple each way.
    # video 9: a lone Q (no same-video partner) -> contributes NO triple.
    return [
        {"video_id": 7, "question_id": 1, "question": "how many dogs bark", "video_url": "u7",
         "youtube_id": "y7", "spans": [(10.0, 20.0)]},
        {"video_id": 7, "question_id": 2, "question": "how many cars pass", "video_url": "u7",
         "youtube_id": "y7", "spans": [(40.0, 50.0)]},
        {"video_id": 9, "question_id": 3, "question": "how many birds fly", "video_url": "u9",
         "youtube_id": "y9", "spans": [(5.0, 8.0)]},
    ]


def _e1_triples_match_decoys() -> None:
    from countledger_sft_eval import build_decoy_windows
    rows = _fixture_rows()
    triples = build_probe_triples(rows)
    decoys = build_decoy_windows(rows)
    assert len(triples) == len(decoys) == 2, (len(triples), len(decoys))
    # every triple's ABSENT (video, span, ask-Q_r) equals some decoy (video, decoy_span, question)
    dset = {(d["video_id"], tuple(d["decoy_span"]), d["question"]) for d in decoys}
    for t in triples:
        assert (t["video_id"], t["span_absent"], t["q_present"]) in dset, t
        assert t["video_id"] == 7 and t["q_present"] != t["q_wrong"]      # wrong-q is a DIFFERENT question
        assert t["span_present"] != t["span_absent"]                       # present frames != absent frames


def _e2_unique_windows_shapes() -> None:
    triples = build_probe_triples(_fixture_rows())
    wins = unique_windows(triples)
    # The two triples share windows across roles, so dedup by (video,span,question) collapses 6 role-slots
    # to 4 distinct forwards: T1.wrongq (cars@10-20) == T2.absent, and T1.absent (dogs@40-50) == T2.wrongq.
    # {(dogs,10-20), (dogs,40-50), (cars,10-20), (cars,40-50)}.
    keys = {(w["span"], w["question"]) for w in wins}
    assert len(wins) == 4 and len(keys) == 4, [(w["span"], w["question"]) for w in wins]
    for w in wins:
        assert w["video_id"] == 7 and w["question"]


def _e3_pooling_visual_vs_all() -> None:
    # 3 layers, seq of 5 tokens (d=4); tokens 1,2 are image tokens (id=99)
    ids = np.array([7, 99, 99, 8, 9])
    hs = [np.arange(5 * 4).reshape(5, 4).astype(np.float32) + 100 * L for L in range(3)]
    out = pool_hidden_states(hs, ids, image_token_id=99)
    assert out["n_visual"] == 2 and out["visual_mean"].shape == (3, 4) and out["last"].shape == (3, 4)
    # layer 0 visual mean = mean of rows 1,2 = mean([4..7],[8..11]) = [6,7,8,9]
    assert np.allclose(out["visual_mean"][0], np.array([6, 7, 8, 9], dtype=np.float32)), out["visual_mean"][0]
    assert np.allclose(out["last"][0], np.array([16, 17, 18, 19], dtype=np.float32))
    # no visual token -> falls back to all-token mean and flags n_visual==0
    out2 = pool_hidden_states(hs, np.array([7, 8, 9, 10, 11]), image_token_id=99)
    assert out2["n_visual"] == 0 and np.allclose(out2["visual_mean"][0], hs[0].mean(axis=0))


def _synth_features(n: int, d: int, n_layers: int, sep_layer: int, sep: float, seed: int):
    """Present/absent/wrongq feature cubes. Only `sep_layer` carries a query-conditioned present/absent
    signal: present has +sep on axis 0, absent -sep; wrong-q (present frames, wrong q) sits at the ABSENT
    location (query-conditioned). Groups = 5 videos. Other layers are pure noise."""
    rng = MC.get_rng(seed)
    def cube():
        return rng.standard_normal((n, n_layers, d)).astype(np.float32)
    fp, fa, fw = cube(), cube(), cube()
    fp[:, sep_layer, 0] += sep
    fa[:, sep_layer, 0] -= sep
    fw[:, sep_layer, 0] -= sep         # wrong-q reads as ABSENT -> query-conditioned
    groups = (np.arange(n) % 5).astype(np.int64)
    return fp, fa, fw, groups


def _e4_scoring_separates_and_null_is_chance() -> None:
    fp, fa, fw, g = _synth_features(n=60, d=8, n_layers=4, sep_layer=2, sep=3.0, seed=0)
    aucs = per_layer_auc(fp, fa, g, g, pca_dim=6, n_splits=5, seed=0)
    assert np.argmax(aucs) == 2 and aucs[2] > 0.9, aucs
    null = permutation_null(fp, fa, g, g, B=15, pca_dim=6, n_splits=5, seed=0)
    assert float(np.percentile(null, 95)) < 0.85, null           # label-shuffle kills the signal
    randf = random_feature_auc(60, 60, 8, g, g, 4, pca_dim=6, n_splits=5, seed=0)
    assert randf < 0.85, randf                                    # random features ~ chance under max-sel
    wq = wrong_query_gap(fp, fa, fw, g, g, best_layer=2, pca_dim=6, n_splits=5, seed=0)
    assert wq["present_meanprob"] > 0.7 and wq["wrongq_meanprob"] < 0.4, wq   # query-conditioned


def _e5_verdict_alive() -> None:
    v = m1_alive_verdict({"best_auc": 0.88, "null_p95": 0.62, "random_feature_auc": 0.55,
                          "wrongq_gap": 0.4, "wrongq_meanprob": 0.25})
    assert v["verdict"] == ALIVE and v["query_conditioned"], v


def _e6_verdict_dead() -> None:
    v = m1_alive_verdict({"best_auc": 0.57, "null_p95": 0.60, "random_feature_auc": 0.55,
                          "wrongq_gap": 0.1, "wrongq_meanprob": 0.5})
    assert v["verdict"] == DEAD, v
    # also DEAD if AUC is only marginally above the null even when numerically > T_DEAD
    v2 = m1_alive_verdict({"best_auc": 0.63, "null_p95": 0.62, "random_feature_auc": 0.55,
                           "wrongq_gap": 0.4, "wrongq_meanprob": 0.2})
    assert v2["verdict"] == DEAD, v2


def _e7_verdict_indeterminate_and_query_invariant() -> None:
    # middle band
    v = m1_alive_verdict({"best_auc": 0.72, "null_p95": 0.58, "random_feature_auc": 0.55,
                          "wrongq_gap": 0.4, "wrongq_meanprob": 0.2})
    assert v["verdict"] == INDET and "middle band" in v["reason"], v
    # high AUC but QUERY-INVARIANT (wrong-q also reads present) -> INDET with the double-count reason
    v2 = m1_alive_verdict({"best_auc": 0.9, "null_p95": 0.6, "random_feature_auc": 0.55,
                           "wrongq_gap": 0.02, "wrongq_meanprob": 0.85})
    assert v2["verdict"] == INDET and not v2["query_conditioned"] and "QUERY-INVARIANT" in v2["reason"], v2


def _e8_verdict_invalid_instrument() -> None:
    v = m1_alive_verdict({"best_auc": 0.9, "null_p95": 0.6, "random_feature_auc": 0.7,
                          "wrongq_gap": 0.4, "wrongq_meanprob": 0.2})
    assert v["verdict"] == INVALID and "random-feature" in v["reason"], v
    v2 = m1_alive_verdict({"best_auc": 0.9, "null_p95": 0.72, "random_feature_auc": 0.55,
                           "wrongq_gap": 0.4, "wrongq_meanprob": 0.2})
    assert v2["verdict"] == INVALID and "permutation-null" in v2["reason"], v2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--extract", action="store_true", help="GPU: frozen forward -> pooled features npz")
    ap.add_argument("--score", action="store_true", help="CPU: features npz -> per-layer AUC + verdict")
    ap.add_argument("--out", default="research/m1_alive_features.npz")
    ap.add_argument("--features", default="research/m1_alive_features.npz")
    ap.add_argument("--result", default="research/m1_alive_result.json")
    ap.add_argument("--pooling", default="visual_mean", choices=["visual_mean", "last"])
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--pca-dim", type=int, default=128)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-frames", type=int, default=12)
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()

    if args.selftest:
        return MC.run_selftests(
            [("e1_triples_match_decoys", _e1_triples_match_decoys),
             ("e2_unique_windows_shapes", _e2_unique_windows_shapes),
             ("e3_pooling_visual_vs_all", _e3_pooling_visual_vs_all),
             ("e4_scoring_separates_and_null_is_chance", _e4_scoring_separates_and_null_is_chance),
             ("e5_verdict_alive", _e5_verdict_alive),
             ("e6_verdict_dead", _e6_verdict_dead),
             ("e7_verdict_indeterminate_and_query_invariant", _e7_verdict_indeterminate_and_query_invariant),
             ("e8_verdict_invalid_instrument", _e8_verdict_invalid_instrument)],
            "m1_alive_probe")
    if args.extract:
        extract_features(args.out, model_id=args.model, max_frames=args.max_frames, smoke_k=args.smoke)
        return 0
    if args.score:
        score(args.features, args.result, pooling=args.pooling, B=args.B, pca_dim=args.pca_dim)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
