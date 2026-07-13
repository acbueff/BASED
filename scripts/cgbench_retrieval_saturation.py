"""cgbench_retrieval_saturation — the O13-saturation de-risk (does the PANEL already find the clue?).

THE DECISIVE panel-beat question (human DEC 2026-07-13). CG-Bench Phase-2 showed localization has apparent
headroom (gold clue >> uniform whole-video glance). BUT the mandate is to beat the FULL panel, which
INCLUDES retrieval (BM25 + dense + cross-encoder reranker + IRCoT). CG-Bench is CLUE-GROUNDED, so the panel
would retrieve toward the clue. If the TEXT-retrieval panel over CG-Bench's subtitles already LOCATES the
gold clue span, the panel accesses the same evidence an AV retriever would deliver -> no AV-method win
(the O13 saturation lesson). If the clue is NON-LEXICAL (audio / visual-only, not in the subtitles) ->
text retrieval MISSES it -> an AV retriever has genuine room over the panel.

MEASURE (pure DATA + text models — NO full videos, NO Omni, cheap): for each question, window the video's
timestamped subtitles, rank windows by relevance to the question with the real panel retrievers, and score
RETRIEVAL-RECALL@k of the GOLD clue span (does a top-k window temporally OVERLAP a clue interval?). Compare
to a RANDOM-recall baseline (the O13 chance control). Retrievers (all offline-cached):
  bm25      (rank_bm25, lexical)         dense (BAAI/bge-base-en-v1.5)      rerank (BAAI/bge-reranker-base)
VERDICT (DRAFT bars):
  RETRIEVAL_SATURATES : best-retriever recall@5 >= T_SAT (>=0.60) AND >> random -> the panel finds the clue
                        -> the AV method cannot beat the panel on clue access -> the cell is DEAD for a
                        panel-beat (O13, on CG-Bench).
  NON_LEXICAL_ROOM    : best recall@5 <= T_ROOM (<=0.35) or ~ random -> the clue is not lexically findable
                        -> an audio/visual retriever that finds it has room over the text panel -> BUILD.
  INDETERMINATE       : middle -> human.

CPU (bm25/tfidf/parse/window/overlap/recall/verdict) + light model calls for dense/rerank (CPU or GPU).
`--selftest` touches NO model/network.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import mm_common as MC

T_SAT = 0.60      # best-retriever recall@5 at/above this (and >> random) -> panel finds the clue -> DEAD
T_ROOM = 0.35     # best-retriever recall@5 at/below this (or ~ random) -> non-lexical -> AV room -> BUILD
WIN_S = 30.0      # subtitle window length (s); clues are seconds -> a window "hits" if it overlaps a clue
DATA = "data/cgbench"

SATURATES = "RETRIEVAL_SATURATES_DEAD"
ROOM = "NON_LEXICAL_ROOM_BUILD"
INDET = "INDETERMINATE_HUMAN"


# ─────────────────────────────────────────── SRT + windows (CPU) ────────────────────────────────────
_TS = re.compile(r"(\d\d):(\d\d):(\d\d)[,.](\d\d\d)\s*-->\s*(\d\d):(\d\d):(\d\d)[,.](\d\d\d)")


def parse_srt(path: str) -> List[Tuple[float, float, str]]:
    """Parse an .srt into [(start_s, end_s, text)] (HH:MM:SS,mmm timestamps)."""
    out, cur_ts, buf = [], None, []
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = _TS.search(line)
        if m:
            if cur_ts and buf:
                out.append((cur_ts[0], cur_ts[1], " ".join(buf).strip()))
            g = [int(x) for x in m.groups()]
            cur_ts = (g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0,
                      g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0)
            buf = []
        elif line.strip() and not line.strip().isdigit():
            buf.append(line.strip())
    if cur_ts and buf:
        out.append((cur_ts[0], cur_ts[1], " ".join(buf).strip()))
    return out


def window_subs(segs: Sequence[Tuple[float, float, str]], win_s: float = WIN_S) -> List[Tuple[float, float, str]]:
    """Bucket subtitle segments into fixed [k*win_s,(k+1)*win_s) windows with concatenated text (empty
    windows dropped). The retrieval unit = a time window (what a retriever would return)."""
    if not segs:
        return []
    end = max(e for _, e, _ in segs)
    buckets: Dict[int, List[str]] = {}
    for a, b, t in segs:
        if t:
            buckets.setdefault(int((a + b) / 2 // win_s), []).append(t)
    return [(k * win_s, (k + 1) * win_s, " ".join(v)) for k, v in sorted(buckets.items())]


def _overlaps(a: float, b: float, clues: Sequence[Sequence[float]], tol: float = 1e-6) -> bool:
    return any(min(b, cb) - max(a, ca) > -tol for ca, cb in clues)


def recall_at_k(ranked_idx: Sequence[int], windows: Sequence[Tuple[float, float, str]],
                clues: Sequence[Sequence[float]], ks: Sequence[int]) -> Dict[int, int]:
    """1 if any of the top-k ranked windows overlaps a gold clue interval, else 0, per k."""
    out = {}
    for k in ks:
        hit = any(_overlaps(windows[i][0], windows[i][1], clues) for i in ranked_idx[:k])
        out[k] = int(hit)
    return out


def random_recall_at_k(windows: Sequence[Tuple[float, float, str]], clues: Sequence[Sequence[float]],
                       ks: Sequence[int]) -> Dict[int, float]:
    """Analytic chance recall@k (no ranking): expected P(a random size-k window subset hits a clue) =
    1 - C(n-h,k)/C(n,k), where h = #windows overlapping a clue, n = #windows. The O13 chance control."""
    n = len(windows)
    h = sum(1 for a, b, _ in windows if _overlaps(a, b, clues))
    out = {}
    from math import comb
    for k in ks:
        kk = min(k, n)
        out[k] = 0.0 if (n == 0 or h == 0) else (1.0 - (comb(n - h, kk) / comb(n, kk) if n - h >= kk else 0.0))
    return out


# ─────────────────────────────────────────── retrievers ─────────────────────────────────────────────
def rank_bm25(query: str, windows: Sequence[Tuple[float, float, str]]) -> List[int]:
    from rank_bm25 import BM25Okapi
    corpus = [w[2].lower().split() for w in windows]
    bm = BM25Okapi(corpus)
    scores = bm.get_scores(query.lower().split())
    return list(np.argsort(scores)[::-1])


def rank_dense(query: str, windows, model) -> List[int]:
    import numpy as _np
    qe = model.encode([query], normalize_embeddings=True)
    we = model.encode([w[2] for w in windows], normalize_embeddings=True, batch_size=64)
    return list(_np.argsort((we @ qe[0]))[::-1])


def rank_rerank(query: str, windows, reranker, prefilter: Sequence[int], top: int = 20) -> List[int]:
    """Cross-encoder rerank the top-`top` BM25-prefiltered windows (the standard reranker pipeline)."""
    cand = list(prefilter[:top])
    if not cand:
        return []
    scores = reranker.predict([[query, windows[i][2]] for i in cand])
    order = list(np.argsort(scores)[::-1])
    return [cand[i] for i in order] + [i for i in prefilter if i not in cand]


# ───────────────────────────── CLIP-frame retrieval arm (visual baseline) ───────────────────────────
def clip_windows_from_video(video_path: str, duration_s: float, win_s: float = WIN_S):
    """1 representative frame per [k*win_s,(k+1)*win_s) window of the FULL video (pyav; downscaled).
    Returns [(a, b, PIL_frame)]. The unit a VISUAL-frame retriever would rank."""
    import lvomni_ceiling as LV
    n = max(1, int(duration_s // win_s))
    out = []
    for k in range(n):
        a, b = k * win_s, (k + 1) * win_s
        fr = LV._frames_pil(video_path, a + win_s / 2, a + win_s / 2 + 0.05, 1, max_side=336)
        if fr:
            out.append((a, b, fr[0]))
    return out


def rank_clip_frame(query: str, fr_windows, clip_model) -> List[int]:
    """Rank windows by CLIP image-text cosine (question vs each window's frame) — the visual-retrieval panel
    baseline the AV method must ALSO beat (residual-risk #3)."""
    import numpy as _np
    qe = clip_model.encode([query], normalize_embeddings=True)
    fe = clip_model.encode([w[2] for w in fr_windows], normalize_embeddings=True, batch_size=64)
    return list(_np.argsort((fe @ qe[0]))[::-1])


def run_clip_frame(data_dir: str = DATA, out_json: str = "research/cgbench_clip_frame_saturation.json",
                   n: int = 120, seed: int = 0) -> Dict[str, object]:
    """The CLIP-frame-retrieval saturation rider: does a VISUAL-frame retriever locate the gold clue? Runs
    on items whose FULL video is present. LOW/~random recall -> visual retrieval ALSO misses -> the AV
    novelty (audio + relational-join) is sharp. HIGH -> a plain frame retriever suffices -> novelty narrows."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import cgbench_reader_screen as CG
    from sentence_transformers import SentenceTransformer
    items = CG.load_cgbench(data_dir)
    pool = [it for it in items if os.path.exists(it["video_path"]) and it["clue_intervals"]
            and it["duration_s"] >= 300.0]
    sub = CG.select_subset(pool, n=n, seed=seed)
    print(f"[clipf] pool={len(pool)} -> subset {len(sub)}", flush=True)
    clip = SentenceTransformer("clip-ViT-B-32")
    ks = [1, 3, 5]
    agg = {k: [] for k in ks}
    rnd = {k: [] for k in ks}
    used = 0
    for i, it in enumerate(sub):
        fw = clip_windows_from_video(it["video_path"], it["duration_s"])
        if len(fw) < 3 or not _any_clue_in_windows(fw, it["clue_intervals"]):
            continue
        used += 1
        ranked = rank_clip_frame(it["question"], fw, clip)
        for k, v in recall_at_k(ranked, fw, it["clue_intervals"], ks).items():
            agg[k].append(v)
        for k, v in random_recall_at_k(fw, it["clue_intervals"], ks).items():
            rnd[k].append(v)
        if (i + 1) % 20 == 0:
            print(f"[clipf] {i + 1}/{len(sub)} (used {used})", flush=True)
    mean = lambda x: float(np.mean(x)) if x else float("nan")
    recall = {k: mean(agg[k]) for k in ks}
    random5 = mean(rnd[5])
    v = saturation_verdict({"clip_frame": recall[5]}, random5)
    result = {"probe": "cgbench_clip_frame_saturation", "n_used": used,
              "clip_frame_recall_at_k": {str(k): round(recall[k], 4) for k in ks},
              "random_recall_at_k": {str(k): round(mean(rnd[k]), 4) for k in ks}, "verdict": v}
    print(f"[clipf] clip_frame recall@5={recall[5]:.3f} vs random {random5:.3f} (used {used}) -> "
          f"{v['verdict']}", flush=True)
    json.dump(result, open(out_json, "w"), indent=2, default=str)
    print(f"[clipf] wrote -> {out_json}", flush=True)
    return result


# ───────────────────── CLAP-audio arm + AV-union recall (the final audio de-risk) ───────────────────
def _audio_window_48k(video_path: str, a: float, b: float):
    """Extract [a,b] audio -> 48kHz mono float array (CLAP's rate). None if no audio/short."""
    import subprocess, tempfile
    import soundfile as sf
    ff = os.path.join(os.path.dirname(sys.executable), "ffmpeg")
    out = tempfile.mktemp(suffix=".wav")
    try:
        subprocess.run([ff, "-y", "-ss", str(a), "-to", str(b), "-i", video_path, "-vn", "-ac", "1",
                        "-ar", "48000", out], timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        w, sr = sf.read(out)
        os.remove(out)
        return w if len(w) > 4800 else None      # >=0.1s
    except Exception:  # noqa: BLE001
        return None


def rank_clap_audio(query: str, aud_windows, clap_model, clap_proc) -> List[int]:
    """Rank windows by CLAP audio-text cosine (question vs each window's audio). Windows with no audio sink.
    NB: this transformers version's get_*_features returns an output object -> the shared-space 512-d embed
    is `.pooler_output`; the processor wants `audio=` (not `audios=`)."""
    import torch
    import numpy as _np
    idx = [i for i, (_, _, w) in enumerate(aud_windows) if w is not None]
    if not idx:
        return list(range(len(aud_windows)))
    with torch.no_grad():
        ti = clap_proc(text=[query], return_tensors="pt", padding=True)
        te = clap_model.get_text_features(**ti).pooler_output
        te = te / te.norm(dim=-1, keepdim=True)
        ai = clap_proc(audio=[aud_windows[i][2] for i in idx], sampling_rate=48000, return_tensors="pt")
        ae = clap_model.get_audio_features(**ai).pooler_output
        ae = ae / ae.norm(dim=-1, keepdim=True)
        sims = (ae @ te[0]).cpu().numpy()
    order = [idx[j] for j in _np.argsort(sims)[::-1]]
    return order + [i for i in range(len(aud_windows)) if i not in idx]


def run_av_union(data_dir: str = DATA, out_json: str = "research/cgbench_av_union_saturation.json",
                 n: int = 120, seed: int = 0) -> Dict[str, object]:
    """THE FINAL DE-RISK: does per-modality AV retrieval (CLIP-frame OR CLAP-audio) already locate the gold
    clue? union recall@5 = {CLIP top-5} U {CLAP top-5} overlaps a clue. HIGH -> per-modality retrieval
    saturates -> the AV method's ONLY edge is the relational-join (weak) -> STOP. LOW -> even AV retrieval
    misses -> the clue needs the RELATIONAL join (co-occurrence) -> genuine room -> BUILD."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import cgbench_reader_screen as CG
    from sentence_transformers import SentenceTransformer
    from transformers import ClapModel, ClapProcessor
    items = CG.load_cgbench(data_dir)
    pool = [it for it in items if os.path.exists(it["video_path"]) and it["clue_intervals"]
            and it["duration_s"] >= 300.0]
    sub = CG.select_subset(pool, n=n, seed=seed)
    print(f"[avu] pool={len(pool)} -> subset {len(sub)}", flush=True)
    clip = SentenceTransformer("clip-ViT-B-32")
    clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval()
    clapp = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    r = {m: [] for m in ("clip", "clap", "union")}
    rnd, used = [], 0
    for i, it in enumerate(sub):
        fw = clip_windows_from_video(it["video_path"], it["duration_s"])
        if len(fw) < 3 or not _any_clue_in_windows(fw, it["clue_intervals"]):
            continue
        aw = [(a, b, _audio_window_48k(it["video_path"], a, b)) for a, b, _ in fw]
        used += 1
        clues = it["clue_intervals"]
        clip_rank = rank_clip_frame(it["question"], fw, clip)
        clap_rank = rank_clap_audio(it["question"], aw, clap, clapp)
        r["clip"].append(recall_at_k(clip_rank, fw, clues, [5])[5])
        r["clap"].append(recall_at_k(clap_rank, fw, clues, [5])[5])
        uni = list(dict.fromkeys(list(clip_rank[:5]) + list(clap_rank[:5])))    # union of the two top-5s
        r["union"].append(int(any(_overlaps(fw[j][0], fw[j][1], clues) for j in uni)))
        rnd.append(random_recall_at_k(fw, clues, [5])[5])
        if (i + 1) % 20 == 0:
            print(f"[avu] {i + 1}/{len(sub)} (used {used})", flush=True)
    mean = lambda x: float(np.mean(x)) if x else float("nan")
    rec = {m: mean(r[m]) for m in r}
    random5 = mean(rnd)
    v = saturation_verdict({"av_union": rec["union"]}, random5)             # union is the panel's AV recall
    result = {"probe": "cgbench_av_union_saturation", "n_used": used,
              "recall5": {m: round(rec[m], 4) for m in rec}, "random_recall5": round(random5, 4), "verdict": v}
    print(f"[avu] recall@5 clip={rec['clip']:.3f} clap={rec['clap']:.3f} UNION={rec['union']:.3f} vs random "
          f"{random5:.3f} (used {used}) -> {v['verdict']}", flush=True)
    json.dump(result, open(out_json, "w"), indent=2, default=str)
    print(f"[avu] wrote -> {out_json}", flush=True)
    return result


# ───────────── relational-JOIN retriever + its pre-registered KILL-GATE (the build's opening step) ──────
def _minmax(x):
    x = np.asarray(x, dtype=float)
    fin = x[np.isfinite(x)]
    lo, hi = (float(fin.min()), float(fin.max())) if len(fin) else (0.0, 1.0)
    y = (x - lo) / (hi - lo + 1e-9)
    y[~np.isfinite(x)] = 0.0
    return np.clip(y, 0.0, 1.0)


def rank_join(clip_sims, clap_sims, mode: str = "product") -> List[int]:
    """The relational-JOIN score: combine per-window CLIP(visual) + CLAP(audio) relevance. 'product' =
    same-time CO-OCCURRENCE conjunction (high only where BOTH modalities are relevant — the clue a
    single-modality retriever ranks low but the conjunction surfaces). 'sum' = soft union. Per-item min-max
    normalized so the two spaces are comparable."""
    cs, as_ = _minmax(clip_sims), _minmax(clap_sims)
    score = cs * as_ if mode == "product" else cs + as_
    return list(np.argsort(score)[::-1])


def _clip_sims(q, fw, clip):
    qe = clip.encode([q], normalize_embeddings=True)
    fe = clip.encode([w[2] for w in fw], normalize_embeddings=True, batch_size=64)
    return fe @ qe[0]


def _clap_sims(q, aw, clap, clapp):
    import torch
    idx = [i for i, (_, _, w) in enumerate(aw) if w is not None]
    sims = np.full(len(aw), np.nan, dtype=float)      # NaN = no-audio -> _minmax excludes then zeroes it
    if idx:
        with torch.no_grad():
            ti = clapp(text=[q], return_tensors="pt", padding=True)
            te = clap.get_text_features(**ti).pooler_output
            te = te / te.norm(dim=-1, keepdim=True)
            ai = clapp(audio=[aw[i][2] for i in idx], sampling_rate=48000, return_tensors="pt")
            ae = clap.get_audio_features(**ai).pooler_output
            ae = ae / ae.norm(dim=-1, keepdim=True)
            s = (ae @ te[0]).cpu().numpy()
        for j, i in enumerate(idx):
            sims[i] = s[j]
    return sims


def join_killgate_verdict(recall5: Dict[str, float], random5: float, margin: float = 0.05) -> Dict[str, object]:
    """GO iff the best relational-join recall@5 CLEARLY beats the best single-modality retriever at matched
    top-5 budget (join@5 >= best_single@5 + margin) AND recovers some of the per-modality UNION's misses.
    Else KILL (the join adds nothing over per-modality retrieval -> no method)."""
    best_single = max(recall5.get("clip", 0.0), recall5.get("clap", 0.0))
    join = max(recall5.get("join_product", 0.0), recall5.get("join_sum", 0.0))
    legs = {**{k: round(v, 4) for k, v in recall5.items()}, "best_single": round(best_single, 4),
            "best_join": round(join, 4), "random": round(random5, 4), "margin": margin}
    if join >= best_single + margin and join > random5 + 0.10:
        return {"verdict": "JOIN_GO", "reason": f"join recall@5 {join:.3f} >= best-single {best_single:.3f}"
                f"+{margin} — the relational join beats per-modality retrieval at matched budget -> proceed to "
                "the full retriever + panel eval", "legs": legs}
    return {"verdict": "JOIN_KILL", "reason": f"join recall@5 {join:.3f} < best-single {best_single:.3f}"
            f"+{margin} — the relational join does NOT beat per-modality retrieval -> no method edge; KILL "
            "before the full build (consolidate the boundary)", "legs": legs}


def run_join_killgate(data_dir: str = DATA, out_json: str = "research/cgbench_join_killgate.json",
                      n: int = 120, seed: int = 0) -> Dict[str, object]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import cgbench_reader_screen as CG
    from sentence_transformers import SentenceTransformer
    from transformers import ClapModel, ClapProcessor
    items = CG.load_cgbench(data_dir)
    pool = [it for it in items if os.path.exists(it["video_path"]) and it["clue_intervals"]
            and it["duration_s"] >= 300.0]
    sub = CG.select_subset(pool, n=n, seed=seed)
    print(f"[join] pool={len(pool)} -> subset {len(sub)}", flush=True)
    clip = SentenceTransformer("clip-ViT-B-32")
    clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval()
    clapp = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    methods = ("clip", "clap", "join_product", "join_sum", "union")
    agg = {m: [] for m in methods}
    rnd, used, join_recovers, union_misses = [], 0, 0, 0
    for i, it in enumerate(sub):
        fw = clip_windows_from_video(it["video_path"], it["duration_s"])
        if len(fw) < 3 or not _any_clue_in_windows(fw, it["clue_intervals"]):
            continue
        aw = [(a, b, _audio_window_48k(it["video_path"], a, b)) for a, b, _ in fw]
        used += 1
        clues = it["clue_intervals"]
        cs, aus = _clip_sims(it["question"], fw, clip), _clap_sims(it["question"], aw, clap, clapp)
        ranks = {"clip": list(np.argsort(cs)[::-1]), "clap": list(np.argsort(aus)[::-1]),
                 "join_product": rank_join(cs, aus, "product"), "join_sum": rank_join(cs, aus, "sum")}
        for m, rk in ranks.items():
            agg[m].append(recall_at_k(rk, fw, clues, [5])[5])
        uni = list(dict.fromkeys(list(ranks["clip"][:5]) + list(ranks["clap"][:5])))
        u_hit = int(any(_overlaps(fw[j][0], fw[j][1], clues) for j in uni))
        agg["union"].append(u_hit)
        j_hit = max(recall_at_k(ranks["join_product"], fw, clues, [5])[5],
                    recall_at_k(ranks["join_sum"], fw, clues, [5])[5])
        if not u_hit:                                  # the ~52% per-modality-union MISSES
            union_misses += 1
            join_recovers += int(j_hit)                # ...does the join recover them?
        rnd.append(random_recall_at_k(fw, clues, [5])[5])
        if (i + 1) % 20 == 0:
            print(f"[join] {i + 1}/{len(sub)} (used {used})", flush=True)
    mean = lambda x: float(np.mean(x)) if x else float("nan")
    recall5 = {m: mean(agg[m]) for m in methods}
    v = join_killgate_verdict(recall5, mean(rnd))
    v["legs"]["join_recovery_of_union_misses"] = (round(join_recovers / union_misses, 4) if union_misses else None)
    v["legs"]["union_misses"] = union_misses
    result = {"probe": "cgbench_join_killgate", "n_used": used,
              "recall5": {m: round(recall5[m], 4) for m in methods}, "random_recall5": round(mean(rnd), 4),
              "verdict": v}
    print(f"[join] recall@5: " + " ".join(f"{m}={recall5[m]:.3f}" for m in methods)
          + f" | join recovers {join_recovers}/{union_misses} union-misses -> {v['verdict']}", flush=True)
    json.dump(result, open(out_json, "w"), indent=2, default=str)
    print(f"[join] wrote -> {out_json}", flush=True)
    return result


# ─────────────────────────────────────────── verdict (CPU) ──────────────────────────────────────────
def saturation_verdict(recall5_by_method: Dict[str, float], random5: float,
                       bars: Optional[Dict[str, float]] = None) -> Dict[str, object]:
    b = bars or {}
    t_sat, t_room = float(b.get("T_sat", T_SAT)), float(b.get("T_room", T_ROOM))
    best = max(recall5_by_method.values()) if recall5_by_method else 0.0
    best_m = max(recall5_by_method, key=recall5_by_method.get) if recall5_by_method else None
    legs = {"recall5_by_method": {k: round(v, 4) for k, v in recall5_by_method.items()},
            "best_recall5": round(best, 4), "best_method": best_m, "random_recall5": round(random5, 4),
            "T_sat": t_sat, "T_room": t_room}
    # the panel finds the clue AND clearly beats chance -> saturated -> the AV method can't win
    if best >= t_sat and best > random5 + 0.10:
        return {"verdict": SATURATES, "reason": f"best text-retrieval recall@5={best:.3f} ({best_m}) >= "
                f"{t_sat} and >> random {random5:.3f} — the panel already locates the clue; an AV retriever "
                "delivering the same clue cannot beat the panel (O13 saturation on CG-Bench)", "legs": legs}
    # retrieval no better than chance, or low -> the clue is not lexically findable -> AV room
    if best <= t_room or best <= random5 + 0.05:
        return {"verdict": ROOM, "reason": f"best recall@5={best:.3f} <= {t_room} or ~ random {random5:.3f} "
                "— text retrieval does NOT locate the clue (non-lexical: audio / visual-only) -> an AV "
                "retriever that finds it has room over the text panel -> BUILD", "legs": legs}
    return {"verdict": INDET, "reason": f"best recall@5={best:.3f} in the middle band ({t_room}, {t_sat}) "
            f"vs random {random5:.3f} — human", "legs": legs}


# ─────────────────────────────────────────── run driver ─────────────────────────────────────────────
def run_saturation(data_dir: str = DATA, out_json: str = "research/cgbench_retrieval_saturation.json",
                   n: int = 300, seed: int = 0, use_dense: bool = True, use_rerank: bool = True) -> Dict[str, object]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import cgbench_reader_screen as CG
    items = CG.load_cgbench(data_dir)
    def srt(v):
        return os.path.join(data_dir, "cg_subtitles", f"{v}.mp4".replace(".mp4", ".srt"))
    pool = [it for it in items if os.path.exists(srt(it["video_id"])) and it["clue_intervals"]
            and it["duration_s"] >= 300.0]
    sub = CG.select_subset(pool, n=n, seed=seed)
    print(f"[sat] pool={len(pool)} -> subset {len(sub)} items", flush=True)
    dense_model = rerank_model = None
    if use_dense:
        from sentence_transformers import SentenceTransformer
        dense_model = SentenceTransformer("BAAI/bge-base-en-v1.5")
    if use_rerank:
        from sentence_transformers import CrossEncoder
        rerank_model = CrossEncoder("BAAI/bge-reranker-base")
    ks = [1, 3, 5]
    agg: Dict[str, Dict[int, List[int]]] = {m: {k: [] for k in ks} for m in ("bm25", "dense", "rerank")}
    rnd = {k: [] for k in ks}
    used = 0
    for i, it in enumerate(sub):
        wins = window_subs(parse_srt(srt(it["video_id"])))
        if len(wins) < 3:
            continue
        clues = it["clue_intervals"]
        if not _any_clue_in_windows(wins, clues):
            continue                                            # clue outside subtitle coverage -> skip (ill-defined)
        used += 1
        q = it["question"]
        bm = rank_bm25(q, wins)
        for k, v in recall_at_k(bm, wins, clues, ks).items():
            agg["bm25"][k].append(v)
        if dense_model is not None:
            for k, v in recall_at_k(rank_dense(q, wins, dense_model), wins, clues, ks).items():
                agg["dense"][k].append(v)
        if rerank_model is not None:
            for k, v in recall_at_k(rank_rerank(q, wins, rerank_model, bm), wins, clues, ks).items():
                agg["rerank"][k].append(v)
        for k, v in random_recall_at_k(wins, clues, ks).items():
            rnd[k].append(v)
        if (i + 1) % 50 == 0:
            print(f"[sat] {i + 1}/{len(sub)} (used {used})", flush=True)
    def mean(x):
        return float(np.mean(x)) if x else float("nan")
    recall = {m: {k: mean(agg[m][k]) for k in ks} for m in agg if agg[m][1]}
    random5 = mean(rnd[5])
    recall5 = {m: recall[m][5] for m in recall}
    v = saturation_verdict(recall5, random5)
    result = {"probe": "cgbench_retrieval_saturation", "n_used": used, "n_subset": len(sub),
              "recall_at_k": {m: {str(k): round(recall[m][k], 4) for k in ks} for m in recall},
              "random_recall_at_k": {str(k): round(mean(rnd[k]), 4) for k in ks},
              "verdict": v, "config": {"win_s": WIN_S, "n": n, "seed": seed}}
    print(f"[sat] VERDICT={v['verdict']} :: {v['reason']}", flush=True)
    print(f"[sat] recall@5: " + " ".join(f"{m}={recall[m][5]:.3f}" for m in recall)
          + f" | random={random5:.3f} (used {used})", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
    json.dump(result, open(out_json, "w"), indent=2, default=str)
    print(f"[sat] wrote -> {out_json}", flush=True)
    return result


def _any_clue_in_windows(windows, clues) -> bool:
    return any(_overlaps(a, b, clues) for a, b, _ in windows)


# ─────────────────────────────────────────── selftests ──────────────────────────────────────────────
def _e1_parse_srt() -> None:
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "x.srt")
    open(p, "w").write("1\n00:00:18,960 --> 00:00:21,600\nThe working day\nbegins\n\n2\n"
                       "00:00:21,600 --> 00:00:25,200\nfor one of the men\n")
    segs = parse_srt(p)
    assert len(segs) == 2 and abs(segs[0][0] - 18.96) < 1e-6 and "working day begins" in segs[0][2], segs


def _e2_window_and_overlap() -> None:
    segs = [(5.0, 8.0, "a b"), (35.0, 40.0, "c d"), (36.0, 39.0, "e")]
    w = window_subs(segs, win_s=30.0)
    assert len(w) == 2 and w[0][0] == 0.0 and "c d e" in w[1][2], w      # first 0-30, second 30-60 merges 2
    assert _overlaps(30.0, 60.0, [[38, 39]]) and not _overlaps(0.0, 30.0, [[38, 39]])


def _e3_recall_and_random() -> None:
    wins = [(0.0, 30.0, ""), (30.0, 60.0, ""), (60.0, 90.0, ""), (90.0, 120.0, "")]  # clue in window 2
    clues = [[65.0, 66.0]]
    assert recall_at_k([2, 0, 1, 3], wins, clues, [1, 3])[1] == 1                    # top-1 is the clue window
    assert recall_at_k([0, 1, 3, 2], wins, clues, [1, 3]) == {1: 0, 3: 0}            # clue only at rank 4
    rr = random_recall_at_k(wins, clues, [1, 2])                                     # 1 of 4 windows hits
    assert abs(rr[1] - 0.25) < 1e-6 and abs(rr[2] - 0.5) < 1e-6, rr


def _e4_verdict() -> None:
    assert saturation_verdict({"bm25": 0.4, "dense": 0.72}, 0.30)["verdict"] == SATURATES
    assert saturation_verdict({"bm25": 0.2, "dense": 0.28}, 0.22)["verdict"] == ROOM   # ~ random
    assert saturation_verdict({"bm25": 0.3, "dense": 0.30}, 0.10)["verdict"] == ROOM   # <= T_room
    assert saturation_verdict({"bm25": 0.45, "dense": 0.5}, 0.28)["verdict"] == INDET


def _e5_join() -> None:
    # 3 windows: w0 clip-only-high, w1 clap-only-high, w2 BOTH-moderate. product surfaces the co-occurrence w2.
    clip = np.array([0.9, 0.1, 0.6]); clap = np.array([0.1, 0.9, 0.6])
    assert rank_join(clip, clap, "product")[0] == 2, rank_join(clip, clap, "product")   # w2 wins under product
    assert rank_join(clip, clap, "sum")[0] in (0, 1, 2)                                   # sum ~ ties the highs
    # no-audio (NaN) -> _minmax zeroes it -> contributes 0 under product (and only visual under sum)
    assert _minmax(np.array([0.8, np.nan]))[1] == 0.0 and _minmax(np.array([0.8, np.nan]))[0] == 1.0
    # kill-gate: join clearly beats best-single -> GO; not -> KILL
    assert join_killgate_verdict({"clip": 0.375, "clap": 0.17, "join_product": 0.46, "join_sum": 0.40},
                                 0.137)["verdict"] == "JOIN_GO"
    assert join_killgate_verdict({"clip": 0.375, "clap": 0.17, "join_product": 0.38, "join_sum": 0.375},
                                 0.137)["verdict"] == "JOIN_KILL"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--clip-frame", action="store_true", help="the visual-frame-retrieval saturation rider")
    ap.add_argument("--av-union", action="store_true", help="CLIP-frame U CLAP-audio union recall (final de-risk)")
    ap.add_argument("--join-killgate", action="store_true", help="relational-join retriever kill-gate (build opener)")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default="research/cgbench_retrieval_saturation.json")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return MC.run_selftests([("e1_parse_srt", _e1_parse_srt), ("e2_window_and_overlap", _e2_window_and_overlap),
                                 ("e3_recall_and_random", _e3_recall_and_random), ("e4_verdict", _e4_verdict), ("e5_join", _e5_join)],
                                "cgbench_retrieval_saturation")
    if args.clip_frame:
        run_clip_frame(args.data, args.out, n=args.n)
        return 0
    if args.av_union:
        run_av_union(args.data, args.out, n=args.n)
        return 0
    if args.join_killgate:
        run_join_killgate(args.data, args.out, n=args.n)
        return 0
    if args.run:
        run_saturation(args.data, args.out, n=args.n, use_dense=not args.no_dense, use_rerank=not args.no_rerank)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
