#!/usr/bin/env python3
"""R3 recall pre-pilot (Fable BLOCKER-1) — the near-zero-cost gate that decides whether R3 is viable
BEFORE any reader/oracle GPU spend.

Governing identity (REV_2026-07-05_r3-design__fable): crux gap ≤ 1 − (single-pass all-golds recall).
So R3 can only open oracle headroom if single-pass retrieval MISSES a gold on a meaningful fraction of
trials. This harness measures exactly that — NO reader, NO oracle arms: load multi-hop trials (HotpotQA
distractor bridge-only; MuSiQue 2-hop answerable), pad to ~16K with PG19 filler, run bm25/dense/rerank
SELECTION only, and report all-golds recall @256 (+ per-hop split: answer-hop vs bridge-hop).

KILL THRESHOLD (pre-registered): a cell proceeds to the reader build ONLY if single-pass all-golds
recall < 0.85 (viability target ≤ ~0.7). recall ≥ 0.85 on all cells → single-pass retrieval reaches all
hops at this geometry → the O13 NO-GO is ROBUST → report + likely ship the boundary paper.

Usage (GPU, ml env, under the flock): python scripts/r3_recall_prepilot.py --n 60 --out paper_results_r3_recall_prepilot.json
"""
import argparse, json, sys, socket
from pathlib import Path
import numpy as np

HASTE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HASTE_ROOT)); sys.path.insert(0, str(HASTE_ROOT / "scripts"))

def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


# ── multi-hop loaders → unified trial schema {passages[], question, answers, gold_indices[], answer_gold_indices[]} ──

def _pad_and_shuffle(dataset_passages, gold_flags, answer_flags, filler_pool, rng, tokenizer, target_ctx=16384):
    """Append PG19 filler passages until ~target_ctx tokens, permute, track gold/answer indices through it.
    dataset_passages: list[str]; gold_flags/answer_flags: parallel bool lists (True = supporting / answer-bearing)."""
    passages = list(dataset_passages)
    flags = list(gold_flags); aflags = list(answer_flags)
    def ntok():
        return len(tokenizer.encode("\n\n".join(passages), add_special_tokens=False))
    while ntok() < target_ctx and filler_pool:
        passages.append(filler_pool[int(rng.integers(len(filler_pool)))]); flags.append(False); aflags.append(False)
    perm = rng.permutation(len(passages))
    sp = [passages[p] for p in perm]
    gold_idx = sorted(int(np.where(perm == i)[0][0]) for i in range(len(flags)) if flags[i])
    ans_idx = sorted(int(np.where(perm == i)[0][0]) for i in range(len(aflags)) if aflags[i])
    return sp, gold_idx, ans_idx


def _answer_bearing(passages_texts, gold_positions, answers):
    """Which gold paragraphs contain an answer string (the answer-hop). Fallback: last gold if none match."""
    ans_pos = []
    for gp in gold_positions:
        txt = passages_texts[gp].lower()
        if any(a.strip().lower() in txt for a in answers if a.strip()):
            ans_pos.append(gp)
    return ans_pos or ([gold_positions[-1]] if gold_positions else [])


def load_hotpotqa_bridge(n, tokenizer, filler_pool, rng, target_ctx=16384, budget=256):
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True)
    trials, excluded = [], 0
    for ex in ds:
        if len(trials) >= n:
            break
        if ex.get("type") != "bridge":
            continue
        titles = ex["context"]["title"]; sents = ex["context"]["sentences"]
        passages = [f"{titles[i]}. {' '.join(sents[i])}".strip() for i in range(len(titles))]
        gold_titles = set(ex["supporting_facts"]["title"])
        gold_flags = [titles[i] in gold_titles for i in range(len(titles))]
        answers = [ex["answer"]]
        aflags = [gold_flags[i] and any(a.lower() in passages[i].lower() for a in answers) for i in range(len(passages))]
        # golds-fit-256 exclusion (Fable Fork-4): all gold passages must fit the budget
        gold_tok = sum(len(tokenizer.encode(passages[i], add_special_tokens=False)) for i in range(len(passages)) if gold_flags[i])
        if gold_tok > budget:
            excluded += 1; continue
        sp, gidx, aidx = _pad_and_shuffle(passages, gold_flags, aflags, filler_pool, rng, tokenizer, target_ctx)
        if not aidx:
            aidx = _answer_bearing(sp, gidx, answers)
        trials.append({"passages": sp, "question": ex["question"], "answers": answers,
                       "gold_indices": gidx, "answer_gold_indices": aidx, "n_hops": 2, "src": "hotpotqa_bridge"})
    return trials, excluded


def load_musique_2hop(n, tokenizer, filler_pool, rng, target_ctx=16384, budget=256):
    from datasets import load_dataset
    ds = load_dataset("dgslibisey/MuSiQue", split="validation", streaming=True)
    trials, excluded = [], 0
    for ex in ds:
        if len(trials) >= n:
            break
        if not ex.get("answerable") or len(ex.get("question_decomposition", [])) != 2:
            continue
        paras = ex["paragraphs"]
        passages = [f"{p.get('title','')}. {p.get('paragraph_text','')}".strip() for p in paras]
        gold_flags = [bool(p.get("is_supporting")) for p in paras]
        answers = [ex["answer"]] + list(ex.get("answer_aliases", []))
        aflags = [gold_flags[i] and any(a.lower() in passages[i].lower() for a in answers if a) for i in range(len(passages))]
        gold_tok = sum(len(tokenizer.encode(passages[i], add_special_tokens=False)) for i in range(len(passages)) if gold_flags[i])
        if gold_tok > budget:
            excluded += 1; continue
        sp, gidx, aidx = _pad_and_shuffle(passages, gold_flags, aflags, filler_pool, rng, tokenizer, target_ctx)
        if not aidx:
            aidx = _answer_bearing(sp, gidx, answers)
        # gold BRIDGE = the hop-1 intermediate answer (question_decomposition[0].answer) — the entity that
        # links hop-1 to hop-2, and the ideal pass-2 re-query term for D1's oracle-bridge arm.
        qd = ex["question_decomposition"]
        gold_bridge = qd[0].get("answer", "") if qd else ""
        trials.append({"passages": sp, "question": ex["question"], "answers": answers,
                       "gold_indices": gidx, "answer_gold_indices": aidx, "gold_bridge": gold_bridge,
                       "n_hops": 2, "src": "musique_2hop"})
    return trials, excluded


# ── retrieval-only recall (bm25 / dense / rerank; select 256, measure all-golds + per-hop recall) ──

def recall_metrics(chosen, gold_indices, answer_gold_indices):
    golds = set(gold_indices); ans = set(answer_gold_indices); bridge = golds - ans; chosen = set(chosen)
    return {
        "all_golds_recall": len(golds & chosen) / max(len(golds), 1),
        "any_gold": 1.0 if (golds & chosen) else 0.0,
        "answer_hop_recall": (len(ans & chosen) / len(ans)) if ans else None,
        "bridge_hop_recall": (len(bridge & chosen) / len(bridge)) if bridge else None,
        "n_golds": len(golds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--target-ctx", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cells", type=str, default="hotpotqa_bridge,musique_2hop")
    ap.add_argument("--out", type=str, default="paper_results_r3_recall_prepilot.json")
    args = ap.parse_args()
    _ipv4()
    import torch
    from transformers import AutoTokenizer
    from rank_bm25 import BM25Okapi
    import eval_o12_matched_budget as H
    import eval_o13_arms as O
    from eval_helmet_pilot import load_pg19_filler

    tok = AutoTokenizer.from_pretrained(H.BASE_MODEL_ID)
    # PG19 filler chunks (~300 chars each), reuse the O12/cell-B filler machinery
    filler_texts = load_pg19_filler(tok)
    filler_pool = []
    for ft in filler_texts:
        for i in range(0, min(len(ft), 8000), 300):
            filler_pool.append(ft[i:i + 300])
    rng = np.random.default_rng(args.seed)

    loaders = {"hotpotqa_bridge": load_hotpotqa_bridge, "musique_2hop": load_musique_2hop}
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]

    print("loading dense + reranker...")
    sbert, bge_id = O.load_dense_model()
    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)

    out = {"_meta": {"n": args.n, "target_ctx": args.target_ctx, "seed": args.seed,
                     "dense_model": bge_id, "reranker": "BAAI/bge-reranker-base", "budget": H.BUDGET,
                     "kill_threshold": 0.85, "viability_target": 0.70,
                     "note": "retrieval-only all-golds recall @256; crux gap <= 1 - all_golds_recall (Fable BLOCKER-1)"}}
    for cell in cells:
        trials, excluded = loaders[cell](args.n, tok, filler_pool, rng, args.target_ctx, H.BUDGET)
        print(f"\n=== {cell}: {len(trials)} trials ({excluded} excluded for golds>256) ===")
        rec = {m: {"all_golds_recall": [], "answer_hop_recall": [], "bridge_hop_recall": [], "any_gold": []}
               for m in ("bm25", "dense", "rerank")}
        for t in trials:
            P = t["passages"]; q = t["question"]
            # bm25
            bm = BM25Okapi([p.lower().split() for p in P]); bm_s = bm.get_scores(q.lower().split())
            # dense (bge)
            dn_s = O.dense_passage_scores(sbert, P, q)
            # rerank (cross-encoder over ALL passages; small n)
            rr_s = np.array(reranker.predict([(q, p) for p in P]))
            for m, sv in (("bm25", bm_s), ("dense", dn_s), ("rerank", rr_s)):
                _, chosen = O.select_passages_by_score(P, sv, tok, H.BUDGET)
                mm = recall_metrics(chosen, t["gold_indices"], t["answer_gold_indices"])
                for k in ("all_golds_recall", "answer_hop_recall", "bridge_hop_recall", "any_gold"):
                    if mm[k] is not None:
                        rec[m][k].append(mm[k])
        summary = {}
        for m in rec:
            summary[m] = {k: (float(np.mean(v)) if v else None) for k, v in rec[m].items()}
        n_golds = [len(t["gold_indices"]) for t in trials]
        n_pass = [len(t["passages"]) for t in trials]
        out[cell] = {"n_trials": len(trials), "excluded_golds_over_budget": excluded,
                     "mean_n_golds": float(np.mean(n_golds)), "mean_n_passages": float(np.mean(n_pass)),
                     "retrieval": summary}
        print(f"  mean golds/trial={np.mean(n_golds):.2f}  mean passages/trial={np.mean(n_pass):.0f}")
        for m in ("bm25", "dense", "rerank"):
            s = summary[m]
            verdict = ("DEAD (>=0.85: retrieval reaches all hops)" if (s["all_golds_recall"] or 0) >= 0.85
                       else ("VIABLE (<=0.70)" if (s["all_golds_recall"] or 1) <= 0.70 else "MARGINAL (0.70-0.85)"))
            print(f"  {m:7s} all-golds-recall={s['all_golds_recall']:.3f}  answer-hop={s['answer_hop_recall']}  bridge-hop={s['bridge_hop_recall']}  -> {verdict}")
        # cell verdict = best single-pass retriever's all-golds recall (the hardest bar to clear)
        best = max(summary[m]["all_golds_recall"] or 0 for m in ("bm25", "dense", "rerank"))
        out[cell]["best_single_pass_all_golds_recall"] = best
        out[cell]["prepilot_verdict"] = ("KILL" if best >= 0.85 else ("VIABLE" if best <= 0.70 else "MARGINAL"))
        print(f"  CELL VERDICT: best single-pass all-golds recall={best:.3f} -> {out[cell]['prepilot_verdict']}")

    json.dump(out, open(HASTE_ROOT / args.out, "w"), indent=2)
    print(f"\n-> {HASTE_ROOT / args.out}")


if __name__ == "__main__":
    main()
