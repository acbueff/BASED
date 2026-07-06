"""SCC L2 GO/NO-GO probe (Fable-designed, 2026-07-06) — the single decisive methods-vs-boundary experiment.

L2-legal Comparison ("which judgments have cause-of-action X?"), CLOSED-SET reframe: the coarse 案由
taxonomy (61 categories, derived from the L3-legal corpus annotations — an external label inventory, NOT the
L2 answer) is given to EVERY arm, so any SCC win is attributable to MECHANISM, not information.

Arms (same items, same taxonomy):
  full       — full-context @ window, taxonomy in prompt -> return X-members
  mapreduce  — per-doc closed-set classify -> LLM REDUCE (same records, LLM aggregation; no Python/verify)
  scc        — per-doc closed-set classify (+verbatim span, verify, reject/re-extract) -> PYTHON filter == X
  xenc       — EXHAUSTIVE cross-encoder: per-doc argmax over all 61 categories (bge-reranker) -> filter == X
  xenc_topk  — cross-encoder retrieve top-k docs for query X -> return them (the unknown-k retrieval variant)
  bm25       — BM25 retrieve top-k docs for query X -> return them

Pre-registered decision rule (frozen): methods GO iff SCC >= 0.70 structured-F1 AND SCC - max(panel arm) >=
0.15 (panel = full, xenc, xenc_topk, bm25). If SCC per-doc TYPING < 0.85, OR xenc within noise of SCC -> the
wall is reader-classification / a reranker suffices -> BOUNDARY, STOP (no LoRA rescue). map-reduce is NOT a
DEC1 panel arm (reported; a tie hollows the Python-aggregation claim but doesn't fail the gate).
Force IPv4; hold the flock externally.
"""
from __future__ import annotations
import argparse, json, os, re, socket, sys
from statistics import mean

import loong_common as L
import scc_core as C
import scc_data as D
from scc_core import norm_title

DOC_ROOT = os.environ.get("LOONG_DOC_ROOT",
    "/tmp/claude-1000/-home-andbu-Documents-autoresearch/e55f8a96-be51-45dc-af20-f28610c27a74/scratchpad/loong_docs/doc")
JSONL = os.environ.get("LOONG_JSONL",
    "/tmp/claude-1000/-home-andbu-Documents-autoresearch/e55f8a96-be51-45dc-af20-f28610c27a74/scratchpad/loong_sample.jsonl")
READER_ID = os.environ.get("SCC_READER", "Qwen/Qwen2.5-7B-Instruct")
RERANKER_ID = os.environ.get("SCC_RERANKER", "BAAI/bge-reranker-base")


def _ipv4():
    o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, *a, **k: [x for x in o(h, p, *a, **k) if x[0] == socket.AF_INET] or o(h, p, *a, **k)


def build_taxonomy(rows):
    cats = set()
    for r in rows:
        if r["level"] == 3 and r["type"] == "legal":
            cats.update(r["gold_struct"]["groups"].keys())   # already norm_title'd
    return sorted(cats)


def _extract_json(gen):
    for s in [m.start() for m in re.finditer(r"\{", gen)][::-1]:
        depth = 0
        for e in range(s, len(gen)):
            depth += (gen[e] == "{") - (gen[e] == "}")
            if depth == 0:
                try:
                    return json.loads(gen[s:e + 1])
                except Exception:
                    break
    return None


def _norm_ws(s):
    return re.sub(r"\s+", " ", str(s)).strip().strip("'\"“”‘’ .…《》")


def _verified(span, content):
    s = _norm_ws(span)
    return len(s) >= 6 and s in _norm_ws(content)


def _l2_target(row):
    m = re.search(r"[‘'\"“]([^’'\"”]+)[’'\"”]", row.get("question", ""))
    return m.group(1) if m else row.get("question", "")


def _label(row, dn, idx, doc_root):
    return f"《判决文书{idx + 1}》"   # legal only in this probe


def _match_cat(pred_cat, taxonomy):
    """Snap a model's category string to the closest taxonomy entry (exact-norm, else containment)."""
    p = norm_title(pred_cat)
    if p in taxonomy:
        return p
    for c in taxonomy:
        if p and (p in c or c in p):
            return c
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--arms", nargs="+", default=["full", "mapreduce", "scc", "xenc", "xenc_topk", "bm25"])
    ap.add_argument("--max-doc-tok", type=int, default=8000)
    ap.add_argument("--max-ctx", type=int, default=30000)
    ap.add_argument("--out", default="paper_results_scc_l2_probe.json")
    ap.add_argument("--audit", default=None)
    args = ap.parse_args()
    if args.selftest:
        tax = ["行政行为-行政给付", "刑事"]
        assert _match_cat("行政给付", [norm_title(x) for x in tax]) == norm_title("行政行为-行政给付")
        assert _verified("本院认为被告违约", "…本院认为被告违约…") is True
        print("eval_scc_l2_probe selftest: PASS"); sys.exit(0)

    _ipv4()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows, _ = L.load_loong(JSONL)
    TAX = build_taxonomy(rows)
    TAXSET = set(TAX)
    print(f"[probe] taxonomy={len(TAX)} categories", flush=True)
    pool = [r for r in rows if r["level"] == 2 and r["type"] == "legal" and 3 <= len(r["doc"]) <= 14]
    import random
    random.Random(42).shuffle(pool)
    items = pool[:args.n]

    tok = AutoTokenizer.from_pretrained(READER_ID)
    mdl = AutoModelForCausalLM.from_pretrained(READER_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

    need_xenc = bool({"xenc", "xenc_topk"} & set(args.arms))
    reranker = None
    if need_xenc:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(RERANKER_ID, max_length=512)
    bm = None
    if "bm25" in args.arms:
        from rank_bm25 import BM25Okapi

    @torch.no_grad()
    def gen(prompt, max_new=180):
        enc = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                      add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to("cuda")
        out = mdl.generate(ids, attention_mask=enc["attention_mask"].to("cuda"), max_new_tokens=max_new,
                           do_sample=False, pad_token_id=(tok.pad_token_id or tok.eos_token_id))
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    TAX_STR = "、".join(TAX)

    def classify_doc(content, shown):
        """Closed-set classify a doc into the 61-cat taxonomy, verbatim span + one retry. -> (cat, verified)."""
        base = (f"{shown}\n\n案由类别候选（必须从中选一个最贴切的）：{TAX_STR}\n\n"
                f'判断本判决文书的案由属于上述哪一类。仅回复JSON {{"案由": "<候选类别之一>", "span": "<原文精确摘录>"}}。')
        prompt, cat, ver = base, "", False
        for att in range(2):
            o = _extract_json(gen(prompt, 160)) or {}
            cat = _match_cat(o.get("案由", ""), TAXSET)
            ver = _verified(o.get("span", ""), content)
            if ver:
                break
            prompt = base + "\n\n上次的span不是原文精确摘录。请从上面的文本中复制一段精确的连续原文。"
        return cat, ver

    audit = open(args.audit, "w") if args.audit else None
    per_arm = {a: [] for a in args.arms}
    typ_scc = []
    result = {"reader": READER_ID, "reranker": RERANKER_ID, "taxonomy_size": len(TAX), "arms": args.arms,
              "n_target": args.n, "decision_rule": "GO iff SCC>=0.70 AND SCC-max(panel)>=0.15 AND typing>=0.85 AND xenc not within noise",
              "items": []}

    for i, row in enumerate(items):
        g = row["gold_struct"]; gold = g["items"]; tgt = _l2_target(row); tgt_n = _match_cat(tgt, TAXSET)
        rec = {"id": row.get("id"), "n_docs": len(row["doc"]), "target": tgt[:30], "scores": {}}

        # per-doc content + closed-set classification (shared by scc/mapreduce)
        docs = []   # (label, content, shown)
        for idx, dn in enumerate(row["doc"]):
            try:
                content = D.doc_content(row, dn, idx, DOC_ROOT)
            except Exception:
                continue
            shown = content if len(tok(content).input_ids) <= args.max_doc_tok else tok.decode(tok(content).input_ids[:args.max_doc_tok])
            docs.append((_label(row, dn, idx, DOC_ROOT), content, shown))

        cls = {}   # label -> (cat, verified)
        if {"scc", "mapreduce"} & set(args.arms):
            for lab, content, shown in docs:
                cls[lab] = classify_doc(content, shown)

        if "scc" in args.arms:
            recs = [{"label": lab, "attribute": ("MATCH" if c == tgt_n else "OTHER")} for lab, (c, v) in cls.items()]
            pred = C.aggregate("set", recs, target_attribute="MATCH")
            per_arm["scc"].append(C.set_f1(pred["items"], gold)); rec["scores"]["scc"] = round(per_arm["scc"][-1], 3)
            tp = [1.0 if ((c == tgt_n) == (norm_title(lab) in gold)) else 0.0 for lab, (c, v) in cls.items()]
            if tp:
                typ_scc.append(mean(tp))

        if "mapreduce" in args.arms:
            pairs = "\n".join(f"{lab}: {c}" for lab, (c, v) in cls.items())
            o = _extract_json(gen(f"文书及其案由类别:\n{pairs}\n\n问题: {row['question']}\n"
                                  f'哪些文书符合？仅回复JSON {{"titles": [标签]}}。', 200)) or {}
            titles = o.get("titles", []) if isinstance(o.get("titles"), list) else re.findall(r"《[^》]+》", str(o))
            per_arm["mapreduce"].append(C.set_f1(frozenset(norm_title(x) for x in titles), gold))
            rec["scores"]["mapreduce"] = round(per_arm["mapreduce"][-1], 3)

        if "full" in args.arms:
            p = (D.build_prompt(row, DOC_ROOT) + f"\n\n案由类别候选：{TAX_STR}\n"
                 f'列出案由属于「{tgt}」的所有文书。仅回复JSON {{"titles": [标签]}}。')
            if len(tok(p).input_ids) <= args.max_ctx:
                o = _extract_json(gen(p, 300)) or {}
                titles = o.get("titles", []) if isinstance(o.get("titles"), list) else re.findall(r"《[^》]+》", str(o))
                per_arm["full"].append(C.set_f1(frozenset(norm_title(x) for x in titles), gold))
                rec["scores"]["full"] = round(per_arm["full"][-1], 3)
            else:
                rec["scores"]["full"] = "OOW"

        if need_xenc and docs:
            # exhaustive cross-encoder: per-doc argmax over the 61 categories (doc excerpt vs category name)
            excerpts = [c[:1500] for _, _, c in [(l, ct, ct) for l, ct, sh in docs]]  # first 1500 chars
            labels = [l for l, _, _ in docs]
            if "xenc" in args.arms:
                doc_cat = {}
                for li, (lab, content, shown) in enumerate(docs):
                    scores = reranker.predict([(cat, content[:1500]) for cat in TAX])
                    doc_cat[lab] = TAX[int(max(range(len(TAX)), key=lambda k: scores[k]))]
                pred = frozenset(norm_title(lab) for lab, c in doc_cat.items() if c == tgt_n)
                per_arm["xenc"].append(C.set_f1(pred, gold)); rec["scores"]["xenc"] = round(per_arm["xenc"][-1], 3)
            if "xenc_topk" in args.arms:
                # unknown-k: retrieve docs most relevant to the target category; use |gold| as an oracle-generous k
                sc = reranker.predict([(tgt, c[:1500]) for _, c, _ in docs])
                order = sorted(range(len(docs)), key=lambda k: -sc[k])
                k = max(1, len(gold))
                pred = frozenset(norm_title(labels[j]) for j in order[:k])
                per_arm["xenc_topk"].append(C.set_f1(pred, gold)); rec["scores"]["xenc_topk"] = round(per_arm["xenc_topk"][-1], 3)

        if "bm25" in args.arms and docs:
            from rank_bm25 import BM25Okapi
            corpus = [list(c) for _, c, _ in docs]   # char-level tokens for CJK
            bmi = BM25Okapi(corpus)
            sc = bmi.get_scores(list(tgt))
            order = sorted(range(len(docs)), key=lambda k: -sc[k])
            k = max(1, len(gold))
            pred = frozenset(norm_title(docs[j][0]) for j in order[:k])
            per_arm["bm25"].append(C.set_f1(pred, gold)); rec["scores"]["bm25"] = round(per_arm["bm25"][-1], 3)

        result["items"].append(rec)
        if audit:
            audit.write(json.dumps({**rec, "cls": {k: v[0] for k, v in cls.items()}, "tgt_norm": tgt_n}, ensure_ascii=False) + "\n")
        print(f"  [{i+1}/{len(items)}] docs={rec['n_docs']} tgt={tgt[:16] } " +
              " ".join(f"{a}={rec['scores'].get(a)}" for a in args.arms), flush=True)

    summary = {a: (round(mean(v), 4) if v else None) for a, v in per_arm.items()}
    summary["n_scored"] = {a: len(v) for a, v in per_arm.items()}
    summary["scc_typing"] = round(mean(typ_scc), 4) if typ_scc else None
    panel = [summary[a] for a in ("full", "xenc", "xenc_topk", "bm25") if summary.get(a) is not None]
    scc = summary.get("scc")
    if scc is not None and panel:
        best = max(panel)
        summary["VERDICT"] = {"scc": scc, "best_panel": round(best, 4), "delta": round(scc - best, 4),
                              "typing": summary["scc_typing"],
                              "GO": bool(scc >= 0.70 and (scc - best) >= 0.15 and (summary["scc_typing"] or 0) >= 0.85)}
    result["summary"] = summary
    print("\n[probe] SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    if audit:
        audit.close()
    print(f"[probe] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
