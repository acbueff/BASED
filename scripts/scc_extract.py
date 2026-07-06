"""SCC minimal streaming-extraction SMOKE (ladder rung 3c).

Tests the load-bearing unknown: can Qwen-7/8B, reading the context DOC-BY-DOC (SCC's read-once coverage
guarantee), extract a correct typed record per document — with a VERBATIM span machine-verified against the
source? Measures verification pass-rate, typing accuracy, record recall, and the aggregated end-task score.

Mechanistic note (confirmed by design here): for CLASSIFY/COMPARE tasks (L2/L3) the coverage guarantee makes
record RECALL trivially ~1.0 (every doc is visited -> every doc yields a record), so the binding constraint is
TYPING (does the 7-8B assign the right attribute/category?) — exactly Fable's typing-hole. This is the honest
signal for L2/L3. (L4 chain, where sparse cross-doc EDGES make recall the real signal, is deferred to the full
build.) Verbatim-verification catches fabricated spans (precision) but NOT silent typing errors — so a high
verification pass-rate with low typing accuracy would be the sharp negative.
"""
from __future__ import annotations
import json, re
from collections import defaultdict
from statistics import mean

import loong_common as L
import scc_core as C
import scc_data as D


def _norm_ws(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def _span_verified(span, content):
    """String-match the verbatim span against the doc content (normalized whitespace)."""
    if not span or len(str(span).strip()) < 4:
        return False
    return _norm_ws(span) in _norm_ws(content)


def _extract_json(gen):
    starts = [m.start() for m in re.finditer(r"\{", gen)]
    for s in reversed(starts):
        depth = 0
        for e in range(s, len(gen)):
            if gen[e] == "{":
                depth += 1
            elif gen[e] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(gen[s:e + 1])
                    except Exception:
                        break
    return None


def _doc_label(row, doc_name, idx, doc_root):
    """The label the gold uses for this doc (matches scc_data.doc_content's wrapping)."""
    dtype = row["type"]
    if dtype == "legal":
        return f"《判决文书{idx + 1}》"
    if dtype == "financial":
        import glob
        from pathlib import Path
        base = Path(doc_root) / "financial"
        pat = f"{base}/*2024-{doc_name}*.txt" if int(row["level"]) != 4 else f"{base}/*{doc_name}*.txt"
        hits = glob.glob(pat)
        return f"《{Path(hits[0]).stem.split('-')[-1]}》" if hits else f"《{doc_name}》"
    # paper: title from first line
    from pathlib import Path
    with open(Path(doc_root) / "paper" / doc_name) as fh:
        return fh.read().split("\n", 1)[0].strip("#").strip()


def _l2_target(row):
    """The attribute the L2 question asks to match (best-effort from the question text)."""
    q = row.get("question", "")
    m = re.search(r"[‘'\"“]([^’'\"”]+)[’'\"”]", q)
    return m.group(1) if m else q[:40]


def run_extraction_smoke(args, rows, tok, load_model, gen_answer, doc_root, result, audit):
    # pick items with a modest doc count so the per-doc smoke is quick; L2/L3 only
    cand = [r for r in rows if r["level"] in (2, 3) and 3 <= len(r["doc"]) <= 14]
    import random
    random.Random(42).shuffle(cand)
    # stratify: a few per (level,type)
    by = defaultdict(list)
    for r in cand:
        by[(r["level"], r["type"])].append(r)
    items = []
    per = max(1, args.n // max(1, len(by)))
    for k in sorted(by):
        items.extend(by[k][:per])
    items = items[:args.n]
    print(f"[extract] smoke on {len(items)} items across {sorted(by)}", flush=True)

    mdl = load_model()
    agg = {"verify_pass": [], "typing": [], "recall": [], "endtask": []}
    per_level = defaultdict(lambda: defaultdict(list))

    for it, row in enumerate(items):
        lvl = int(row["level"]); g = row["gold_struct"]
        cats = None
        if lvl == 3 and row["type"] != "paper":
            # category universe: the gold's categories (a fair closed-set for the smoke)
            cats = sorted(g["groups"].keys())
        records, n_pass, n_rec = [], 0, 0
        for idx, dn in enumerate(row["doc"]):
            try:
                content = D.doc_content(row, dn, idx, doc_root)
            except Exception:
                continue
            label = _doc_label(row, dn, idx, doc_root)
            # keep the per-doc prompt within window
            content_tok = content
            if len(tok(content).input_ids) > 6000:
                content_tok = tok.decode(tok(content).input_ids[:6000])
            if lvl == 2:
                tgt = _l2_target(row)
                prompt = (f"{content_tok}\n\nQuestion: {row['question']}\n"
                          f"Does THIS document satisfy the criterion '{tgt}'? "
                          f'Reply ONLY JSON {{"match": true/false, "span": "<exact quote from the document above>"}}.')
            elif lvl == 3 and cats is not None:
                prompt = (f"{content_tok}\n\nCategories: {cats}\n"
                          f"Assign THIS document to exactly one category above. "
                          f'Reply ONLY JSON {{"category": "<one category>", "span": "<exact quote>"}}.')
            else:  # L3 paper
                prompt = (f"{content_tok}\n\nTarget paper: {row.get('question','')}\n"
                          f"Is THIS paper a Reference of the target (target cites it), a Citation (it cites the "
                          f'target), or neither? Reply ONLY JSON {{"category": "Reference"/"Citation"/"neither", '
                          f'"span": "<exact quote>"}}.')
            gen, _ = gen_answer(mdl, prompt, 160)
            obj = _extract_json(gen) or {}
            span = obj.get("span", "")
            ver = _span_verified(span, content)
            n_rec += 1
            n_pass += int(ver)
            if lvl == 2:
                match = bool(obj.get("match", False))
                records.append({"label": label, "attribute": ("MATCH" if match else "OTHER"), "span": span, "verified": ver})
            else:
                cat = L.norm_title(obj.get("category", ""))
                if cat and cat != "neither":
                    records.append({"member": label, "category": cat, "span": span, "verified": ver})
            if audit is not None:
                audit.write(json.dumps({"id": row.get("id"), "lvl": lvl, "doc": idx, "label": label,
                                        "gen": gen[:300], "verified": ver}, ensure_ascii=False) + "\n")

        # aggregate (verified records only — the coverage+verification path)
        vrecs = [r for r in records if r["verified"]]
        if lvl == 2:
            pred = C.aggregate("set", vrecs, target_attribute="MATCH")
            typ = C.typing_accuracy(records, g, target_attribute="MATCH")
        else:
            pred = C.aggregate("cluster", vrecs)
            typ = C.typing_accuracy(records, g)
        rec_recall = C.record_recall(records, g)
        end = C.score_structured(pred, g)
        vp = (n_pass / n_rec) if n_rec else 0.0
        for key, val in (("verify_pass", vp), ("typing", typ), ("recall", rec_recall), ("endtask", end)):
            agg[key].append(val); per_level[lvl][key].append(val)
        result["items"].append({"id": row.get("id"), "level": lvl, "type": row["type"], "n_docs": len(row["doc"]),
                                "verify_pass": round(vp, 3), "typing": round(typ, 3),
                                "recall": round(rec_recall, 3), "endtask": round(end, 3)})
        print(f"  [{it+1}/{len(items)}] L{lvl} {row['type']} docs={len(row['doc'])} "
              f"verify={vp:.2f} typing={typ:.2f} recall={rec_recall:.2f} endtask={end:.2f}", flush=True)

    summary = {k: round(mean(v), 4) if v else None for k, v in agg.items()}
    summary["by_level"] = {lvl: {k: round(mean(v), 4) for k, v in d.items()} for lvl, d in per_level.items()}
    summary["extraction_kill"] = (summary["recall"] is not None and summary["recall"] < 0.5)
    result["summary"] = summary
    print("\n[extract] SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[extract] recall={summary['recall']} (kill<0.5) | typing={summary['typing']} | "
          f"verify_pass={summary['verify_pass']} | endtask={summary['endtask']}", flush=True)
