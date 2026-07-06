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
    # collapse whitespace + strip wrapping quotes/ellipsis/space so a faithful quote isn't failed on cosmetics
    return re.sub(r"\s+", " ", str(s)).strip().strip("'\"“”‘’ .…")


def _span_verified(span, content):
    """Verify a verbatim span against the FULL doc content (normalized whitespace). Honest match: the
    normalized span must be a contiguous substring of the normalized content (a real grounding check),
    tolerating only wrapping-quote/whitespace cosmetics. Empty/too-short spans do NOT verify."""
    s = _norm_ws(span)
    if len(s) < 8:
        return False
    return s in _norm_ws(content)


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
    # pick items with a modest doc count so the per-doc smoke is quick; L2/L3 only.
    # exclude L2-financial: its labels are filename-tail abbreviations (Loong quirk) that don't cleanly
    # match the gold company-name answers -> noisy, not a fair extraction test.
    cand = [r for r in rows if r["level"] in (2, 3) and 3 <= len(r["doc"]) <= 14
            and not (r["level"] == 2 and r["type"] == "financial")]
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
    agg = {"verify_pass": [], "verify_pass_pre": [], "typing": [], "recall": [], "endtask": []}
    per_level = defaultdict(lambda: defaultdict(list))
    MAX_RETRY = 2

    def extract_positive(base_prompt, content):
        """Run the reject+re-extract loop for a record that makes a POSITIVE claim (needs a span).
        Returns (obj, verified, verified_on_first_try)."""
        prompt = base_prompt
        obj, ver, first = {}, False, False
        for attempt in range(MAX_RETRY + 1):
            gen, _ = gen_answer(mdl, prompt, 200)
            obj = _extract_json(gen) or {}
            ver = _span_verified(obj.get("span", ""), content)
            if attempt == 0:
                first = ver
            if ver:
                break
            # reject + re-extract: force an exact copy
            prompt = (base_prompt + "\n\nYour previous 'span' was NOT found verbatim in the document. "
                      "Copy an EXACT contiguous substring from the document text above (verbatim, including "
                      "punctuation) that supports your answer. Return the SAME JSON schema.")
        return obj, ver, first

    for it, row in enumerate(items):
        lvl = int(row["level"]); g = row["gold_struct"]
        cats = None
        if lvl == 3 and row["type"] != "paper":
            cats = sorted(g["groups"].keys())
        records = []
        pos_pass, pos_pass_pre, pos_n = 0, 0, 0   # verify-pass measured over POSITIVE records only
        for idx, dn in enumerate(row["doc"]):
            try:
                content = D.doc_content(row, dn, idx, doc_root)
            except Exception:
                continue
            label = _doc_label(row, dn, idx, doc_root)
            shown = content
            if len(tok(content).input_ids) > 16000:   # show more; verify against FULL content
                shown = tok.decode(tok(content).input_ids[:16000])
            if lvl == 2:
                tgt = _l2_target(row)
                base = (f"{shown}\n\nQuestion: {row['question']}\n"
                        f"Does THIS document satisfy the criterion '{tgt}'? "
                        f'Reply ONLY JSON {{"match": true/false, "span": "<exact verbatim quote or empty if no>"}}.')
            elif lvl == 3 and cats is not None:
                base = (f"{shown}\n\nCategories: {cats}\n"
                        f"Assign THIS document to exactly one category above. "
                        f'Reply ONLY JSON {{"category": "<one category>", "span": "<exact verbatim quote>"}}.')
            else:  # L3 paper
                base = (f"{shown}\n\nTarget paper: {row.get('question','')}\n"
                        f"Is THIS paper a Reference of the target (target cites it), a Citation (it cites the "
                        f'target), or neither? Reply ONLY JSON {{"category": "Reference"/"Citation"/"neither", '
                        f'"span": "<exact verbatim quote>"}}.')

            # decide positive vs negative with a single call; run the retry loop only for positives
            gen0, _ = gen_answer(mdl, base, 200)
            obj = _extract_json(gen0) or {}
            if lvl == 2:
                positive = bool(obj.get("match", False))
            else:
                positive = bool(L.norm_title(obj.get("category", "")) and L.norm_title(obj.get("category", "")) != "neither")

            ver = _span_verified(obj.get("span", ""), content)
            first = ver
            if positive and not ver:
                obj, ver, first = extract_positive(base, content)   # reject + re-extract

            if positive:
                pos_n += 1
                pos_pass += int(ver)
                pos_pass_pre += int(first)
            if lvl == 2:
                match = bool(obj.get("match", False))
                records.append({"label": label, "attribute": ("MATCH" if match else "OTHER"),
                                "span": obj.get("span", ""), "verified": ver})
            else:
                cat = L.norm_title(obj.get("category", ""))
                if cat and cat != "neither":
                    records.append({"member": label, "category": cat, "span": obj.get("span", ""), "verified": ver})
            if audit is not None:
                audit.write(json.dumps({"id": row.get("id"), "lvl": lvl, "doc": idx, "label": label,
                                        "positive": positive, "gen": gen0[:250], "verified": ver}, ensure_ascii=False) + "\n")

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
        vp = (pos_pass / pos_n) if pos_n else None            # positives-only, post-retry
        vp_pre = (pos_pass_pre / pos_n) if pos_n else None     # positives-only, first try (retry-lift = vp - vp_pre)
        rec = {"id": row.get("id"), "level": lvl, "type": row["type"], "n_docs": len(row["doc"]),
               "verify_pass": (round(vp, 3) if vp is not None else None),
               "verify_pass_pre": (round(vp_pre, 3) if vp_pre is not None else None),
               "typing": round(typ, 3), "recall": round(rec_recall, 3), "endtask": round(end, 3)}
        result["items"].append(rec)
        for key in ("typing", "recall", "endtask"):
            agg[key].append(rec[key]); per_level[lvl][key].append(rec[key])
        if vp is not None:
            agg["verify_pass"].append(vp); per_level[lvl]["verify_pass"].append(vp)
            agg["verify_pass_pre"].append(vp_pre)
        print(f"  [{it+1}/{len(items)}] L{lvl} {row['type']} docs={len(row['doc'])} "
              f"verify={vp if vp is None else round(vp,2)}(pre {vp_pre if vp_pre is None else round(vp_pre,2)}) "
              f"typing={typ:.2f} recall={rec_recall:.2f} endtask={end:.2f}", flush=True)

    summary = {k: round(mean(v), 4) if v else None for k, v in agg.items()}
    summary["by_level"] = {lvl: {k: round(mean(v), 4) for k, v in d.items()} for lvl, d in per_level.items()}
    summary["extraction_kill"] = (summary["recall"] is not None and summary["recall"] < 0.5)
    result["summary"] = summary
    print("\n[extract] SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[extract] recall={summary['recall']} (kill<0.5) | typing={summary['typing']} | "
          f"verify_pass={summary['verify_pass']} | endtask={summary['endtask']}", flush=True)
