"""SCC on L2 Comparison (the DEC1 battleground) — extract-then-filter vs map-reduce vs full-context.

Fable's key insight (2026-07-06): L2 typing was 0.2 because the arm did query-conditioned yes/no in the
PROMPT instead of SCC's thesis — extract the attribute (案由) per doc, then FILTER in Python. L3-legal proved
the same model extracts 案由 at typing ~1.0. This harness routes L2 through extract-then-filter and pits it
against (a) map-reduce (per-doc extract + an LLM REDUCE, no Python/verify — isolates SCC's aggregation
contribution) and (b) full-context (the floor). Judge-free structured F1 over the gold label set.

Arms (same items):
  full       — full-context @ window -> {"titles":[...]}                         (the floor)
  mapreduce  — per-doc extract 案由 (map) -> LLM reduce over (label,案由) pairs      (no Python, no verify)
  scc        — per-doc extract 案由 (+verbatim span, verify, reject/re-extract) -> PYTHON filter for X

Reports per-arm structured F1 + SCC extraction typing (does the extracted 案由 imply the right membership).
Force IPv4; hold the flock externally.
"""
from __future__ import annotations
import argparse, json, os, re, socket, sys
from statistics import mean

import loong_common as L
import scc_core as C
import scc_data as D

DOC_ROOT = os.environ.get("LOONG_DOC_ROOT",
    "/tmp/claude-1000/-home-andbu-Documents-autoresearch/e55f8a96-be51-45dc-af20-f28610c27a74/scratchpad/loong_docs/doc")
JSONL = os.environ.get("LOONG_JSONL",
    "/tmp/claude-1000/-home-andbu-Documents-autoresearch/e55f8a96-be51-45dc-af20-f28610c27a74/scratchpad/loong_sample.jsonl")
READER_ID = os.environ.get("SCC_READER", "Qwen/Qwen2.5-7B-Instruct")


def _ipv4():
    o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, *a, **k: [x for x in o(h, p, *a, **k) if x[0] == socket.AF_INET] or o(h, p, *a, **k)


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


def _norm_ws(s):
    return re.sub(r"\s+", " ", str(s)).strip().strip("'\"“”‘’ .…《》")


def _verified(span, content):
    s = _norm_ws(span)
    return len(s) >= 6 and s in _norm_ws(content)


def _l2_target(row):
    q = row.get("question", "")
    m = re.search(r"[‘'\"“]([^’'\"”]+)[’'\"”]", q)
    return m.group(1) if m else q


def _fuzzy_match(a, b):
    """Does attribute a match target b? normalized containment either way."""
    na, nb = L.norm_title(a), L.norm_title(b)
    if not na or not nb:
        return False
    return na in nb or nb in na


def _label(row, dn, idx, doc_root):
    dtype = row["type"]
    if dtype == "legal":
        return f"《判决文书{idx + 1}》"
    if dtype == "financial":
        import glob
        from pathlib import Path
        base = Path(doc_root) / "financial"
        pat = f"{base}/*2024-{dn}*.txt"
        hits = glob.glob(pat)
        return f"《{Path(hits[0]).stem.split('-')[-1]}》" if hits else f"《{dn}》"
    from pathlib import Path
    with open(Path(doc_root) / "paper" / dn) as fh:
        return fh.read().split("\n", 1)[0].strip("#").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--type", default="legal")
    ap.add_argument("--arms", nargs="+", default=["full", "mapreduce", "scc"])
    ap.add_argument("--max-doc-tok", type=int, default=12000)
    ap.add_argument("--max-ctx", type=int, default=30000)
    ap.add_argument("--out", default="paper_results_scc_l2.json")
    ap.add_argument("--audit", default=None)
    args = ap.parse_args()
    if args.selftest:
        assert _fuzzy_match("行政给付", "行政行为-行政给付") is True
        assert _fuzzy_match("刑事", "行政给付") is False
        assert _verified("本院认为被告行为构成", "……本院认为被告行为构成违约……") is True
        assert _verified("认为", "……本院认为……") is False   # too short -> not a real grounding
        assert _extract_json('x {"案由":"行政给付","span":"本院认为"} y')["案由"] == "行政给付"
        print("eval_scc_l2 selftest: PASS"); sys.exit(0)

    _ipv4()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows, _ = L.load_loong(JSONL)
    pool = [r for r in rows if r["level"] == 2 and r["type"] == args.type and 3 <= len(r["doc"]) <= 14]
    import random
    random.Random(42).shuffle(pool)
    items = pool[:args.n]
    print(f"[L2] {len(items)} {args.type} items | arms={args.arms}", flush=True)

    tok = AutoTokenizer.from_pretrained(READER_ID)
    mdl = AutoModelForCausalLM.from_pretrained(READER_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

    @torch.no_grad()
    def gen(prompt, max_new=200):
        enc = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                      add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to("cuda")
        out = mdl.generate(ids, attention_mask=enc["attention_mask"].to("cuda"), max_new_tokens=max_new,
                           do_sample=False, pad_token_id=(tok.pad_token_id or tok.eos_token_id))
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    audit = open(args.audit, "w") if args.audit else None
    per_arm = {a: [] for a in args.arms}
    typ_scc = []
    result = {"reader": READER_ID, "type": args.type, "arms": args.arms, "items": []}

    def extract_attr(content, shown):
        """Per-doc 案由 extraction with verbatim span + one reject/re-extract retry. Returns (attr, verified)."""
        base = (f"{shown}\n\nExtract THIS judgment's 案由 (cause of action) as a short phrase, plus a verbatim "
                f'quote from the text. Reply ONLY JSON {{"案由": "<phrase>", "span": "<exact quote>"}}.')
        prompt = base
        attr, ver = "", False
        for att in range(2):
            o = _extract_json(gen(prompt, 160)) or {}
            attr = o.get("案由", "")
            ver = _verified(o.get("span", ""), content)
            if ver:
                break
            prompt = base + "\n\nYour 'span' was NOT verbatim. Copy an EXACT substring from the text above."
        return attr, ver

    for i, row in enumerate(items):
        g = row["gold_struct"]; gold = g["items"]; tgt = _l2_target(row)
        rec = {"id": row.get("id"), "n_docs": len(row["doc"]), "target": tgt[:40], "scores": {}}

        # per-doc attribute extraction shared by scc + mapreduce
        attrs = {}   # label -> (attr, verified)
        if {"scc", "mapreduce"} & set(args.arms):
            for idx, dn in enumerate(row["doc"]):
                try:
                    content = D.doc_content(row, dn, idx, DOC_ROOT)
                except Exception:
                    continue
                shown = content if len(tok(content).input_ids) <= args.max_doc_tok else tok.decode(tok(content).input_ids[:args.max_doc_tok])
                attrs[_label(row, dn, idx, DOC_ROOT)] = extract_attr(content, shown)

        if "scc" in args.arms:
            # PYTHON filter: labels whose extracted 案由 fuzzy-matches the target X
            recs = [{"label": lab, "attribute": ("MATCH" if _fuzzy_match(a, tgt) else "OTHER")}
                    for lab, (a, v) in attrs.items()]
            pred = C.aggregate("set", recs, target_attribute="MATCH")
            s = C.set_f1(pred["items"], gold)
            per_arm["scc"].append(s); rec["scores"]["scc"] = round(s, 3)
            # typing: does extracted-attr membership decision match gold membership?
            tp = [1.0 if (_fuzzy_match(a, tgt) == (L.norm_title(lab) in gold)) else 0.0 for lab, (a, v) in attrs.items()]
            if tp:
                typ_scc.append(mean(tp))

        if "mapreduce" in args.arms:
            pairs = "\n".join(f"{lab}: {a}" for lab, (a, v) in attrs.items())
            red = gen(f"Documents and their 案由:\n{pairs}\n\nQuestion: {row['question']}\n"
                      f'Which documents satisfy it? Reply ONLY JSON {{"titles": [labels]}}.', 200)
            o = _extract_json(red) or {}
            titles = o.get("titles", []) if isinstance(o.get("titles"), list) else re.findall(r"《[^》]+》", red)
            s = C.set_f1(frozenset(L.norm_title(x) for x in titles), gold)
            per_arm["mapreduce"].append(s); rec["scores"]["mapreduce"] = round(s, 3)

        if "full" in args.arms:
            p = D.scored_prompt(row, DOC_ROOT)
            if len(tok(p).input_ids) <= args.max_ctx:
                o = _extract_json(gen(p, 300)) or {}
                titles = o.get("titles", []) if isinstance(o.get("titles"), list) else re.findall(r"《[^》]+》", str(o))
                s = C.set_f1(frozenset(L.norm_title(x) for x in titles), gold)
            else:
                s = None   # exceeds window -> full can't read it (feasibility)
            if s is not None:
                per_arm["full"].append(s)
            rec["scores"]["full"] = (round(s, 3) if s is not None else "OOW")

        result["items"].append(rec)
        if audit:
            audit.write(json.dumps({**rec, "attrs": {k: v[0] for k, v in attrs.items()}}, ensure_ascii=False) + "\n")
        print(f"  [{i+1}/{len(items)}] docs={rec['n_docs']} tgt={tgt[:20]} " +
              " ".join(f"{a}={rec['scores'].get(a)}" for a in args.arms), flush=True)

    summary = {a: (round(mean(v), 4) if v else None) for a, v in per_arm.items()}
    summary["n_scored"] = {a: len(v) for a, v in per_arm.items()}
    summary["scc_extraction_typing"] = round(mean(typ_scc), 4) if typ_scc else None
    result["summary"] = summary
    print("\n[L2] SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    if audit:
        audit.close()
    print(f"[L2] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
