"""SCC gate — the cheap-kill LADDER (scc_gate_frozen_meta.json).

Runs BEFORE the full 8-arm streaming build (Fable: the ladder must be able to KILL first). Judge-free:
scores with the BASED structured co-primary metric (scc_core.score_structured), no external LLM judge.

Arms (this ladder stage):
  full        — Qwen full-context, native window, on Loong Set1 items that FIT (clean best-case floor).
  closed_book — no-docs contamination control.
  oracle      — gold-derived record table -> Python aggregation -> formatted answer (validates the
                scorer/plumbing end-to-end; the CRUX already confirmed ~1.0 on CPU).
  scc_smoke   — minimal streaming extraction on ~N items: record recall / verification pass / typing
                (the load-bearing unknown; recall <~0.5 => zero-train SCC dead).

Kill logic (rung ordering): stale-wall (full > ~0.65) fires FIRST and cheapest. Then contamination.
Then oracle sanity. Then the extraction smoke.

Usage:
  python eval_scc_ladder.py --selftest
  python eval_scc_ladder.py --stage floor  --sets 1 --levels 2 3 --max-ctx 31000 --n-per-slice 20
  python eval_scc_ladder.py --stage extract --sets 1 --levels 2 3 4 --n 20
Force IPv4; hold the machine-global flock externally.
"""
from __future__ import annotations
import argparse, json, os, re, socket, sys
from collections import defaultdict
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
    _orig = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, *a, **k: (
        [x for x in _orig(h, p, *a, **k) if x[0] == socket.AF_INET] or _orig(h, p, *a, **k))


# ─────────────────────────── answer parsing (uniform JSON schema) ───────────────────────────

def _extract_json(gen: str):
    """Return the last balanced {...} object parsed from the generation, else None."""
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


def parse_answer(gen: str, level: int):
    """Map a generation to a pred struct comparable to gold_struct. Robust to non-JSON via regex fallback."""
    obj = _extract_json(gen)
    if level == 2:
        items = []
        if isinstance(obj, dict) and isinstance(obj.get("titles"), list):
            items = obj["titles"]
        else:  # fallback: pull 《...》 labels
            items = re.findall(r"《[^》]+》", gen)
        return {"kind": "set", "items": frozenset(L.norm_title(x) for x in items if str(x).strip())}
    if level == 3:
        # accept {"groups":{cat:[...]}}, {"Reference":[...],"Citation":[...]}, or a raw {cat:[...]} map
        raw = {}
        if isinstance(obj, dict):
            if isinstance(obj.get("groups"), dict):
                raw = obj["groups"]
            else:
                raw = obj
        groups = {}
        for cat, members in (raw.items() if isinstance(raw, dict) else []):
            if isinstance(members, list):
                groups[L.norm_title(cat)] = frozenset(L.norm_title(m) for m in members if str(m).strip())
        return {"kind": "cluster", "groups": groups}
    if level == 4:
        chain = []
        if isinstance(obj, dict) and isinstance(obj.get("chain"), list):
            chain = obj["chain"]
        return {"kind": "chain", "chain": tuple(L.norm_title(x) for x in chain if str(x).strip())}
    raise ValueError(level)


def format_oracle_answer(row):
    """The oracle arm's 'answer' = Python aggregation over gold-derived records, rendered as the
    uniform JSON, then re-parsed through the SAME path (end-to-end scorer validation)."""
    g = row["gold_struct"]
    recs, kw = C.oracle_records(row)
    pred = C.aggregate(g["kind"], recs, **kw)
    if g["kind"] == "set":
        return json.dumps({"titles": sorted(pred["items"])}, ensure_ascii=False)
    if g["kind"] == "cluster":
        return json.dumps({"groups": {c: sorted(ms) for c, ms in pred["groups"].items()}}, ensure_ascii=False)
    return json.dumps({"chain": list(pred["chain"])}, ensure_ascii=False)


# ─────────────────────────── selftest (CPU, no model) ───────────────────────────

def _selftest():
    assert _extract_json('blah {"titles": ["a","b"]} tail') == {"titles": ["a", "b"]}
    assert parse_answer('{"titles":["《判决文书6》","《判决文书8》"]}', 2)["items"] == \
        frozenset({"《判决文书6》", "《判决文书8》"})
    assert parse_answer("junk 《判决文书3》 more 《判决文书5》", 2)["items"] == \
        frozenset({"《判决文书3》", "《判决文书5》"})   # regex fallback
    p3 = parse_answer('{"groups": {"Reference":["# A "],"Citation":["B"]}}', 3)
    assert p3["groups"]["reference"] == frozenset({"a"}) and p3["groups"]["citation"] == frozenset({"b"})
    # raw category-map (financial/legal flavour) also accepted
    p3b = parse_answer('{"行政给付":["《判决文书3》"],"刑事":["《判决文书1》"]}', 3)
    assert p3b["groups"]["行政给付"] == frozenset({"《判决文书3》"})
    assert parse_answer('{"chain":["x","y","z"]}', 4)["chain"] == ("x", "y", "z")
    assert parse_answer("no json here", 3)["groups"] == {}
    # oracle round-trip through the string path on a synthetic set row
    row = {"level": 2, "type": "legal", "question": "", "doc": ["a", "b"],
           "answer": "《判决文书1》，《判决文书2》"}
    row["gold_struct"] = L.parse_gold(row)
    oa = format_oracle_answer(row)
    assert C.score_structured(parse_answer(oa, 2), row["gold_struct"]) == 1.0
    print("eval_scc_ladder selftest: PASS")
    return True


# ─────────────────────────── item selection ───────────────────────────

def select_items(rows, sets, levels, per_slice, seed=42):
    import random
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        if r["set"] in sets and r["level"] in levels:
            by[(r["set"], r["level"], r["type"])].append(r)
    out = []
    for key in sorted(by):
        pool = by[key][:]
        rng.shuffle(pool)
        out.extend(pool[:per_slice] if per_slice else pool)
    return out


# ─────────────────────────── main ───────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stage", choices=["floor", "extract"], default="floor")
    ap.add_argument("--sets", type=int, nargs="+", default=[1])
    ap.add_argument("--levels", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--max-ctx", type=int, default=31000, help="only items whose prompt fits this many tokens")
    ap.add_argument("--n-per-slice", type=int, default=20)
    ap.add_argument("--n", type=int, default=20, help="extract-stage item cap")
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--arms", nargs="+", default=["oracle", "closed_book", "full"])
    ap.add_argument("--chunk-tokens", type=int, default=3000, help="SCC streaming chunk size (extract stage)")
    ap.add_argument("--out", default="paper_results_scc_ladder.json")
    ap.add_argument("--audit", default=None)
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if _selftest() else 1)

    _ipv4()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows, stats = L.load_loong(JSONL)
    print(f"[ladder] structured subset n={stats['n']} {stats['by_level']}", flush=True)

    tok = AutoTokenizer.from_pretrained(READER_ID)
    DTYPE = torch.bfloat16
    DEV = "cuda"

    def load_model():
        return AutoModelForCausalLM.from_pretrained(READER_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEV).eval()

    @torch.no_grad()
    def gen_answer(mdl, prompt_text, max_new):
        msgs = [{"role": "user", "content": prompt_text}]
        enc = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to(DEV); mask = enc["attention_mask"].to(DEV)
        out = mdl.generate(ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=(tok.pad_token_id or tok.eos_token_id))
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip(), int(ids.shape[1])

    audit = open(args.audit, "w") if args.audit else None
    result = {"reader": READER_ID, "stage": args.stage, "sets": args.sets, "levels": args.levels,
              "max_ctx": args.max_ctx, "meta": "scc_gate_frozen_meta.json", "items": []}

    if args.stage == "floor":
        cand = select_items(rows, set(args.sets), set(args.levels), args.n_per_slice)
        # token-length filter (clean best-case full-context; record the >max-ctx exclusions)
        fit, too_long = [], 0
        for r in cand:
            try:
                p = D.scored_prompt(r, DOC_ROOT)
            except Exception as e:
                print(f"  [assembly-skip] {r.get('id')}: {type(e).__name__} {str(e)[:60]}", flush=True)
                continue
            n_tok = len(tok(p).input_ids)
            if n_tok <= args.max_ctx:
                r["_prompt_full"] = p
                r["_ntok"] = n_tok
                fit.append(r)
            else:
                too_long += 1
        print(f"[floor] {len(fit)} items fit <= {args.max_ctx} tok; {too_long} excluded (>window, a feasibility datum for SCC)", flush=True)
        result["n_fit"] = len(fit); result["n_too_long"] = too_long

        mdl = load_model() if ({"full", "closed_book"} & set(args.arms)) else None
        per_arm = defaultdict(lambda: defaultdict(list))   # arm -> level -> [scores]
        for i, r in enumerate(fit):
            lvl = int(r["level"]); g = r["gold_struct"]
            rec = {"id": r.get("id"), "level": lvl, "set": r["set"], "type": r["type"], "ntok": r["_ntok"], "scores": {}}
            for arm in args.arms:
                if arm == "oracle":
                    genstr = format_oracle_answer(r)
                elif arm == "closed_book":
                    genstr, _ = gen_answer(mdl, D.scored_prompt(r, DOC_ROOT, closed_book=True), args.max_new)
                elif arm == "full":
                    genstr, _ = gen_answer(mdl, r["_prompt_full"], args.max_new)
                else:
                    continue
                s = C.score_structured(parse_answer(genstr, lvl), g)
                rec["scores"][arm] = s
                per_arm[arm][lvl].append(s)
                if audit is not None:
                    audit.write(json.dumps({"id": r.get("id"), "arm": arm, "level": lvl,
                                            "gold": str(g), "gen": genstr[:500], "score": s}, ensure_ascii=False) + "\n")
            result["items"].append(rec)
            print(f"  [{i+1}/{len(fit)}] L{lvl} {r['type']} ntok={r['_ntok']} " +
                  " ".join(f"{a}={rec['scores'].get(a):.2f}" for a in args.arms if a in rec['scores']), flush=True)

        summary = {}
        for arm in args.arms:
            all_s = [s for lvl in per_arm[arm].values() for s in lvl]
            summary[arm] = {"overall": (mean(all_s) if all_s else None), "n": len(all_s),
                            "by_level": {lvl: round(mean(v), 4) for lvl, v in per_arm[arm].items()}}
        result["summary"] = summary
        # stale-wall verdict
        fullm = summary.get("full", {}).get("overall")
        if fullm is not None:
            result["stale_wall"] = {"full_mean": round(fullm, 4), "threshold": 0.65,
                                    "KILL": fullm > 0.65,
                                    "note": "full > 0.65 on fitting items => wall stale => KILL. Else wall holds."}
        print("\n[floor] SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if fullm is not None:
            print(f"[floor] STALE-WALL: full={fullm:.4f} vs 0.65 -> {'KILL' if fullm>0.65 else 'wall holds'}", flush=True)

    else:  # extract smoke — imported lazily to keep the floor stage light
        from scc_extract import run_extraction_smoke
        run_extraction_smoke(args, rows, tok, load_model, gen_answer, DOC_ROOT, result, audit)

    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[ladder] wrote {args.out}", flush=True)
    if audit is not None:
        audit.close()


if __name__ == "__main__":
    main()
