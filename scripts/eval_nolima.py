#!/usr/bin/env python3
"""NoLiMa-two-hop evaluation for HASTE — the E0/A8 WITHIN-construction capacity control (DEC20 / RT-8c).

NoLiMa (Modarressi et al., 2025) = "No Literal Matching": needles whose QUERY word is ABSENT from the gold
so BoW/PMI retrieval cannot shortcut. The E0 corpus trains on NoLiMa-SINGLE-hop; this eval is the held-out
NoLiMa-TWO-hop (DISJOINT construction, RT-8c) — a WITHIN-construction generalization + capacity control (NOT
the W1 kill, which is RULER-vt). Two linked facts scattered far apart in a PG19 haystack; the answer requires
chaining them; a literal-match distractor defeats one-hop shortcuts.

Synthetic-two-hop (self-contained, no external NoLiMa download): programmatic entities over a PG19 background,
matching the NoLiMa construction. Reuses the eval_ruler_official runners (run_haste/full/truncation/...) so the
HASTE arm (+ --scorer-ckpt A8) runs through the SAME code path as RULER/LV-Eval, and the paper_artifact writer.

--deid (RT-8): KPR-rename the BRIDGE entity (the org linking the two hops) to a fresh name in BOTH facts, so a
head that MEMORIZED the eval entity collapses while a head that READS the chain holds (the capacity control).

Scope: 16k/32k tiers only (DEC12). Usage:
    python scripts/eval_nolima.py --tiers 16k,32k --n-per-tier 50 --conditions no_context,truncation,full,haste \
        --scorer-ckpt a8_hardneg_s42.pt --out paper_results_nolima.json
    python scripts/eval_nolima.py --smoke        # tiny, offline, no GPU-needed except the arms
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.paper_artifact import git_commit, now_iso, resolve_out_path, write_artifact, rederive_check
from evaluation.long_context_common import load_background_docs, insert_sentences
from evaluation.deid_capacity import kpr_rename
from scripts.eval_ruler_official import (
    DEVICE, DTYPE, BASE_MODEL_ID,
    HASTE_K_RETAINED, HASTE_STATE_TOKENS, HASTE_REENCODE_LAYERS,
    SNAPKV_BUDGET, SNAPKV_WINDOW, RETRIEVAL_TOP_K, LLMLINGUA_TARGET_TOKEN,
    run_truncation, run_full_context, run_bm25, run_sbert, run_snapkv, run_haste, load_haste,
)
from scripts.eval_lveval import run_no_context

HASTE_ROOT = Path(__file__).resolve().parent.parent
TIER_TOKENS = {"16k": 16384, "32k": 32768}
DEFAULT_TIERS = "16k,32k"
DEFAULT_CONDITIONS = "truncation,full,haste"
MAX_GEN = 32
BASE_CONDS = ("no_context", "truncation", "full", "bm25", "sbert", "snapkv")
SUPPORTED_CONDITIONS = BASE_CONDS + ("haste", "haste_gist_off")

# disjoint entity pools (bridge orgs are renamed for the --deid capacity control)
PERSONS = ["Aldous Renwick", "Mira Castellan", "Tomas Vane", "Ingrid Solberg", "Rafael Ortiz",
           "Nadia Farouk", "Emil Bjornsson", "Lucia Marchetti", "Omar Haddad", "Sofia Reyes"]
ORGS = ["the Halden Institute", "Verado Systems", "the Orsini Foundation", "Kestrel Logistics",
        "the Thornwood Trust", "Aurelia Textiles", "the Belmarch Society", "Nord Petroleum"]
ORGS_ALT = ["the Calderon Group", "Windmere Analytics", "the Pashka Collective", "Ardent Freight",
            "the Lachlan Endowment", "Merida Fabrics", "the Vossberg League", "Sund Energy"]
CITIES = ["Trondheim", "Palermo", "Nagpur", "Windhoek", "Rovaniemi", "Cuenca", "Gdansk",
          "Malacca", "Antofagasta", "Kuopio", "Bulawayo", "Tarija"]


def _two_hop(person, org, city, wrong_city):
    """Return (fact1, fact2, distractor, query, answer). Lexically decoupled: the query names `person`
    (only in fact1), the answer is `city` (only in fact2), the chain is person->org->city."""
    fact1 = f"{person} works for {org}."
    fact2 = f"The headquarters of {org} is in {city}."
    distractor = f"{person} once travelled to {wrong_city} on holiday."   # literal person+city TRAP (wrong city)
    query = f"\nIn which city is the headquarters of the organisation {person} works for?\nAnswer:"
    return fact1, fact2, distractor, query, city


def build_two_hop_trials(tokenizer, tiers, n_per_tier, seed, deid=False):
    """Synthetic NoLiMa-two-hop trials over a PG19 background. deid=True KPR-renames the bridge org in BOTH
    facts (a fresh disjoint name) -> the capacity control. Returns (trials, deid_ok_all)."""
    bg = load_background_docs("pg19", tokenizer, num_docs=6,
                              min_token_len=max(TIER_TOKENS.values()) + 512, offline=True, seed=seed)
    rng = np.random.default_rng(seed)
    trials = []
    for tier in tiers:
        target = TIER_TOKENS[tier]
        for j in range(n_per_tier):
            person = PERSONS[int(rng.integers(len(PERSONS)))]
            oi = int(rng.integers(len(ORGS)))
            org, org_alt = ORGS[oi], ORGS_ALT[oi]
            city = CITIES[int(rng.integers(len(CITIES)))]
            wrong = CITIES[int(rng.integers(len(CITIES)))]
            while wrong == city:
                wrong = CITIES[int(rng.integers(len(CITIES)))]
            fact1, fact2, distractor, query, answer = _two_hop(person, org, city, wrong)
            deid_ok = True
            if deid:
                # KPR-rename the BRIDGE org in both facts; the answer (city) is unchanged.
                fact1, _, _ = kpr_rename(fact1, [answer], [answer], org, org_alt)
                fact2, _, _ = kpr_rename(fact2, [answer], [answer], org, org_alt)
                deid_ok = (org.lower() not in (fact1 + " " + fact2).lower()) and (answer in fact2)
            d = int(rng.integers(len(bg)))
            base = bg[d]["ids"][:target]
            sents = [tokenizer.encode(" " + s + " ", add_special_tokens=False)
                     for s in (fact1, distractor, fact2)]      # order: fact1 ... distractor ... fact2 (far apart)
            ctx_ids, positions = insert_sentences(base, sents, rng)
            ctx_ids = ctx_ids[:target]
            q_ids = tokenizer.encode(query, add_special_tokens=False)
            trials.append({
                "full_ids": list(ctx_ids) + list(q_ids), "query_ids": list(q_ids),
                "ctx_len": len(ctx_ids) + len(q_ids), "tier": tier,
                "answers": [answer], "task": "nolima_2hop",
                "meta": {"person": person, "org": org, "city": city, "deid": bool(deid), "deid_ok": bool(deid_ok)},
                "selection": {"insert_positions": positions, "source": "synthetic_two_hop"},
            })
    for idx, t in enumerate(trials):
        t["trial_index"] = idx
    return trials


def _single_hop(person, city, wrong_city):
    """A lexically-DECOUPLED single-hop needle: the gold states a fact about `person` with a phrasing the
    query does NOT reuse (query word ABSENT from the gold, NoLiMa-single). answer = city."""
    gold = f"{person} settled permanently in {city} after the long voyage."
    distractor = f"{person} once passed briefly through {wrong_city} by train."   # literal person+wrong-city trap
    query = f"\nIn which place does {person} now reside?\nAnswer:"                 # 'reside' decoupled from 'settled'
    return gold, distractor, query, city


def build_single_hop_trials(tokenizer, tiers, n_per_tier, seed):
    """The T2-8a ON-CORPUS-QUERY probe: on-distribution NoLiMa-SINGLE-hop NIAH trials (a lexically-decoupled
    gold needle + a literal-match distractor + a corpus-style query, in a PG19 haystack). This MATCHES the E0
    corpus's NoLiMa-single construction -> ON-DISTRIBUTION for A8: if A8 retrieves here but FAILS standard
    NIAH, that parity FAIL is a query-distribution shift (INDETERMINATE_TRANSFER, node 3b); if A8 fails here
    too, the wall is genuine (WALL_DEEPER, node 3d). DISTINCT from build_two_hop_trials (the held-out
    WITHIN-construction control, which must stay two-hop-DISJOINT from the corpus, RT-8c)."""
    bg = load_background_docs("pg19", tokenizer, num_docs=6,
                              min_token_len=max(TIER_TOKENS.values()) + 512, offline=True, seed=seed)
    rng = np.random.default_rng(seed + 991)          # offset so the probe haystack != the two-hop haystack
    trials = []
    for tier in tiers:
        target = TIER_TOKENS[tier]
        for j in range(n_per_tier):
            person = PERSONS[int(rng.integers(len(PERSONS)))]
            city = CITIES[int(rng.integers(len(CITIES)))]
            wrong = CITIES[int(rng.integers(len(CITIES)))]
            while wrong == city:
                wrong = CITIES[int(rng.integers(len(CITIES)))]
            gold, distractor, query, answer = _single_hop(person, city, wrong)
            d = int(rng.integers(len(bg)))
            base = bg[d]["ids"][:target]
            sents = [tokenizer.encode(" " + s + " ", add_special_tokens=False) for s in (distractor, gold)]
            ctx_ids, positions = insert_sentences(base, sents, rng)
            ctx_ids = ctx_ids[:target]
            q_ids = tokenizer.encode(query, add_special_tokens=False)
            trials.append({
                "full_ids": list(ctx_ids) + list(q_ids), "query_ids": list(q_ids),
                "ctx_len": len(ctx_ids) + len(q_ids), "tier": tier,
                "answers": [answer], "task": "nolima_1hop_ocq",
                "meta": {"person": person, "city": city},
                "selection": {"insert_positions": positions, "source": "ocq_probe_single_hop"},
            })
    for idx, t in enumerate(trials):
        t["trial_index"] = idx
    return trials


# ── the REAL NoLiMa benchmark (amodaresi/NoLiMa; Modarressi et al. 2025) ────────────────────────────
def _fill_nolima(s, char, args):
    """Fill a NoLiMa template: {CHAR}->char, {1}/{2}/{3}->input_args[0/1/2] (a place chain, e.g.
    Kiasma museum / Helsinki / Uusimaa)."""
    s = s.replace("{CHAR}", char)
    for k, a in enumerate(args):
        s = s.replace("{" + str(k + 1) + "}", str(a))
    return s


def nolima_trials_from(needle_sets, book_ids_list, tiers, n_per_tier, hop, tokenizer, rng):
    """PURE: build real-NoLiMa NIAH trials from parsed needle records + tokenized haystack books. Each trial =
    a filled needle (CHAR lives next to {place1}) inserted into a haystack book at a depth, truncated to the
    tier; the query is the onehop/twohop question (query place ABSENT from the needle -> lexical decoupling +
    a world-knowledge hop). Answer = the CHAR. hop='twohop' = the real two-hop within-construction cell."""
    combos = []
    for nd in needle_sets:
        if hop not in nd.get("questions", {}):
            continue
        for _tname, tv in nd.get("tests", {}).items():
            args = tv.get("input_args", [])
            if len(args) >= 3:                        # need place1 (needle) + place2 (onehop) + place3 (twohop)
                combos.append((nd, args))
    trials = []
    for tier in tiers:
        target = TIER_TOKENS[tier]
        order = list(range(len(combos)))
        rng.shuffle(order)
        for j in order[:n_per_tier]:
            nd, args = combos[j]
            cs = nd.get("character_set") or ["Alex"]
            char = cs[int(rng.integers(len(cs)))]
            needle = _fill_nolima(nd["needle"], char, args)
            question = _fill_nolima(nd["questions"][hop], char, args)
            bk = book_ids_list[int(rng.integers(len(book_ids_list)))]
            base = list(bk[:target])
            n_ids = tokenizer.encode(" " + needle + " ", add_special_tokens=False)
            ctx_ids, positions = insert_sentences(base, [n_ids], rng)
            ctx_ids = ctx_ids[:target]
            q_ids = tokenizer.encode(f"\nQuestion: {question}\nAnswer:", add_special_tokens=False)
            trials.append({
                "full_ids": list(ctx_ids) + list(q_ids), "query_ids": list(q_ids),
                "ctx_len": len(ctx_ids) + len(q_ids), "tier": tier, "answers": [char],
                "task": f"nolima_real_{hop}",
                "meta": {"needle_id": nd.get("id"), "char": char, "hop": hop,
                         "reasoning_type": nd.get("reasoning_type")},
                "selection": {"insert_positions": positions, "source": "amodaresi/NoLiMa"},
            })
    for i, t in enumerate(trials):
        t["trial_index"] = i
    return trials


def load_real_nolima(tokenizer, tiers, n_per_tier, seed, hop="twohop", needle_set="needle_set"):
    """Load the REAL NoLiMa benchmark (amodaresi/NoLiMa) — needle sets + the rand_shuffle haystack books — and
    build NIAH trials (nolima_trials_from). This is the REAL within-construction two-hop cell (disjoint from
    the SYNTHETIC NoLiMa-single training construction; RT-8c). Network + force_ipv4."""
    import numpy as _np
    from evaluation.long_context_common import force_ipv4
    with force_ipv4():
        from huggingface_hub import hf_hub_download
        ns = json.load(open(hf_hub_download("amodaresi/NoLiMa", f"needlesets/{needle_set}.json",
                                            repo_type="dataset")))
        books = []
        for i in (1, 2, 3, 4, 5):
            bp = hf_hub_download("amodaresi/NoLiMa", f"haystack/rand_shuffle/rand_book_{i}.txt", repo_type="dataset")
            books.append(open(bp, encoding="utf-8").read())
    if isinstance(ns, dict):
        ns = list(ns.values())
    book_ids = [tokenizer.encode(b, add_special_tokens=False) for b in books]
    return nolima_trials_from(ns, book_ids, tiers, n_per_tier, hop, tokenizer, _np.random.default_rng(seed))


def nolima_eval_texts(tokenizer=None, n=8, seed=0):
    """Text source for the E0 leak filter's NoLiMa split — a sample of two-hop trial surface text (facts +
    query). tokenizer-optional (uses a whitespace splitter's inverse is not needed — returns raw strings)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        person = PERSONS[int(rng.integers(len(PERSONS)))]
        org = ORGS[int(rng.integers(len(ORGS)))]
        city = CITIES[int(rng.integers(len(CITIES)))]
        wrong = CITIES[int(rng.integers(len(CITIES)))]
        f1, f2, dis, q, _ = _two_hop(person, org, city, wrong)
        out.append(" ".join([f1, f2, dis, q]))
    return out


def score_em(prediction, answers):
    p = prediction.lower()
    return 1.0 if any(str(a).strip().lower() in p for a in answers) else 0.0


def make_records(trials, evaluator_out, condition, seed, source):
    recs = []
    for t, eo in zip(trials, evaluator_out):
        pred = eo["prediction"]
        rec = {
            "trial_index": t["trial_index"], "task": t["task"], "condition": condition,
            "ctx_len": t["ctx_len"], "tier": t["tier"], "gold": t["answers"],
            "prediction": pred, "score": score_em(pred, t["answers"]), "metric": "exact_match",
            "corpus": {"dataset_id": source, "split": "eval",
                       "background": (t.get("selection", {}) or {}).get("source", "pg19"),
                       "selection_key": t["selection"], "source": source},
            "seed": seed, "n_input_tokens": eo.get("n_input_tokens"),
        }
        if t["meta"].get("deid"):
            rec["deid"] = True
            rec["deid_valid"] = bool(t["meta"].get("deid_ok", True))
        recs.append(rec)
    return recs


def main():
    p = argparse.ArgumentParser(description="NoLiMa-two-hop eval (E0/A8 within-construction capacity control)")
    p.add_argument("--tiers", type=str, default=DEFAULT_TIERS, help="subset of 16k,32k ONLY")
    p.add_argument("--conditions", type=str, default=DEFAULT_CONDITIONS)
    p.add_argument("--seeds", type=str, default="42")
    p.add_argument("--n-per-tier", type=int, default=50)
    p.add_argument("--max-input-tokens", type=int, default=0)
    p.add_argument("--scorer-ckpt", type=str, default=None,
                   help="override the haste-arm learned scorer (A8: a8_hardneg_s{seed}.pt); default clean.pt")
    p.add_argument("--deid", action="store_true",
                   help="RT-8 capacity control: KPR-rename the bridge org in both facts (memorization test)")
    p.add_argument("--single-hop", action="store_true",
                   help="T2-8a ON-CORPUS-QUERY probe: on-distribution NoLiMa-SINGLE-hop NIAH trials (matches the "
                        "E0 corpus construction) instead of the held-out two-hop control. Feed the output to "
                        "eval_e0_a8.py --ocq-probe-json. Incompatible with --deid.")
    p.add_argument("--real", action="store_true",
                   help="load the REAL NoLiMa benchmark (amodaresi/NoLiMa; Modarressi 2025) instead of the "
                        "synthetic construction — the REAL within-construction cell. Network. Incompatible with "
                        "--deid/--single-hop.")
    p.add_argument("--nolima-hop", default="twohop", choices=["onehop", "twohop"],
                   help="real NoLiMa question hop (default twohop = the two-hop within-construction cell)")
    p.add_argument("--needle-set", default="needle_set",
                   help="real NoLiMa needle set (needle_set | needle_set_hard | needle_set_w_Distractor | ...)")
    p.add_argument("--out", type=str, default="paper_results_nolima.json")
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny: 1 seed, n_per_tier=1, 16k, truncation,full,haste")
    args = p.parse_args()

    import scripts.eval_ruler_official as _ero
    _ero.HASTE_SCORER_CKPT = args.scorer_ckpt          # thread the A8 ckpt into the reused run_haste

    if args.single_hop and args.deid:
        raise SystemExit("--single-hop (the T2-8a on-corpus-query probe) is NOT a de-id arm; drop --deid.")
    if args.real and (args.deid or args.single_hop):
        raise SystemExit("--real (real NoLiMa) is incompatible with --deid / --single-hop (world-knowledge hop; "
                         "no clean bridge to rename — do de-id on LV-Eval-KPR instead).")
    if args.single_hop and args.out == "paper_results_nolima.json":
        args.out = "paper_results_ocq_probe.json"
    if args.real and args.out == "paper_results_nolima.json":
        args.out = f"paper_results_nolima_real_{args.nolima_hop}.json"

    if args.smoke:
        args.seeds = "42"; args.n_per_tier = 1; args.tiers = "16k"
        if args.conditions == DEFAULT_CONDITIONS:
            args.conditions = "truncation,full,haste"
        if args.out in ("paper_results_nolima.json", "paper_results_ocq_probe.json"):
            args.out = args.out.replace(".json", "_SMOKE.json")

    tiers = [t for t in args.tiers.split(",") if t.strip()]
    bad = [t for t in tiers if t not in TIER_TOKENS]
    if bad:
        raise SystemExit(f"unsupported tier(s) {bad}; only {sorted(TIER_TOKENS)} (DEC12)")
    conditions = [c for c in args.conditions.split(",") if c.strip()]
    bad_c = [c for c in conditions if c not in SUPPORTED_CONDITIONS]
    if bad_c:
        raise SystemExit(f"unsupported condition(s) {bad_c}; supported: {sorted(SUPPORTED_CONDITIONS)}")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_path = resolve_out_path(args.out, args.force)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if args.real:
        trials_by_seed = {s: load_real_nolima(tokenizer, tiers, args.n_per_tier, s, hop=args.nolima_hop,
                                              needle_set=args.needle_set) for s in seeds}
        kind = f"REAL NoLiMa {args.nolima_hop} ({args.needle_set})"
    elif args.single_hop:
        trials_by_seed = {s: build_single_hop_trials(tokenizer, tiers, args.n_per_tier, s) for s in seeds}
        kind = "single-hop OCQ-probe"
    else:
        trials_by_seed = {s: build_two_hop_trials(tokenizer, tiers, args.n_per_tier, s, deid=args.deid) for s in seeds}
        kind = "two-hop"
    for s in seeds:
        print(f"  seed {s}: {len(trials_by_seed[s])} {kind} trials (deid={args.deid and not args.single_hop})")

    source = "amodaresi/NoLiMa" if args.real else ("ocq_probe_single_hop" if args.single_hop else "synthetic_two_hop")
    per_trial, backends = [], {}
    t_start = time.time()

    base_conds = [c for c in conditions if c in BASE_CONDS]
    if base_conds:
        print("\nLoading base model (sdpa)...")
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        model.eval()
        for c in base_conds:
            backends[c] = "sdpa"
        for s in seeds:
            trials = trials_by_seed[s]
            for cond in base_conds:
                print(f"  seed {s} / {cond} ({len(trials)} trials)...")
                if cond == "no_context":
                    eo = run_no_context(model, tokenizer, trials, MAX_GEN)
                elif cond == "truncation":
                    eo = run_truncation(model, tokenizer, trials, MAX_GEN)
                elif cond == "full":
                    eo = run_full_context(model, tokenizer, trials, MAX_GEN, args.max_input_tokens)
                elif cond == "bm25":
                    eo = run_bm25(model, tokenizer, trials, MAX_GEN)
                elif cond == "sbert":
                    eo = run_sbert(model, tokenizer, trials, MAX_GEN)
                elif cond == "snapkv":
                    eo = run_snapkv(model, tokenizer, trials, MAX_GEN, max_input_tokens=args.max_input_tokens)
                per_trial.extend(make_records(trials, eo, cond, s, source))
        del model; torch.cuda.empty_cache()

    if "haste" in conditions or "haste_gist_off" in conditions:
        print("\nLoading HASTE LoRA r4 (sdpa)...")
        haste_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa").to(DEVICE)
        haste_base.eval()
        haste_model = load_haste(haste_base, DEVICE, tokenizer)
        for cond, dropout in (("haste", None), ("haste_gist_off", "fact_only_remove")):
            if cond not in conditions:
                continue
            backends[cond] = "sdpa"
            haste_model.set_memory_dropout(dropout)
            for s in seeds:
                eo = run_haste(haste_model, tokenizer, trials_by_seed[s], MAX_GEN)
                per_trial.extend(make_records(trials_by_seed[s], eo, cond, s, source))
        haste_model.set_memory_dropout(None)
        del haste_model, haste_base; torch.cuda.empty_cache()

    if args.real:
        _exp = f"REAL NoLiMa {args.nolima_hop} (amodaresi/NoLiMa, Modarressi 2025) — E0/A8 within-construction cell"
        _gen = f"scripts/eval_nolima.py:load_real_nolima (needle_set={args.needle_set}, hop={args.nolima_hop})"
        _mode = f"real_nolima_{args.nolima_hop}"
        _constr = ("REAL NoLiMa benchmark: a decoupled needle ('CHAR lives next to {place1}') + a world-knowledge "
                   "onehop/twohop question ('which character has been to {place2/3}?'; the query place is ABSENT "
                   "from the needle). REAL items, DISJOINT from the SYNTHETIC training NoLiMa-single (RT-8c) -> the "
                   "real within-construction generalization cell.")
    elif args.single_hop:
        _exp = "NoLiMa single-hop OCQ probe (synthetic) — E0/A8 T2-8a on-corpus-query disambiguator (DEC20)"
        _gen = "scripts/eval_nolima.py:build_single_hop_trials (on-distribution decoupled needle)"
        _mode = "single_hop_ocq_probe"
        _constr = ("single-hop DECOUPLED: gold states a fact about the person with phrasing the query does NOT "
                   "reuse (query word ABSENT from the gold) + a literal person+wrong-place distractor. MATCHES the "
                   "E0 corpus NoLiMa-single construction -> ON-DISTRIBUTION for A8 (the T2-8a disambiguator).")
    else:
        _exp = "NoLiMa two-hop (synthetic) — E0/A8 within-construction capacity control (DEC20/RT-8c)"
        _gen = "scripts/eval_nolima.py:build_two_hop_trials (synthetic person->org->city chain)"
        _mode = "two_hop_within_construction_control"
        _constr = ("two-hop: fact1(person->org) + fact2(org->city) + a literal person+wrong_city distractor; query "
                   "names the person (absent from fact2), answer is the city (absent from fact1); DISJOINT from the "
                   "E0 corpus's NoLiMa-SINGLE-hop construction (RT-8c).")
    meta = {
        "experiment": _exp,
        "git_commit": git_commit(), "timestamp": now_iso(), "base_model": BASE_MODEL_ID, "precision": "bfloat16",
        "backends": backends, "seeds": seeds,
        "trial_generator": _gen,
        "mode": _mode,
        "construction": _constr,
        "deid": {"enabled": bool(args.deid),
                 "transform": "KPR-rename the bridge org in both facts (evaluation/deid_capacity.kpr_rename); "
                              "answer city unchanged -> a memorized-entity head collapses, a chain-reading head holds"},
        "corpus": {"dataset_id": ("amodaresi/NoLiMa" if args.real else "synthetic_nolima_two_hop"), "tiers": tiers,
                   "tier_tokens": {t: TIER_TOKENS[t] for t in tiers}},
        "budgets": {                                       # DEC9 provenance contract (per-condition budget keys)
            "haste_k_retained": HASTE_K_RETAINED, "haste_state_tokens": HASTE_STATE_TOKENS,
            "haste_reencode_layers": HASTE_REENCODE_LAYERS,
            "snapkv_budget": SNAPKV_BUDGET, "snapkv_window": SNAPKV_WINDOW,
            "bm25_top_k": RETRIEVAL_TOP_K, "sbert_top_k": RETRIEVAL_TOP_K,
            "sbert_model": "all-MiniLM-L6-v2", "llmlingua_target_token": LLMLINGUA_TARGET_TOKEN,
            "max_gen": MAX_GEN, "max_input_tokens": args.max_input_tokens or None,
        },
        "checkpoints": {"haste_scorer_ckpt": args.scorer_ckpt or "learned_token_scorer_clean.pt"},
        "cli_args": vars(args), "metric": "exact_match (answer city in prediction)",
        "note": "16k/32k tiers only (DEC12). WITHIN-construction control, NOT the W1 kill (that is RULER-vt). "
                "Synthetic (no external NoLiMa download); a real-NoLiMa loader could be added later.",
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    payload = write_artifact(out_path, per_trial, meta, group_keys=("tier",))
    ok, problems = rederive_check(payload, group_keys=("tier",))
    print(f"\nSaved {out_path}\nper_trial records: {len(per_trial)}  "
          f"re-derivation: {'OK' if ok else 'FAILED ' + str(problems)}")
    for key in sorted(payload["results"]):
        r = payload["results"][key]
        print(f"  {key:<28} EM={r['mean']:.3f}  n={r['n']}")


if __name__ == "__main__":
    main()
