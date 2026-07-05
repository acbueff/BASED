#!/usr/bin/env python
"""CPU tests for the r2 strengthening integration (haste_v2_aaai_strengthening_directions.md, human-approved
2026-07-03): Tier-B mk/mv de-id transforms, the A1 ceiling-relative control bar + e0_a8_frozen_meta_r2.json,
the A2/A4 blind-head trainer path, the A3 INSERT corpus construction + template-distance stamp, and the A4
orchestrator arm wiring (clean_ref / stems / deid tasks). NO GPU. Run: `python scripts/test_r2_strengthening.py`.
"""
import json, os, random, sys, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

n_pass = 0


def check(name, cond):
    global n_pass
    assert cond, f"FAIL: {name}"
    n_pass += 1
    print(f"  ok: {name}")


def raises(fn, exc=Exception):
    try:
        fn(); return False
    except exc:
        return True
    except Exception:
        return False


class MockTok:
    """Whitespace word-split tokenizer: stable ids, exact decode (mirrors test_e0_eval_transforms)."""
    def __init__(self):
        self.v, self.inv = {}, {}

    def encode(self, text, add_special_tokens=False):
        ids = []
        for w in text.split():
            if w not in self.v:
                i = len(self.v) + 1
                self.v[w], self.inv[i] = i, w
            ids.append(self.v[w])
        return ids

    def decode(self, ids):
        return " ".join(self.inv.get(int(i), "?") for i in ids)


tok = MockTok()

# ════ A. deid_capacity: the new Tier-B transforms ═══════════════════════════════════════════════════
from evaluation.deid_capacity import deid_mk_carrier, deid_mk_query, deid_mv_query, deid_mv_query_keep, deid_needle

ct, ok = deid_mk_carrier("Tokyo", "54321")
check("deid_mk_carrier keeps the key (mk disambiguator)", "Tokyo" in ct)
check("deid_mk_carrier strips the eval template", "special magic" not in ct.lower())
check("deid_mk_carrier keeps the value + ok flag", "54321" in ct and ok)
qk = deid_mk_query("Tokyo")
check("deid_mk_query keeps the key, drops the template, continuation-shaped",
      "Tokyo" in qk and "special magic" not in qk.lower() and qk.rstrip().endswith("is:"))
qmv = deid_mv_query()
check("deid_mv_query (legacy, back-compat) is key-free + list-shaped", "commas" in qmv and "marked location" in qmv)
qmvk = deid_mv_query_keep("Oslo")
check("deid_mv_query_keep (r2 FIX) KEEPS the key, list-shaped, drops the template",
      "Oslo" in qmvk and "commas" in qmvk and "special magic" not in qmvk.lower())

# ════ B. eval_ruler_official: mk/mv de-id trial transforms ═════════════════════════════════════════
import eval_ruler_official as E

FILL = ("word%d " * 60)


def _mk_trial():
    cities = ["Tokyo", "Berlin", "Cairo"]
    numbers = ["11111", "22222", "33333"]
    target_idx = 1
    ctx, per_key = [], []
    for i, (c, nm) in enumerate(zip(cities, numbers)):
        ctx += tok.encode(FILL % tuple(range(i * 60, (i + 1) * 60)))
        nid = tok.encode(f"The special magic {c} number is: {nm}.")
        per_key.append([len(ctx), len(ctx) + len(nid)])
        ctx += nid
    ctx += tok.encode(FILL % tuple(range(300, 360)))
    q = f"What is the special magic {cities[target_idx]} number? The special magic {cities[target_idx]} number is: "
    q_ids = tok.encode(q)
    return {
        "full_ids": ctx + q_ids, "query_ids": q_ids, "ctx_len": len(ctx), "depth": -1,
        "answers": [numbers[target_idx]], "task": "mk_niah",
        "meta": {"num_keys": 3, "target_city": cities[target_idx], "target_idx": target_idx,
                 "cities": cities, "numbers": numbers},
        "selection": {"needle_spans": list(per_key), "needle_spans_per_key": list(per_key),
                      "target_idx": target_idx, "truncated_nontarget": [],
                      "answer_value_spans": [[0, 1]], "answer_value_exact": [True]},
    }


t = _mk_trial()
dt, valid = E.deid_mk_niah_trial(t, tok)
dec_ctx = tok.decode(dt["full_ids"][:len(dt["full_ids"]) - len(dt["query_ids"])])
check("mk de-id: template stripped from EVERY needle", "special magic" not in dec_ctx.lower())
check("mk de-id: all keys kept in the context", all(c in dec_ctx for c in ("Tokyo", "Berlin", "Cairo")))
check("mk de-id: all values survive", all(nm in dec_ctx for nm in ("11111", "22222", "33333")))
check("mk de-id: valid flag", valid and dt["meta"]["deid_valid"] and dt["meta"]["deid"])
dq = tok.decode(dt["query_ids"])
check("mk de-id: query keeps the TARGET key, drops the template",
      "Berlin" in dq and "special magic" not in dq.lower())
for i, sp in enumerate(dt["selection"]["needle_spans_per_key"]):
    seg = tok.decode(dt["full_ids"][sp[0]:sp[1]])
    assert seg.startswith("Filed under the"), (i, seg)
check("mk de-id: per-key spans decode to the carriers", True)
vs = dt["selection"]["answer_value_spans"][0]
check("mk de-id: target value span covers the value + exact",
      "22222" in tok.decode(dt["full_ids"][vs[0]:vs[1]]) and dt["selection"]["answer_value_exact"][0])
check("mk de-id: answers unchanged", dt["answers"] == ["22222"])

# a truncated non-target (None span) is preserved as None
t2 = _mk_trial()
t2["selection"]["needle_spans_per_key"][2] = None
t2["selection"]["needle_spans"] = t2["selection"]["needle_spans_per_key"][:2]
dt2, _ = E.deid_mk_niah_trial(t2, tok)
check("mk de-id: truncated non-target span stays None", dt2["selection"]["needle_spans_per_key"][2] is None
      and len(dt2["selection"]["needle_spans"]) == 2)


def _mv_trial():
    city = "Oslo"
    values = ["44444", "55555", "66666"]
    ctx, spans = [], []
    for i, v in enumerate(values):
        ctx += tok.encode(FILL % tuple(range(400 + i * 60, 400 + (i + 1) * 60)))
        nid = tok.encode(f"The special magic {city} number is: {v}.")
        spans.append([len(ctx), len(ctx) + len(nid)])
        ctx += nid
    q = f"What are all the special magic {city} numbers? List them separated by commas: "
    q_ids = tok.encode(q)
    return {
        "full_ids": ctx + q_ids, "query_ids": q_ids, "ctx_len": len(ctx), "depth": -1,
        "answers": list(values), "task": "mv_niah",
        "meta": {"num_values": 3, "city": city},
        "selection": {"answer_value_spans": [[s, e] for s, e in spans], "answer_value_exact": [True] * 3,
                      "needle_spans": list(spans), "needle_values": list(values)},
    }


mt = _mv_trial()
mdt, mvalid = E.deid_mv_niah_trial(mt, tok)
mdec = tok.decode(mdt["full_ids"])
check("mv de-id (r2 FIX): key KEPT everywhere (mirrors mk; preserves value<->key association)", "Oslo" in mdec)
check("mv de-id: template stripped", "special magic" not in mdec.lower())
check("mv de-id: all values survive", all(v in mdec for v in ("44444", "55555", "66666")))
check("mv de-id: valid + list query rewritten (key-keeping)",
      mvalid and "commas" in tok.decode(mdt["query_ids"]) and "Oslo" in tok.decode(mdt["query_ids"]))
for k, sp in enumerate(mdt["selection"]["needle_spans"]):
    seg = tok.decode(mdt["full_ids"][sp[0]:sp[1]])
    assert seg.startswith("Filed under the"), (k, seg)
check("mv de-id: needle spans decode to the key-keeping carriers", True)
check("mv de-id: per-value spans cover the values",
      all(mdt["selection"]["needle_values"][k] in tok.decode(mdt["full_ids"][vs[0]:vs[1]])
          for k, vs in enumerate(mdt["selection"]["answer_value_spans"])))

# legacy trial (pre-Tier-B metadata) fails closed; dispatcher routes + rejects vt
mt_legacy = _mv_trial()
del mt_legacy["selection"]["needle_spans"], mt_legacy["selection"]["needle_values"]
check("mv de-id: legacy trial without needle_spans fails closed",
      raises(lambda: E.deid_mv_niah_trial(mt_legacy, tok), SystemExit))
check("deid_trial_any dispatches mk", E.deid_trial_any(_mk_trial(), tok)[0]["meta"]["deid"])
check("deid_trial_any rejects vt", raises(lambda: E.deid_trial_any({"task": "vt"}, tok), SystemExit))

# ════ C. hard_negative_corpus: INSERT construction + template distance ═════════════════════════════
from evaluation.hard_negative_corpus import (
    make_insert, make_insert_mv, render_insert_fact, render_insert_query,
    INSERT_FACT_TEMPLATES, INSERT_QUERY_TEMPLATES, BANNED_EVAL_PHRASES,
    template_token_jaccard, template_distance_stamp, _assert_templates_clean,
)

rng = random.Random(0)
fact = render_insert_fact("the Halloran estate", "91-2044", rng)
check("render_insert_fact carries key+value, no banned phrase",
      "the Halloran estate" in fact and "91-2044" in fact
      and not any(b in fact.lower() for b in BANNED_EVAL_PHRASES))
rec = make_insert(fact, render_insert_fact("the Verrey consignment", "70311", rng),
                  "filler before text here", "filler after text here", tok)
check("make_insert: 4 spans, gold at 1, margin pair (1,2)",
      len(rec["span_bounds"]) == 4 and rec["gold_span_idx"] == [1] and rec["pairs"] == [[1, 2]]
      and rec["construction"] == "INSERT")
mvrec = make_insert_mv([render_insert_fact("the Ostrom parcel", "10001", rng),
                        render_insert_fact("the Ostrom parcel", "10002", rng)],
                       [render_insert_fact("the Calloway trust", "20002", rng)],
                       "connective filler", tok)
check("make_insert_mv: >=2 golds, every gold margin-paired",
      len(mvrec["gold_span_idx"]) == 2 and len(mvrec["pairs"]) == 2
      and mvrec["construction"] == "INSERT_MV")
check("make_insert_mv fails closed on <2 golds",
      raises(lambda: make_insert_mv([fact], [fact], "f", tok), ValueError))
check("template jaccard: identity=1, disjoint=0, stopword-strip drops function words",
      template_token_jaccard("ledger docket cipher", "ledger docket cipher") == 1.0
      and template_token_jaccard("ledger docket", "boundary post") == 0.0
      and template_token_jaccard("what is the ledger", "what is the boundary", strip_stopwords=True) == 0.0)
check("banned-phrase guard raises on an eval phrase",
      raises(lambda: _assert_templates_clean(("the special magic {key} number",)), ValueError))

from build_e0_corpus import EVAL_TEMPLATE_STRINGS, build_insert_records
stamp = template_distance_stamp(INSERT_FACT_TEMPLATES + INSERT_QUERY_TEMPLATES, EVAL_TEMPLATE_STRINGS)
check("template distance vs eval suite is low (quantified disjointness)",
      0.0 <= stamp["max_jaccard_content"] < 0.35 and stamp["max_jaccard_raw"] < 0.5
      and stamp["n_eval_templates"] == len(EVAL_TEMPLATE_STRINGS))

passages = [{"gold": f"gold sentence {i}", "filler_before": f"before text {i} " * 10,
             "filler_after": f"after text {i} " * 10} for i in range(6)]
irecs = build_insert_records(passages, tok, 20, random.Random(7), mv_frac=0.3)
kinds = {r["construction"] for r in irecs}
check("build_insert_records: 20 records, both kinds, all with q_ids + pairs + answer(s)",
      len(irecs) == 20 and kinds == {"INSERT", "INSERT_MV"}
      and all(r.get("q_ids") and r.get("pairs") for r in irecs)
      and all(("answer" in r) or ("answers" in r) for r in irecs))

# ════ D. assemble_e0_results: the r2 ceiling-relative control bar ═══════════════════════════════════
from assemble_e0_results import assemble


def arr(frac, n=50):
    k = int(round(frac * n))
    return [1.0] * k + [0.0] * (n - k)


REC = ["s_niah@16384", "mk_niah@16384", "mv_niah@16384", "s_niah@32768", "mk_niah@32768", "mv_niah@32768"]
VT = ["vt@16384", "vt@32768"]


def make_inter(control_fracs, clean_fracs=None):
    arms = {
        "a8": {**{c: arr(0.9) for c in REC}, **{c: arr(0.4) for c in VT}},
        "control": {c: arr(f) for c, f in zip(REC, control_fracs)},
        "bce_only": {c: arr(0.9) for c in REC},
        "a8_deid": {}, "needle_blind": {c: arr(0.0) for c in VT},
    }
    if clean_fracs is not None:
        arms["clean_ref"] = {c: arr(f) for c, f in zip(REC, clean_fracs)}
    return {"recovery_cells": REC, "w1_kill_cells": VT, "deid_cells": [], "arms": arms,
            "on_corpus_query_probe_pass": False}


META_R2 = {"thresholds": {"delta_EARNED": 0.05, "delta_deid": 0.15, "KPR_point_min_DEC15_H2": 0.29,
                          "transfer_win_point_min": 0.215},
           "control_bar": {"mode": "ceiling_relative", "delta": 0.05, "min_counted_cells": 4}}
META_R1 = {"thresholds": dict(META_R2["thresholds"])}

# r1 absolute bar preserved (back-compat): control 1.0 passes, 0.9 fails the 0.939 bar
r = assemble(make_inter([1.0] * 6), META_R1)
check("legacy absolute bar: control=1.0 passes", r["control_pass"]
      and r["_provenance"]["control_bar"]["mode"] == "absolute")
r = assemble(make_inter([0.9] * 6), META_R1)
check("legacy absolute bar: control=0.9 fails (the r1 miscalibration, preserved for r1 provenance)",
      not r["control_pass"])

# r2 ceiling-relative: control ~= clean_ref per cell -> PASS (even at the realistic 0.33/0.55 mk/mv ceilings)
clean = [0.97, 0.35, 0.55, 0.97, 0.40, 0.44]
r = assemble(make_inter([0.97, 0.35, 0.55, 0.97, 0.40, 0.44], clean_fracs=clean), META_R2)
check("ceiling-relative: control at the clean.pt ceiling passes", r["control_pass"]
      and r["_provenance"]["control_bar"]["mode"] == "ceiling_relative")
# the r1 failure mode (query-aware control halves mv vs clean.pt) now FAILS the bar explicitly
r = assemble(make_inter([0.97, 0.35, 0.28, 0.97, 0.40, 0.21], clean_fracs=clean), META_R2)
check("ceiling-relative: the mv-halving control FAILS (the A2 confound is surfaced, not masked)",
      not r["control_pass"])
# clean_ref floored on a cell -> that cell not counted
clean_fl = [0.97, 0.20, 0.55, 0.97, 0.40, 0.44]      # mk@16K clean_ref floored (0.20 < 0.327)
r = assemble(make_inter([0.97, 0.05, 0.55, 0.97, 0.40, 0.44], clean_fracs=clean_fl), META_R2)
cb = r["_provenance"]["control_bar"]
check("ceiling-relative: a clean_ref-floored cell is excluded from the count",
      r["control_pass"] and cb["cells"]["mk_niah@16384"]["counted"] is False)
# too few counted cells -> control_pass False with a reason (never a crash)
clean_low = [0.97, 0.20, 0.20, 0.97, 0.20, 0.20]
r = assemble(make_inter([0.97] * 6, clean_fracs=clean_low), META_R2)
check("ceiling-relative: <min_counted cells -> False + reason", not r["control_pass"]
      and "min_counted" in r["_provenance"]["control_bar"]["reason"])
# missing clean_ref arm -> False + reason
r = assemble(make_inter([0.97] * 6), META_R2)
check("ceiling-relative: missing clean_ref arm -> False + MISSING reason", not r["control_pass"]
      and "MISSING" in r["_provenance"]["control_bar"]["reason"])

# ════ E. the r2 frozen meta: freeze checklist + tree binding + new fields ═══════════════════════════
import e0_a8_verdict as V

r2meta = json.load(open(os.path.join(ROOT, "e0_a8_frozen_meta_r2.json")))
check("r2 meta: check_freeze clean (committed numbers only)", not V.check_freeze(r2meta))
n_combo, seen = V.self_test(r2meta)
check("r2 meta: verdict tree binding + MECE (unchanged semantics)", n_combo == 128 and len(seen) == 9)
check("r2 meta: ceiling-relative control bar + power + A2 rule pinned",
      r2meta["control_bar"]["mode"] == "ceiling_relative"
      and r2meta["power_pinned"]["n_per_recovery_cell_min"] == 100
      and "ARCH" in r2meta["a2_diagnostic"]["decision_rule_pre_registered"])
check("r2 meta: NOT yet frozen (fail-closed until --freeze)",
      not str(r2meta["frozen_utc_placeholder"]).startswith("FROZEN "))
check("r2 meta: INSERT construction + r2 mixture + blind arms recorded",
      "e_INSERT_r2" in r2meta["corpus"]["constructions"]
      and "40:15:15:15:15" in r2meta["corpus"]["mixture_pinned"]
      and "HEADLINE_A8_BLIND_r2" in r2meta["arms"] and "CLEAN_REF_r2" in r2meta["arms"])

# ════ F. eval_e0_a8 orchestrator: clean_ref arm / stems / deid tasks ════════════════════════════════
import eval_e0_a8 as O

specs = O.arm_specs(42)
check("r1 default arm set unchanged (6 arms, no clean_ref)",
      set(specs) == {"a8_recovery", "a8_vt", "control", "bce_only", "a8_deid", "needle_blind"}
      and specs["a8_recovery"][0] == "a8_hardneg_s42.pt" and specs["a8_deid"][1] == "s_niah")
O.CLEAN_REF, O.HEADLINE_STEM, O.CONTROL_STEM = True, "a8_blind", "a8_blindctrl"
O.DEID_TASKS_ORCH = ("s_niah", "mk_niah", "mv_niah")
try:
    specs = O.arm_specs(42)
    check("r2 arm set: clean_ref added with the fixed clean.pt + paired task order",
          specs["clean_ref"] == (O.CLEAN_REF_CKPT, "s_niah,mk_niah,mv_niah", []))
    check("r2 stems: a8_blind/a8_blindctrl ckpts + 3-task deid arm",
          specs["a8_recovery"][0] == "a8_blind_s42.pt" and specs["control"][0] == "a8_blindctrl_s42.pt"
          and specs["a8_deid"][1] == "s_niah,mk_niah,mv_niah")
    rec, w1, deid = O.cells_for((16384, 32768), deid_tasks=O.DEID_TASKS_ORCH)
    check("cells_for: 6 deid cells for the 3-task Tier-B battery", len(deid) == 6 and "mv_niah@16384" in deid)
    cmds = O.plan_commands(tempfile.gettempdir(), seeds=(42,))
    check("plan_commands emits 7 arms with --clean-ref", len(cmds) == 7
          and any(a == "clean_ref" for _, a, _ in cmds))
    # build_seed_intermediate picks up the clean_ref arm
    with tempfile.TemporaryDirectory() as td:
        def w(arm, cells):
            pt = [{"condition": "haste", "task": c.split("@")[0], "ctx_len": int(c.split("@")[1]), "score": s}
                  for c, ss in cells.items() for s in ss]
            json.dump({"per_trial": pt}, open(os.path.join(td, f"e0_eval_s42_{arm}.json"), "w"))
        cells6 = {c: [1.0, 0.0] for c in REC}
        for arm in ("a8_recovery", "control", "bce_only", "clean_ref"):
            w(arm, cells6)
        w("a8_vt", {c: [1.0, 0.0] for c in VT})
        w("needle_blind", {c: [0.0, 0.0] for c in VT})
        w("a8_deid", {c: [1.0, 0.0] for c in REC})
        paths = {arm: os.path.join(td, f"e0_eval_s42_{arm}.json") for arm in specs}
        inter = O.build_seed_intermediate(paths, on_corpus_query_pass=False,
                                          recovery_cells=REC, w1_cells=VT, deid_cells=[])
        check("build_seed_intermediate threads the clean_ref arm",
              "clean_ref" in inter["arms"] and inter["arms"]["clean_ref"][REC[0]] == [1.0, 0.0])
finally:
    O.CLEAN_REF, O.HEADLINE_STEM, O.CONTROL_STEM = False, "a8_hardneg", "a8_needlectrl"
    O.DEID_TASKS_ORCH = ("s_niah",)

# ════ G. trainer: the blind-head training path (torch CPU, tiny) ════════════════════════════════════
import torch
from train_downstream_selector import train_query_selector

N, C, D = 8, 12, 16
h = torch.randn(N, C, D)
lab = torch.zeros(N, C)
lab[:, 2:4] = 1.0
sb = [[(2, 4), (6, 8)]] * N
prs = [[(0, 1)]] * N
scorer, f1 = train_query_selector(h, lab, None, D, num_epochs=2, lr=1e-3, pos_weight=5.0, device="cpu",
                                  span_bounds_by_chunk=sb, pairs_by_chunk=prs, margin=0.5, margin_weight=0.5,
                                  query_mode="none")
check("blind-head training runs (query_mode='none', h_q=None, margin on)",
      getattr(scorer, "query_mode", None) == "none" and 0.0 <= f1 <= 1.0)
out = scorer(h[:2])
check("blind scorer forward is h_q-free with (B,C) scores", tuple(out.shape) == (2, C))
hq = torch.randn(N, 1, D)
scorer_q, _ = train_query_selector(h, lab, hq, D, num_epochs=1, lr=1e-3, pos_weight=5.0, device="cpu",
                                   query_mode="query")
check("query-head path unchanged (query_mode='query')", getattr(scorer_q, "query_mode", None) == "query")

print(f"\nALL PASS: {n_pass} checks (Tier-B de-id mk/mv, A1 ceiling-relative bar + r2 meta, "
      f"A2/A4 blind-head, A3 INSERT corpus, A4 orchestrator wiring).")
