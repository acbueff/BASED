# SCC L2 GO/NO-GO probe — RESULT: NO-GO. SCC is boundary-bound on Loong; retrieval beats it on the DEC1 battleground.

*Engineer/researcher, 2026-07-06 (Opus 4.8). Fable-designed decisive probe (`research/reviews` = the two Fable
consults this session). Judge-free structured F1, Qwen2.5-7B zero-train, L2-legal, closed-set 案由 taxonomy (61
cats, external inventory) given to ALL arms. Pre-registered rule frozen in the harness. STAGED. Candidate F1/O2/DEC3.*

---

## Bottom line

**NO-GO.** On L2-legal Comparison — the DEC1 battleground where the retrieval panel genuinely applies — SCC is
**the worst arm (0.223)**; retrieval **beats** it (BM25 0.525, cross-encoder-topk 0.60, both oracle-k), and it
loses even to plain full-context (0.289) and map-reduce (0.323). SCC per-doc typing is **0.78 < the 0.85 bar**.
Per the pre-registered decision rule → **BOUNDARY, STOP, no LoRA rescue.** This is the exact failure DEC1 was
written to forbid ("beats full but loses to BM25") — here SCC doesn't even beat full. Combined with the earlier
findings, **SCC has no DEC1-satisfying methods win on Loong at a 7B base**, exactly as Fable's brutal-honesty
check predicted.

## The numbers (n=20, judge-free structured F1)

| arm | F1 | notes |
|---|---|---|
| xenc_topk (reranker retrieval, **oracle-k**) | **0.60** | best panel arm |
| bm25 (char-level, **oracle-k**) | 0.525 | retrieval matches the query 案由 term to doc text |
| mapreduce (per-doc classify + LLM reduce) | 0.323 | |
| full-context (taxonomy in prompt) | 0.289 | 15/20 fit the window |
| **SCC** (per-doc classify + Python filter==X) | **0.223** | nearly worst; exact filter amplifies classification error |
| xenc (exhaustive argmax over 61 cats) | 0.20 | reranker can't do fine→coarse subsumption either |

SCC typing **0.782** (< 0.85). VERDICT.GO = **False** (SCC−best_panel = −0.377). *(bm25/xenc_topk are given an
oracle k=|gold|, generous to retrieval; but SCC loses to full and map-reduce too, so the verdict is robust to that.)*

## The mechanism (why SCC fails, confirmed from the audit)

7B closed-set classification into the fine-grained 61-category 案由 taxonomy is **genuinely poor**: the model
picks *related-but-wrong* coarse categories and over-uses generic buckets. Examples (target → model's picks):
- `执行案由-刑事` → most docs labelled `执行案由-对下级法院执行异议裁定的复议` / `行政案件` (wrong).
- `渎职罪` → `行政案件` ×6, `刑事案件` ×2, none `渎职罪`.
- `所有权纠纷` → `物权保护纠纷` / `行政案件` (related, not exact).

So the wall is **semantic fine→coarse legal-taxonomy classification at 7B** (a reader-capability wall,
sharpened-filter #4). SCC's exact `filter==X` **amplifies** every classification error into a miss (→ 0.22),
whereas the LLM-reduce (map-reduce, 0.32) and full (0.29) are slightly more forgiving, and **retrieval sidesteps
classification entirely** by matching the query term to doc text (→ 0.53–0.60). SCC's architecture is actively
counter-productive here.

## Why this closes the SCC methods thesis (the whole arc)

Fable's structural diagnosis is confirmed by measurement: SCC's mechanism needs **BOTH** (a) reliable per-doc
extraction AND (b) non-trivial Python aggregation — and on Loong at 7B these **do not coincide**:
- **L3-legal Clustering:** reliable extraction (typing ~1.0) BUT trivial aggregation (group-by) → map-reduce
  ties → thin mechanism, AND retrieval-as-selection is inapplicable → doesn't discharge DEC1 (retrieval never
  runs). Also the 0.37 full floor there is truncation-confounded.
- **L2 Comparison:** non-trivial aggregation (exhaustive filter) BUT unreliable extraction (typing 0.78, exact
  filter → 0.22) → SCC loses to retrieval → fails DEC1 head-on.
- **L4 Chain:** strong Python edge (longest-path) but paper-only, n=130, and full solves the short in-window
  instances; the long (>32K) instances are untested — the ONLY unexplored SCC regime (see the fork below).

So the generic "SCC beats the panel on exhaustive multi-doc QA" pitch is **dead**. SCC helps only where
aggregation is trivial and retrieval can't play; where retrieval plays, SCC loses.

## Decision

Per the frozen rule and Fable's pre-registration: **STOP SCC as a methods bet. Do NOT train the extraction-LoRA**
(Fable: a LoRA 案由-classifier + group-by is "we fine-tuned a classifier", attributing any win to supervision,
not the method — and it wouldn't beat the retrieval that already wins here). The fork now returns to the human
(consulting Fable): (1) the ONE untested SCC regime — **L4-chain longest-path at EXTREME length** (>32K, where
full is infeasible and Python longest-path ≫ LLM-reduce ≫ recall-walled retrieval) — a narrow last shot; (2) the
original handoff **BACKUP: extreme-length selection** (a different method, not SCC); (3) **stop** and write the
boundary/demarcation result ("structured aggregation beats retrieval/full only when extraction is closed-set AND
reliable AND aggregation is non-trivial — a conjunction that doesn't hold at a 7B base on real exhaustive tasks";
Fable's honest read: this is thin, ~a workshop note, not a standalone paper).

## Artifacts
- `scripts/eval_scc_l2_probe.py` (Fable-designed, self-test), `scripts/eval_scc_l2.py` (free-form precursor).
- Results: `paper_results_scc_l2_probe.json` (+ `_l2_legal.json`, audits in scratchpad).
- The two Fable consults this session (gate-target fork; L2-wall/DEC1-target fork) — decisive in scoping this.
