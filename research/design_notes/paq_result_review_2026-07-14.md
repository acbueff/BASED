# PAQ v1 GO — RESULT cross-family review (2026-07-14): NOT-BELIEVED, reversibility NOT isolated

Both reviewers + orchestrator's offline reproduction converge: the GO is a weak-baseline artifact.
Countercheck (reproduced): PAQ gold-recall 0.438 vs BEST-STATIC 0.392, doc-cluster LB95(paq-best_static)=-0.037 (incl 0).
Decisive next test = ACCURACY isolation (paq_stale + best_static); routed to Lane A. Confirmatory HELD.

## RAW — codex (gpt-5.3-codex-high): VERDICT = NEEDS-Y-BEFORE-BELIEF
```
**VERDICT = NEEDS-Y-BEFORE-BELIEF**

Core signal is strong, but the central “reversibility isolation” is not yet bulletproof enough for paper-level belief.

- **1) Fresh→stale isolation soundness:** Mostly sound in code (same SnapKV scorer path, same budget selector, only stale commit changes), so this is **not obviously a code-path bug**.  
  The real risk is methodological: `snapkv_stale` is built from the **first M=3 queries in fixed arrival order**. If order is biased, fresh→stale can be inflated.
- **2) Query-agnostic arms at/below random:** Not fatal if you **don’t make them the headline**. They’re defensible as query-blind eviction controls, but reviewers will call strawman if over-emphasized.  
  Headline survives on `paq` vs `snapkv_stale` (+0.24 acc) and even vs `snapkv_fresh` (+0.11 acc pooled).
- **3) Beating `snapkv_fresh`:** In this harness it looks real, but vulnerable to “weak SnapKV proxy” criticism (head/layer averaging + pooled page score proxy, not full canonical per-head/top-k port).  
  Claim should **not require** beating fresh; stale is the thesis-critical comparator.
- **4) 37% oracle-unanswerable:** This is mostly ceiling/noise, not obvious pairwise bias. On answerable (`oracle>0`) subset, effect is actually larger, so report both all-query and answerable-subset.
- **5) `attn_best` optimism:** Yes, it is mildly post-hoc. Using `paq` alone still passes comfortably (pooled `min_lb95_over_family` stays strongly >0; `paq - fresh` LB95 still >0).
- **6) Other recede risks at n>=500/full budgets:** Biggest are (a) only 5% gate run so far, (b) no full-context row in gate run, (c) first-3 order dependence in stale commit, (d) possible stronger fresh baseline if SnapKV port is upgraded.
- **7) Framing honesty:** Keep it as **query-conditioned page routing**. Calling this “KV compression” in headline text is overclaim.

**Single most important fix before paper:**  
Run an **order-robust stale audit**: randomize query order per doc (many permutations), recompute `snapkv_stale` from first-3 each time (plus an offline best-static commit-once upper bound), and show `paq` still beats stale with doc-cluster LB95 > 0. If that holds, the reversibility claim is genuinely hard to break.
```

## RAW — Sol (gpt-5.6-sol-xhigh): VERDICT = NEEDS-SELECTOR-IDENTICAL-COMMIT-ABLATION
```
VERDICT = NEEDS-SELECTOR-IDENTICAL-COMMIT-ABLATION-BEFORE-BELIEF

1. No obvious fresh/stale code-path bug: both use identical SnapKV scores and budget selection; stale correctly averages first three query score vectors. But raw, unnormalized averaging is an arbitrary fixed-subset policy—not proof that commitment itself causes the loss.

   Critical countercheck from the JSONL: an omniscient single fixed subset at the same budget achieves 0.400 gold-recall, versus PAQ’s 0.438; the clustered interval for PAQ−oracle-fixed includes zero (LB95 ≈ −0.039). SnapKV-stale’s 0.086 therefore mostly demonstrates a poor stale selector/aggregation, not the structural cost of one subset.

2. Drop the broad family claim. H2O is sink-dominated prefill attention; FastV is explicitly a context-only proxy; LOOK-M degenerates to H2O; KVzip lacks reconstruction. Their ≤random recall is strawman evidence. The numerical PAQ-vs-SnapKV claim survives, but not “beats the eviction family.”

3. PAQ’s +0.11 over `snapkv_fresh` is real for this harness: PAQ still wins with LB95 ≈ +0.065. It is not a trustworthy claim against canonical SnapKV because the port averages heads/layers before pooling and never performs per-head top-k. Beating fresh is unnecessary for the reversibility claim, but necessary if claiming a superior query-conditioned selector.

4. Oracle failures do not invalidate the paired full-set comparison, but are not independent noise. Also, oracle is not a ceiling: PAQ outscored it on 13 queries. Keep all queries primary; report a pre-specified answerable subset secondarily, alongside full context.

5. Replace `attn_best`: it selects per query using gold task score and is undeployable. PAQ alone still passes: LB95 ≈ +0.186 versus stale and +0.065 versus fresh.

6. Do the existing-sample full contest before ≥500: 2.5/10%, full-context, faithful fresh SnapKV, and more independent documents—not merely more queries. Account for retained full coarse KV, per-query full-cache scoring, rereading, and increased pixels per selected page.

7. “Query-conditioned coarse-to-fine page routing” is honest. “KV compression/eviction” is not: PAQ retains the full coarse cache and rerenders selected pages for a fresh read.

Single most important fix: add `paq_stale`—the identical PAQ scorer committed once using a predeclared normalized aggregation—and gate PAQ-fresh against it. If that isolation is weak, do not fund the confirmatory.
```
