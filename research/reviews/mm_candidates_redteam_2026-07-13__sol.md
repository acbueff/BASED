I am GPT-5.6 Sol, a GPT-5-family model.

1. **Verdict: SURVIVES-IF for C1; KILL VRAG as a primary cell.**

VRAG is probably O13 again—or an entity-linking benchmark disguised as retrieval. Its gold is an entity lead/KILT passage; distractors were produced using entity-name retrieval. Once the entity is identified, BM25+dense+reranker can plausibly reach ≥96.5% gold recall, leaving ≤3.5 points of selector headroom. If the baseline receives the hidden entity name, however, that is construction-metadata leakage; report image→entity recall separately from entity→passage recall.

KG1 lacks an absolute reader gate. `oracle − full ≥8` can pass with oracle accuracy 18% and full 10%, repeating the reader-wall failure. Require:

- oracle evidence-only score ≥60% and within 5 points of the 8K score;
- full-128K at least 10 points below oracle;
- panel recall at C1’s realized budget ≤85%, with its 95% upper bound <90%;
- LB95(oracle − best panel) ≥5 points.

With zero retrieval misses, n=50 only bounds the miss rate below about 5.8%; n≈84 is required to establish ≤3.5%.

Pre-register provisionally: LongDocURL and SlideVQA multi-page questions, plus Stanford Cars and iNat ICL. Exclude InfoSeek/ViQuAE, VH/MM-NIAH retrieval, counting, and MMLongBench-Doc vision-needed cases unless they pass the reader floor.

**Strongest fix:** add the absolute-reader and retrieval-headroom eligibility gate before naming primary cells.

2. **Verdict: SHIP-RISK.**

Yes: if random 8K already beats full 128K, C1 can be dismissed as “delete padding.” Worse, Qwen2.5-VL-7B’s configured/native limit is 32,768; 64K–128K uses extrapolation/YaRN. A method compressing back toward 32K can therefore be a boundary fix, exactly what the mandate excludes.

Define the primary 128K estimand as:

`C1 − max(full context, best deterministic truncation, repeated random selection, strongest retrieve-then-read)`

where every compressed baseline receives each instance’s exact realized C1 token/KV budget. Require:

- simultaneous LB95 >0 against every baseline, not a CI against a test-selected maximum;
- observed aggregate advantage ≥3 points;
- no degradation >1 point at 64K;
- positive effects across evidence-position terciles;
- random selection averaged over ≥10 seeds;
- packed-token, original-position-ID, and full-position masking variants to separate deletion from position rescue.

The threshold-free rule still contains implicit choices—layer, head pooling, norm definition, stopping rule—which must be frozen on disjoint development data.

**Strongest fix:** make native-256K Qwen3-VL-8B the primary model and relegate Qwen2.5-VL-7B to legacy replication.

3. **Verdict: KILL as a standalone candidate.**

At 8B, STRING’s relevant prior is only +3 points on synthetic RULER. A static 1D method ported to temporal/height/width M-RoPE is an implementation contribution, while PAS/SoFA already occupy the neighborhood. Adding optional DySCO creates another researcher degree of freedom rather than novelty.

KG2 is statistically and methodologically defective:

- “≥1 category” invites five-way category fishing;
- +3 points cannot obtain LB95≥3 on roughly 150 examples unless the observed gain is closer to 9–10 points;
- Qwen2.5-VL’s 32K boundary makes a 128K positional fix a boundary paper;
- a relative-distance census is correlational, not mechanism evidence.

**Strongest fix:** demote C2 to a fixed, pre-registered C1 ablation; do not submit it independently.

4. **Verdict: SURVIVES-IF, but KG3 is invalid.**

EASE-TTT reports 9.1 seconds and 8.6GB for 1.7B models at ≤32K, using 15 steps. At 7–8B and 128K, expect approximately 40–150 seconds per instance if context K/V is cached and only suffix-query computation is differentiated. A naïve full-context backward pass will likely exceed 96GB. For 150 examples, that is roughly 2–6 GPU-hours per variant; several ablations/seeds exceed one GPU-day.

Direct gold-position logit bias is not an upper bound on query-LoRA:

- it belongs to a different intervention class;
- attention mass is not causally equivalent to answer production;
- gold positions are unavailable at test time;
- the real gain may come entirely from the evidence retriever.

The 50%-gap rule is also arbitrary: ICL’s 49.4-point degradation would demand +24.7 points, killing a publishable +5–8-point method.

**Strongest fix:** replace KG3 with an oracle-LoRA realizability gate using the actual rank/steps/layers, requiring LB95≥5 over the best panel—not 50% gap closure—then repeat with non-oracle retrieved evidence.

5. **Verdict: KILL.**

Qwen2.5-Omni-7B vanilla averages 70.5. HeadRouter at 103% implies about 72.6. Beating HeadRouter by 3–5 points means scoring 75.6–77.6: +5.1 to +7.1 over vanilla. That is implausible from span selection alone.

Most AudioMarathon tasks are not query-localized:

- ASR needs the complete sequence;
- genre, scene, gender, age, emotion, and authenticity are global;
- only parts of SCR/SER/SED admit localized evidence.

AudioMarathon does not expose benchmark-wide gold temporal evidence spans; DESED’s source timestamps do not repair the other tasks. KG4 is therefore largely non-executable.

The 90–300-second inputs encode only about 2,250–7,500 audio tokens. “Long-form audio” is defensible; presenting it as the same 64K–128K position-dilution regime is not.

**Strongest fix:** restrict the gate to a public timestamped, query-localized subset and proceed only if oracle spans beat HeadRouter by ≥5 points and the cascade by ≥3 with LB95>0.

6. **Verdict: SHIP-RISK.**

For paired binary accuracy, let `q` be the fraction of examples on which method and baseline disagree. With one-sided 95% confidence and 80% power:

| True delta | n if q=.15 | n if q=.20 | n if q=.30 |
|---|---:|---:|---:|
| +3 points | 1,025 | 1,368 | 2,055 |
| +4 points | 573 | 767 | 1,153 |
| +5 points | 365 | 489 | 736 |

Two-sided 95% intervals increase these by about 27%.

At n=150 and q=.20:

- a +3-point estimate has LB95≈−3.0;
- a +5-point estimate has LB95≈−1.0;
- 80%-power minimum detectable effect is about 9.1 points.

If 150 is split into three 50-item cells, the MDE is approximately 15.7 points. Repeated lengths, evidence positions, permutations, and random seeds do not increase n; cluster by the underlying question.

KG1’s current LB thresholds silently require observed gaps around 14 points and 11 points even when all 150 are pooled; with n=50 per cell, approximately 18 and 15 points. Also use simultaneous paired bootstrap/maxT bounds when comparing several baselines.

Use one primary aggregate and at most three pre-registered heterogeneity strata; do not require significance in every bucket.

**Strongest fix:** retain 150 only as screening, then confirm on ≥500 examples for a 5-point target or ≥1,400 for a 3-point target.

7. **Verdict: SURVIVES-IF for funding C1’s gate; KILL C5 until it has a gate.**

Fund the redesigned KG1 first, on Qwen3-VL-8B. It is the cheapest test of whether any non-boundary, non-retrieval-saturated opportunity exists. Do not fund full C1 implementation until that passes.

C5 has no KG5 and may be conceptually invalid: if the query arrives after the stream, a query-conditioned write policy leaks future information. If the query is known from the start, the task is conditional streaming, not general memory writing. Require an oracle matched-memory write/read study before training.

The missing structural class is a trained query-conditioned **reader-calibration adapter**, not another selector: train a low-rank per-head logit/routing module on paired short-evidence and 128K-distractor contexts to distill short-context answer distributions while retaining all tokens at inference. That attacks reader dilution directly and cannot lead with an efficiency claim.

**Strongest fix:** add this as C6, evaluated on a held-out constituent dataset with LB95≥3 over full context and the complete retrieval panel.

8. **Verdict: SHIP-RISK; the proposed panel is not yet acceptable.**

A citation-only agentic map-reduce baseline will be rejected. The panel also overweights efficiency baselines while omitting stronger accuracy-oriented and category-specific competitors.

Missing:

- oracle evidence/page-only and oracle-original-position controls;
- executed R&R/reading-agent or hierarchical map-reduce;
- LongLLMLingua and relevant 2026 methods such as STRING, DySCO, ReFreeKV/RetMask;
- ICL analogues: SigLIP/DINOv2/CLIP kNN and class prototypes;
- VRAG image→entity→hybrid retrieval without hidden metadata;
- DocVQA OCR-text hybrid retrieval plus ColPali;
- tuned top-k/budget and passage-order sweeps;
- question-first/question-last and evidence-reordering controls;
- exact native-context configuration and a native-128K ≤9B model;
- retrieval recall and answer accuracy conditional on recall.

All compressed methods need both matched realized budgets and equal-compute reporting. IRCoT/agentic systems may use more calls, but accuracy comparisons still remain mandatory.

**Strongest fix:** pre-register and execute a baseline matrix covering full, oracle, truncation, multimodal retrieval, compression/recalibration, and one real agentic reader—no citation-only baseline classes.
