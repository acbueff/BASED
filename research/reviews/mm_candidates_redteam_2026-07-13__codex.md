Model/family: **Codex 5.3** (OpenAI Codex family).

1. **C1 O13-repeat risk** — **Verdict: SURVIVES-IF**  
   Yes, VRAG factoid cells can absolutely be O13 again. If your dense+rereanker stack gets evidence recall@20 in the ~0.85-0.95 band, retrieve-then-read will sit near oracle and your selector has no room.  
   The only plausible survivors are cells where both hold: (a) reader can use evidence (e.g., oracle-evidence accuracy still high), and (b) retrieval does **not** saturate (oracle - retrieval still material).  
   **Strongest fix:** add a pre-gate per cell: require `oracle@128K >= 0.55` and `LB95(oracle - panel) >= +5 pts`; otherwise the cell is excluded before method testing.

2. **C1 truncation-artifact risk** — **Verdict: SURVIVES-IF**  
   Right now reviewers can say you just removed padding/noise. Especially with ICL where random 8K can beat 128K full-context, your win is vulnerable to “cheap truncation.”  
   **Strongest fix:** make the primary endpoint a **late-evidence split** (gold evidence forced into 96K-128K), with matched-token baselines (random contiguous + random stratified). If you still win by `>= +5 pts`, truncation critique weakens hard.

3. **C2 remap/logit-bias as incremental port** — **Verdict: KILL**  
   At 8B scale, +3-ish from STRING-class methods is near the noise floor for small n; your KG2 (“+3 on >=1 category”) is p-hack-prone and underpowered. PAS/SoFA adjacency makes novelty attack easy.  
   **Strongest fix:** demote C2 to an add-on ablation under C1; only keep if pooled 128K gain is `>= +2.5 pts` with `LB95 > 0` on a confirmatory n (not the pinned-150).

4. **C3 per-instance TTT feasibility/proxy validity** — **Verdict: SHIP-RISK**  
   On 7B @128K, per-instance gradient TTT is likely minutes/query on one 96GB GPU (5 steps can be ~12-18x inference-equivalent compute), with memory pressure from backprop activations.  
   KG3 oracle steering is directionally useful but confounded: it uses privileged gold positions, while real TTT learns from noisy self-supervision.  
   **Strongest fix:** add a hard feasibility gate **before** accuracy: `latency <= 3x full-context` and `fits 96GB` with max 2 updates on selected `<=16K` tokens; if not, kill C3 immediately.

5. **C4 audio headroom vs HeadRouter/cascade** — **Verdict: KILL**  
   If HeadRouter is already ~101.8-103% of vanilla, residual headroom on AudioMarathon at 7B is likely small (often ~0-2 abs). Your +3-5 expectation is likely unrealistic there.  
   Also, 90-300s “long-context” branding invites reviewer rejection as minutes-scale, not hour-scale.  
   **Strongest fix:** change the bar: require beating a strong Whisper-style cascade by `>= +3 abs` on a predeclared `>180s` tail-evidence subset, not just beating vanilla Omni.

6. **Cross-cutting power / LB95 with +3 to +5 effects** — **Verdict: KILL (current n)**  
   For paired binary-style accuracy deltas, rough n needed for `LB95 > 0`:  
   - `+3 pts`: ~850-1100  
   - `+4 pts`: ~480-650  
   - `+5 pts`: ~300-420  
   Pinned-150 is triage-only; it reliably supports only large effects (~7-8 pts). Bucketization (category x length) makes it worse.  
   **Strongest fix:** two-stage protocol: keep 150 only for kill-screening, then confirm on `>=800` total with one locked primary endpoint.

7. **What to fund first + missing method class** — **Verdict: SURVIVES-IF (C1 only)**  
   Fund C1 first because it is inference-only, cheapest, and directly targets the stated wall (position dilution at 64K-128K). C2/C3/C4 are either tiny-effect-risk or deployment-risk-heavy.  
   Missing class: you still underweight the **production wall** (answer generation from evidence). Selection alone may not fix it.  
   **Strongest fix:** add a new candidate class now: evidence-grounded constrained decoding (pointer/copy/verifier-style decoding over selected evidence) as a direct production-wall attack.

8. **Panel adequacy as “standard baselines”** — **Verdict: SHIP-RISK**  
   Your panel is broad, but a hostile reviewer can still claim baseline gaming unless selection/tuning protocol is fixed. “Agentic map-reduce cited as baseline-class” is not enough unless actually run and tuned.  
   **Strongest fix:** pre-register a single **best-of-standard** baseline chosen on dev from the full panel under equal token/latency budget, and require your method to beat that one on test with LB95>0.
