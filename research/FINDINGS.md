# BASED — FINDINGS

*Canonical record of what we believe is empirically true in the BASED program. Fresh spine (HASTE's
findings are prior-art, cited as `HASTE-F##` from `../HASTE-v2/research/FINDINGS.md`, not re-derived here).*
*Confidence tags: `[CONFIRMED]` / `[HIGH]` / `[NEEDS-CONFIRM]` / `[SUPERSEDED]`.*

## Prior-art carried in from HASTE (constraints on the search — see MISSION.md §assets)
- **THE WALL — HASTE-F41/O13:** on single-hop factoid QA, dense retrieval = the gold-span oracle → no
  selector can beat retrieval there. BASED must operate where retrieval does NOT saturate the oracle.
- **THE OPENINGS — HASTE-R3:** single-pass retrieval misses the 2nd-hop answer paragraph 47–81% → multi-hop /
  aggregation / dispersed evidence / global synthesis are where oracle ≫ retrieval.
- **A live positive — HASTE-F41/F22:** the frozen decoder's attention heads carry a genuine query-dependent
  signal (100% vs ~40% gold recall).
- **Closed — HASTE-F28–F35:** query-blind salience, pooled-query MLP scorer, high-ratio soft compression, gist
  lane. Do not re-propose.

## BASED findings
*(none yet — the program opens with the kickoff research prompt)*

Next-free id: **F1**.
