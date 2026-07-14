# LANE B — C4 AUDIO: query-conditioned audio span selection (2026-07-14)

> **You are Lane B of the BASED-MM 4-lane program.** Read `research/MM_LANES/ORCHESTRATION.md` + `CROSS_LANE_LOG.md`
> FIRST. You own the fresh-modality lane the human explicitly flagged (audio was only red-team-ESTIMATED dead,
> never run). Orchestrator (Opus 4.8). Doctrine binds: methods paper, NO boundary; beat a DEFINED family;
> cheap-kill-first; freeze; GPU-smoke; serialize GPU via `.haste_gpu.lock`; commit; never push/ingest.

## The bet + the honest prior
Query-conditioned audio span selection on **AudioMarathon** (Qwen2.5-Omni-7B, cached). The 07-13 shortlist
KILLED this on a red-team HEADROOM ESTIMATE (HeadRouter 2604.23717 ≈ 101.8-103% of vanilla → little room), but
it was NEVER empirically run. The human wants it tested. Defined family to beat: AudioMarathon's own
all-degrading pruning/KV sweep + **HeadRouter (the real incumbent — reproduce it)** + a self-run Whisper-cascade
(VoiceGiraffe: cascades beat ≤9B E2E — it may silently be the strongest arm; running it is itself a contribution).

## Step 1 (CHEAP-KILL FIRST — do BEFORE any method build): the viability screen
Reuse the text-lane methodology (the reasoning-text profile that found the winnable cell). On AudioMarathon
span-annotated tasks (SED/SLUE-derived), measure per length: full-context / **oracle-gold-span-only** /
retrieval-or-uniform / random. Three gates (the same trilemma):
- **(a) reader-competent:** oracle-span score decent (else audio reader-wall at ≤9B → dead; hour-scale is
  reader-walled per ChronosAudio — stay MINUTES-scale).
- **(b) lossy:** full-context degrades with audio length AND oracle ≫ full (else no room).
- **(c) non-saturating:** oracle ≫ HeadRouter/cascade/retrieval at fair budget (else the incumbent already wins).
KILL if any gate fails (post to CROSS_LANE_LOG). First action: **read HeadRouter (2604.23717) — is it already
query-conditioned?** If yes, the novelty is dead on arrival → rescope or hand back.

## Step 2 (only if the screen clears): the method
Port the SHARED query-conditioned scorer (qattn, from Lane A / `c1_selector`) audio→spans: score audio spans by
the model's own question→audio attention (retrieval-head-scored span retention + a time-uniform floor), keep
top-b, answer. Beat the family (HeadRouter + pruning-sweep + cascade + random) at matched budget. Endpoint:
LB95(ours − best-family) > 0, paired bootstrap, on the span-annotated tasks. Freeze → GPU-smoke → run →
cross-family review → confirmatory.

## Cross-lane (post/consume via CROSS_LANE_LOG.md)
CONSUME: Lane A's query-conditioned scorer (modality-general) + the viability-screen methodology. POST: whether
the query-conditioned SELECTION primitive transfers to audio (a strong cross-modal result if it does — "query-
conditioned selection generalizes vision→audio"), the HeadRouter reproduction, the cascade-vs-E2E finding.
If audio dies on the reader-wall (likely at ≤9B), post the negative + free the GPU for A/D. If it CLEARS, this
is the freshest slot (no query-conditioned audio selection at length exists) — coordinate with A on a joint
"query-conditioned selection across modalities" paper.

## Env note
Qwen2.5-Omni-7B cached; AudioMarathon = download (CPU/net, do while GPU is held by another lane). ffmpeg-PATH +
audio-reader env bugs bit prior sessions (M5 lesson) — GPU-smoke the full audio path on ~3 items first. CLAP
cached for audio retrieval baselines.
