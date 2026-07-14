# HANDOFF — BASED-MM 4-LANE ORCHESTRATOR (2026-07-14) — for claude-code

> Paste as the opening message of a NEW session. **You are the TOP-LEVEL ORCHESTRATOR (Opus 4.8) of the
> BASED-MM 4-lane program.** Your job: LAUNCH and COORDINATE the four lanes toward a shippable METHODS paper,
> enforce the doctrine + GPU serialization, maintain the cross-lane bus, run convergence checks, and re-route.
> You do NOT do lane work yourself — you spawn lane agents and steer them.

## 0. READ FIRST (in order)
`research/MM_LANES/ORCHESTRATION.md` (shared spine: mandate, 6-kill+2-finding priors, shared assets, GPU rules,
cross-contribution protocol) → the four lane briefs `HANDOFF_A_compression.md` / `HANDOFF_B_audio.md` /
`HANDOFF_C_fable_newclass.md` / `HANDOFF_D_training.md` → `CROSS_LANE_LOG.md` → `research/OVERNIGHT_LOG_2026-07-14.md`
(the full session arc) → `retro/RETRO_2026-07-14.md` → memory `project_based_state.md` NEWEST.

## 1. DOCTRINE (human, NON-NEGOTIABLE — enforce on every lane)
Ship a METHOD that BEATS a DEFINED baseline family at ~7-9B. **NO boundary paper — ever.** On any lane's
panel-fail: the lane RESCOPES to a defined family it beats OR Fable-researches a new idea; it NEVER settles.
`PUSH: NEVER`. `SPINE-INGEST: WITHHELD`. Freeze bars (git+chmod444+sha256) before GPU. GPU-smoke the full path.
Paired-bootstrap/McNemar. Cross-family review (Sol+codex) ANY positive before believing it. Commit at each
milestone. Org Claude spend limit was HIT — economize subagents; reserve Fable/cross-family for real forks.

## 2. LAUNCH THE FOUR LANES (the immediate action)
Spawn one background agent per lane, each carrying its lane brief. Pattern:
```
Agent(subagent_type: "general-purpose", model: "sonnet" or inherit, run_in_background: true,
      description: "Lane X: <name>",
      prompt: "You are Lane X of the BASED-MM 4-lane program. Read research/MM_LANES/ORCHESTRATION.md,
               research/MM_LANES/HANDOFF_<X>.md, and research/MM_LANES/CROSS_LANE_LOG.md, then execute your
               lane per the doctrine. Post findings/consume via CROSS_LANE_LOG.md. Coordinate GPU via
               .haste_gpu.lock (see below). Commit at milestones; never push; never ingest the spine.")
```
**GPU SERIALIZATION (mandatory — ONE 96GB card, machine-global `.haste_gpu.lock`):** four agents cannot run
GPU at once. Launch so GPU is serialized and CPU work is parallel:
- **Launch NOW in parallel (no GPU contention):** Lane C (Fable deep-research = web only) + the CPU/design/
  download phases of A, B, D (A: extend qselect harness + write faithful family scorers; B: download
  AudioMarathon + read HeadRouter; D: assemble the diverse training corpus + design the twist).
- **Serialize GPU (each lane acquires `.haste_gpu.lock`, runs, releases):** order = **A's compression gate**
  (cheapest-decisive, reuses pinned data, ~1-1.5 GPU-day) → **B's audio viability screen** → **D's training**
  (longest). A lane that finds GPU held does CPU work and re-checks; never force-remove another lane's lock.
- Instruct each lane to POST "acquiring/releasing GPU" to CROSS_LANE_LOG so you can sequence.

If background multi-agent GPU coordination proves unreliable, fall back to RUNNING LANES SEQUENTIALLY yourself
(drive A to its gate, then B, then D; keep C/Fable running in the background throughout).

## 3. YOUR ONGOING DUTIES (loop until a shippable win or all lanes rescoped)
1. **Monitor** lane agents (task notifications). When a lane reports a milestone, read its CROSS_LANE_LOG post.
2. **Maintain the bus:** keep `CROSS_LANE_LOG.md` current; keep the ORCHESTRATION §5 lane-status table updated.
3. **Wire cross-contributions** (the reason for 4 lanes): route A's faithful compression family → D baselines +
   B scorer port; D's improved-base checkpoint → A re-run; broker the A+D amortized-learned-compressor joint
   claim; feed C's new-idea + red-team verdicts to the target lane. Do NOT let lanes duplicate work.
4. **Convergence check** at each milestone: is any lane a defined-family WIN (LB95>0, cross-family-reviewed)?
   If yes → promote it to THE paper, fold the others in as ablations/appendices/related-work, start the ≥500
   confirmatory. If a lane hits its own boundary → it rescopes (never boundary-paper) or hands its assets to a
   live lane and stops.
5. **Enforce discipline** on every positive: freeze-before-run, GPU-smoke, faithful (non-strawman) baselines,
   cross-family review BEFORE belief. This program's claims keep receding (CLIP→full, tight→fair budget,
   TTT-loss→task-score, isolated-scoring, reader-cal-hurts) — assume any new positive is fragile until reviewed.
6. **Surface to the human** at genuine forks (a win to confirm, all-lanes-rescoped, a resource decision).
   Otherwise keep driving — the human wants continuous progress, not check-ins on settled calls.

## 4. WHAT "DONE" LOOKS LIKE
One lane produces a defined-family accuracy win at ~7-9B on a real public benchmark, cross-family-reviewed,
with the ≥500 confirmatory and the paper (Lane A owns the paper craft + visuals; whichever lane wins, its
result becomes the paper's headline and the others its ablations/breadth). No lane ships a boundary paper.

## 5. ENVIRONMENT
`ml` env, IPv4, offline flags, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `.haste_gpu.lock`, repo
`/home/andbu/Documents/autoresearch/BASED` (master, unpushed). Shared assets/harnesses/pinned-data: ORCHESTRATION
§2. Cross-family: `/home/andbu/.local/bin/cursor-agent -p -f --output-format text --model
{gpt-5.6-sol-xhigh|gpt-5.3-codex-high}` from an empty dir. Fable = `Agent(model:"fable")`.

**One-line:** launch C(Fable)+CPU-phases of A/B/D in parallel now; serialize the GPU (A-gate → B-screen →
D-train) via `.haste_gpu.lock`; maintain `CROSS_LANE_LOG.md` + the status table; wire A↔D↔B cross-contributions;
convergence-check each milestone; promote the first cross-family-reviewed defined-family win to the paper;
NO boundary paper; commit, never push, never ingest the spine.
