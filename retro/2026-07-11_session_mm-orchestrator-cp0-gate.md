# Retro — BASED-MM orchestrator session (2026-07-11): the CP-0 perception gate

Role: **orchestrator + primary engineer**, BASED-MM (D1 COUNTLEDGER), continuing
`HANDOFF_PROMPT_2026-07-10_MM_ORCHESTRATOR_v3.md`. Model: Opus 4.8 (1M). Frame: `retro/RETRO_FRAME.md`. This
session took the repin → SFT plan → and built/ran/ruled the **CP-0 zero-train perception gate**, then took the
human's staged-SFT funding decision. It also stood up the GPT-5.6 cross-family review lane the user asked about.

## 1. What I accomplished this session

- **Repin 821→505 (ratified, verified).** Deterministic, hash-checked with the same module functions the
  verdict tree verifies with; MUST-FIX A/B/E discharged. Resolved the retro's open bias worry: median gold_n 5
  (kept) vs 4 (dropped) — no difficulty skew; the 0.539 wasn't an optimistic-denominator artifact.
- **Stood up + validated the cross-family model strategy the user asked about.** Verified live via
  `cursor-agent --list-models`: **GPT-5.6-Sol-xhigh → concept slot** (retires 5.5); **keep 5.3-codex → code**
  (no 5.5/6 codex exists); **Terra not reachable**. Not theory — both slots earned real catches (below).
- **Ran the full CP-0 arc to a decisive, trustworthy verdict:** authored the gate → **Sol BLOCKED it** →
  redesigned (paired wrong-input null, after proving gold-timestamp grounding is infeasible in this protocol) →
  **Fable adjudicated (BLESS-WITH-CHANGES, reversed my kill-polarity error)** → engineer built → **codex code
  review (3 latent bugs fixed)** → froze (chmod-444 + sha) → GPU-smoked → **ran ~12 GPU-h** (survived a session
  boundary via nohup+checkpoint) → scored → **Fable gate-#4 ruling.**
- **The scientific result (the real deliverable):** the 7B base **genuinely perceives** the events (emission
  pump REFUTED: LIFT +0.67 over a valid null) **but can't produce them in a single precise decode** (frontier
  tops ~(0.42R, 0.91P); q-level is the wall). Honest **P(DEC1 win) ≈ 0.02.**
- **Governance + handoff:** human funded the STAGED SFT; **CP-A kill pre-registered** (recall≥0.51@P≥0.90 ∧
  Q≥0.25 ∧ LIFT held), **wrong-input rider ratified**, **v4 handoff** written + made self-contained (stripped a
  HASTE-term leak "S8/A8"; pre-declared the 12f primary arm). 14 commits, nothing pushed, frozen bars intact.

## 2. What I learned this session

- **The multi-family review guard is real, and it cuts every direction — including at me.** Sol caught the CP-0
  BLOCKER that Fable *and* I both endorsed. Codex caught 3 scorer bugs the CPU selftests missed. Fable caught
  **my** over-optimism (I read "union 0.71 ≈ bar 0.70" as encouraging; Fable showed it was spray-inflated —
  1.85× over-emission — and dropped P from ~0.08 to ~0.02). No single reviewer, and no single family, would have
  produced the final instrument. This is the strongest empirical case for the methodology I've seen in-program.
- **A metric's blind spot propagates into every instrument built on it.** EC-Bench count scoring is label-only
  (no timestamp match), so *both* bar (i) and CP-0-v1 were blind-passable by emission — discovered twice. My
  "fix" (timestamp-cluster dedup) didn't fix it (Sol: it's a timestamp-diversity pump); the real fix (gold-
  timestamp grounding) turned out infeasible in the within-span protocol, so a **paired wrong-input null** had
  to carry the load. The metric decides what is even *measurable*; you don't out-engineer it, you control for it.
- **Verify-don't-assume applies to my own interpretation, not just others' claims.** I anchored on a single
  number (union 0.71) without decomposing it (1.85× over-emission). The frozen-bar/oracle machinery is built to
  catch this in others' results; I needed Fable to catch it in *my reading*.
- **Decouple the expensive irreversible step from the cheap reversible one.** The GPU run persists raw records;
  the scorer is re-runnable (`--score`). So a scorer bug is a CPU re-score, not a GPU re-run — which is why
  codex's latent bugs (none happy-path-fatal) were fix-before-freeze, not run-blocking.
- **Operational:** the GPU memory ratchet was **cyclic** (peak ~92 → cleanup → ~52), not the monotonic march-to-
  OOM of the 2026-07-10 probe — my 92 GB alarm was too tight and false-fired on a normal sampling peak.
  Watchers do **not** survive a session boundary; the nohup'd run + per-question checkpoint do. Robust pattern:
  nohup + checkpoint + re-arm-on-resume, and gate memory alarms near the true ceiling (96 GB), not the peak.

## 3. What I'm least confident about right now

- **Whether the CP-A kill thresholds are calibrated or just plausible.** recall≥0.51@P≥0.90 ∧ Q≥0.25 is Fable's
  "close ≥⅓ of the gap at the first checkpoint" heuristic — not grounded against real SFT learning curves. A
  viable-but-slow-starting LoRA could false-kill at a single early checkpoint. Fable's logic ("can't close ⅓ →
  won't close the rest") is reasonable but untested; I pre-registered them (MF-4 discipline forbids tuning
  post-hoc), so if they're wrong we eat a false-kill rather than move the goalpost.
- **Whether the wrong-input rider actually closes the gameability hole at certification.** It catches a wrong-
  *video* null spraying, but the deeper failure — the SFT learning to spray on the *correct* video in a way a
  different-video null can't police — is only partially covered. The rider mitigates; the label-only metric is
  still the substrate.
- **Whether a MECHANISM_ONLY result (the modal ~0.10 positive) is worth anything under BASED's hard rule.** It
  is explicitly *not* a DEC1 win. I recommended the staged path partly on "it completes the story" — but a more
  thorough dead-end is still a dead-end.
- **Whether I should have pushed the M8 pivot harder at P≈0.02** instead of presenting GO-STAGED as the lead.

## 4. The biggest thing we might be missing

- **The methodology may be keeping D1 alive past the point where a clean kill is the honest answer.** Every gate
  has landed "not quite a kill": P 0.12 (gate 1) → 0.06–0.10 (gate 3) → **0.02** (gate 4). The frozen-bar/oracle/
  wrong-input apparatus is *so* good at refusing false-kills that D1 keeps surviving at ever-lower odds. "The
  base perceives but can't produce precisely, on a benchmark whose metric is emission-gameable" is a complete,
  coherent answer *right now*. The staged SFT may just buy a more expensive restatement of it. I have spent this
  entire session inside D1 and should name the sunk-cost pull on my own judgment.
- **The gameability finding may be the actual paper, not D1.** The most novel, robust, already-in-hand output is
  not a P≈0.02 SFT — it's *"label-only count-matching video benchmarks are systematically emission-gameable
  (measured on ≥2 instruments); here is the wrong-input-null hardening; and the base perceives-but-cannot-produce
  mechanism."* That's a citable methods contribution today. I filed it as a fallback option; it may be the
  strongest deliverable, and the staged SFT is a detour from writing it.
- **Data-rot is unaddressed and I kept deferring it.** The 505 is 62%-downloadable and shrinking; no bar captures
  it. Fable's missing-item #3 (tar + sha256 the ~2118 cached sections) is *still open* after two sessions. If D1
  is serious, the substrate must be archived NOW, before the next replicator's N is lower than ours.
- **Cost zoom-out — the 2026-07-10 "apparatus over work" scar, recurred at a higher altitude.** This session
  produced a beautiful, rigorous CP-0 gate — null construction, video-level bootstrap, held-out-half m-selection,
  9 fail-closed reason codes — whose headline output is that D1 is probably dead. The apparatus *was* justified
  (it delivered the pump refutation and a trustworthy P), but I should be honest that its sophistication may
  exceed what a 2%-win-prob direction warrants. The cheapest thing that would most change the picture is not
  more gate-building — it's the human choosing, with eyes open, between (a) the staged CP-A (cheap, definitive,
  completes the story) and (b) banking the gameability finding + pivoting the GPU to the untouched, kill-safe M8
  lane. I set that choice up honestly; the meta-risk is that I keep building elegant machinery for a direction
  the evidence has been quietly telling us to leave.
