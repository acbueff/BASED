# BASED — operating rules for agents (review-loop mechanics, inherited from HASTE)

*Read this first. Every agent working in this repo — Claude Code (engineer/researcher), Cursor/GPT-5.5
(reviewer), and any other — obeys these rules so the file-based review loop stays coherent.*

> **Inheritance note (2026-07-10).** This file was seeded verbatim from HASTE (BASED was founded from
> the HASTE-v2 tree). The review-loop MECHANICS below (REQ/REV/REBUT files, personas, naming, the
> manual trigger) apply unchanged with BASED paths. But HASTE-specific STATE mentioned below (AAAI
> venue, W1–W8, id ranges like F1…F20/DEC1…DEC11) describes HASTE, not BASED. Authoritative BASED
> docs: `MISSION.md` (charter + hard rule + 2026-07-10 multimodal scope), `research/ORCHESTRATION.md
> §0` (global agent rules), `research/ORCHESTRATION_MM.md` (live board + spine-id counters),
> `research/ACTION_QUEUE_MM.md` (dispatch index).

---

## Quick start (kicking off the loop in a fresh session)

A blank Claude Code session is oriented by one line — it reads this file, which points at everything else.

**Cold start (always works):**
> Read BASED/AGENTS.md — it's the operating rules for the file-based review loop. We're in the BASED
> project (`research/` is the spine). Then help me **author a review request** / **ingest completed reviews**.

**To commission a review** — name the decision, the persona, the in-scope artifacts, and a tight out-of-scope:
> Read BASED/AGENTS.md first. Commission a review.
> Decision it must inform: `<one sentence>`.
> Reviewer: `methods` (GPT-5.5) | `code` | `framing`.
> Artifacts in scope: `<script/result JSON / paper section / git diff>`.
> Commit: `<git rev-parse --short HEAD>`. Out of scope: `<DEC#s>`.
> Draft the `REQ_` file from `research/meta_prompts/TEMPLATE_review_request.md`, show it to me, and give
> me the exact `review_handoff.sh` command — **don't run it** (I trigger it).

**To ingest reviews that came back:**
> Read BASED/AGENTS.md. Find unprocessed reviews
> (`grep -rl "^status: unprocessed" research/reviews/REV_*.md`), summarize each, and fold the findings
> into FINDINGS/OPEN_QUESTIONS/DECISIONS (and `research/REVIEWER_FEEDBACK.md` for paper-text items).
> Propose edits for my approval before writing, then flip each review to `status: processed`.

Tips: always name the persona; use `scripts/review_handoff.sh <req> --roles <r> --dry-run` first when
unsure (prints the composed prompt + command, runs nothing); the `methods`/`code` lanes need Cursor
**Max Mode** on (they use `gpt-5.5-high`) — if it errors, the script falls back to a paste-ready prompt
in `research/reviews/_pending/`.

---

## Source of truth: the `research/` spine

The current state of the project lives in four version-controlled files. **Read them before acting; do
not contradict a `[CONFIRMED]` finding or reopen a settled `DECISION` without new evidence.**

| File | Holds |
|------|-------|
| [research/FINDINGS.md](research/FINDINGS.md) | What we currently believe is empirically true (F1…F20, confidence-tagged). |
| [research/OPEN_QUESTIONS.md](research/OPEN_QUESTIONS.md) | Live hypotheses / unresolved directions (O1…O9), P0/P1/P2. |
| [research/DECISIONS.md](research/DECISIONS.md) | Strategic & architectural choices already made, with rationale (DEC1…DEC11). |
| [research/JOURNAL.md](research/JOURNAL.md) | Chronological activity log; newest at the tail. |

Venue: **AAAI 2027** (DEC1). The 2026-06-11 AAAI pass produced weaknesses **W1–W8**; the reject-blockers
are **W1** (supervision conflation), **W2** (no learned-compression baseline), **W4** (query-aware
SnapKV control). The review loop is built to attack exactly these.

---

## The review loop (file-based, Claude Code ↔ Cursor/GPT-5.5)

The repo is the channel. Neither agent shares the other's chat; review requests and reviewer outputs are
committed files, so every exchange leaves an audit trail and feeds back as durable context.

### The loop has a MANUAL trigger — and that is deliberate

**A human runs `scripts/review_handoff.sh`. There is no auto-closing loop, by design.** Automated review
amplifies whatever bias is baked into a persona prompt and removes the checkpoint where the researcher
catches drift before it propagates into the spine. The manual trigger *is* the safety mechanism. Do not
add automation that dispatches reviews or ingests their output without a human in the loop.

### Directory layout

```
research/
  meta_prompts/   REQ_<key>.md            review requests (the researcher/engineer writes these)
                  TEMPLATE_review_request.md
                  TEMPLATE_rebuttal.md    template for an engineer rebuttal (see "rebuttal round-trip")
  reviews/        REV_<key>__<role>.md    reviewer outputs (round 1; round N>=2 -> REV_<key>__<role>__rN.md)
                  REBUT_<key>__<role>.md  engineer rebuttals (round N>=2 -> REBUT_<key>__<role>__rN.md)
                  personas/{methods,code,framing}.md   fixed persona system prompts
                  OUTPUT_CONTRACT.md      the section contract every reviewer obeys
                  _pending/               composed prompts parked for manual paste (CLI-missing fallback)
  REVIEWER_FEEDBACK.md                    paper-level items, keyed to manuscript sections (paper/ is gitignored)
scripts/
  review_handoff.sh                       REQ_ -> review; REBUT_ -> re-review. Composes prompt -> CLI
                                          (or fallback) -> writes REV_ file.
```

### Naming & the join key

```
key  =  <YYYY-MM-DD>_<NN>_<slug>          e.g.  2026-06-21_01_o1-supervision-ablation
request  =  research/meta_prompts/REQ_<key>.md
outputs  =  research/reviews/REV_<key>__<role>.md     role ∈ {methods, code, framing}
```

- One request → N outputs, all sharing `<key>`; `__<role>` disambiguates. `grep -rl <key> research/` finds
  the whole conversation (REQ + every REV + every REBUT).
- The slug names the **question/decision**, not the artifact. Artifact pointers (commit hash, exp id,
  manuscript section) live in the request front-matter — `grep -rl "commit: <hash>" research/meta_prompts/`.
- Commit hashes are the repo's **7-char** short form.
- Sequence `NN` is zero-padded and per-day; the date+NN sorts lexically by recency.
- **Rounds:** round 1 is the bare `REV_<key>__<role>.md`. A round-`N` rebuttal/re-review carries an
  `__rN` suffix (`REBUT_…__r2.md` → `REV_…__r3.md`); the round-1 rebuttal is the bare `REBUT_<key>__<role>.md`
  and produces `REV_<key>__<role>__r2.md`. A `round:` front-matter field is the source of truth; the
  suffix mirrors it for greppability.

### Processed vs unprocessed (how a fresh session finds new work)

Every `REV_` file carries `status: unprocessed` in front-matter when written. To find new reviews:

```
grep -rl "^status: unprocessed" research/reviews/REV_*.md
```

After ingesting a review into the spine, flip it to `status: processed` and add
`processed_in: <JOURNAL date>` / `processed_commit: <hash>`. The state machine is just
`unprocessed → processed`; an unprocessed review *is* the work item. (We use an explicit field rather
than "newer than the latest JOURNAL entry" because reviews can arrive out of order and the field is
self-documenting in the committed trail.)

### Reviewer personas (heterogeneous models break the echo chamber)

| Role | Default model (CLI) | Owns | Scope (one line) |
|------|--------------------|------|------------------|
| **methods** | GPT-5.5 (`cursor-agent`, id `gpt-5.5-high`) | W1, W2, W4, W6, W8 | Experimental design, baseline fairness, supervision-vs-architecture confounds, statistical validity. The independent reject-blocker voice — **never** Claude reviewing Claude's own methods. |
| **code** | selectable; default GPT-5.5 | W3, F18/F19-class, DEC9 | Does the code do what the paper claims; known-artifact regressions (masking/F18, split leak/F17, trial drift, PEFT, dropout, provenance). Default GPT-5.5 avoids self-review; `--model code=claude` for fast iteration. |
| **framing** | Claude (`claude -p`) | W5, W7 | AAAI narrative, contribution framing (DEC3), conservative claims (DEC5), related-work cite-and-distinguish (DEC7). Lowest stakes. |

Persona prompts are fixed in `research/reviews/personas/`. **Methods is always GPT-5.5** — the
reject-blocker axis must not be Claude grading its own work.

### Reviewer output contract

Every reviewer, regardless of model, obeys [research/reviews/OUTPUT_CONTRACT.md](research/reviews/OUTPUT_CONTRACT.md):
front-matter (script-generated) → **§1 Scope ack** → **§2 Decision-informed answer** → **§3 Verdict**
(`ship`/`revise`/`block`) → **§4 Findings** (severity-tagged `[BLOCKER]/[MAJOR]/[MINOR]/[NIT]`, each
claim · evidence/location · concrete fix) → **§5 What's good — keep it** (mandatory) → **§6 Out-of-scope
notes** (optional, flagged). Severity tags are fixed so ingestion can triage by grep.

### Running a review

```
scripts/review_handoff.sh research/meta_prompts/REQ_<key>.md --roles methods,code [--model code=claude] [--dry-run]
```

The script composes `persona + contract + request + inlined required_reading` and dispatches per role,
writing `REV_<key>__<role>.md` with canonical front-matter (`status: unprocessed`).

**Concurrent dispatch (default, 2026-06-29).** A multi-role review fires the lanes **concurrently** (they
are independent CLI/API calls writing disjoint `REV_` files — no shared mutable state, no GPU), ~3× the
wall-clock of the old sequential loop; each lane's console output is buffered and printed in stable role
order. Lanes still **degrade independently** (a CLI failure on one writes its stub and never aborts the
others). Pass `--sequential` to dispatch one lane at a time. Rebuttal mode (single role) and `--dry-run`
are always sequential. This does **not** change the manual trigger — a human still runs the script.

> **CLI flags + model ids VERIFIED 2026-06-21** (claude 2.1.114, cursor-agent 2026.06.19; GPT-5.5 =
> `gpt-5.5-high`). The first live `methods` review dispatched successfully on 2026-06-21. The methods/code
> lanes need Cursor **Max Mode** on; if `cursor-agent`'s session expires the script detects "not logged in"
> and **falls back** to a composed prompt in `research/reviews/_pending/` + a ready-to-fill REV stub, so the
> manual paste loop still works with a full audit trail. Always sanity-check with `--dry-run` first.

### The rebuttal round-trip (engineer answers a review; the same reviewer re-reviews)

A review verdict is not the end of the exchange. When a `REV_` comes back `revise`/`block`, the **engineer
(Claude Code)** may answer it with a rebuttal, and the **same reviewer** (persona + model fixed) re-reviews:

```
REQ_<key>.md ──► REV_<key>__<role>.md ──► REBUT_<key>__<role>.md ──► REV_<key>__<role>__r2.md ──► …
   (engineer)        (reviewer, r1)          (engineer)                 (reviewer, r2)
```

- **The engineer authors `REBUT_<key>__<role>.md`** from `meta_prompts/TEMPLATE_rebuttal.md`: respond to
  the verdict, then tag every prior finding `[ACCEPT]` / `[ACCEPT-WITH-MOD]` / `[CONTEST]` with evidence,
  and state what to re-check. A rebuttal is an engineer artifact — it is **not** ingested into the spine;
  the *agreed* design lands in the spine later via the normal human-checkpointed ingestion path.
- **Dispatch the re-review** (still a manual human trigger — same rule, same script):
  ```
  scripts/review_handoff.sh research/reviews/REBUT_<key>__<role>.md [--dry-run]
  ```
  The script reads the rebuttal's `role`/`round`, finds the originating `REQ_` and the prior `REV_`,
  composes `persona + contract + original request + prior review + rebuttal + required_reading`, and
  dispatches to the same model — writing `REV_<key>__<role>__r<round+1>.md` (`status: unprocessed`).
  The reviewer must mark each prior finding RESOLVES / PARTIALLY-RESOLVES / DOES-NOT-RESOLVE and update
  its verdict. `--roles` is rejected in this mode (the role is fixed by the prior round).
- **REBUT status machine:** `pending_rereview → dispatched`. Find rebuttals awaiting dispatch with
  `grep -rl "^status: pending_rereview" research/reviews/REBUT_*.md`; flip to `dispatched` after the script
  writes the `__r<N>` review. The round-`N` review is then ingested like any other (`unprocessed → processed`).
- **The trigger stays manual.** Rebuttal and re-review are dispatched by a human running the script (or by
  Claude Code running it *in-session at the researcher's request* — that still keeps a human in the loop
  each turn). Do **not** wire an unattended dispatch→rebut→re-dispatch daemon; that reintroduces exactly
  the echo-chamber/drift risk the manual trigger exists to prevent.

---

## Ingestion: closing the loop into the spine (do NOT argue in chat)

When a session consumes reviews, feedback becomes durable edits, not chat replies:

1. **Find new work:** `grep -rl "^status: unprocessed" research/reviews/REV_*.md`.
2. **Triage** each finding by verdict + severity: accept / reject-with-reason / defer.
3. **Route into durable files:**
   - empirical corrections → `research/FINDINGS.md`
   - new/changed direction (rationale cites `per REV_<key>`) → `research/DECISIONS.md`
   - new hypotheses / actions → `research/OPEN_QUESTIONS.md`
   - paper-level / per-section items → `research/REVIEWER_FEEDBACK.md` (keyed to the manuscript section;
     under `research/` because `paper/` is gitignored — keeps the feedback trail committed)
4. **Log it:** append a `JOURNAL.md` entry summarising what was ingested and decided.
5. **Mark processed:** flip the review's `status: processed`; add `processed_in:` / `processed_commit:`.

A rejected finding is still recorded (with the reason) — the audit trail captures *why* we didn't act,
so the same point isn't relitigated next pass.

---

## Don't-relitigate list (settled DECISIONS)

Reviewers and ingesting sessions must not reopen these without new evidence (full text in
[research/DECISIONS.md](research/DECISIONS.md)): DEC1 (venue AAAI 2027), DEC2 (RULER headline, not
single-NIAH), DEC3 (core = exact retention, not soft-token novelty), DEC4 (split baselines by metric),
DEC5 (present by task family, no cross-family averaging), DEC9 (eval/training hygiene). A request's
*Out of scope* block names the ones off-limits for that review.
