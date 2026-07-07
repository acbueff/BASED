# agent_logs/ — the async message bus for the three-paths program

One append-only file per orchestration step: `L0.md`, `Q0.md`, `P0d.md`, `S1.md`, `P1b.md`, `L-RUN.md`,
`Q-RUN.md`, `P-RUN.md`, `X-CONS.md`. See `research/ORCHESTRATION.md` for the DAG and the per-step prompts.

**Rules**
- Append only. Never rewrite another agent's log. Never edit the spine
  (`research/{FINDINGS,OPEN_QUESTIONS,DECISIONS,JOURNAL}.md`) — propose deltas in your footer instead.
- Every session ends by appending the **HANDOFF FOOTER** (schema in ORCHESTRATION §3). The next/continuation
  agent's first action is to read the relevant upstream footer(s).
- Spine ids are assigned only by **X-CONS** (or the human) from the counter in ORCHESTRATION §2. Agents write
  `F?/O?/DEC?` placeholders.
- If you hit your token budget mid-step: append a footer with `STATUS: PARTIAL` and a precise `HANDOFF`, then
  STOP. A continuation agent resumes from it.

**Footer template**
```
── HANDOFF FOOTER ─────────────────────────────
STEP:            STATUS: DONE|PARTIAL|KILLED
RAN:
RESULT:
FROZEN-META:     (path; FROZEN|DRAFT; bars touched)
ARTIFACTS:
CPU-TESTS:       GPU-RUN-CMD:
SPINE-DELTAS-PROPOSED:
  - F?:
  - O?:
  - DEC?:
BLOCKERS:
HANDOFF → <next step>:
NOVELTY-WATCH:
───────────────────────────────────────────────
```
