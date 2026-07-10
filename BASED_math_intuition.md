# BASED — the maths behind the method search (a teaching document)

*Read-only explainer, written 2026‑07‑06 against the live BASED spine (`research/FINDINGS.md`,
`research/OPEN_QUESTIONS.md`, `research/DECISIONS.md`, `research/JOURNAL.md`) and the design notes for
D1 / G0 / G0.5 / the FILM gate. Every equation is grounded in the harness code
(`scripts/eval_film_gate.py`, `scripts/eval_g0_gate.py`, `scripts/eval_g0_5_probe.py`,
`scripts/r3_reader_pilot.py`, `scripts/eval_o12_matched_budget.py`) and every number is from a result JSON,
a frozen `*_meta.json`, or the spine. This is yours to rewrite — the goal is intuition, not rigour-for-its-own-sake.*

**Provenance tags** (same convention as the HASTE doc):
`[OURS]` = measured in a BASED result JSON this session · `[EXT]` = from the literature (arXiv), cited but not
re-derived here · `[CLAIMED]` = stated in the spine / a design note, not re-computed in this file.

> **⭐ WHERE TO LOOK FIRST (updated 2026‑07‑06 PM).** The frontier has moved **twice** since the middle of this
> document was written, and the honest headline flipped: **§9 (SCC on Loong)** is now the *current frontier* and
> the **one live methods shot**; the modal outcome is a strong **boundary paper** ("The Panel Is the Ceiling").
> Two earlier "positives" did not survive scrutiny — **§6 (FILM/IN²)**'s GO was re‑analyzed as **HOLLOW** (a
> diff‑in‑diff showed IN²'s special sauce ≈ 0 over generic long‑SFT), and **§8 (QRHead)**'s two‑axis gate was
> **superseded** (its Axis‑2 became a *kill‑test* that also points at the boundary). If you read one section,
> read **§9**; read §6/§8 for the two instructive near‑misses and the maths (the FILM diff‑in‑diff and the
> attention‑vs‑embeddings contrast) that still teach.

---

## 0. Orientation: the pivot, the hard rule, and the arc

**BASED in one breath.** BASED is a **hard pivot from HASTE** (2026‑07‑05). HASTE ended as an honest
*characterization / boundary* paper — a method that loses to full‑context and to BM25 outside a narrow
"the base model already collapsed" regime. A hostile reviewer's one‑line rejection of that — *"why would
anyone use this?"* — is the reason BASED exists. So BASED is governed by a single binding rule:

> **DEC1 (THE HARD RULE).** BASED produces a *methods* paper: a long‑context method that **BEATS** the standard
> long‑context baselines on accuracy — in particular **BM25**, and also dense retrieval, a cross‑encoder
> reranker, iterative/agentic RAG, and full‑context — OR generalizes across long‑context tasks better than any
> of them. *Beating BM25 is a hard requirement.* "Characterize a boundary," "match retrieval," or "win only
> where the base collapsed" does **not** count. [CLAIMED — `MISSION.md`, `research/DECISIONS.md` DEC1]

**Teach‑by‑contrast (BASED vs HASTE), because the delta is the whole point.**

| | HASTE (the prior program) | BASED (this program) |
|---|---|---|
| Bar | characterize where a selector helps/hurts | **must WIN** vs BM25 + dense + reranker + IRCoT + full |
| Base | 1.5B frozen, *collapsing* at length | 3B/7B, a **working** base (never a collapsed one) |
| Winning regime | narrow (NIAH@32K, where full attention failed) | must name a task a practitioner would actually reach for |
| Verdict it fears | "why would anyone use this?" | designed to answer exactly that |

**The arc so far — a cascade of cheap gates, and a frontier that keeps moving.** BASED's method is *ruthless
triage*: never build before a zero‑train gate says the ceiling is there. Two apparent positives (FILM, QRHead)
were later demoted by exactly that discipline; the live shot is now SCC. The arc:

```
 KICKOFF (Fable) ── 6 ranked directions, 5 paradigm families
     │  top pick = D1 (decoder-native bridge-following selection)
     ▼
 D1 DE-RISK ─────── Stage A PASS (+0.45 headroom @3B) → Stage B  ✗  D1 DEAD
     │  even with the GOLD bridge, decoder attn reaches hop-2 at 0.16 << rerank 0.49  (§3)
     ▼
 G0 (reader-ceiling gate) ── selection is LARGELY CLOSED on MuSiQue-2hop  (§4)
     │  opening real (+0.155) but UNCAPTURABLE: recall wall + coverage cap; the READER is the bottleneck
     ▼
 G0.5 (prompting ceiling) ── INDETERMINATE  (§5)
     │  self-ask prompting recovers ~half the gap for free (+0.11); a +0.12 residual is all training can chase;
     │  realistic selection HURTS a thinking reader (−0.12)
     ▼
 FILM / IN² GATE ───────── GO … then HOLLOW  (§6)   ← apparent positive, later demoted
     │  +0.105 over its backbone — BUT a diff-in-diff vs generic long-SFT ≈ 0 → not IN²-specific → boundary call
     ▼
 FAMILY PIVOT + QRHead ──── SUPERSEDED  (§8)   ← two-axis gate replaced by an Axis-2 kill-test → also boundary
     │  the head-selector = QRHead (just published); its non-lexical "kill-test" points at the boundary too
     ▼
 DEEP METHODS SEARCH ────── "The Panel Is the Ceiling" = BOUNDARY paper is MODAL (Fable + workflow converge)
     │  no surveyed paradigm beats the FULL panel (BM25+dense+reranker+IRCoT+thinking-full); residual = COMPOSITION
     ▼
 ⭐ SCC on LOONG ────────── CURRENT FRONTIER + the ONE LIVE METHODS SHOT  (§9)   ← gate ladder running
        exhaustive-evidence multi-doc QA (every doc relevant → retrieval recall-walled BY CONSTRUCTION).
        stream once → verbatim-VERIFIED typed records → aggregate in PYTHON (not attention) → answer.
        CPU-confirmed: perfect records → Python → gold 99.6% ⇒ aggregation is NOT the wall; residual = extraction.
        odds ~20-25% (zero-train) / ~35-40% (w/ extraction-LoRA); boundary still modal.
```

**The one sentence to remember.** BASED tried to *select* better tokens (§§3–5, all died), then to *train the
reader* (§6 FILM — GO but **hollow** on re‑analysis), then a *family pivot* to reuse attention‑head selection
(§8 QRHead — **superseded**) — and a deep search then concluded the **panel is the ceiling** (a strong boundary
paper is the modal outcome), leaving **exactly one live methods shot: SCC (§9)** — stream‑read every token once,
extract *machine‑verified* records, and do the aggregation in a **Python program instead of in attention**, on
**exhaustive‑evidence** tasks where retrieval is recall‑walled *by construction*.

### Notation used throughout

| Symbol | Meaning |
|---|---|
| $C$ | the long loaded context (here ~16K tokens of passages) |
| $q$ | the question |
| $a$ | the gold answer (string / alias set) |
| $P = \{p_1,\dots,p_m\}$ | the passages that make up $C$ |
| $g \subseteq P$ | the **gold** passages (the evidence the answer needs) |
| **budget** $B$ | the token budget a *selector* may keep (default $B=256$) |
| **hop‑1 / hop‑2** | in 2‑hop QA: hop‑1 = the query‑matchable passage; hop‑2 = the *answer* passage, reached only via a **bridge entity** |
| **oracle_multi** | the ceiling selector: it is *told* the gold indices $g$ and keeps them all — the upper bound on any selector (§2.1) |
| **oracle_answer_only** | a weaker oracle: keeps only the hop‑2 answer passage |
| **ans_hop** | recall of the hop‑2 answer passage (did selection put it in budget?) |
| **EM** | exact‑match accuracy of the reader's answer (the headline metric; §2.4) |
| $R_\text{base}, R_\text{think}, R_\text{film}$ | the reader models: Qwen2.5‑7B‑Instruct / Qwen3‑8B‑thinking / FILM‑7B |

---

## 1. The inherited map — where retrieval is beatable, and where it is a wall

**TL;DR.** BASED did not start blind. HASTE *measured* where a selector can and cannot beat retrieval. Two
facts define the whole search space: on **single‑hop factoid QA retrieval is a wall** (it already finds the
gold ~100% — no selector can win), and on **multi‑hop QA there is a real opening** (single‑pass retrieval
misses the 2nd‑hop answer paragraph 47–81% of the time). BASED must fight only on the opening.

### 1.1 THE WALL — factoid QA is retrieval‑saturated `[OURS — HASTE-F41/O13]`

On single‑hop factoid QA, BM25 selects the gold passage essentially always (gold‑selected rate
**1.000 / 0.965 / 0.910** across cells, even under paraphrase). So the gold‑span *oracle* — the best any
selector could ever do — beats BM25 by **−0.005 … +0.005** (CI upper ≤ +0.035, ≪ the +0.15 the hard rule
needs). If the oracle can't beat BM25, no learnable selector can. **Do not fight here.**

### 1.2 THE OPENING — multi‑hop, where the answer paragraph is *not query‑matchable* `[OURS — HASTE-R3]`

A 2‑hop question ("In what country was the composer of *X* born?") has two evidence passages:

```
  hop-1 passage   ── the query matches it directly ("composer of X")   →  reveals a BRIDGE entity ("Steve Hillage")
  hop-2 passage   ── the ANSWER lives here, but the query never names it →  reached ONLY via the bridge
```

Single‑pass retrieval finds hop‑2 only **19% (BM25) / 29% (dense) / 53% (rerank)** of the time — because the
answer paragraph *exists and is readable* but is **not query‑matchable**. This is the one measured place where
a perfect selector (oracle) ≫ retrieval. **This is BASED's battleground: MuSiQue‑2hop and 2WikiMultihopQA.**
(HotpotQA‑bridge is *excluded* — a $0 reranker already reaches both hops 87.5% of the time, so it is a wall,
not an opening.)

### 1.3 The positive asset, and the closed dead‑ends

- **Positive `[OURS — HASTE-F41/F22]`:** the frozen decoder's own **retrieval heads** give a training‑free,
  *query‑aware* passage selector that recalls the single‑hop gold **100% with the right query vs 37–40% with
  a wrong query** (a clean wrong‑query control). The decoder *knows* what's relevant — on single‑hop.
- **Closed — do not re‑propose `[OURS — HASTE-F28–F35]`:** query‑blind salience (surprise, TIE, future‑attention),
  the pooled‑query MLP scorer (+0.014, effectively zero), high‑ratio soft compression, the gist lane.

> **The trap this map sets (and §3 springs).** The positive asset (1.2/1.3) was measured on **single‑hop**,
> where ranking is easy. D1 bet that the same retrieval‑head signal would follow a **bridge** to hop‑2. It does
> not. The map's "positive" is narrower than it looked — that is finding #1 of BASED.

---

## 2. The methodology (the crown jewel BASED inherited from HASTE)

**TL;DR.** The reason BASED's *negatives* are trustworthy and its *positive* will be believed is a fixed
discipline: an **oracle upper bound** on every gate, **pre‑registered numeric bars** frozen before the run,
**paired** statistics (not CI‑overlap eyeballing), **wrong‑X controls**, and **cheap zero‑train gates before
any expensive build**. This section walks the four pieces of maths that recur in every later section.

### 2.1 The oracle — the upper bound that makes a gate honest

Before asking "can my selector help?", measure "could *any* selector help?" — by building the selector that
**cheats**: it is handed the gold indices $g$ and keeps them. `oracle_multi_score_vec`
(`scripts/r3_reader_pilot.py`) scores passage $i$:

$$s_i^{\text{oracle}} = \begin{cases} +\infty & i \in g \quad(\text{a gold passage}) \\ -\min_{j\in g}\lvert i-j\rvert & \text{otherwise (negative distance to the nearest gold)} \end{cases}$$

Top‑budget selection then keeps all golds first, then their doc‑neighbours until the budget $B$ fills.

**Worked example (illustrative).** 6 passages, golds $g=\{2,5\}$, budget = 3 passages:

$$s = [\,\underbrace{-2}_{p_0},\ \underbrace{-1}_{p_1},\ \underbrace{+\infty}_{p_2},\ \underbrace{-1}_{p_3},\ \underbrace{-1}_{p_4},\ \underbrace{+\infty}_{p_5}\,]$$

Rank: $p_2,\,p_5$ (both $+\infty$) then a tie among $p_1,p_3,p_4$ at $-1$. Top‑3 keeps $\{p_2, p_5, +\text{one neighbour}\}$
— **both golds are in.** So `oracle_multi` is the *ceiling*: if the reader still can't answer when handed the
gold passages, the wall is the **reader**, not selection. This one idea drives the entire G0 verdict (§4).

### 2.2 The paired bootstrap CI — comparing two arms on the *same* items

Two selectors are run on the *same* $n$ trials, giving per‑trial binary scores $a_i, b_i \in \{0,1\}$. We want
a confidence interval on the mean difference $\delta = \bar a - \bar b$ that respects the pairing (each trial
is one hard/easy item common to both arms). `paired_delta_ci` (`scripts/eval_o12_matched_budget.py`):

1. For $t = 1\dots 10{,}000$: resample **trial indices** $I_t$ with replacement (the *same* indices index both
   $a$ and $b$ — pairing preserved), compute $\delta_t = \operatorname{mean}(a_{I_t}) - \operatorname{mean}(b_{I_t})$.
2. Report $\delta$ and the 2.5 / 97.5 percentiles of $\{\delta_t\}$ as `[ci_lo, ci_hi]`.

$$\delta = \bar a - \bar b, \qquad [\text{ci\_lo},\text{ci\_hi}] = \big(\text{pctl}_{2.5},\ \text{pctl}_{97.5}\big)\big(\{\delta_t\}_{t=1}^{10^4}\big).$$

**Decision rule everywhere in BASED:** a delta "counts" only if **ci_lo > 0** (or ci_hi < 0 for a negative).
`n_discordant` $= \sum_i \mathbb 1[a_i \ne b_i]$ is reported alongside — the count of trials where the two arms
*disagree*, the only trials that carry information about $\delta$ (§2.3).

### 2.3 McNemar — the same idea, as a paired significance test

For two binary arms, arrange the trials in a 2×2 table by (arm A right?) × (arm B right?):

```
                    B right   B wrong
       A right   │    e     │    b    │
       A wrong   │    c     │    d    │
```

The **concordant** cells $e,d$ (both right / both wrong) carry *no* signal about which arm is better. Only the
**discordant** cells $b$ (A right, B wrong) and $c$ (A wrong, B right) matter — and $b+c = $ `n_discordant`.
McNemar tests whether $b$ and $c$ differ more than a coin flip would explain:

$$\chi^2 = \frac{(b-c)^2}{b+c}\quad(\text{1 dof});\qquad \text{or exact: } b \sim \text{Binomial}(b+c,\ \tfrac12).$$

**Worked example — G0.5's self‑ask gain (real numbers, §5).** self‑ask beat plain on **27** items and lost on
**5** ($b{=}27, c{=}5, n_\text{discordant}{=}32$):

$$\chi^2 = \frac{(27-5)^2}{27+5} = \frac{484}{32} = 15.1 \Rightarrow p \approx 1\times10^{-4}.$$

So the +0.11 self‑ask lift is not luck — 27‑vs‑5 is far from a 16‑16 coin flip. This is *why* we report paired
tests, not two separate accuracy bars with overlapping CIs.

### 2.4 The EM metric — and the metric‑invalidity saga (a methodology result in its own right)

The headline metric is **contains‑EM with refusal‑checked‑first** (`score_answer`, `scripts/eval_g0_gate.py`):

```
score_answer(pred, answers):
    p = pred.strip().lower()
    if p == "unanswerable" or p.startswith("unanswerable"):   #  ← refusal checked FIRST
        return em = 0.0, refused = True
    em = 1.0 if any(ans.lower() in pred.lower() for ans in answers) else 0.0   #  ← substring "contains"
```

**Why the order matters — the bug that discarded a whole run.** The *first* G0 run used naïve substring‑EM at
`MAX_GEN=32` on a chatty instruct model, and was **metric‑invalid** two ways that don't cancel:

- **Truncation → deflation.** 32 tokens clipped verbose answers (a diagnostic showed 0.40 → 0.60 when the cap
  went 32 → 128). Real correct answers scored 0.
- **Hedge false‑positive → inflation.** A refusal that *names* the entity — *"the passage does NOT provide
  info… Mike Medavoy"* — contains the gold string, so naïve substring‑EM scored it **1.0**. ~4 of 6 "correct"
  answers were hedges.

$$\text{naïve substring-EM} = \underbrace{\text{clips true positives (deflate)}}_{\text{MAX\_GEN=32}}\ \cup\ \underbrace{\text{scores hedges as hits (inflate)}}_{\text{"…does not say… Medavoy"}}$$

The fix (validity‑grounded, thresholds unchanged, committed *before* the re‑run): concise + explicit‑`unanswerable`
prompt, **refusal checked first**, MAX_GEN 128/2048, token‑F1 + refusal‑rate secondaries, and a human audit of
raw generations. **Lesson for the spine:** *substring‑EM is invalid on chatty instruct/thinking readers without
a concise+refusal protocol; the 3B harness only worked because base models emit terse completions.* [CLAIMED —
`g0_result_2026-07-06.md` §1]

> **The one to keep:** an oracle bounds *what's possible*, a paired CI/McNemar tells you *whether a delta is
> real*, and a validated metric tells you *whether you measured the right thing at all* — all three failed at
> least once in the arc below, and catching each is why the results are trustworthy.

---

## 3. D1 — decoder‑native bridge‑following (the LEAD that DIED)

**TL;DR.** The top‑ranked idea: make the frozen decoder follow a bridge entity through its *own* attention —
two attention passes, no external retriever. It died. Even handed the **gold** bridge entity verbatim, the
decoder's attention reaches the hop‑2 answer passage only **16%** of the time, versus a $0 cross‑encoder
reranker's **49%**. The decoder is a *weak passage ranker* on the non‑query‑matched hop — the exact thing D1
needed it to be good at.

### 3.1 The mechanism — two attention passes over the loaded KV

$R_\text{think}$'s retrieval heads (§1.3) give a query→context attention score per passage. D1 chains two reads:

```
  PASS 1:  render(question) → forward C → read retrieval-head attention
           → surface hop-1 passage  AND  extract the top-attended span inside it = the BRIDGE
                                                                  │
  PASS 2:  re-issue query as (question ⊕ bridge) → read attention again
           → NOW points at the hop-2 ANSWER passage the bare question never matched
                                                                  │
           assemble hop-1 ⊕ hop-2 into budget B → the base reads it → answers
```

The bet: relevance that is *only computable after the first read reveals the bridge* — a mechanism BM25/dense
lack, and one that is **decoder‑native** (a second attention pass over the already‑loaded KV cache; no vector
DB, no per‑hop re‑prefill — unlike iterative RAG / IRCoT).

### 3.2 Why it died — the numbers `[OURS — paper_results_d1_stageB_musique_3b.json, n=100 @Qwen2.5-3B]`

Two guards make the negative safe. First, an **oracle‑bridge** arm: re‑query with MuSiQue's *gold* intermediate
answer, so the test is "does re‑querying with the *correct* bridge work?" — independent of whether extraction
works. Second, a **wrong‑bridge** control.

| arm | ans_hop (hop‑2 recall) | all_golds | EM |
|---|---|---|---|
| two_pass_oracle (re‑query with **gold** bridge) | **0.16** | 0.43 | 0.19 |
| two_pass_attn (extracted bridge) | 0.07 | 0.19 | 0.10 |
| two_pass_wrong (wrong‑bridge control) | 0.10 | 0.25 | 0.13 |
| sp_qattn (single‑pass, pass‑1 only) | 0.11 | 0.315 | 0.16 |
| bm25 | 0.19 | 0.415 | 0.13 |
| dense | 0.30 | 0.61 | 0.20 |
| **rerank (bge‑reranker‑base, $0, single‑pass)** | **0.49** | **0.69** | **0.26** |

$$\underbrace{\text{MECHANISM} = \text{oracle-bridge ans\_hop} - \text{rerank ans\_hop} = 0.16 - 0.49 = \boxed{-0.33}}_{\text{CI }[-0.43,\,-0.24]},\qquad \underbrace{\text{bridge} - \text{wrong-bridge} = +0.06}_{\text{CI }[+0.02,+0.11]}$$

**Read it carefully.** The gold bridge moves qattn only 0.11 → 0.16 — the bridge *does* carry a whiff of signal
(+0.06 vs wrong), but the absolute ranker is so weak that even question‑*only* dense (0.30) beats the
bridge‑augmented decoder (0.16). A ranker that, handed the answer entity verbatim, still finds the
(now lexically present!) passage 16% of the time is simply a bad ranker.

### 3.3 The two reframes that reshaped the whole program

D1's death was not just "one idea failed" — it moved the map:

1. **The reranker is a *strong* baseline on MuSiQue (0.49 / 0.69).** The decoder‑native selector loses to a
   **$0** cross‑encoder → the entire *selection* family (D1, D2) is weakened, and any learned‑selector bar
   rises to "beat a free reranker."
2. **The READER, not selection, is the bottleneck.** rerank has all golds in context **69%** of the time but
   the reader converts that to only **EM 0.26**; a clean single answer passage reads **0.63**. The reader is
   *distracted by over‑selection* and *can't compose two clean golds*. → the search must turn **reader‑side**
   (this is the seed of D6/FILM, §6).

> **Honest caveat.** What died is *decoder attention as a passage ranker*, **not** "bridges can't be followed."
> Append the gold bridge to a *BM25/cross‑encoder* re‑query and it would rank hop‑2 well — but that just
> reinvents **IRCoT**, a baseline BASED must *beat*, not a method. The framework lives on in the baselines; the
> decoder‑native instantiation is dead.

---

## 4. G0 — the reader‑ceiling gate: selection on MuSiQue‑2hop is largely CLOSED

**TL;DR.** Before building any selector, one zero‑train gate priced the whole portfolio at a *working* base.
Result: the opening is **real** (a perfect selector beats full‑context by +0.155) but **structurally
uncapturable** by any realizable 256‑token selector — blocked by a **recall wall** and a **coverage cap** — and
a *free* prompt already eats half of it. The live fork it leaves: train the reader (D6), or write a boundary
paper.

### 4.1 The opening is real and survives a working base `[OURS — paper_results_g0_lean_musique.json, n=200]`

At $R_\text{base}$ = Qwen2.5‑7B‑Instruct on MuSiQue‑2hop@16K:

$$\text{opening} = \text{oracle\_multi} - \text{full} = 0.385 - 0.230 = \boxed{+0.155},\quad \text{CI }[0.085,\,0.225],\ n_\text{disc}=57.$$

And it is *not* a reasoning‑free‑lunch: a **thinking** reader ($R_\text{think}$ = Qwen3‑8B) reads full‑16K at
**0.42** but its own oracle_multi is **0.65** — so even a thinking reader would gain **+0.23** from perfect
selection. **The wall is recognition (finding the evidence), not reasoning.** Good — that means selection
*could* help in principle.

### 4.2 …but no realizable selector can capture it — two structural bars

**The recall wall.** To beat full‑context at a strong reader, a 256‑token selector must land *both* hops
≳ 0.65 of the time. The best measured recall is rerank's **ans_hop = 0.455** (and an answer‑*oracle* attention
probe only 0.405). The selector cannot get the evidence in often enough.

**The coverage cap.** Of 314 gold passages, **114 individually exceed the 256‑token budget**. So *by
construction*, a budgeted selector can serve at most:

$$\text{coverage cap} = \frac{314 - 114}{314} = \frac{200}{314} = \boxed{63.7\%}\ \text{of items — even with a perfect ranker.}$$

```
  what a 256-token selector faces on MuSiQue-2hop
  ┌──────────────────────────────────────────────┐
  │  need both-hop recall ≳ 0.65  ── best = 0.455  │  ✗ recall wall
  │  36.3% of golds don't even FIT in 256 tokens   │  ✗ coverage cap  → ≤ 63.7% servable
  └──────────────────────────────────────────────┘
        the opening is real (+0.155) but sits behind two walls a budgeted selector can't pass
```

### 4.3 The free prompt eats half of it, and the cheap methods are dead

A free chain‑of‑thought prompt (cot_full) already reads **0.345** (vs full 0.23) — recovering ~50–74% of the
base opening with **zero** machinery. And the two cheapest selector ideas are refuted *on base‑independent
structure* (so a bigger base cannot un‑fail them):

- **D3 answer‑attention** (de‑confounded: answer string *masked*): ans_hop **0.405** < rerank 0.455 — and it's
  an *oracle* (it sees the answer), so a deployable student can't exceed it. A **figure**, not a method:
  answer‑conditioning localizes +0.145 better than question‑conditioning (0.405 vs 0.26) — the selection wall
  is *recall*, not *conditioning*.
- **D7 precision** (read fewer passages): rerank_top1 EM **0.045** ≪ rerank‑at‑budget 0.185 — 2‑hop needs
  *both* golds, so precision *hurts*.

### 4.4 The pre‑registered verdict tree (frozen before the run)

The ordered MECE tree (`scripts/g0_verdict.py`, self‑tested) fired **gate 1 FAIL** — $R_\text{base}$ full
0.23 < the 0.35 "working base" floor. But two Fable‑ruled calibration calls reframe it (and are recorded, not
silently applied):

- **(a) 0.23 is MuSiQue's genuine 7B difficulty, not a collapse.** The base *follows* the unanswerable
  instruction (noctx refusal 0.94), responds to CoT (+0.115), refuses faithfully, has monotone cells — none of
  which a collapsed base does. External anchor: agentic 7B methods report strict‑EM ~0.14–0.17 on MuSiQue
  *with* a retriever; full‑context 0.23 is *above* that. → amendment #3 re‑anchors the floor to a
  family‑appropriate ~0.10 (which 0.23 clears 2×).
- **(b) The method‑viability gates fail on base‑independent structure** (the recall/coverage/precision facts),
  so escalating to 14B would only re‑measure the *opening* and change no method verdict.

**The one sentence (G0):** at a working 7B reader the multi‑hop selection opening is real (+0.155) but
uncapturable — a free CoT eats half, the recall wall + coverage cap bar the rest, and both cheap
decoder‑native methods lose to a $0 reranker — so the only live method is **training the reader (D6)**, and the
honest alternative is a **boundary paper**.

---

## 5. G0.5 — the prompting ceiling: how much can a *free* prompt do?

**TL;DR.** If a free decomposition prompt closes the reader gap, there is nothing left for training to sell.
G0.5 measured exactly that on the thinking reader. Prompting recovers ~half the gap (+0.11, real), a **+0.12
residual** to the oracle ceiling remains (the *only* thing training could still capture), and *realistic
selection actively hurts* (−0.12). Net verdict: **INDETERMINATE** — which is precisely what sends the decision
to the FILM gate in §6.

### 5.1 The self‑ask directive and the numbers `[OURS — paper_results_g0_5_probe.json, n=200, Qwen3-8B]`

The scaffold (`SELFASK_DIRECTIVE`, `scripts/eval_g0_5_probe.py`) is a *prompt*, not training — it tells the
reader **how** to decompose:

> *"This is a MULTI‑HOP question needing two steps… (1) identify the intermediate 'bridge' entity… then
> (2) find the fact about THAT entity which answers the question. Search the passages for BOTH hops before
> answering."*

| cell | EM | paired vs baseline |
|---|---|---|
| full_plain | **0.42** | (reproduces G0's $R_\text{think}$ full exactly) |
| full_selfask | **0.53** | selfask − plain = **+0.11**, CI [0.06, 0.165], McNemar 27↑/5↓, $p\approx10^{-4}$ (§2.3) |
| oracle_multi (both golds, ceiling) | **0.65** | oracle − selfask = **+0.12**, CI [0.06, 0.185] — *the residual* |
| rerank‑selected (thinking reader reads it) | **0.30** | rerank − full = **−0.12**, CI [−0.19, −0.05] — *selection HURTS* |

### 5.2 The closure statistic and why it's INDETERMINATE

Define **closure** = fraction of the plain→oracle gap that the best prompt recovers:

$$\text{closure} = \frac{\text{best\_prompt} - \text{full\_plain}}{\text{oracle\_multi} - \text{full\_plain}} = \frac{0.53 - 0.42}{0.65 - 0.42} = \frac{0.11}{0.23} = \boxed{47.8\%},\quad \text{CI }[0.269,\,0.703].$$

The frozen bar (`g0_5_frozen_meta.json`): ≥ 0.535 best‑prompt EM → **boundary paper**; ≤ 0.47 → **fund D6
training**; the band (0.47, 0.535) → **INDETERMINATE → human**. best_prompt 0.53 sits *just* below the 0.535
line, and the closure CI [0.27, 0.70] spans **all three** decision regions → the result cannot be sharpened by
re‑analysis, only by a new gate. That new gate is FILM (§6).

### 5.3 The three firm sub‑conclusions (all CI‑clean)

1. **Decomposition prompting genuinely helps** (+0.11) — a real, *free* capability lift on full‑context.
2. **A real residual remains** (+0.12 to the oracle) that even the best prompt can't reach — the *only* target
   left for a method.
3. **Selection is closed even for the thinking reader** (rerank −0.12): imperfect recall (ans_hop 0.455) +
   distractors make realistic selection *worse* than just reading the full context. This kills the last
   selection‑for‑thinking‑readers angle.

> **The bridge to §6.** Sub‑conclusion 2 is the whole reason FILM matters: prompting has a ceiling, and there
> is a measured, CI‑clean **+0.12** of headroom *above* that ceiling. The only lever left that could reach it
> is **training the reader**. So the question becomes: does a data‑centrically *trained* reader capture what
> the best *prompt* cannot? That is exactly what a released IN²/FILM checkpoint tests **for free**.

---

## 6. FILM / IN² — the reader‑training branch (GO on the gate → HOLLOW on re‑analysis)

> **⚠ UPDATE (2026‑07‑06 PM) — the GO did not survive.** A **zero‑cost diff‑in‑diff** (Fable review #4) asked
> the sharper question: is the +0.105 *IN²‑specific*, or just what *any* long‑context SFT buys? Answer: the
> IN²‑over‑generic‑long‑SFT delta is **≈ 0**. So FILM's win is real over its *untrained* backbone but **hollow
> for the D6 (reader‑training) thesis** — reproducing IN² would be reproducing generic long‑SFT, not a novel
> method → this branch folded into the **boundary paper** and the search moved on (§§8–9). The gate maths below
> is still a clean teaching example of a paired GO‑gate and its *critical control*; only the verdict flipped
> once the *right* control (generic‑SFT, not the untrained backbone) was added. **Hold onto the lesson: a GO vs
> a weak control is not a win — §6.3's "beat the backbone's *best prompt*" was the right instinct; the
> diff‑in‑diff extended it to "beat the *generic‑training* baseline too."** [CLAIMED — git `7cd6442`;
> `methods_paper_search_2026-07-06.md` §3]

**TL;DR — the bottom line first (as it stood at the gate).** BASED loaded a released, data‑centrically **trained** long‑context reader
(**FILM‑7B** = Mistral‑7B‑Instruct‑v0.2 + **IN²** SFT) and its **exact untrained backbone**, and ran them
head‑to‑head on the *same* 200 MuSiQue‑2hop items, zero training of our own. FILM beats its backbone's **best
prompt** by **+0.105 EM** (CI [0.04, 0.17], excludes 0) → verdict **GO**: fund a *scaled* reader‑training
probe. This is the **first "a method helped" signal in the entire arc** — after four selection negatives, the
lever that finally moved a strong baseline is *training the reader to use its whole context*.

### 6.1 What IN²/FILM actually is — and it's the DATA, not the loss

**The disease: "lost‑in‑the‑middle."** A long‑context LLM uses information at the *start* and *end* of its
context far better than information in the *middle* — accuracy as a function of the gold's position $\pi$ is a
**U‑shape** `[EXT — Liu et al. 2023]`. Define the gap:

$$\text{LIM‑gap} = \max_\pi \text{acc}(\pi) - \min_\pi \text{acc}(\pi).$$

```
  acc(π)  ▲
    high  │ ●                                   ●     ← ends: fine
          │   ●                               ●
          │      ●                         ●
          │         ●                   ●               U-shape = lost-in-the-middle
     low  │            ● ● ● ● ● ● ● ●                   the MIDDLE is dropped
          └──────────────────────────────────────►  position π of the gold in the context
             start            middle             end

  LIM-gap:  Mistral backbone 56.2   ───IN² training───►   FILM-7B 13.9   [EXT]
            (huge U)                                        (nearly flat)
```

**The cure: IN² = INformation‑INtensive training.** The *loss* is ordinary supervised fine‑tuning — full
cross‑entropy on the answer given the long context:

$$\mathcal{L}_{\text{IN}^2}(\theta) = -\frac{1}{|a|}\sum_{t=1}^{|a|}\log p_\theta\big(a_t \mid a_{<t},\, C,\, q\big),$$

where $\theta$ = *all* the model weights (full FT), $C$ = a long synthetic context (up to 32K), $q,a$ = a
question/answer. Nothing exotic in the maths. **The novelty is how $(C,q,a)$ are generated** — two synthetic
task types deliberately engineered to break the position bias `[EXT — An et al., NeurIPS 2024, arXiv:2404.16811]`:

| IN² task | construction | what it forces |
|---|---|---|
| **fine‑grained awareness** | the answer needs one specific ~128‑token segment, placed at a **random** position in $C$ | attend *anywhere*, not just the ends |
| **integration / aggregation** | the answer needs **2+** segments combined from far‑apart positions | cross‑segment synthesis |

**The teaching contrast — why IN² data ≠ ordinary long‑context SFT.** Natural documents put the load‑bearing
sentence near the top (topic sentences) or the end (conclusions), so a model trained on them *learns the lazy
U‑shape* — "the answer is usually at the edges." IN² **uniformly randomizes** the gold's position, severing
that correlation, so the only way to fit the data is to genuinely read the middle:

```
   ordinary long-context SFT              IN² training
   ─────────────────────────             ────────────
   gold ~ near start/end (natural)       gold ~ Uniform(position)   ← the key difference
   model learns "look at the edges"      model must read everywhere
   → U-shape persists                    → U-shape flattens (56.2 → 13.9)
```

**Reported effect `[EXT]`** (LongBench F1, not our strict‑EM — do not import as BASED evidence): MuSiQue
**20.8 → 39.0**, 2Wiki 24.3 → 47.0, HotpotQA 42.4 → 62.1, LIM‑gap **56.2 → 13.9**, short‑context preserved
(MMLU 59.3 → 59.2). The full recipe is **~300 GPU‑days on 128 A100** — *not* reproducible locally, but the
checkpoint (`In2Training/FILM-7B`) is **released and free to evaluate**.

### 6.2 Why training can beat prompting (the deep, testable claim)

This is the conceptual heart of §6, so make it explicit. Prompting (self‑ask, §5) and training (IN²) act on
**different things**:

$$\underbrace{\text{self-ask prompt}}_{\text{tells the model HOW to decompose}}\quad\perp\quad\underbrace{\text{IN}^2\text{ training}}_{\text{fixes WHERE the model can look}}$$

A decomposition prompt gives the reasoning *scaffold* ("find the bridge, then the fact"), but it **cannot
repair lost‑in‑the‑middle** — if the model structurally can't retrieve a middle passage, the decomposed
sub‑query still can't reach it. IN² repairs the *substrate* (positional attention). So the two are
**orthogonal**, and training can add exactly what prompting cannot. The gate below tests this prediction
directly — and it is *falsifiable*: if IN² only re‑bakes what a prompt already gives, FILM would beat plain but
**not** beat self‑ask.

### 6.3 The gate mechanism — and the critical control `[OURS — scripts/eval_film_gate.py]`

The decision variable and the *frozen* rule (`film_gate_frozen_meta.json`), which run on the **same** 200
items, same budget 256, same amended metric, for both readers:

$$\text{FILM\_best} = \max(\text{FILM full\_plain},\ \text{FILM full\_selfask}),\qquad \text{margin} = \text{FILM\_best} - \underbrace{\text{Mistral full\_selfask}}_{\text{the backbone's BEST prompt}}.$$

```python
# film_verdict(), scripts/eval_film_gate.py  — pre-registered, frozen before the run
if   film_best >= 0.53:                              v = "IMMEDIATE_FUND"      # beats our 8B reader's best prompt outright
elif margin >= 0.06 and ci_lo_vs_backbone_selfask>0: v = "GO_scaled_probe"     # ← the fired branch
elif margin <= 0:                                    v = "KILL"                # trained reader ≤ prompting → boundary paper
else:                                                v = "MIDDLE -> KILL_for_funding"
```

**Why compare to the backbone's *self‑ask*, not its *plain*? — the control that makes the gate mean something.**
This is the single most important design choice in §6:

- If FILM beat only Mistral‑**plain** → IN² merely *bakes in what a free prompt already gives* → **redundant**,
  don't spend GPU‑days → KILL.
- If FILM beats Mistral‑**self‑ask** (its *best* prompt) → IN² adds what prompting **cannot reach** → the
  §6.2 prediction holds → **fund**.

### 6.4 The result — GO `[OURS — paper_results_film_gate.json, n=200]`

| cell | FILM‑7B | Mistral backbone | Δ (FILM − Mistral) |
|---|---|---|---|
| full_plain | 0.430 | 0.350 | **+0.080** |
| full_selfask | **0.445** | 0.340 | **+0.105** |
| oracle_multi | 0.575 | 0.500 | +0.075 |

$$\text{margin} = \underbrace{0.445}_{\text{FILM\_best}} - \underbrace{0.340}_{\text{Mistral self‑ask}} = \boxed{+0.105},\quad \text{paired CI }[0.04,\ 0.17]\ (\text{excludes }0),\ n_\text{disc}=47 \Rightarrow \textbf{GO\_scaled\_probe}.$$

**The decisive detail — the control fired the *right* way.** On the untrained Mistral backbone, self‑ask does
**nothing** (0.350 → 0.340, if anything slightly worse) — the untrained model *can't act on* the decomposition
because of lost‑in‑the‑middle. IN² adds +0.105 *on top of the best prompt*. That is precisely the §6.2
signature: **training reaches what prompting cannot.**

```
   MISTRAL (untrained backbone)              FILM (Mistral + IN²)
   ────────────────────────────             ─────────────────────
   plain     0.350                           plain     0.430   (+0.080)
   selfask   0.340   ← prompt does NOTHING   selfask   0.445   (+0.105)  ← best
                     (can't act on it)
                                             training adds what the prompt could not:
                     0.340  ──── +0.105 ────► 0.445     (CI [0.04, 0.17], excludes 0)
```

### 6.5 The honest caveats — a GO, not a win (read every one)

FILM is the first positive, but it is a *narrow, de‑risking* positive. Four caveats travel with it:

1. **CI‑lo 0.04 < the +0.06 threshold.** We are confident FILM beats its backbone by **>0**, *not* confident
   by **≥ +0.06**. The pre‑reg rule (point margin ≥ 0.06 *and* CI excludes 0) fired GO — but a stricter reading
   (CI‑lo ≥ 0.06) would be INDETERMINATE. → this licenses only a **cheap scaled probe**, never the 300‑GPU‑day
   recipe.
2. **Item‑subset / family confound.** The FILM gate used Mistral's tokenizer for the budget filter → **162**
   items excluded (vs 114 in the Qwen G0/G0.5 runs), so its 200 items are a *different, shorter‑gold* subset.
   The within‑gate FILM‑vs‑Mistral comparison is clean; the cross‑reference to Qwen3's 0.53 is **not** — and
   FILM_best 0.445 < 0.53, so it does **not** hit "immediate fund." The GO rests purely on the backbone margin.
3. **DEC1 (the hard rule) is NOT yet tested for FILM.** The gate measured FILM vs its backbone + oracle,
   **not** vs the retrieval panel (rerank / IRCoT / full). FILM's full 0.43–0.445 is above the retrieval EMs
   seen so far, but "beats BM25 + dense + reranker + IRCoT" — the actual bar — is **unmeasured**. *Beating your
   own weak backbone is necessary, not sufficient.*
4. **Transfer is the real open question.** FILM is *Mistral*‑family, where self‑ask does nothing (so IN² is
   clearly non‑redundant there). But on **Qwen3‑8B‑thinking**, self‑ask *does* help (+0.11, §5). So: does IN²
   add anything **on top of a thinking reader whose decomposition already works**? A GO here only buys the
   right to *test* that — it does not prove it. That is exactly what the scaled Qwen3 IN² probe must measure.

> **The one sentence (FILM/IN²):** a released, data‑centrically *trained* reader beats its untrained backbone's
> *best prompt* by +0.105 (CI‑clean) — the first evidence in BASED that a method can capture the +0.12 residual
> prompting leaves behind — but it is a **GO to a cheap scaled probe**, not a hard‑rule win, because it has not
> yet been raced against BM25/rerank/IRCoT and its transfer to a thinking reader is untested.

---

## 7. The fork the human owns — boundary paper vs a scaled D6 probe

**TL;DR.** After G0.5's INDETERMINATE, the FILM GO turns a near‑certain boundary paper into a *live methods
path*, but does not settle it. The decision is explicitly the human's; the maths only *prices* it.

The state of the two deliverables:

```
                          ┌─────────────────────────────────────────────┐
     G0.5 INDETERMINATE ──┤  +0.12 residual is real but prompting-proof   │
                          └───────────────────┬─────────────────────────┘
                                              │  FILM gate (zero-train, free)
                        ┌─────────────────────┴─────────────────────┐
                        ▼                                             ▼
                  KILL (FILM ≤ prompt)                        GO (FILM > best prompt)   ← what happened
                        │                                             │
              boundary paper GAINS a leg:                   the D6 (reader-training) methods
              "even the released trained reader              path is REVIVED → fund a SCALED
               can't beat prompting"                         Qwen3 IN² probe (not 300 GPU-days)
```

**The boundary paper** (the fallback deliverable) already has three quantified teeth `[CLAIMED]`: the
metric‑invalidity methodology finding (§2.4), the recall‑wall + coverage‑cap impossibility (§4.2), and the
answer‑attention mechanistic figure (§4.3). Its one‑sentence claim: *on multi‑hop QA at 16K with working
readers, the selection opening is real (+0.155–0.23) but structurally uncapturable, realistic selection
actively hurts (−0.12), and free decomposition prompting recovers ~half the reader gap — so the residual
belongs to the **reader**, not to selection.*

**The scaled D6 probe** (the live methods shot) must clear a *pre‑registered* bar before any full recipe:
trained reader − best zero‑train prompt ≥ +0.10 EM (CI‑clean) **AND** beats *all* retrieval baselines
(the DEC1 hard rule, finally tested), on the full 314 items (reader‑training has **no budget cap** → it can
also claim the coverage‑cap win §4.2 denies every selector).

**The human's three options** (from `g0_5_result_2026-07-06.md` §5): (a) fund the scaled D6 probe; (b) write
the boundary paper anyway (the D6 window is narrow/uncertain); (c) both — boundary paper as insurance while the
probe runs. **No full‑recipe training without the human.**

> **What the human actually chose — a *fourth* option: pivot the task family.** Rather than commit the ~1‑GPU‑day
> D6 probe now, the human chose to **change the battleground** — leave MuSiQue‑2hop @16K (where selection is
> closed) for a *longer, harder* family (~90–128K multi‑hop) where selection comes back to life. That is §8, the
> current frontier — and it is where the "attention‑head selector" idea gets its second life, and its collision
> with a paper that just published the same mechanism.

---

## 8. The family pivot + QRHead — the two‑axis gate (SUPERSEDED)

> **⚠ UPDATE (2026‑07‑06 PM) — SUPERSEDED, kept for the mechanism it teaches.** After a Fable red‑team (#6),
> the two‑axis gate was **replaced**: the Axis‑1 panel merged into the general "beat the panel" bar, and Axis‑2
> ("attention sees what embeddings can't") was recast as a cheaper **analysis‑grade *kill‑test*** (~0.35–0.45)
> whose most likely outcome *also* points at the boundary paper (one more "a panel member fails, and so does
> our method" datum). Then the deep methods search (§9's preamble) concluded the **boundary is modal** and put
> the remaining chips on **SCC (§9)**. Read §8 for the **attention‑vs‑embeddings linear‑algebra contrast**
> (§8.2) — that mechanism is still the sharpest way to see *why* a bi‑encoder is structurally blind to
> non‑lexical evidence — not as a live gate. [CLAIMED — git `9509d76`, `9fff15a`]

> **ORIGINAL STATUS BADGE (as staged): `DESIGN-STAGED · NO GPU`** (`qrhead_novelty_and_gate_2026-07-06.md`,
> commit `57d8147`). Every number in §8 is either QRHead's published result `[EXT]` or a *pre‑registered
> threshold* — never a BASED measurement.

**TL;DR / bottom line.** After the FILM fork, the human pivoted the *task family*: leave MuSiQue‑2hop @16K for
**feasible‑but‑degraded ~90–128K multi‑hop**, where a *training‑free attention‑head selector* (BASED's own
F22/F41 mechanism) demonstrably beats full‑context **and** single‑pass retrieval. The catch: that exact
mechanism was **just published as QRHead** — so BASED is no longer novel by default, and its real edge over
QRHead's *best* baseline is only **~+5**. BASED's contribution must therefore be the two things QRHead never
tested: **Axis‑1** — survive a *strong* baseline panel (reranker + thinking‑reader + IRCoT); and **Axis‑2**
(the headline) — find **non‑lexical** evidence that *all* embedding/lexical retrievers are structurally blind
to ("attention sees what embeddings can't"). A **two‑axis zero‑train gate** decides strong‑paper / weak‑paper /
boundary.

### 8.1 Why pivot — the 16K → 115K regime change (teach by contrast)

The MuSiQue selection thesis died for two *specific* reasons (§§3–5): the hop‑2 evidence was **not
query‑matchable** (a recall wall), and at 16K **full‑context is a strong baseline** (a thinking reader + self‑ask
ate the gap). The pivot deliberately picks a cell where *both* flip:

| | MuSiQue‑2hop @16K (closed, §§3–5) | feasible‑but‑degraded ~115K multi‑hop (§8) |
|---|---|---|
| why retrieval misses | evidence **not query‑matchable** (bridge) → *recall wall* | evidence **query‑matchable but DILUTED** across 115K → *findable, just buried* |
| full‑context strength | **strong** (fits; a thinking reader + self‑ask ate the gap) | **weak** ("context rot" is steepest at 100–500K) |
| head‑selector outcome | lost to a $0 reranker (§3.2) | **beats** full + BM25 + dense (QRHead existence proof, §8.3) |
| the killer risk | — (already dead) | does a thinking reader + self‑ask *still* eat the gap here? (the MuSiQue failure mode, **untested**) |

**Why this is not just re‑opening the closed door.** Different *failure mode* (dilution, not non‑matchability),
different *length regime* (full‑context is weak at 115K where it was strong at 16K), and — unlike D1 — a
*positive existence proof* (QRHead). The family adjudication picked this cell over six others, each killed by a
*reader* wall, not a selection one: aggregation/counting (RULER‑CWE‑hard <1% for everyone), global synthesis
(NoCha: retrieval < full, no oracle≫retrieval story), cross‑doc contradiction (no public 50K+ benchmark exists).
[CLAIMED — `family_pivot_2026-07-06.md` §1]

### 8.2 The head‑selector mechanism — QRscore, walked

**TL;DR.** The selector is *the model's own attention*, not a trained network. Two stages: (1) **once**, find
the ~16 attention heads that best point the query at its evidence; (2) **per query**, score each context token
by how much attention‑mass those heads send it, and keep the top‑k. No gradients, ever.

**Stage 1 — head identification (calibration, done once).** A transformer has one attention map per (layer
$\ell$, head $h$). Most heads do syntax/position; a *few* are "retrieval heads" that reliably send the query's
attention onto the relevant evidence. For each head, measure that tendency over a handful of calibration
examples $\mathcal C$ (QRHead uses **70**; BASED's current JSON used **30** at the 95th percentile):

$$r_{\ell,h} = \frac{1}{|\mathcal C|}\sum_{c\in\mathcal C}\Big(\underbrace{\text{fraction of head }(\ell,h)\text{'s query→context attention mass landing on the \emph{gold} span in example } c}_{\text{how "retrieval‑like" this head is}}\Big),$$

then keep the top heads by $r_{\ell,h}$ into a **fixed set** $H$ (QRHead: 16 heads, ~1–2% of all heads;
`retrieval_heads_qwen25_7b.json` currently holds the top ~17 at p95, e.g. `{layer 23, head 18, score 0.983}`).
**Forward‑pass only — no backprop.** (The gate will *re‑derive* $H$ with QRHead's 70‑example LongMemEval recipe
so the comparison is clean.)

**Stage 2 — passage scoring (per query, at inference).** Render the query, forward the whole context, and read
the attention. Let $A^{(\ell,h)}_{i,j}\in[0,1]$ be the attention weight *from* query token $i$ *to* context
token $j$ at head $(\ell,h)$ (a row of the softmax attention matrix). The per‑context‑token score is the mean,
over the selected heads and over the query rows, of that weight (grounded exactly in `score_context_qattn`,
`scripts/eval_o13_arms.py:177`):

$$\boxed{\; s_j \;=\; \frac{1}{|H|}\sum_{(\ell,h)\in H}\ \frac{1}{n_q}\sum_{i=1}^{n_q} A^{(\ell,h)}_{i,j}\;}$$

- $H$ = the fixed retrieval‑head set (|H| = 16); $n_q$ = number of query tokens; $j$ ranges over the $n_\text{ctx}$ context tokens.
- **Shapes:** each head's map restricted to (query rows × context cols) is $A^{(\ell,h)}\in\mathbb R^{\,n_q\times n_\text{ctx}}$; `.mean(dim=0)` collapses the $n_q$ query rows → a length‑$n_\text{ctx}$ vector; averaging over $|H|$ heads keeps it length‑$n_\text{ctx}$. So $s\in\mathbb R^{\,n_\text{ctx}}$ — one relevance score per context token.

Aggregate token scores → passage scores, keep the top‑k passages that fit budget $B$ → hand them to the reader.
That is **QRRetriever**.

**Worked example (illustrative).** 2 heads, a 1‑token query, 4 context tokens. The two heads' query→context
attention rows:

$$A^{(1)} = [\,0.1,\ 0.6,\ 0.2,\ 0.1\,],\qquad A^{(2)} = [\,0.2,\ 0.5,\ 0.2,\ 0.1\,].$$

$$s = \tfrac12\big(A^{(1)} + A^{(2)}\big) = [\,0.15,\ \mathbf{0.55},\ 0.20,\ 0.10\,]\ \Rightarrow\ \text{token 2 wins the budget.}$$

Both retrieval heads agree the query is "looking at" context token 2 → it is kept. No training touched this;
the signal is entirely in the frozen model's attention.

**The linear‑algebra contrast that *is* Axis‑2 (attention vs embeddings).** This is the mechanism behind the
headline claim, so make it explicit. An **embedding retriever** (BM25, dense, cross‑encoder) scores a passage
by a similarity between representations computed *independently*:

$$\text{embedding score} = \big\langle\, E(q),\ E(p)\,\big\rangle,\qquad E(q),E(p)\in\mathbb R^{d}\ \text{computed \emph{separately}, then compared.}$$

Because $E(q)$ and $E(p)$ are each a *fixed point* in one embedding geometry, their dot product can only see
similarity that geometry represents — overwhelmingly **lexical / surface‑semantic overlap**. The **attention**
score is a *bilinear interaction computed with both present*:

$$A_{i,j} = \operatorname{softmax}_j\!\Big(\frac{q_i^\top k_j}{\sqrt d}\Big),\qquad q_i = W_Q h_i^{(q)},\ \ k_j = W_K h_j^{(\text{ctx})}.$$

```
   BI-ENCODER (BM25 / dense / cross-encoder)          ATTENTION HEAD (QRScore)
   ────────────────────────────────────────          ─────────────────────────
     q ─► E(·) ─► [ q-vector ]                          every q_i  ⊗  every k_j   (a full grid of
     p ─► E(·) ─► [ p-vector ]   compared AFTER,          q_iᵀk_j interactions, computed WITH
                  independently                             both the query and context present)
        one fixed dot product  →  lexical/semantic       per-token-pair bilinear form  →  can light up on
        overlap only                                     an ASSOCIATIVE (non-lexical) match
```

Since $q_i^\top k_j$ is computed per token‑pair *inside the model*, it can fire on a context token that is
**associatively** (not lexically) related to a query token — *if* the frozen model's representations encode
that association. That is the whole of "**attention sees what embeddings can't**." It is a *hypothesis the gate
tests*, not a proven fact (§8.6).

### 8.3 The QRHead collision + the honest reframe

BASED's F22/F41 "the decoder's retrieval heads are query‑aware" was a *measured live positive* — but the exact,
few‑shot‑calibrated version was **just published**: **QRHead** (arXiv:2506.09944, Princeton), which even tested
**our base** (Qwen2.5‑7B‑Instruct). Its headline (Llama‑3.1‑8B, end‑to‑end accuracy) `[EXT]`:

| benchmark (length) | full | BM25 | Contriever | **QRRetriever** | over vanilla full | **over best‑tested baseline** |
|---|---|---|---|---|---|---|
| LongMemEval (~115K) | 46.5 | 50.9 | 55.4 | **60.2** | +13.7 | **+4.8** (vs Contriever) |
| CLIPPER (~90K) | 31.3 | 37.9 | 31.1 | **41.9** | +10.6 | **+4.0** (vs BM25) |

**The load‑bearing reframe (an honesty move, and the crux of the whole pivot).** QRHead's advertised
"**+10% over full**" is over *vanilla* full. But **BM25 and Contriever already beat vanilla full** on
LongMemEval — so QR's margin over its *best‑tested* baseline is only **+4.8**, and ~+4 on CLIPPER:

$$\underbrace{60.2 - 46.5 = +13.7}_{\text{the advertised number (vs \emph{vanilla} full)}}\quad\text{but}\quad\underbrace{60.2 - 55.4 = +4.8}_{\text{the \emph{real} margin (vs Contriever, its best baseline)}}$$

And QRHead **never faced** a cross‑encoder reranker, a thinking/CoT reader on full, self‑ask, or IRCoT; it is
**English‑query‑matchable only**; and it explicitly states *"we do not explore techniques that update
parameters."* So the ~+5 edge is thin **and** untested against exactly the strong baselines that killed
MuSiQue‑2hop. **That thin, untested margin is BASED's entire opening — and its entire risk.**

### 8.4 The two‑axis contribution (ranked)

Because reproducing QRHead is not a paper, BASED's novelty must be what QRHead is silent on:

- **Axis‑1 (NECESSARY — the hard‑rule floor).** Show the head‑selector beats the *strong* panel QRHead skipped
  at ~90–115K: a **cross‑encoder reranker**, a **thinking reader on full + self‑ask**, and **IRCoT**. Alone
  this is a "we ran the baseline they skipped" *evaluation* result, not a method — but it is DEC1's bar and the
  exact MuSiQue killer.
- **Axis‑2 (HEADLINE — the real methods claim).** "**Attention sees what embeddings can't**": the head‑selector
  recalls **non‑lexical / associative** needles that BM25 + dense + cross‑encoder are *structurally* blind to
  (§8.2). The clean test family is **NoLiMa** — needles connected to the query by *association, not words*
  (ROUGE‑decoupled). There, even a *thinking* reader on full fails (o1 → **31%** @32K) while the reader answers
  a *short clean* needle **~99%** — so the evidence is method‑fixable, and a selector that finds it has a
  capability *no retriever can match*. This is the "why use this" that survives a hostile reviewer.
- **Axis‑3 (OPTIONAL — incremental).** Label‑free or per‑query‑*adaptive* head selection, vs QRHead's fixed
  70‑example 16‑head set — which is QRHead's *own explicit future work*. Pursue only if Axes 1–2 clear.

> **What NoLiMa is (define‑on‑first‑use).** **NoLiMa** = "Long‑context evaluation *beyond literal matching*"
> `[EXT — arXiv:2502.05167]`. A needle whose connection to the query is *latent*: e.g. query *"Which character
> has been to Dresden?"*, needle *"Yuki lives right next to the Semperoper"* — you must **know the Semperoper
> is in Dresden**; the word "Dresden" never appears in the needle. Lexical/embedding retrievers, which score
> surface similarity, are the *most* exposed to this by construction.

### 8.5 The two‑axis gate + verdict tree (pre‑registered, zero‑train)

Base = **Qwen2.5‑7B‑Instruct** (a working base *and* QRHead‑tested → reproduce‑then‑extend). Metric = the G0
protocol (concise + `unanswerable`, refusal‑first — §2.4). ~1.5 GPU‑days, no training.

**Axis‑1 arm** — the hard‑rule panel on LongMemEval + CLIPPER @ ~90–115K ($n\approx100$–150):

$$\text{arms} = \{\text{full},\ \underbrace{\text{thinking‑full}+\text{self‑ask}}_{\text{the MuSiQue killer}},\ \text{BM25},\ \text{dense},\ \text{reranker},\ \text{IRCoT},\ \text{head‑selector}\}.$$
$$\textbf{Axis‑1 GO} \iff \text{head‑selector} > \textbf{every} \text{ arm (paired CI‑clean)} — \text{esp.} > \text{thinking‑full+self‑ask}\ \wedge\ \ge \text{reranker}\ \wedge\ \ge \text{IRCoT}.$$

**Axis‑2 arm** — non‑lexical relevance on NoLiMa @32K ($n\approx150$):

$$\textbf{Axis‑2 GO} \iff \underbrace{\text{head‑sel recall} - \max(\text{BM25},\text{dense},\text{reranker}) \ge +0.15}_{\text{(CI‑clean) attention finds what embeddings miss}}\ \wedge\ \underbrace{\text{oracle‑needle} \ge 0.5}_{\text{method‑fixable, not a reader wall}}\ \wedge\ \underbrace{\text{thinking‑full fails } (\sim31\%)}_{\text{the opening is real}}.$$

**The verdict tree (MECE):**

```
   Axis-1 (necessary, hard-rule floor)   Axis-2 (headline capability)      →  verdict
   ──────────────────────────────────────────────────────────────────────────────────────
      GO  (beats reranker+think+IRCoT)  ∧   GO  (finds non-lexical needle)  →  STRONG methods paper
      GO  (beats the strong panel)      ∧   NO                              →  WEAKER paper  ("rigorous
                                                                               eval that extends QRHead"
                                                                               — an eval result, not a method)
      NO  (panel eats the edge)         ∧  (either)                         →  BOUNDARY paper
   ──────────────────────────────────────────────────────────────────────────────────────
   Axis-1 is NECESSARY: if the head-selector loses the strong panel, the hard rule (DEC1) is unmet on the
   REAL task, so no Axis-2 (synthetic-NoLiMa) capability rescues it. The cleanest boundary is Axis-1 NO ∧
   Axis-2 NO → "non-lexical relevance is invisible to attention-head selection TOO" (a crisp negative).
```

### 8.6 Honest caveats + the self‑audit (the part not to skip)

1. **Axis‑1 alone is thin.** QRHead is prior art; "we added the missing baseline" is an *eval* paper, not a
   *method*. The contribution genuinely needs **Axis‑2** — bias the build toward the non‑lexical headline, keep
   Axis‑1 as the hard‑rule floor.
2. **The MuSiQue risk is live and ~coin‑flip.** QRHead's real margin over its best baseline is only ~+5, and it
   never faced a reranker or a thinking reader. It is entirely plausible those erase the edge at 115K → NO‑GO →
   boundary paper. The single hope is *length*: "context rot" is steepest at 100–500K, so at 115K full‑context
   may degrade enough that the selector wins even vs a thinking reader (it did **not** at 16K). That hope is
   *unmeasured* — the gate exists to test it, not to assume it.
3. **Axis‑2's own recall wall (the symmetric risk).** The headline *assumes* attention sees the non‑lexical
   needle. It might not — attention could be **just as blind** as embeddings (then NoLiMa is a recall wall for
   *everyone*, and Axis‑2 fails → boundary paper: *"non‑lexical relevance is invisible to attention‑head
   selection too"* — still a clean, publishable negative). And a **confound to kill**: at 32K a context is short
   enough that *any* per‑chunk read might find the needle — so the gate must include a **windowed‑LLM‑scan
   baseline**, or an "Axis‑2 win" could be a short‑context‑scan artifact, not a head‑selector property.
4. **The self‑audit (harshest‑reviewer honesty).** *Are we rationalizing a pivot to dodge the boundary paper?*
   Partly, yes — that risk is real, and "attention sees what embeddings can't" is an *exciting* framing that
   could be biasing the read. The discipline against it: (a) the boundary paper remains the committed fallback
   in **two** of the three verdict branches; (b) the gate is zero‑train and pre‑registered, so it can *kill* the
   direction cheaply; (c) the Axis‑2 threshold (+0.15 recall, CI‑clean) and the windowed‑scan control are set
   *before* the run. **The single result that most makes the direction doubtful:** a thinking reader + self‑ask
   on full at 115K matching the head‑selector — the MuSiQue‑2hop failure mode, one length regime up.

> **The one sentence (§8):** the head‑selector idea comes back to life at 115K where full‑context is weak and
> the evidence is merely diluted — but the mechanism is now QRHead's, so BASED wins *only* if a zero‑train gate
> shows it (Axis‑1) beats the strong reranker/thinking/IRCoT panel QRHead never ran **and** (Axis‑2) finds the
> non‑lexical, association‑only evidence every embedding retriever is blind to — and either half failing sends
> BASED back to the boundary paper.

---

## 9. SCC — Streaming Context Compilation on Loong (the current frontier + the one live methods shot)

> **STATUS BADGE: `DESIGN-FROZEN · CPU-CORE BUILT + 12 TESTS GREEN · GPU LADDER RUNNING · NO FULL RESULT YET`.**
> The gate is frozen in `scc_gate_frozen_meta.json` (commit `0047373`); the CPU core (`scripts/scc_core.py`,
> `loong_common.py`, `scc_verdict.py`, `test_scc_cpu.py`) is built and self‑tested; the Loong docs are
> downloaded and the GPU cheap‑kill ladder is *running* as of this writing. **The only measured SCC number so
> far is the CPU oracle‑aggregation crux (99.6%);** every threshold below is *pre‑registered*, and every method
> claim about RAH/CoA/Loong is `[EXT]`. The odds are honest: **~20–25% (zero‑train) / ~35–40% (with an
> extraction‑LoRA leg); a boundary paper remains the modal outcome.**

**TL;DR / bottom line.** After FILM went hollow (§6) and QRHead was superseded (§8), a **deep methods search**
(Fable + a web‑grounded workflow, independently) concluded that **no surveyed paradigm beats the full panel**
(BM25 + dense + reranker + IRCoT + a *thinking* reader on full) — the residual above that panel is
*composition/synthesis*, a **reader wall** no retrieval/selection method touches. So the **modal outcome is a
strong boundary paper: "The Panel Is the Ceiling."** But the same search found **one structural exception —
exhaustive‑evidence tasks** — and one method for it: **SCC = Streaming Context Compilation.** SCC **streams**
the whole context once (read‑once coverage), extracts **machine‑verified typed records**, and does the
aggregation in a **Python program instead of in attention** — the one thing no panel member can do. The bet:
that *bypasses the composition wall*. CPU‑confirmed: given perfect records, Python reproduces the gold **99.6%**
of the time — so **aggregation is not the wall; the residual is extraction.**

### 9.0 Why SCC is the *only* live shot (the deep‑search preamble)

Two independent searches (Fable's analytical ideation; a web workflow surveying ~40 papers across 5 paradigms)
converged on one structural fact `[EXT]`:

$$\text{every published "beats‑full" result beats only \emph{vanilla} full or \emph{weak single‑pass} RAG/IRCoT —}\ \textbf{never}\ \text{a thinking reader on full}\ \wedge\ \text{a reranker}\ \wedge\ \text{IRCoT \emph{simultaneously}.}$$

and the residual above that full panel is **reasoning/composition** (a *reader* wall), not retrieval. That is why
selection (§§3–5), reader‑training (§6), and head‑selection (§8) all top out at the panel. The **one exception
by construction** is **exhaustive‑evidence** tasks, where the panel is walled for a *structural* reason, not a
contingent one (§9.1) — and SCC is the method built to exploit exactly that. Fable's odds: ~25–35%; the workflow
pulls it lower; **boundary still modal.**

### 9.1 Why exhaustive‑evidence (Loong) — the anti‑retrieval task (teach by contrast)

**Definition.** An **exhaustive‑evidence** task is one where *every* document is relevant and the answer needs
*all* of them — Loong's own words: *"each document is relevant to the final answer; ignoring any document will
lead to the failure of the answer."* This is the **opposite** of a retrieval task. Contrast the three regimes
BASED has now mapped:

| regime | example | what retrieval does | is there room for a method? |
|---|---|---|---|
| retrieval‑saturated | single‑hop factoid (the WALL, §1.1) | finds the 1 gold ~100% | **no** — oracle ≈ BM25 |
| retrieval‑openable | MuSiQue‑2hop (§1.2) | misses hop‑2, but a reranker gets 0.49–0.69 | thin — a strong panel largely closes it |
| **exhaustive‑evidence** | **Loong** (§9) | **recall‑walled by construction** — top‑k *cannot* be exhaustive; IRCoT retrieves only what it thinks to ask | **yes, structurally** — oracle ≫ panel *by definition* |

**Loong `[EXT — arXiv:2406.17419, EMNLP 2024]`.** 1600 instances, ~11 docs each, EN+ZH, 3 domains
(Financial/Legal/Academic), context sets 1–4 = 10–50K / 50–100K / 100–200K / 200–250K. The in‑scope levels are
the three where the answer is an *aggregate* over all docs — each maps to a canonical program:

| level | gold answer | the aggregation | count (structured subset) |
|---|---|---|---|
| **L2 Comparison** | a set of doc titles | **FILTER** docs by a typed field | 293 |
| **L3 Clustering** | `{Reference:[…], Citation:[…]}` | **GROUP** directed citation edges | 640 |
| **L4 Chain** (paper) | an ordered title list | **LONGEST‑PATH** over citation edges | 130 |

(**L1 Spotlight** — single‑doc locating — is *excluded*: retrieval can win, so it's not exhaustive.) Official
scoring is an **LLM judge** (GPT‑4‑class, 0–100 on Accuracy/Hallucination/Completeness); BASED also builds a
**judge‑free structured metric** on the enumerable subset (n = 1063). Frontier full‑context (2024 models) tops
out at ~54 (Comparison) / ~46 (Clustering) — **≪ the ~70 "stale wall" line** — and *no 2025–26 or Qwen 7–8B
Loong score exists*, so the working‑base number is unmeasured and BASED must produce it (this is the §9.6 kill).

### 9.2 The SCC mechanism, walked

**TL;DR.** Four stages, and the two novel ones are *read‑once coverage* and *aggregate‑in‑Python*:

```
  full context (100–250K, ~11 docs)
       │  ① STREAM in 2–4K chunks — READ-ONCE COVERAGE: every token is read exactly once (no top-k, no skipping)
       ▼
  per chunk: the LLM emits TYPED RECORDS
       │  ② each record carries a VERBATIM span → string-matched against the source → reject + re-extract on miss
       ▼
  the RECORD TABLE  (typed, machine-verified)
       │  ③ EXECUTABLE PYTHON AGGREGATION over the table  (filter / group / longest-path) — DETERMINISTIC, no LLM
       ▼
  ④ concise synthesized answer + citations   (the LLM writes prose FROM the Python result)
```

**Stage ② — the record schema (task‑typed, grounded in `scc_core.py`).**

$$\underbrace{\text{L2}}_{\text{Comparison}}:\ \{\text{label},\ \text{attribute},\ \text{span}\}\qquad\qquad \underbrace{\text{L3 / L4}}_{\text{Clustering / Chain}}:\ \{\text{src},\ \text{dst},\ \text{span}\}\ \text{(a directed citation edge } \text{src}\to\text{dst})$$

`span` is a **verbatim** quote from the source; verification is a literal string‑match (`span in source_text`),
and a record that fails is **rejected and re‑extracted**. That is SCC's anti‑hallucination guarantee — a typed
field is only trusted if its evidence quote is provably present.

**Stage ③ — the three aggregators are one‑line programs (this is the crux).** Each is a *deterministic* set/graph
op over the record table — no attention, no LLM judgment:

$$\text{aggregate}_{\text{L2}}(\mathcal R, a^\star) = \big\{\ \text{label}(r)\ :\ r\in\mathcal R,\ \ \text{attribute}(r) = a^\star\ \big\}\quad(\textbf{filter})$$
$$\text{aggregate}_{\text{L3}}(\mathcal R, T) = \Big(\ \underbrace{\{d : (T\!\to\! d)\in\mathcal R\}}_{\text{Reference}(T)},\ \ \underbrace{\{s : (s\!\to\! T)\in\mathcal R\}}_{\text{Citation}(T)}\ \Big)\quad(\textbf{group edges})$$
$$\text{aggregate}_{\text{L4}}(\mathcal R) = \arg\max_{\text{simple path } \pi\ \text{in } G(\mathcal R)}\ \lvert\pi\rvert\quad(\textbf{longest path over the edge graph } G)$$

- $\mathcal R$ = the record table; $a^\star$ = the query's target attribute; $T$ = the target paper; $G(\mathcal R)$ = the directed graph whose edges are the records.
- L2 keeps every doc whose typed field equals the query's target; L3 groups edges into the two lists around $T$; L4 runs a memoized DFS for the longest simple directed path (cycle‑safe, deterministic tie‑break).

**Worked example (L2 filter, illustrative).** Query "which judgments involve *fraud*?" → target $a^\star=$ fraud.
Verified records: `{文书3, fraud}`, `{文书6, theft}`, `{文书8, fraud}`. Then
$\text{aggregate}_{\text{L2}} = \{文书3, 文书8\}$. Gold $=\{文书3, 文书8\}$ → **set‑F1 = 1.0**. The LLM never
"decided" the answer — it only produced typed rows; a `==` filter produced the answer. (Appendix A.10 walks the
L4 longest‑path.)

**The metric (judge‑free co‑primary, `score_structured`).** L2/L3 use **set‑F1** over the answer elements
(L3 tags each element `R`/`C` so a Reference and a Citation of the same title don't collide); L4 uses an
**ordered‑chain** score (exact = 1, else longest‑common‑*prefix* / |gold|). This runs on every arm with **zero
judge cost**, and it is what the mechanism leg and the verdict tree are scored on.

**The teach‑by‑contrast that is the whole thesis — aggregate in Python, not in attention.**

```
  FULL-CONTEXT / THINKING READER              SCC
  ──────────────────────────────             ────
  read 100K → COUNT/COMPARE/GROUP             read 100K once → emit a typed TABLE →
  inside attention (lossy: RULER-CWE-hard      COUNT/COMPARE/GROUP in a Python program
  <1% for everyone; "composition wall")        (exact, given the table)
        │                                            │
        └── the residual is COMPOSITION ────────────►└── the residual is only EXTRACTION (did the
             (a reader wall)                              right rows get into the table?)
```

A program *counts and compares perfectly* given the table. So SCC's bet is that it converts a **composition**
problem (which the panel can't solve) into an **extraction** problem (which it might). §9.3 tests exactly that.

### 9.3 The crux and the one CPU result — aggregation is NOT the wall

**The crux question the two searches disagreed on:** does executing aggregation in Python *bypass* the
composition wall (Fable: yes — the residual becomes per‑record extraction), or does the wall *re‑appear* as the
LLM still deciding what to extract and how to type it (workflow: yes, the composer is still an LLM)? BASED
resolves it by a **decomposition**: the end‑task score factorizes into three measurable stages,

$$\text{end‑task} \;\approx\; \underbrace{\text{record\_recall}}_{\text{did the fact reach a row?}}\ \times\ \underbrace{\text{typing\_accuracy}}_{\text{is the row's field right?}}\ \times\ \underbrace{\text{oracle\_aggregation}}_{\text{does Python turn a \emph{perfect} table into the gold?}}$$

The **oracle‑table probe** measures the last factor directly and *without a GPU*: build the perfect record table
from each row's gold, run only the Python aggregator + a synthesis step, and score it. Result [OURS — the one
measured SCC number, `test_scc_cpu.py` against real `loong.jsonl`]:

$$\text{oracle\_aggregation} = \frac{1059}{1063} = \boxed{99.6\%}\quad(\text{L2 } 100\%,\ \text{L3 } 100\%,\ \text{L4‑chain } 96.9\%;\ \text{the 4 misses are duplicate‑title chains}).$$

So **aggregation is not the wall** (Fable's prediction holds for enumerable tasks). With oracle_aggregation ≈ 1,
the whole end‑task ceiling collapses onto $\text{record\_recall}\times\text{typing}$ — i.e. **SCC lives or dies
on extraction fidelity**, which is what the GPU ladder (§9.5) measures next.

### 9.4 The RAH collision — the prior‑art narrowing (this section's QRHead)

Exactly as QRHead was BASED's own head‑selector already published (§8.3), **SCC's broad pattern is already
published as RAH** (arXiv:2606.13643, June 2026): RAH *also* does "executable aggregation over structured
records from chunked reading," and hits **81–90% on OOLONG‑synth with FRONTIER backbones** (GPT‑5 / Sonnet‑4.5)
`[EXT]`. So SCC's novelty **narrows** to the three things RAH openly lacks:

$$\text{SCC novelty} = \underbrace{\text{verbatim‑offset machine‑verified records}}_{\text{RAH excerpts are unverified}}\ +\ \underbrace{\text{read‑once coverage guarantee}}_{\text{RAH divides retrieval‑style}}\ +\ \underbrace{\text{substitution‑audited extraction}}_{\text{RAH ran no extraction validation}}$$

**The consequence — the bar becomes an ACCURACY win, not a trust win (this is the make‑or‑break).** RAH shows
the *cheap, unverified* version already scores 81–90% with a frontier reader. So verification+coverage must
**buy end‑task accuracy**, or SCC is merely a *trust/rigor* story — which DEC1 rejects. Hence the gate's central
ablation and its pre‑registered margin:

$$\text{R0 (RAH‑faithful)} = \text{unverified excerpts + retrieval‑like division + code aggregation};\qquad \textbf{ACCURACY\_NOT\_TRUST} \iff \underbrace{\text{SCC} - \text{R0} \ge +5\ \text{pts}}_{\text{[+0.05 structured‑F1]}}\ \wedge\ \text{CI excludes }0.$$

The base is deliberately **Qwen 7–8B** (which RAH *never* tested) — a *weaker* reader is where offloading
aggregation to Python and forcing an exhaustive read should help *most*.

### 9.5 The gate — bars, the ordered cheap‑kill ladder, and the verdict tree

**Three ablation arms decompose the contribution** (each isolates one distinctive):

$$\underbrace{\text{SCC} - \text{R0}}_{\text{novelty vs prior art (GATED)}},\qquad \underbrace{\text{SCC} - \text{A1}}_{\text{verification delta}},\qquad \underbrace{\text{A1} - \text{R0}}_{\text{coverage delta}}\qquad(\text{A1} = \text{SCC minus verbatim‑verification}).$$

**The pre‑registered bars** (0–100 judge scale ≡ 0–1 structured‑F1; the buggy G0 "1.5×" leg was dropped):

| bar | threshold | what it proves |
|---|---|---|
| **PANEL_WIN** | SCC − max(BM25,dense,rerank,IRCoT,full) ≥ **+15** pts, CI‑lo > 0 | beats the DEC1 panel |
| **ACCURACY_NOT_TRUST** | SCC − R0 ≥ **+5** pts, CI excludes 0, margin > 2× judge SD | the win is *accuracy*, not rigor |
| **MECHANISM** | record_recall ≥ **0.85**, typing ≥ **0.90**, oracle_agg ≥ **0.95** | the decomposition holds |

**The ordered cheap‑kill ladder — run *before* building the streaming infra** (Fable's discipline: the oracle
probe must be able to kill SCC before its cost is incurred):

```
  rung 2  oracle-table probe (near-free)  ── perfect table → Python+synth. Doesn't crush full → KILL.  [CPU part = 99.6% ✓]
  rung 3a STALE-WALL (the cheapest kill)  ── Qwen 7-8B full-context on L2/L3.  > ~65–70 → WALL STALE → SCC DEAD.
  rung 3b CONTAMINATION                   ── closed-book arm.  ≫ chance → floors are memory-inflated → adjust.
  rung 3c EXTRACTION-RECALL smoke (20 items) ── zero-shot record recall < ~0.5 → zero-train SCC DEAD → LoRA load-bearing.
  ─────────────────────────────────────────────────────────────────────────────────────────────────────────
  ALL GREEN → build the full streaming 8-arm gate.        ANY KILL → pivot to the backup (extreme-length selection).
```

**The verdict tree (MECE, ordered — `scc_verdict.py`):** ① wall not stale → ② not contaminated →
③ **crux**: oracle_agg ≥ 0.95 ∧ ≫ full (else the bypass thesis is dead → boundary) → ④ PANEL_WIN → ⑤
ACCURACY_NOT_TRUST → ⑥ mechanism. The action map is the honest part:

- ③‑pass ∧ ④‑pass ∧ ⑤‑pass → **SCC WINS → methods paper.**
- ③‑pass ∧ ④‑fail ∧ record_recall < 0.85 (typing/agg ok) → **extraction‑LoRA licensed** (a few GPU‑days, with its own pre‑registered diff‑in‑diff vs generic long‑SFT — the §6 lesson, applied up front).
- ③‑pass ∧ ④‑fail ∧ record_recall ≥ 0.85 → **STOP** (the wall is typing/synthesis; a LoRA on extraction won't fix it).
- ④‑pass ∧ ⑤‑fail → **trust story → FAILS the hard rule** (report verification as free rigor; fold into the boundary paper).
- stale/contaminated at ①–② → **pivot to the backup.**

### 9.6 Honest caveats + the self‑audit (do not skip)

1. **The stale‑wall is the un‑refuted residual, and it's the cheapest kill.** *No 2025–26 or Qwen 7–8B Loong
   score exists.* If a modern 7–8B full‑context reader already scores > ~70 on L2/L3, the oracle‑≫‑panel headroom
   is *stale* and SCC dies at near‑zero cost. That is why rung 3a runs **first** on the GPU — measure the wall
   before believing it.
2. **Fable's "missing kill" — recall, not precision.** SCC's reject+re‑extract fixes *precision* (a bad span is
   caught), but it **cannot fix recall**: a 7–8B that *silently skips* a fact never triggers a rejection. So
   zero‑shot record_recall < ~0.5 means zero‑train SCC is dead and the whole thing rests on an
   **extraction‑LoRA** (hence the ~20–25% → ~35–40% odds jump with the LoRA leg). Verbatim verification is *not*
   a recall guarantee — internalize that.
3. **The typing‑hole tension (honest, and recorded in the frozen meta).** The judge‑free structured subset
   **skews to L3‑Clustering (640/1063)** — which is exactly where the "typing hole" bites hardest: a cluster
   label *is* an LLM judgment, so a Python group‑by over it is near‑vacuous. Meanwhile the *cleanest* executable
   showcase, L4‑paper longest‑path, is only **130** items. The mix under‑samples SCC's best case → the gate
   stratifies n ≥ 300 across L2/L3/L4‑paper and reports per level (no silent caps).
4. **The judge is a new dependency.** Loong scores with an LLM judge; BASED **de‑fangs** it — all arms emit the
   *same* JSON schema (no chattiness penalty), SCC's citations go in a field the judge never sees, and the gated
   margin must exceed **2× the judge's test‑retest SD**. The structured metric carries the verdict where the
   judge is noisy.
5. **The self‑audit (harshest reviewer).** *Is SCC "we ran the panel QRHead/RAH skipped + a new benchmark" —
   an eval paper, not a method?* The **R0 (RAH‑faithful) ablation is the entire defense**: SCC − R0 ≥ +5 is the
   line between "verification+coverage buy accuracy" (a method) and "we were just more rigorous" (an eval note).
   If that margin fails, the honest output is the boundary paper — which is *already* the modal outcome, so the
   incentive to over‑claim is bounded. **The single result that most kills SCC:** Qwen full‑context > 70 on
   Loong L2/L3 (stale wall) — measured first, on purpose.

> **The one sentence (§9):** on exhaustive‑evidence tasks — the one family where retrieval is recall‑walled *by
> construction* and the panel's residual is composition — SCC replaces aggregation‑in‑attention with
> aggregation‑in‑Python over machine‑verified records; the CPU crux says aggregation is solved (99.6%) so the
> whole bet reduces to *extraction fidelity on a 7–8B*, and a frozen cheap‑kill ladder (stale‑wall first, then
> extraction‑recall) will either license the build or send BASED to the already‑modal boundary paper.

---

## 10. What BASED must still prove — the honest scorecard

**TL;DR.** BASED has **zero measured hard‑rule wins**, two demoted near‑misses (FILM hollow, QRHead
superseded), and **one live shot under test (SCC)** — and the *modal* outcome is now an explicit, strong
**boundary paper** ("The Panel Is the Ceiling"). Here is the state, without polish.

| the hard‑rule question (DEC1) | status |
|---|---|
| a method beats **BM25**? | ✗ not shown — 16K selection lost to a $0 reranker (§3); SCC's panel bar (incl. BM25) is **unmeasured** (§9.5, gate running) |
| beats dense / reranker? | ✗ decoder‑native selection *lost* to rerank @16K (§3.2); the reranker is in SCC's panel arm — unmeasured |
| beats **IRCoT** / iterative RAG? | ✗ **unmeasured** — the binding baseline; an explicit SCC panel arm (§9.5) |
| beats a **thinking reader on full**? | ✗ **unmeasured on our harness for anything** — and the deep search says this is *the* wall (§9.0): the residual above it is composition |
| **FILM/IN² reader‑training**? | ⬇ GO on the gate but **HOLLOW** — IN²‑over‑generic‑long‑SFT diff‑in‑diff ≈ 0 (§6 callout) |
| **QRHead head‑selection**? | ⬇ **superseded** — two‑axis gate → an Axis‑2 kill‑test that also points at the boundary (§8 callout) |
| **SCC on Loong** (the live shot)? | ❓ gate running; only the CPU crux is in (oracle‑aggregation 99.6% → aggregation isn't the wall). Odds ~20–25% / ~35–40% w/LoRA (§9) |
| a **measured** hard‑rule win at all? | ✗ **none yet** — the honest state is "boundary paper modal, SCC = one live shot" |

**The single biggest open risk** (carried from the D1 retro, and confirmed by the deep search): the residual
above the full panel is **composition/synthesis — a reader wall no retrieval‑or‑selection method touches.**
That is precisely why FILM, QRHead, and every surveyed paradigm top out at the panel, and it is the thesis of
the modal boundary paper. SCC's whole claim to escape it is *structural* — it moves aggregation **out of the
reader and into Python** on tasks where retrieval is recall‑walled by construction (§9). If even that fails to
beat the panel (or fails SCC − R0, the accuracy‑not‑trust bar), the honest deliverable is the boundary paper —
which the program has already declared modal, so the incentive to over‑claim is bounded.

> **The one sentence to remember (whole document):** BASED tried to *select* better (§§3–5, all died), to *train
> the reader* (§6 FILM — GO but hollow), and to *reuse attention‑head selection* (§8 QRHead — superseded), and a
> deep search then concluded **the panel is the ceiling** (a strong boundary paper is modal) — leaving one live
> methods shot, **SCC (§9)**: on exhaustive‑evidence tasks, read every token once and do the aggregation in a
> **Python program instead of in attention**, a bet whose CPU crux (99.6%) is in and whose fate now rides on
> whether a 7–8B can *extract* the records faithfully.

---

## Appendix A — worked toy examples (verify these by hand)

### A.1 The oracle score vector (illustrative)
Passages 0–5, golds $g=\{2,5\}$. $s_i = -\min_{j\in g}|i-j|$ except $s_i=+\infty$ for $i\in g$:

| $i$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| nearest gold dist | 2 | 1 | 0 | 1 | 1 | 0 |
| $s_i$ | −2 | −1 | **+∞** | −1 | −1 | **+∞** |

Top‑3 by score → $\{2, 5\}$ (the $+\infty$ golds) + one $-1$ neighbour. Both golds served → this is the *ceiling*.

### A.2 Paired bootstrap CI (illustrative, tiny)
FILM vs Mistral on 5 items (1 = correct): FILM $a=[1,1,0,1,1]$, Mistral $b=[0,1,0,0,1]$.
$\bar a = 0.8,\ \bar b = 0.4,\ \delta = +0.4$. Discordant items (differ): items 1, 4 → $n_\text{disc}=2$ (both
FILM‑right/Mistral‑wrong). One bootstrap resample of indices $[1,1,3,4,5]$ →
$a=[1,1,0,1,1]\to0.8$, $b=[0,0,0,0,1]\to0.2$, $\delta_t=+0.6$. Repeat $10^4\times$, take the 2.5/97.5
percentiles. (The real FILM run: $\delta=+0.105$, CI $[0.04,0.17]$, $n_\text{disc}=47$.)

### A.3 McNemar (the real self‑ask numbers)
self‑ask vs plain: $b=27$ (self‑ask right, plain wrong), $c=5$ (plain right, self‑ask wrong):

```
                 plain right   plain wrong
   selfask right │    e     │    27 (b)  │
   selfask wrong │    5 (c) │    d       │
```
$\chi^2 = (27-5)^2 / (27+5) = 484/32 = 15.1$, 1 dof → $p \approx 1\times10^{-4}$. Concordant cells $e,d$ never
enter the test — only the 32 discordant trials carry the signal.

### A.4 The contains‑EM hedge false‑positive (why refusal is checked first)
`pred = "The passage does not provide this information. Mike Medavoy"`, `answers = ["Mike Medavoy"]`.
- **Naïve substring‑EM:** `"mike medavoy" in pred` → **1.0** (a *refusal* scored as correct — inflation).
- **Refusal‑first:** the answer doesn't *start* with "unanswerable" (it hedges in prose), so this specific
  hedge still slips through contains‑EM — which is *why* the fix also forces a concise `unanswerable`‑only
  refusal format and a human audit, not just re‑ordering. The clean case
  `pred = "unanswerable"` → refusal‑first returns em 0, refused = True. ✓

### A.5 Lost‑in‑the‑middle gap (illustrative)
Gold placed at 5 positions, measured accuracy per position:

| position | 1 (start) | 2 | 3 (mid) | 4 | 5 (end) |
|---|---|---|---|---|---|
| Mistral backbone | 0.80 | 0.50 | **0.24** | 0.55 | 0.80 |
| FILM (IN²) | 0.62 | 0.58 | **0.55** | 0.60 | 0.63 |

$\text{LIM‑gap}_\text{Mistral} = 0.80 - 0.24 = 0.56$; $\text{LIM‑gap}_\text{FILM} = 0.63 - 0.55 = 0.08$.
(Toy numbers chosen to match the reported 56.2 → ~14 `[EXT]`.) IN² doesn't lift the *peak* — it *fills the
middle*, flattening the U. That is the whole mechanism in one table.

### A.6 The FILM gate decision, end‑to‑end
`FILM_best = max(0.430, 0.445) = 0.445`; `Mistral_selfask = 0.340`; `margin = 0.105`.
`0.445 ≥ 0.53?` no → not immediate‑fund. `0.105 ≥ 0.06 and ci_lo 0.04 > 0?` **yes** → **GO_scaled_probe**.
Contrast the control: had we compared to `Mistral_plain = 0.350`, margin would be 0.095 — *still* GO, but it
would fail to distinguish "training > prompting" from "training = a free prompt." Comparing to the backbone's
**best** prompt (0.340) is what makes the +0.105 mean "IN² reaches what prompting can't."

### A.7 The head‑selector QRscore (illustrative)
$H = \{h_1, h_2, h_3\}$ (3 retrieval heads), a 2‑token query, 4 context tokens. Each head's query→context rows
$A^{(h)}\in\mathbb R^{2\times4}$; first average over the 2 query rows (`.mean(dim=0)`):

| head | row‑avg over context tokens $[c_0,c_1,c_2,c_3]$ |
|---|---|
| $h_1$ | $[0.10,\ 0.55,\ 0.25,\ 0.10]$ |
| $h_2$ | $[0.20,\ 0.45,\ 0.20,\ 0.15]$ |
| $h_3$ | $[0.15,\ 0.50,\ 0.25,\ 0.10]$ |

Then average over the 3 heads: $s = [\,0.15,\ \mathbf{0.50},\ 0.233,\ 0.117\,]$. Context token $c_1$ scores
highest across *all* retrieval heads → it wins the budget. Note the two averages are the two sums in
$s_j = \tfrac1{|H|}\sum_{(\ell,h)}\tfrac1{n_q}\sum_i A^{(\ell,h)}_{i,j}$ (§8.2), done inner‑then‑outer.

### A.8 The QRHead reframe arithmetic (why +13.7 is really ~+4.8)
LongMemEval, Llama‑3.1‑8B `[EXT]`: full 46.5, BM25 50.9, Contriever 55.4, QR 60.2.
- Advertised: $60.2 - 46.5 = +13.7$ over *vanilla* full.
- But $\max(\text{tested baselines}) = \text{Contriever } 55.4 > 46.5$, so the honest margin is $60.2 - 55.4 = +4.8$.
- Untested stronger baselines (reranker / thinking‑full / IRCoT) could sit *above* 55.4 → the real margin could
  be **≤ 0**. The gate (§8.5) measures exactly that gap — it is the crux of the pivot, not a footnote.

### A.9 "Attention sees what embeddings can't" — the toy that shows it's *possible*
Query token *"Dresden"*, two context tokens: $c_1$ = *"Dresden"* (lexical match), $c_2$ = *"Semperoper"*
(associative — the opera house *in* Dresden; no shared word).
- **Embedding dot** $\langle E(q), E(\cdot)\rangle$: $E(\text{"Dresden"})\!\cdot\!E(\text{"Dresden"})$ is high;
  $E(\text{"Dresden"})\!\cdot\!E(\text{"Semperoper"})$ is *low* (different surface tokens, distant in embedding
  geometry) → an embedding retriever ranks $c_1 \gg c_2$ and **misses** the non‑lexical needle $c_2$.
- **Attention** $q^\top k_j/\sqrt d$: if the frozen model has *learned* the Dresden–Semperoper association, the
  key $k_{c_2}$ can align with the query $q$ *inside the model*, so $A_{q,c_2}$ can be large → the head‑selector
  **can** keep $c_2$.

This is only an *existence* argument (it shows the mechanism is *not structurally barred*, unlike the
bi‑encoder). Whether real retrieval heads actually do this on NoLiMa is the Axis‑2 gate — and §8.6 caveat 3 is
the reason: attention might be just as blind, in which case NoLiMa is a recall wall for everyone.

### A.10 The SCC L4 longest‑path aggregator (illustrative)
Verified citation‑edge records (each a `{src, dst}` from a verbatim span): $A\!\to\!B,\ B\!\to\!C,\ C\!\to\!D,\ A\!\to\!E,\ E\!\to\!C$.
Build the graph $G$: $A\!\to\!\{B,E\},\ B\!\to\!\{C\},\ C\!\to\!\{D\},\ E\!\to\!\{C\}$. Enumerate simple paths from
each node; the longest is $A\!\to\!B\!\to\!C\!\to\!D$ (4 nodes) — tie with $A\!\to\!E\!\to\!C\!\to\!D$, broken by
sorted node order. $\text{aggregate}_\text{L4} = (A,B,C,D)$. If gold $=(A,B,C,D)$ → chain‑score 1.0; if the reader
had *missed* the $C\!\to\!D$ record, the graph yields $(A,B,C)$ → prefix‑credit $3/4 = 0.75$. The answer is a
graph algorithm over rows — **no LLM composed it** — which is why the oracle probe (A.11) hits ~1.0.

### A.11 The crux decomposition — why extraction is the whole ballgame
End‑task $\approx$ record_recall $\times$ typing $\times$ oracle_aggregation. The CPU probe fixed the last factor:
$\text{oracle\_aggregation} = 1059/1063 = 0.996$. So the end‑task ceiling is essentially record_recall $\times$ typing:

| record_recall | typing | oracle_agg | ⇒ end‑task | reading |
|---|---|---|---|---|
| 0.85 (the bar) | 0.90 | 0.996 | ≈ **0.76** | a panel win is *possible* |
| 0.50 (Fable's kill line) | 0.90 | 0.996 | ≈ **0.45** | below any panel win → zero‑train SCC dead → LoRA |
| 0.30 | 0.90 | 0.996 | ≈ **0.27** | dead |

This is exactly why rung 3c (extraction‑recall smoke) is a *decisive* cheap kill: with aggregation solved, a
low zero‑shot recall caps the whole method before a single streaming‑infra line is written.

### A.12 The R0 ablation attribution (why "accuracy, not trust")
Three arms, one subtraction each isolates one distinctive: $\text{SCC}-\text{R0}$ = the *novelty* margin
(verification+coverage over the RAH‑faithful cheap arm — **the gated bar, ≥ +5**); $\text{SCC}-\text{A1}$ = the
*verification* delta alone; $\text{A1}-\text{R0}$ = the *coverage* delta alone. Illustrative: if
SCC = 62, A1 = 60, R0 = 59, then novelty = +3 (**< +5 → FAILS accuracy‑not‑trust → trust story → boundary**),
verification = +2, coverage = +1. The whole point: a big SCC−full but a small SCC−R0 means the win came from
*aggregation‑in‑Python* (which RAH already has), not from SCC's verification — so it is not a *new* method.

---

*End. This document tracks the BASED spine as of 2026‑07‑06 PM. The frontier moved twice since the middle
sections were written: **FILM gate GO (commit `44e1fcd`) → re‑analyzed HOLLOW (`7cd6442`)**; **QRHead two‑axis
gate (`57d8147`) → superseded (`9509d76`)**; **deep methods search (`9fff15a`) → boundary paper modal**; and the
live shot is **SCC on Loong (`0047373`, gate frozen, CPU core + 12 tests green, GPU cheap‑kill ladder running).**
The only measured SCC number is the CPU oracle‑aggregation crux (99.6%). When the ladder returns (stale‑wall →
contamination → extraction‑recall) or the full 8‑arm gate runs, update §§9–10 and add the worked numbers here.*
