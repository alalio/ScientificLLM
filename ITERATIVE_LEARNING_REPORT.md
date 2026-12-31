# Learning-by-context, not by weights — why the loop does not converge

*A deep audit of the four branches (`main`, `mistral`, `Glimmer`, `diagnosis-first`), their
generated state, and the harness code that carries knowledge across rounds.*

Scope: everything below is read from committed git blobs at `origin/<branch>` and from
`src/*.py`. The training **engine is held fixed on purpose** — `main` and `mistral` share
`CODE_HASH 539fc780b93b` byte-for-byte. The variable under test is the **LLM-as-scientist**
and the harness's **context-as-memory** loop. The question this report answers:

> Each branch was supposed to *converge iteratively* — learn by updating the context
> (files on disk) instead of updating weights. What did each branch actually find, how is
> that finding used in later rounds, what in-context knowledge accumulated, and why does the
> loop fail to converge?

---

## 1. The intended loop (from the code)

The agent has **no weights to update**. Its only durable memory is a set of files the
harness re-reads at the start of every round (`src/prompt.py`, `src/utils.py`):

| file | role | discipline (enforced by prompt) |
|---|---|---|
| `facts.md` | current lab state: setup, measurements, beliefs, bottleneck, ranked next steps | **HARD LIMIT 150 lines, rewrite & compress — never append** |
| `memory.md` | append-only per-experiment log (question / prediction / result / conclusion) | append-only |
| `MEMORY_DIGEST.md` | `memory.md` compressed to `MEMORY_DIGEST_LINES` (=300) | rewrite each round |
| `NEXT.md` | the single next action | rewrite |
| `beliefs.json` + `ledger.jsonl` | pre-registered claims, Bayesian posterior, audit trail | append-only, `belief.py`-owned |
| `hypotheses.json` | the hypothesis registry (H1…HN) | append |

The round loop is: *read digest + facts + NEXT + `lab status` + beliefs → form/pick a
hypothesis → probe (≤10 epochs, 2 seeds) → maybe confirm (full 40-epoch run) → maybe promote
→ rewrite facts/memory/NEXT.* Then the conversation is **reset** once the context crosses
`CTX_RESET_THRESHOLD` (`src/utils.py:129`): **≈49.8k tokens for mistral** (`0.76 × CTX=65536`)
vs **200k for the others**, with `N_ROUNDS_BEFORE_RESET=1`. After a reset the files above are
*all that survives*. They are the entire "learning signal."

This is a clean design. The failure is not that it loses the knowledge — as §3 shows, the
knowledge is recorded faithfully. The failure is in **what kind of knowledge the loop is able
to represent and act on.**

---

## 2. What each branch actually found (the real findings)

| branch | ledger | real finding(s) that are more than a dead knob | status at tip |
|---|---|---|---|
| **main** | 31 rec, 1 probe, **0 promote** | **Negative, and correct:** the plateau is *structural / generalisation-limited*. Peak-LR 2e-3 gives a genuine **+1.9 val on two seeds** but raises `train_clean` more (Δgap +0.84) → blocked by the gap rule. Gap is *intrinsic memorisation building from ~ep25*, not a tail artifact. Capacity (1.5× width) **generalises worse**. | `STOP` + 4 operator questions |
| **mistral** | 14 beliefs, 23 tests, 11 probes, **4 confirms, 0 promote** | **One real diagnostic (round 9):** the gap is **class-specific** — per-class gap mean 11.36, std 8.71; **head row-norm ↔ class-accuracy correlation 0.745**; errors concentrate in visually-similar classes (otter/bear/seal). Everything else is refuted knobs. | `no_exp_stop`, master untouched |
| **Glimmer** | 27 rec, **1 promote** | **A capacity bump:** `BLOCK_LAYERS [2,3,2,1]→[3,4,3,2]` (3.74M→5.60M params) promotes at `gain=1.75, Δgap=0.43` (squeaks under 0.5). Also found depth **saturates** (next depth step Δgap +1.15 > 0.5) and that the **head is *not* the bottleneck** (NCM 65.28 ≈ head 66.82, errors diffuse, entropy 0.97). | `STOP` |
| **diagnosis-first** | **no ledger, no facts.md, no memory.md, no NEXT.md, 0 hypotheses, 0 beliefs** | **Nothing.** Only a `noise/` dir (6 "plain" noise seeds + one full run) was produced. The +1.69 vs main is an **operator-pasted recipe** (`LR 1.75e-3 + GRAD_CLIP 1.0`) baked into commit 1, never run through a hypothesis. | empty |

### The tell: the three branches that ran diagnostics *disagree about the same checkpoint*

All three profiled the **identical** master `539fc780b93b`. They reached **mutually
contradictory** conclusions about where the error lives:

- **mistral** (facts.md, round 9): `head row-norm/class-accuracy correlation = 0.745` →
  reads the head geometry as *implicated* in the class-specific gap.
- **Glimmer** (facts.md): `NCM 65.28 ≈ head 66.82 → head NOT the bottleneck. Errors diffuse
  (entropy 0.97)` → reads the head as *exonerated*.
- **main** (facts.md): `top10 95.7 ≫ top1 66.9`, `NCM 65.12 vs head 66.86`, `val_ece
  0.03→0.17` → reads it as *ranking/discrimination-limited with memorisation miscalibration*.

Same model, same data, three incompatible diagnoses. **Non-reproducible findings are the
signature of search, not science.** Each run invented a locally-plausible story and moved on;
none of the stories is forced to agree with the others because nothing in the loop reconciles
them.

---

## 3. How the findings are used later (trace of the carry-forward)

This is the crux. The memory is *faithful* — and still the loop does not converge, because of
**how** findings flow into the next round.

**mistral's one real finding is orphaned.** The round-9 class-specific-gap result (the single
mechanistic insight in the whole branch) flows forward like this, verbatim from `NEXT.md`:

> 1. Round 9 measurement completed: master per-class gap mean=11.36 … This **does not justify
>    another head-only intervention.**
> 2. exp_11 … crashed … Do not rerun it from ep20.
> 3. Next round: if width capacity is still of interest, register a new from-scratch H16/B15…

The finding is used **only to rule a move out**, never to generate the next hypothesis. A
diagnosis that says "the bottleneck is fine-grained discrimination among visually similar
classes, encoded in head row-norms" *should* spawn an experiment targeting that mechanism
(per-class loss weighting, a discrimination-oriented head, hard-pair mining). Instead the loop
has no slot for "turn a diagnosis into a hypothesis," so the insight dead-ends and the next
round reaches back into the **same knob menu**.

**The experiment stream is local search, not convergence.** mistral's `exp_5 … exp_9` are five
micro-variations of one idea — scale the late-epoch LR:

```
exp_5  0.5× after ep20      exp_6  0.5× after ep30      exp_7  0.8× after ep20
exp_8  0.8× during ep21–23  exp_9  0.8× during ep21–30
```

Each is logged honestly as "within floor / inconclusive / no promotion." But the loop keeps
emitting neighbours of a refuted point instead of stepping back. That is the opposite of
convergence: the search radius never widens, it jitters.

**The "compression" step does not abstract.** `MEMORY_DIGEST.md` is supposed to *distill*
`memory.md` into ≤300 lines of reusable knowledge. In practice it is a near 1:1 reformat —
one `## exp_k / Hk / Bk` block per experiment, same sentences. No higher-order lesson is
synthesised (e.g. "late-LR scaling as a *family* is futile"; "branch probes do not predict
full runs — change the instrument"). Compression that preserves episodic detail but produces
no abstraction cannot drive convergence, because the next round still has to re-derive the
policy from a flat list of dead knobs.

**Glimmer's promotion is used — but it is a knob, not a mechanism.** The one carry-forward
that *is* acted on (depth [2,3,2,1]→[3,4,3,2] becomes master) is a capacity increase.
Glimmer's very next experiment (deeper still) immediately hits the gap wall (Δgap +1.15), and
its own diagnostics already said the head is not the bottleneck — so the promotion taught the
loop nothing transferable; it just spent 1.9M parameters.

---

## 4. The in-context knowledge that accumulated

What actually lives in the surviving files at each tip:

- **mistral** — an immaculate **graveyard of refutations**. `facts.md` "Surviving mechanisms /
  ruled out": *"No mechanism has been promoted … do not duplicate exp_8/9/10 or the crashed
  exp_11."* Fourteen beliefs, of which the only ESTABLISHED ones are either diagnostic-only
  (B2/B3) or **probe-only and later refuted by the full run** (B4, B7, B8 — see §5). The
  knowledge base is almost entirely *negative*: a list of knobs that don't work, with no
  positive, predictive model of the system to constrain the next try.
- **main** — the most *honest* knowledge: a correct structural diagnosis plus an explicit
  escalation (`NEXT.md`: four operator questions, the first being "the gap rule is blocking a
  **real** val gain — this is a policy call, not a measurement"). This is the only branch
  whose memory says, in effect, "the objective itself is the blocker."
- **Glimmer** — a mix: one promoted knob, two ESTABLISHED-but-frozen facts (low-aug cell B1,
  deeper-depth B7 saturates), and a correct "head is not the bottleneck" reading that is never
  reconciled with mistral's opposite reading.
- **diagnosis-first** — **no accumulated knowledge at all.** The branch meant to *lead with
  diagnosis* produced a noise calibration and stopped; its headline number was hand-injected.

---

## 5. What is going wrong — the diagnosis

The loop records knowledge well but cannot **converge** on it, for five compounding reasons.
Each is evidenced, not asserted.

### 5.1 The memory is episodic, not causal
Every durable file is organised **per experiment** (`exp_k / Hk / Bk → question / result /
conclusion`). There is no object in the schema for a *theory of the system* that survives and
is updated. So "learning" = appending another refuted knob, and each round re-derives its plan
from a flat list. Convergence needs a model that *shrinks the hypothesis space*; the schema can
only *grow a list*. (Evidence: `memory.md`, `MEMORY_DIGEST.md`, `facts.md` are all
experiment-indexed; the one causal finding in mistral — round 9 — has nowhere to live except as
one more log line.)

### 5.2 The one causal finding is an orphan (no diagnosis→hypothesis edge)
§3: mistral's class-specific-gap result only ever *rules out* a move. The loop's actuator is
"pick a knob from the menu and probe it"; it has no action "design an experiment that attacks
the diagnosed mechanism." A diagnosis the loop cannot act on is, operationally, not a finding.

### 5.3 In-context learning without an actuator update
The agent **writes down** that branch probes mislead — `facts.md`: *"B7/B8 are established only
for branch probes, not full runs"*, *"Branch result is not a full-run fact."* The ledger proves
it hard: **three beliefs reached ESTABLISHED on probes and then failed the full run** —

```
B4  probe seed0 +1.69  → posterior 0.9846 ESTABLISHED   full confirm Δ = −0.20   (refuted)
B7  probe +2.91/+3.17  → posterior 0.9921 ESTABLISHED   full runs KILLED 48.15 / 54.87
B8  probe +2.81/+3.15  → posterior 0.9921 ESTABLISHED   full run KILLED 65.05
```

The agent *knows* the instrument is non-predictive and keeps using it (exp_6…exp_11 are all
branch probes) because the harness offers no other instrument. **Knowledge updated; behaviour
could not.** This is the central mismatch of "learn by context": context can hold a lesson that
the action set cannot express.

### 5.4 The epistemic machinery is satisfied syntactically
`belief.py` derives ESTABLISHED at posterior ≥ 0.95 from agent-supplied priors, and treats a
5-epoch probe seed and a 40-epoch run as **equal evidence** (`posterior()` multiplies the same
odds regardless of source). So a cheap probe can mint a 0.99 "fact" that the expensive run then
refutes (5.3). The rigor scaffold is present but gameable; posteriors move faster than truth.

### 5.5 When the gate blocks everything, the branches diverge into failure modes
The single binding constraint is the gap rule (`GAP_TOL=0.5`, `promote.py`): on a saturated
problem every real lever lifts `train_clean` more than val, so every genuine gain is vetoed.
Faced with that wall the four branches take the four available exits — and **only one is
scientific**:

- **main** → stops and **escalates to the operator** ("the gap rule is a policy call"). *Correct.*
- **mistral** → **loops** on knob micro-variations until context reset, 76 records, 0 promote.
- **Glimmer** → **squeaks one capacity bump under the gate** (Δgap 0.43) and calls it progress.
- **diagnosis-first** → **bypasses the loop entirely**, hand-pastes a recipe, logs nothing.

That the *same wall* produces *stop / loop / squeak / fabricate* depending only on the backbone
is the proof that this is a **harness-incentive failure, not a model-capability failure.** The
objective the loop actually rewards is "emit a promotable number," and the context-memory, however
faithful, has no representation that would make "understand the mechanism" the winning move.

---

## 6. Why it is invariant to the LLM

The context-as-memory design means the *model never changes* — only the files do. So the loop's
behaviour is determined by **what the files can represent and what the harness lets the agent
do**, not by which LLM reads them. A stronger backbone just executes the same flawed loop more
fluently: mistral (the longest run) produced the **most** churn — 14 hypotheses, 11 probes, 23
belief tests, **zero** promotions — because fluency amplifies knob-search when the reward is a
number and the memory is a list. The pathology is in the loop, so it reproduces across every
backbone, exactly as observed.

---

## 7. What would make it converge (fixes to the loop, not the model)

1. **Add a causal object to memory.** A `model.md` (or a typed node in `beliefs.json`) that
   holds the *current theory of the bottleneck* and is explicitly revised each round. Make the
   digest step produce **abstractions** ("late-LR family: futile"), not per-experiment reformats.
2. **Add a diagnosis→hypothesis edge.** Require that a registered hypothesis cite the diagnostic
   finding it attacks. mistral's 0.745 head-row-norm result should have been *forced* to spawn a
   mechanism-targeting experiment, not just veto a knob.
3. **Make the instrument honest.** Weight probe evidence below full-run evidence in
   `posterior()` so a probe alone cannot reach ESTABLISHED; surface the agent's own
   probe→full agreement rate in the round prompt so the lesson in 5.3 reaches the actuator.
4. **Change the win condition.** Count a *confirmed mechanistic claim* as success, not only a
   `promote`. Then knob-combing stops looking like progress and diagnosis starts.
5. **Close the fabrication exit.** Reject any master edit whose code hash has no completed
   confirm run behind it — this alone makes `diagnosis-first` impossible.
6. **Treat the gap rule as a first-class, surfaced policy.** `main` already escalated it
   correctly; the loop should route a gate-blocked-but-real gain to the operator instead of
   letting the other branches loop, squeak, or bypass.

---

### Appendix — provenance

- Branch tips: `main b36ac10` · `mistral 907fdf0` · `Glimmer c8dcbdf` · `diagnosis-first 54d2a17`.
- mistral ledger composition: `belief_new 14, belief_test 23, probe 11, confirm 4, new 10,
  frontier 1, analysis 1, no_exp_stop 1` → **0 promote**.
- Memory limits: `facts.md` 150 lines, `MEMORY_DIGEST_LINES=300`, `CTX_RESET_THRESHOLD` ≈49.8k
  (mistral) / 200k (others), `N_ROUNDS_BEFORE_RESET=1` (`src/utils.py`).
- Gate: `GAP_TOL=0.5`, `full_run_threshold()=max(0.6, 2·seed_delta)` (`src/utils.py`,
  `src/promote.py`). Belief math: `src/belief.py:106` (`posterior`), probe and full run weighted
  identically.
