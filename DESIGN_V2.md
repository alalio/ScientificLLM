# Lab v2 — letting the LLM derive its action set, and making the context loop converge

Target branch: `mistral-lab-v2` (off `mistral`; supports claude-code **and** qwen/mistral modes).
Status: design + first backend increment landed. Prompt rewrites + promotion/verify-master
guard are the next increment (see §6 checklist). **Nothing here has been run** — no GPU in the
authoring environment; validate on a live round before trusting numbers.

## 0. The problem this fixes

From `ITERATIVE_LEARNING_REPORT.md`: across every backbone the loop *updates knowledge but
cannot update behaviour*. The agent records that branch probes mislead and that the gap is
class-specific, then keeps combing the same hyperparameter menu, because:

1. the **action set is behaviourally closed** — the reward-bearing path is `lab probe --set
   '{knob: value}'`, and the frozen-knob policy blocks the interesting levers;
2. a **diagnosis has no edge to an experiment** — a finding can only *veto* a knob, never
   *generate* an intervention;
3. the **instrument is dishonest** — a 5-epoch probe mints a 0.99 "ESTABLISHED" fact that the
   full run refutes (`belief.py` weights probe and full-run evidence equally);
4. the **win condition is a promoted number**, so understanding never looks like progress;
5. there is a **fabrication exit** — master can be edited with no confirm run behind it.

## 1. Design principles

- **The action set is code, not a knob menu.** An experiment already *is* an editable copy of
  `config/model/engine/data.py`. v2 makes a *novel coded intervention* the first-class action
  and demotes `--set` to "quick knob check." The agent derives what to try; the harness only
  validates and measures.
- **Every intervention is grounded in a finding.** You may not register a hypothesis that does
  not cite a measured finding. This is the diagnosis→intervention edge that was missing.
- **Evidence is weighted by how it was produced.** A probe is a hint; only a full run (or a
  diagnostic measurement) can establish a fact.
- **The unit of progress is a confirmed mechanism**, not only a promotion. A gate-blocked but
  *real* gain is an operator decision, surfaced — not a silent "no".
- **No result without a run behind it.** Master's code hash must trace to a completed confirm.

## 2. New object: the finding registry (`agent_state/findings.json`)

A **finding** is a measured, grounded observation — the output of `lab errors/curve/frontier/
analyze`, a dynamics reading, or a probe/confirm result — stated as a fact with its source.

```
lab finding new "head row-norm correlates 0.745 with per-class val accuracy; gap is
    class-specific, not global" --source analysis/errors.json --metric rownorm_acc_corr=0.745
lab finding show
```

Each finding: `{id: F1, text, source, metric, created}`. Findings are the *only* legal parents
of a hypothesis. This is what turns mistral's orphaned round-9 result into the thing that
*spawns* the next experiment instead of only ruling one out.

## 3. Grounding: a hypothesis must cite a finding

`lab hyp new "CLAIM" --from F1[,F3]` now **requires** `--from` naming registered findings and
stores them on the hypothesis (`findings: [...]`). `lab probe`/`lab confirm` refuse a `--hyp`
that has no findings. Bootstrapping (before any measurement exists) is possible with
`--from none`, which is *logged loudly* as an ungrounded hypothesis so it is visible in review.

Effect: the loop becomes **measure → finding → hypothesis(cites finding) → intervention →
probe → confirm**. A knob tweak with no finding behind it can no longer be registered, which is
exactly the behaviour main/mistral/Glimmer defaulted to.

## 4. Honest instrument: evidence weighting in `belief.py`

`belief.py test ID SEED RESULT_JSON [--source probe|full|diagnostic]` (default `probe` for a
branch result, `full` for a 40-epoch run — inferred from the result JSON's `epochs_done` when
the flag is omitted).

- **Posterior**: a probe result contributes **half its log-odds** (`weight 0.5`); full and
  diagnostic contribute full weight. A cheap probe can no longer swing the posterior to 0.95.
- **Status cap**: `ESTABLISHED` requires **at least one non-probe PASS**. Probe-only evidence
  caps at `inconclusive`, with the reason printed. This structurally kills the exact pathway
  that produced mistral's B7/B8 (0.9921 ESTABLISHED on a probe, then full run killed).
- The belief's result records now carry `source`, so the ledger shows how each fact was earned.

## 5. Win condition, operator routing, anti-fabrication (next increment)

- **Mechanism ledger**: a confirmed mechanism (belief ESTABLISHED on ≥1 full run, tied to a
  finding) is recorded as `kind: mechanism` and counted in `lab status` as the primary success
  metric — above `promote`. Combing knobs stops looking like progress.
- **Operator routing in `promote.decide`**: when a gain *clears the noise threshold on ≥2
  seeds* (i.e. it is real) but `Δgap > GAP_TOL`, emit `kind: operator_decision` and write a
  one-line flag into `NEXT.md` instead of a flat rejection. This is `main`'s correct behaviour,
  made automatic for all branches.
- **`lab verify-master`** (run at session start by both engines): assert master's
  `code_hash` equals the `code_hash` of a completed, non-killed `confirm` run in the ledger.
  If not, fail loudly — this makes the `diagnosis-first` hand-pasted recipe impossible.

## 6. Causal memory: `theory.md` + abstracting digest (next increment)

- Add `theory.md` (held under `Runtime/lab/`, like `facts.md`): the **current model of the
  bottleneck** — what binds, what is ruled out, and the single most informative next
  measurement. The prompt requires revising it each round; it is the object that carries a
  *theory* across resets, which the episodic `memory.md`/digest never did.
- The digest step must **abstract** ("late-LR family: futile across exp_5–9"), not reformat one
  block per experiment. Prompt instruction + a soft check that the digest is materially shorter
  than `memory.md`.

### Checklist

- [x] finding registry + `lab finding` command
- [x] hypothesis must cite a finding (`hyp new --from`); probe surfaces ungrounded
- [x] belief.py evidence weighting + ESTABLISHED requires a non-probe pass
- [x] `lab status` surfaces findings and probe→full agreement
- [x] confirmed-mechanism count shown as the primary success metric in `lab status`
- [x] `promote.decide` operator_decision routing (+ NEXT.md flag)
- [x] `lab verify-master` guard (command added; wire into engine session-start = optional)
- [x] noise rejection: 80% CI over per-seed deltas in `lab probe` (signal vs noise)
- [x] crash capture (`kind:crash` + log tail) + `lab crash show/resolve`, surfaced in status
- [x] harness-issue recording (`harness.py` wrapper + `lab issue`), surfaced in status
- [x] unfreeze path (`lab propose-unfreeze` + operator `unfrozen.json`), `--set` honours it
- [x] `theory.md` seeded; both prompts (claude-code **and** qwen) teach the v2 loop
- [ ] wire `lab verify-master` into both engines' session-start (fail-loud) — optional hardening
- [ ] abstracting-digest *enforcement* (currently prompt-instructed, not checked)
- [ ] validation round on a live GPU host (both modes)

### Significance redesign (increment 4/n)

The decision rule for "does the candidate beat master" is now two levels, each
tool on the axis it actually measures:

- **Eval/sampling noise** — `lab significance N` (new `src/analysis/significance.py`,
  CPU, modelled on errors.py): **McNemar** on per-sample val correctness (discordant
  pairs b,c — cancels the images both agree on) + a **paired val-set bootstrap** 80%
  CI on Δacc. One model each, no retraining, unbiased. A sub-EPOCHS run is reported
  as a HINT and cannot establish a belief. `mcnemar_p` is belief-testable.
- **Training/seed noise** — `promote.decide` now uses an **EWMA of the last epochs**
  as the per-run point estimate (not the single epoch-40 value) and requires the
  per-seed gain's **80% CI over seeds to exclude 0** (>=2 seeds, consistent sign).
- **Not conflated with the gap rule.** McNemar/CI answer "is it real?"; the gap rule
  (unchanged) answers "generalisation or memorisation?". MC-Dropout was rejected: it
  samples within one trained solution (and dropout is 0.0 here), so it cannot see
  seed-basin variance — the noise that actually caused the probe→full inversions.
- Both prompts teach the two-level rule; the per-epoch curve is never treated as
  independent samples (pseudo-replication).

Validated in isolation (no GPU/numpy here): McNemar b=70/c=170 → p=1.6e-10,
b=60/c=70 → p=0.43 (not significant); EWMA weights recent epochs. Needs a live
round to confirm val-index alignment and the CPU eval cost.

### Election + dashboard redesign (increment 5/n)

Stronger, cheaper promotion gate + the evidence dashboard (plan
`crispy-growing-finch`). 5-fold CV was rejected (5× cost; folds train on less
data → a biased, not-deployed model; CV conflates split+seed noise; eval noise
is not the bottleneck on a 10k val set). Instead:

- **Paired, common-seed election** — `promote.decide` compares `cand_s` EWMA vs
  the **matched** master seed (`utils.master_run_for_seed`: `master/run`=s0,
  `noise/full_s{k}`), cancelling shared seed variance; requires ≥2 seeds with
  consistent-sign positive deltas.
- **Fixed the k=2 CI flaw** — `utils.delta_ci` now builds a sample-SD Student-t
  interval (t=3.078 at k=2, not z=1.28) AND a known-σ normal interval (6-seed
  `noise.json` σ), reports the widest, and is significant only if **both** exclude
  0 — so an optimistic external σ can't rescue sign-flipping seeds.
- **McNemar wired into the gate** — promotion also requires a full-run
  `lab significance` record (`is_full`, `mcnemar_p<0.05`): eval-noise AND
  training-noise must both pass.
- **Sequential early-stop** — `cmd_confirm` auto mode runs seed 0, stops a loser,
  adds seeds only while the paired known-σ decision is undecided (cap 3).
- **Evidence dashboard** — `lab dashboard` assembles dynamics / gap / calibration /
  per-class / loss-landscape / significance into one view + `dashboard.json`; the
  agent reads it and updates `theory.md`, so the election is a consequence of a
  model, not a scalar threshold.
- **Loss-landscape probes** (new `src/analysis/{perclass_calibration,grad_noise,
  hessian_spectrum}.py`, standalone, reuse `errors.py` loaders) — also fix the
  prompt's references to these exact filenames, which previously **did not exist**.
  Wired as `lab calib | gradnoise | hessian | landscape`.
- Both prompts: MEASURE starts at `lab dashboard`; cheap no-retrain robustness
  (val-bootstrap, seeds); no CV. Leaderboard/tournament election remains future.

Validated in isolation: `delta_ci` sign-flip→not-significant, consistent→significant,
1-seed big→significant/small→not; `seed_of_run` parses `full_s{N}`; McNemar/EWMA math
(increment 4). New analysis scripts AST-only (no numpy/torch locally). **README
"For Claude Code" command list still needs the new commands added** (maintenance
contract) — pending. Needs a live round.

### Trajectory logging + scientist-of-structure reframe (increment 7–8/n)

**Logging** — a 12h run now produces a self-contained record for a fresh session:
`trajectory.jsonl` (hand-off, NOT in the agent's context) snapshots each round's
meta + causal state (theory.md, belief status, findings, master acc) + session/reset
events, in both engines; `promote_refused` and `precheck_failed` are now ledgered
(were stdout-only); `lab trajectory` renders it + the ledger into `trajectory.md`.
Complete record = `ledger.jsonl` + `trajectory.jsonl` + analysis JSONs + round commits.

**Scientist, not sampler** — honest audit: v2 is scientist-capable but still pulled
toward the val scalar. Fixes (framing + surfacing, no gate rewrite, since the data
already exists):
- `theory.md` schema now separates MODEL inductive biases, PROBLEM structure, the
  MISMATCH, ruled-out, and a next experiment stated as a PREDICTION of the mismatch.
- `lab dashboard` surfaces explicit **problem_structure** (superclass within/across
  error split, per-class spread, worst classes, top-k) and **model_structure** (NCM
  vs head, Fisher, CKA drift, Hessian sharpness, attn_entropy / branch_ratio /
  dead_channels) — all from signals `errors.py`/`dynamics.jsonl`/landscape already
  produce.
- both prompts: "you are a SCIENTIST of structure, not a knob search; explain the gap
  as a model<->problem mismatch; every experiment is a PREDICTION of a structural
  claim; trying settings without a structural reason is random search — stop."

Still open (bigger, needs a decision): fully inverting the gate so a val gain only
*corroborates* a pre-registered structural prediction (prompt framing gets ~80% of it
now). README command list still pending. Needs a live round.

### Context = weights: canonical K + update rule + policy + loss (increment 9/n)

Makes "learn by updating the context, not the weights" real and harness-enforced
(plan `crispy-growing-finch`, revised).

- **K = `agent_state/knowledge.json`** (new `src/knowledge.py`, standalone, modelled on
  belief.py): the canonical state — model_biases | problem_structure | mechanisms (each
  tied to a belief, status derived from it) | ruled_out (monotone) | open_questions |
  loss_history. Integrates ON TOP of beliefs.json/findings.json by id (no duplication).
- **Update rule (enforced)** — `lab know bias|problem|mechanism|ruleout|ask|resolve`
  validate against beliefs/findings, ruled_out is append-only, and every op re-renders
  theory.md. theory.md/facts.md/digest are now VIEWS of K, never the source — so a reset
  reloads K verbatim (lossless persistence; no recompression of the "weights").
- **Policy** — `lab next` = `rank_next(K)`: the most-informative open question (ruled-out
  excluded, ordered by info value). The agent derives the next step from K, not a free knob.
- **Loss** — `lab loss` / logged every round into loss_history + trajectory: unexplained =
  1 − Σ explains_error_frac over ESTABLISHED mechanisms. The learning curve. Convergence =
  loss stalled + churn 0 for N rounds -> claude-code auto-stops (`kind:converged`); qwen logs it.
- Both prompts: Orient = load K (`lab know show`/`lab next`/`lab loss`); UPDATE = `lab know`
  ops (K is your weights, you learn by updating it); the next step is the top of `lab next`.

Verified in isolation (no GPU): pure logic (loss 1.0->0.4 on ESTABLISHED, monotone ruleout,
rank_next excludes ruled-out + orders by info, mechanism status derived, render round-trips)
AND a full disk round-trip (load/update/save/render/log_loss: loss 1.0->0.5 as a belief is
established, loss_history persists, churn 0 at convergence). Both prompts render with the
K-loop. Needs a live round to confirm K converges over 12h and survives resets.

### What each listed problem maps to

| problem | mechanism |
|---|---|
| noise ruins reasoning | CI-over-seeds verdict; probes can't establish; 1-seed flagged |
| crash → register + move on | `kind:crash` + log tail + `lab crash`; status blocks a clean stop; prompts say fix+rerun |
| harness failures unrecorded / untouchable | `harness.py` logs uncaught exceptions; `lab issue`; status surfaces; prompt says "harness can be wrong" |
| can't stretch the action set | grounding (finding→hypothesis) + "intervention is code, not a knob" in prompts + `propose-unfreeze` negotiates the frozen wall |

## 7. Two-mode parity

Every prompt change lands in **both** `build_system_prompt()`/`build_brief()` (claude-code) and
`build_qwen_system()`/`build_qwen_episode()` (qwen/mistral) in `src/prompt.py`. Every new lab
command is in `COMMANDS` (shared by both). `belief.py` is standalone and shared. No mode-specific
science logic.
