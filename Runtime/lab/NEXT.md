# Next action

STOP — the recipe is at its ceiling within the rules (round 7 diagnosis).

## Why STOP (evidence, all ESTABLISHED or measured this round)
- The only lever that lifts val is peak LR (2e-3: +1.9 val, 2 seeds, B6 ESTABLISHED),
  but it lifts train_clean MORE → Δgap +0.84 > 0.5 (B7 ESTABLISHED) → NOT promotable.
- The gap cost is INTRINSIC memorisation: it builds from ~ep25, not a tail artifact
  (R7 gap-trajectory), so no tail-targeted change removes it.
- Capacity hurts generalisation: 1.5x-width model was ~2-3 pts behind master from ep20
  with a WIDER gap (exp_2, killed by the guard) → leans H4, refutes H3.
- Tail-LR exhausted (B2), aug/wd knobs exhausted (B3), all generalisation knobs FROZEN.
- R7b (dynamics): model is stable (no instability → GRAD_CLIP unmotivated) and
  generalisation-limited (gradients present but 100x tail-LR doesn't lift val).
- Remaining editable knobs (PCT_START, DIV_FACTOR, GRAD_CLIP, BN_MOMENTUM, arch,
  ATTN_SCALE) are optimisation/fitting levers with NO measurement-explaining
  hypothesis → probing them is tuning, which the rules forbid.

## Open questions for the operator (would change the conclusion)
1. GAP RULE: the peak-LR gain (+1.9 val, 68.65-68.89 vs 66.87) is a REAL val
   improvement, blocked only because train_clean rose more (Δgap +0.84). The rule
   reads this as "fitting more, not generalising better." If the operator relaxed
   GAP_TOL (or judged the val gain genuine), exp_3 would promote. This is a policy
   call, not a measurement.
2. FROZEN GENERALISATION KNOBS: mixup/cutmix/wd/dropout/stoch-depth are frozen. The
   frontier's peak direction (lower aug+wd) lifted val +1.39 (within noise) AND widened
   the gap +0.71 — same memorisation direction. Unfreezing + tuning these is the only
   surface that could plausibly raise val, but it is outside the current rules.
3. BUDGET: the model is under-trained (val + train_clean rising at ep40; curve needs
   ~122 ep for 90%). EPOCHS is frozen at 40. More epochs would help but are not allowed.
4. UNTESTED KNOBS: PCT_START/DIV_FACTOR/GRAD_CLIP/BN_MOMENTUM/arch/ATTN_SCALE were never
   probed. They are unlikely to help (optimisation/fitting, not generalisation) but a
   broader search is possible if the operator overrides the no-tuning rule.

## If resumed
- Do NOT re-run exp_2/exp_3/exp_4 (done, logged). Do NOT re-probe tail-LR or the
  aug/wd frontier (exhausted). The next action requires an operator decision on
  open questions 1-4 above; there is no measurement-motivated probe left.