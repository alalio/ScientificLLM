# Experiment log (append-only)

Reconstructed in round 7 from agent_state/ledger.jsonl + beliefs.json (the
file was empty through round 6). Entries below are the authoritative record
of every probe/confirm; the digest in MEMORY_DIGEST.md compresses them.

## R4 — tail-LR probe (H1 vs H2)  [probe 1230-150416]
- Question: is the flat master val tail (ep35-40) an LR-anneal artifact?
- Setup: FINAL_DIV_FACTOR 5000->50 (tail LR ~100x), branch ep30, 10 epochs,
  seeds 0,1, paired vs cached master control. Code 66275af27f77.
- Prediction (H1 anneal-artifact): d_val_acc_last3 > floor 1.89.
- Result: d_val_acc_last3 = -0.04 (s0), -0.01 (s1); d_gap_last3 0.06. WITHIN NOISE.
- Beliefs: B1 (tail-LR lifts val) inconclusive post 0.13; B2 (plateau
  structural, d<0.95) ESTABLISHED post 0.998. H2 confirmed.
- Conclusion: tail LR is NOT the constraint. The ep31-40 plateau is structural
  (recipe/capacity), not an anneal artifact. Ruled out: H1.

## R4 — frontier (framework 2, aug x wd factorial)  [B3]
- Question: is the gap variance or bias? 9 cells, 5-ep paired probes from ep20.
- Result: grid val 55.13-58.16; peak a0.5_w0.01_s0 val 58.16 train_clean 65.91;
  master cell a1.0_w0.1_s0 val 56.77. peak - master = +1.39 < floor 1.89.
- B3 (knobs exhausted, peak_minus_master < 1.89) ESTABLISHED post 0.970.
- Conclusion: regularisation knobs (frozen for probe --set) exhausted at this
  resolution. Lower aug+wd raises BOTH train_clean and val (Pareto direction)
  but within noise. wd 0.5 hurts train_clean everywhere (bias side).

## R5 — capacity test (H3 vs H4)  [exp_2, confirm seed 0]
- Question: does ~1.5x width lift val (H3 representation-limited) or widen the
  gap with val flat (H4 budget/generalisation-limited)?
- Setup: BLOCK_CHANNELS [64,128,128,128]->[96,192,192,192], full 40-ep run.
  Code a71308e93954.
- Result: KILLED at ep23 (epochs_done 23/40), final_val_acc 52.15. NOT diverged:
  the wide model was ON PAR with master through ep18 (ep8 18.5 vs 16.2, ep10
  27.0 vs 25.1) then fell ~2-3 pts behind from ep20 (ep20 49.2 vs 52.8, ep22
  52.1 vs 54.8) with a WIDER gap (ep20 gap 6.3 vs master 4.8). Kill guard:
  val >1.0 pt below master's curve for 3 consecutive epochs from ep20 (KILL_
  FROM_EPOCH 20, PATIENCE 3, MARGIN 1.0) — a genuine lag, not a false kill.
- Beliefs: B4 (delta>0.84) inconclusive post 0.653 (tested value -2.73);
  B5 (d_gap>0.5) inconclusive post 0.653 (tested value 0.38).
- Conclusion: capacity is NOT representation-limited in a way that helps — the
  wider model generalises WORSE (wider gap, lower val) from ep20. Leans H4
  (generalisation-limited: more capacity -> more memorisation). Inconclusive
  (1 seed, killed) but the trajectory is a clean signal against H3.

## R6 — peak-LR test (H5 vs H6)  [exp_3, confirm seeds 0+1]
- Question: does a 2x peak LR lift val (H5 under-trained/LR-limited) or leave
  it flat with a wider gap (H6 recipe-limited)?
- Setup: BASE_LEARNING_RATE 1e-3 -> 2e-3, full 40-ep runs. Code ac87c4b81fdb.
- Result: s0 final 68.65 (Δ+1.78, d_gap +0.58); s1 final 68.89 (Δ+2.02,
  d_gap +1.09). val gain REAL (> floor, both seeds). gap cost REAL (both >0.5).
- Beliefs: B6 (delta>0.84) ESTABLISHED post 0.996; B7 (d_gap>0.5) ESTABLISHED
  post 0.995. H5 supported (val lifts), H6 refuted (val is NOT flat).
- Conclusion: peak LR is the one lever that lifts val (+1.9). But it lifts
  train_clean MORE (+2.5) -> Δgap +0.84 mean > 0.5 limit -> NOT promotable.
  The gain "comes from fitting more, not generalising better" (promote.py).

## R6 — promotable-LR sweet spot (H7)  [exp_4, confirm seed 0]
- Question: does a 1.5x bump (1.5e-3) land between — val>0.84 AND d_gap<=0.5?
- Setup: BASE_LEARNING_RATE 1.5e-3, full 40-ep run, seed 0.
- Result: final 67.77 (Δ+0.90, just over the 0.84 bar), d_gap +0.84 (>0.5).
- Belief: B8 (d_gap<=0.5) inconclusive post 0.540 (tested value 0.84, FAIL).
- Conclusion: H7 refuted by data — the gap cost is ~constant (~0.84) across the
  LR ladder (1.5x: +0.84; 2x: +0.58/+1.09), NOT proportional to the bump. There
  is no promotable peak-LR point. val gain +0.90 at 1.5x is a poor trade.

## R7 — gap-trajectory diagnosis (this round, MEASURE only)
- Question: where does the 2e-3 Δgap cost accumulate — mid-training (intrinsic)
  or tail (fixable by a tail anneal)?
- Method: per-epoch gap = train_clean - val, master vs exp_3 s0/s1 (read from
  metrics.json; no new training).
- Result: d_gap(exp3 - master) is small through ep20 (-0.9..+0.5), then builds
  steadily: ep25 +0.5/+0.3, ep30 +1.2/+0.8, ep34 +1.2/+1.3, ep38-40 +0.6/+1.0.
  The cost is present from ~ep25 and grows through the second half — NOT a
  tail-only artifact. Both val AND train_clean are still rising at ep40 in every
  run (model under-trained).
- Conclusion: the gap tax is INTRINSIC memorisation from faster optimisation,
  baked in by mid-training. A tail-targeted change (harder FINAL_DIV_FACTOR
  anneal) would freeze, not remove, it. Combined with exp_2 (capacity hurts)
  and B2/B3 (tail-LR + knobs exhausted): the recipe is at its ceiling within
  the frozen generalisation knobs + gap rule. The editable surface (schedule
  shape, GRAD_CLIP, BN_MOMENTUM, capacity) affects optimisation speed / fitting,
  not generalisation — so it cannot satisfy the gap rule (which demands gains
  from generalising, not fitting).

## R7b — optimisation-geometry check (this round, MEASURE from dynamics.jsonl)
- Question: is the model in a sharp/unstable-minima regime (which would motivate
  a flatness lever like GRAD_CLIP), or frozen-but-stable (ceiling)?
- Method: read master/run/dynamics.jsonl (grad_mean, upd_ratio, losses, ECE per
  epoch; no new training).
- Result: grad norms FLAT across training (stem ~1.2, head ~0.4 at ep40) → NO
  instability/divergence, so GRAD_CLIP (a stability tool) is not motivated.
  upd_ratio collapses 0.05→1e-4 as LR→0: the model is FROZEN by the anneal, not
  converged (gradients still present). BUT B2 already showed a 100x tail-LR bump
  does NOT lift val → the binding constraint is generalisation, not optimisation
  speed. train_clean_loss 0.99 vs val_loss 1.35 (memorisation); val_ece
  0.03→0.17, val_mean_conf→0.50 (miscalibration from memorising).
- Conclusion: confirms the ceiling. The model is generalisation-limited and
  stable; the optimisation surface (LR/GRAD_CLIP/schedule) cannot yield a
  promotable (generalisation) gain. No new experiment is measurement-motivated.