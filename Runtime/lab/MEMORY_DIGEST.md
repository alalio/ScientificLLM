# MEMORY_DIGEST (rewritten round 7; ≤300 lines; compresses memory.md)

## One-line state
master val 66.87 (gap 11.21). The only lever that lifts val (peak LR, +1.9)
is GAP-BLOCKED (Δgap +0.84 > 0.5). Capacity hurts. Knobs + tail-LR exhausted.
Recipe is at its ceiling within the frozen generalisation knobs + gap rule.

## Experiments (question → prediction → result → conclusion)

### R4 tail-LR probe (H1 vs H2) [probe 1230-150416]
- Q: is the flat val tail an LR-anneal artifact? P: d_val>1.89 if yes.
- R: FINAL_DIV_FACTOR 5000→50 (tail LR ~100x), ep30 branch, 10ep, 2 seeds →
  d_val -0.04/-0.01, d_gap 0.06. WITHIN NOISE.
- C: tail LR is NOT the constraint; plateau is structural. B2 ESTABLISHED
  (0.998), B1 inconclusive (0.13). H1 ruled out.

### R4 frontier (framework 2) [B3]
- Q: gap variance or bias? 9 aug×wd cells, 5-ep paired probes from ep20.
- R: peak a0.5_w0.01 val 58.16 vs master cell 56.77 → +1.39 < floor 1.89.
- C: regularisation knobs exhausted. B3 ESTABLISHED (0.970). Lower aug+wd
  raises train_clean AND val (Pareto) but within noise. wd 0.5 hurts (bias).

### R5 capacity test (H3 vs H4) [exp_2 confirm s0]
- Q: does 1.5x width lift val (H3) or widen gap w/ val flat (H4)?
- R: BLOCK_CHANNELS→[96,192,192,192], full run → KILLED ep23, val 52.15. NOT
  diverged: on par thru ep18, then ~2-3 pts behind master from ep20 (ep20 49.2
  vs 52.8) with WIDER gap (6.3 vs 4.8). Kill guard = genuine lag (val >1.0 below
  master curve, 3 ep, from ep20).
- C: wider model generalises WORSE → leans H4 (generalisation-limited; more
  capacity → more memorisation). B4/B5 inconclusive (1 seed, killed). H3 not
  supported.

### R6 peak-LR test (H5 vs H6) [exp_3 confirm s0+s1]
- Q: does 2x peak LR lift val (H5) or flat+wider gap (H6)?
- R: BASE_LEARNING_RATE 2e-3 → s0 68.65 (Δ+1.78, d_gap+0.58); s1 68.89
  (Δ+2.02, d_gap+1.09). val gain REAL; gap cost REAL.
- C: peak LR is the one lever that lifts val (+1.9) but lifts train_clean MORE
  (+2.5) → Δgap+0.84 > 0.5 → NOT promotable. B6 ESTABLISHED (0.996), B7
  ESTABLISHED (0.995). H5 supported, H6 refuted.

### R6 sweet-spot (H7) [exp_4 confirm s0]
- Q: does 1.5x (1.5e-3) land between — val>0.84 AND d_gap≤0.5?
- R: 67.77 (Δ+0.90), d_gap +0.84 (>0.5). FAIL.
- C: H7 refuted. Gap cost ~constant (~0.84) across the LR ladder, NOT
  proportional to bump. No promotable peak-LR point. B8 inconclusive (0.540).

### R7 gap-trajectory diagnosis (MEASURE only, this round)
- Q: where does the 2e-3 Δgap accumulate — mid-training (intrinsic) or tail?
- R: per-epoch gap master vs exp_3: d_gap small thru ep20 (-0.9..+0.5), builds
  ep25 +0.5, ep30 +1.2, ep34 +1.2, ep38-40 +0.6/+1.0. Present from ~ep25.
  val AND train_clean still rising at ep40 in every run (under-trained).
- C: gap tax is INTRINSIC memorisation from faster optimisation, baked in by
  mid-training. A tail anneal would freeze, not remove, it.

## Surviving mechanisms
- master: final_val_acc 66.87, best 66.87@ep40, gap 11.21, code 539fc780b93b.
  3.74M params. train_clean plateaus ~78%, val ~66.9%. Both still rising @ep40.
- Noise: probe floor ±1.89 (branch20, 5ep, paired rms 0.629 over 6); full-run
  seed Δ 0.42; promotion threshold = max(0.6, 2·seedΔ) = 0.84; GAP_TOL 0.5.
- Promotion rule (promote.py): mean Δ>0 AND mean Δ>0.84 unless 2 seeds both beat
  master; AND mean tail_gap Δ ≤ +0.5. tail_gap = mean(train_clean−val) last 3 ep.
- Kill guard (tools.py): val >1.0 pt below master's curve for 3 consecutive ep
  from ep20 → KILLED. exp_2 hit this genuinely.
- Controls: 539fc780b93b_f20_e5_s0. ckpt_ep20.pt + ckpt_ep30.pt exist → probes
  from 20 or 30 allowed. Scheduler REBUILT from config on resume → LR/schedule
  edits take effect from a branch point; ARCH changes cannot branch.
- 2 GPUs (DDP), ~32 s/epoch, ~22 min/full run, ~11.5 min/seed confirm.
- Editable: BASE_LEARNING_RATE, PCT_START, DIV_FACTOR, FINAL_DIV_FACTOR,
  GRAD_CLIP, STEM/BLOCK_CHANNELS, BLOCK_LAYERS, STRIDES, PARTITION_SIZES,
  HEAD_DIM, SQUEEZE/EXPANSION/MLP_RATIO, BN_MOMENTUM, ATTN_SCALE_BY_HEAD_DIM.
  Frozen: data, EPOCHS, WEIGHT_DECAY, JITTER, MIXUP_*, CUTMIX_ALPHA,
  LABEL_SMOOTHING, STOCHASTIC_DEPTH, MLP/ATTENTION_DROPOUT, DECAY_NORM_WEIGHTS.

## Ruled out
- H1 tail-LR artifact: tail-LR probe within noise (B2 ESTABLISHED).
- H-head (head binds): NCM ≈ head (−1.9), top10 95.7 ≫ top1 66.9 (errors.json).
- H-data-ceiling "tail is mislabels": tail hard-but-learnable, ceiling ~100.
- Regularisation knobs: frontier peak +1.39 < floor (B3 ESTABLISHED).
- H3 capacity/representation: wider model generalises WORSE (exp_2, killed,
  wider gap from ep20). Leans H4 generalisation-limited.
- Promotable peak-LR point: gap cost ~constant ~0.84 across 1.5x/2x ladder.
- Tail-anneal fix for the gap: gap builds from ep25, not tail-only (R7).

## Open questions / next
- The recipe is at its ceiling within the rules: the val gain (+1.9 from peak
  LR) is real but comes from fitting more (memorisation), which the gap rule
  correctly blocks. No generalisation lever is editable (all frozen).
- Untested-but-weakly-motivated editable knobs: GRAD_CLIP, BN_MOMENTUM,
  PCT_START, DIV_FACTOR, ATTN_SCALE_BY_HEAD_DIM, arch (BLOCK_LAYERS/STRIDES/
  HEAD_DIM). These affect optimisation speed / fitting, NOT generalisation, so
  under the gap rule + H4 they are unlikely to produce a promotable gain.
  Probing them without a measurement-explaining hypothesis = tuning (forbidden).
- If the gap rule were relaxed (or generalisation knobs unfrozen), peak LR 2e-3
  (+1.9 val) would be the obvious promote. That is an operator decision.