# Memory digest — memory.md compressed at session start (Session 8, Round 1)

Source: memory.md (append-only, ~945 lines). This digest is the working knowledge of past
experiments; memory.md remains the full record. Current state: master 68.56 (code 9916ca44817c),
0 open hypotheses, beliefs B1-B5 all INCONCLUSIVE. ALL THREE measurement frameworks are COMPLETE
(errors ✓, curve ✓, frontier ✓). The frameworks are MEASURE steps (decompose "why not 90%" into
representation/data × budget × knobs); winners go through probe → confirm → promote only. With the
frontier consumed, the STOP condition ("nothing left to test within the rules") is MET again — STOP
re-touched at lab root; open questions in NEXT.md.

## Experiments (16 total: 1 win, 11 losses, 2 killed-dropped, 2 stale dirs)

- exp_1 input normalization (CIFAR mean/std in to_input): pred +2..+4; got Δ-0.06 (neutral).
  REFUTED. Per-channel norm is a no-op here.
- exp_2 LR 1e-3→2e-3 (no clip): pred +1..+3; got Δval +1.71 but Δgap +1.69. PARTIAL — val gain
  real, fails the gap rule. Started the LR frontier.
- exp_3 LR 2e-3 + PCT_START 0.5: KILLED ep20 twice. DROPPED (no valid data).
- exp_4 LR 2e-3 + PCT_START 0.6: KILLED ep20. DROPPED. PCT_START>0.3 at 2e-3 consistently killed.
- exp_5 LR 1.5e-3 + PCT_START 0.3 + GRAD_CLIP 1.0: pred Δval +0.5..+1.0, Δgap ≤+0.5; got
  Δval +1.54, Δgap +0.41. PROMOTED (round 2): 66.95→68.49. H2 confirmed. Clip + moderate LR =
  flat-minima regime: the val gain nearly persists while the gap stays in tolerance.
- exp_6 PCT_START 0.3→0.2: pred +0.5; got Δval -1.0, Δgap +0.63. REFUTED. Earlier peak (ep8)
  hurts: less time learning at moderate LR outweighs extra annealing. 0.3 is the sweet spot.
- exp_7 ATTN_SCALE_BY_HEAD_DIM True→False (cooler attention, scale 0.088 vs 0.177): pred Δval
  ≥+0.3; KILLED ep25, val 58.1, 1-3 pts below master from ep19. REFUTED. Near-uniform softmax →
  severe UNDERFIT. The model NEEDS sharp/standard attention.
- exp_8 HEAD_DIM 32→16 (2x heads, param-neutral, warmer scale 0.25): pred Δval ≥+0.4, Δgap ≤+0.4;
  got Δval -0.1, Δgap +1.42. REFUTED. Extra attention expressiveness went into FITTING
  (train_clean +1.3), val flat. Do NOT add attention capacity.
- exp_9 BN_MOMENTUM 0.01→0.1: pred Δval ≥+0.2; got Δval -0.41, Δgap +0.74. REFUTED. Fresher
  running stats = noisier at eval. BN momentum is eval-time-only (weight trajectory seed-identical).
- exp_10 AdamW betas (0.9,0.999)→(0.9,0.95): pred Δval ≥+0.3; got Δval -0.62, Δgap +0.57.
  REFUTED. Noisier 2nd moment → aggressive fitting → overfit. Keep (0.9,0.999); the long-window
  2nd moment acts as a stabiliser.
- exp_11 LR 1.75e-3 + GRAD_CLIP 1.0: pred Δval +0.1..+0.2; got seed0 +0.07/Δgap+0.48, seed1
  +0.28/Δgap+0.46. PROMOTED (round 9, both-seeds-beat-master path): →68.56. H8 confirmed.
  THE ONLY WIN. Clip 1.0 is the enabler that keeps the gap in tolerance at the higher LR.
- exp_12 random erasing / CutOut (8-14px box, prob 0.5, in data.augment): pred Δval ≥+0.3;
  KILLED ep27, val 60.6, gap 6.98. REFUTED. Erasing REMOVES info; the model is info-hungry →
  UNDERFIT (train_clean AND val fell together, small gap). Removal ≠ replacement (contrast cutmix,
  which keeps information).
- exp_13 BN_MOMENTUM 0.01→0.005: pred Δval ≥+0.1; KILLED ep27, val 59.3. REFUTED. Staler running
  stats (~200-step EMA) degrade eval-mode normalization while weights still move mid-training.
  Optimum ~0.01 (0.1 too noisy, 0.005 too stale).
- exp_14 BLOCK_CHANNELS →[64,128,160,160] (+26% params, 4.70M): pred Δval ≥+0.2; KILLED ep24,
  val 55.59, gap 5.0. REFUTED. train_loss HIGHER (2.95 vs 2.89) + underfit: the larger model is
  UNDERTRAINED in the fixed 40-ep schedule. ADD capacity hurts.
- exp_15 BLOCK_LAYERS [2,3,2,1]→[2,2,2,1] (-15% params, 3.17M): pred Δval >0; got Δval -0.66
  (>> seed-Δ 0.31, a REAL loss), Δgap -0.52. REFUTED. Converges FASTER early (ep20 +4.4) but hits
  a LOWER ceiling; master overtakes by ep28 and stays ahead. REMOVE capacity hurts. Capacity is
  CLOSED BOTH WAYS — 3.74M is the capacity↔schedule sweet spot.
- exp_16 LR 2e-3 + GRAD_CLIP 1.0 (the last untested LR combo): pred Δval +0.15; got Δval -0.10,
  Δgap +1.03 (2x the +0.5 tolerance). REFUTED. The gap-vs-LR extrapolation was WRONG (the gap
  cliff is non-linear); clip helps but cannot rescue 2e-3. LR 1.75e-3 is the HARD ceiling, now
  proven with data, not extrapolation.

## Audit rounds 21-26 — consolidation at 5+ evidence levels (SUPERSEDED by the frameworks, then re-confirmed)
- R21 (behavioural/per-class): worst classes = fine-grained animals (seal 0.28, otter 0.34, bear
  0.38, mouse 0.40); best = distinct objects (road 0.97, skunk 0.94). Typical CIFAR-100 shape,
  NO pathology. Late dynamics: val flat ~68.5 over 6 ep, LR 1.56e-8 @ep40 = FULLY CONVERGED;
  mean_conf 0.51 < acc 0.68 = UNDERCONFIDENT (well-regularised, not memorising).
- R22 (code): OneCycleLR (max 1.75e-3, pct_start 0.3, div 25 → init 7e-5, final_div 5000 →
  1.4e-8); FINAL_DIV_FACTOR below noise floor (UNTESTABLE); DIV_FACTOR not promotable. Loss =
  standard CE vs mixed/smoothed targets → nothing to fix. SGD rejected (slower convergence wrong
  for frozen 40-ep schedule; OneCycle tuned for AdamW; HARNESS_RESUME assumes AdamW moments).
- R23 (internals): grads well-conditioned, upd_ratio ~1e-4 all layers (converged), dead_frac 0.0
  every layer (init can't help), attn entropy 0.64-0.90 healthy. Ceiling is GENUINE
  capacity/schedule, NOT a fixable internal defect.
- R25 (harness mechanics): train.py is not file-level-frozen but the code_hash gate rejects a
  train.py-only change; EMA/SWA/TTA expected gain (+0.07-0.2) below the 0.62 bar anyway.
- R26: re-confirmed. (These rounds concluded "LAB DONE / STOP"; the S7 frameworks re-opened a
  measurement axis, which is now fully consumed — STOP holds again.)

## Rounds 28-96 + Session 2 Rounds 1-22 (~91 rounds): health checks only
Master INTACT each round; nothing fired (knob-fishing, negative EV vs the 0.62 bar). Operator
decision pending: STOP vs authorize relaxing a frozen constraint (EPOCHS = only material gain).

## Session 3-6: STOP written/removed/re-written 4x (pattern: harness removes STOP at each
session start; re-evaluate from scratch each fresh session). The S7 frameworks re-opened the axis;
now consumed, so STOP holds again (Session 8).

## Session 7-8: measurement frameworks "why not 90%?" — errors ✓, curve ✓, frontier ✓ (ALL COMPLETE)
- S7R1 `lab errors` (fw3, CPU, via wrapper analysis/errors_run.py — canonical errors.py has 2 bugs:
  uint8 input + superclass typo): top-1 67.82 / top-3 86.52 / top-5 91.44 / top-10 95.84 (5000 val,
  state.pt). NCM 66.02 ≈ head 67.82 (Δ-1.8), Fisher 0.6 → head NOT the bottleneck; features coarse
  for top-1 BUT top-10 ≥ 90 → info IS in features. CKA ep20→final 0.6465. Noise audit: 5% top-loss
  tail (250/5000) 100% consistently wrong at ALL ckpts; val_ceiling_estimate 100.0 but formula
  INVERTED (broken — ignore); interpretable ceiling ~95 > 90. Superclass coverage 65%, within-super
  err 43.3%, top err superclasses aquatic_mammals 130 / people 128. → B1 (H-data-ceiling).
- S7R2 `lab curve` (fw1, GPU, 4 runs ~22 min): STEPS axis fit DEGENERATE (sse 3086, c pinned at grid
  bound 0.05, asymptote 532% impossible; short-run anchors OFF master trajectory — ep10 27.22 vs
  24.01, ep20 48.03 vs 45.61) → "H-budget plausible, B*=114.9ep, val@4x 97.27" UNRELIABLE. Direct:
  slope@ref 0.18 pts/ep. DATA axis fit TRUSTWORTHY (c pinned 1.0, sse 0.46; 3 monotonic points
  7.5k/15k/30k → 34.4/56.3/68.6): asymptote 79.51 < 90 → H-ceiling: more data helps a lot (val@4x
  76.7) but saturates below 90 → recipe/capacity binds. Lab trains 300/class (30k); CIFAR-100 has
  500/class; fit predicts ~73.9 at 50k — TRAIN_IMAGES_PER_CLASS FROZEN. → B2 (H-budget-steps),
  B3 (H-budget-data), B4 (H-ceiling-data).
- S8R1 `lab frontier` (fw2, GPU, 9 cells ~20 min, measured in interrupted S7R3, consumed in S8R1):
  aug × WD factorial, 5-ep paired probes from ep20. Master cell a1.0_w0.1: val 58.51, train_clean
  65.49, gap 6.98. PEAK a0.5_w0.01: val 59.44 (+0.93), train_clean 67.51 (+2.02), gap 8.07 (Δgap
  +1.09). aug axis MONOTONIC (less aug → more fit AND more val, bigger gap: val 59.29→58.51→56.87
  for a0.5→a1.0→a2.0 at wd 0.1). wd axis FLAT within noise (w0.01 ≈ w0.1); w0.5 COLLAPSES (underfit).
  Pareto front = [a0.5_w0.01] only. HARNESS BUG #4: the a0.0 corner CRASHES (timm Mixup asserts
  alpha>0; default grid --aug 0,0.5,1,2 includes an unrunnable value) → least-augmented corner
  UNMEASURABLE (needs frozen train.py edited). Only H-knobs-exhausted FIRED (peak beside master,
  knobs trade bias↔variance, structural); H-variance NOT fired (margin +0.93 < floor 1.56); H-bias
  NOT fired (train_clean varies 55.85-67.51, not capped). → B5 (H-knobs-exhausted, peak_margin<1.56,
  PASS, posterior 0.819, inconclusive).
- Beliefs (ALL 5 inconclusive — none is a fact): B1 data-ceiling<90 (0.50, broken metric);
  B2 H-budget steps val@4x>75 (0.928, degenerate fit — unreliable); B3 H-budget data val@4x>75
  (0.900, pass 76.68); B4 H-ceiling data asymptote<90 (0.855, pass 79.51); B5 H-knobs-exhausted
  peak_margin<1.56 (0.819, pass 0.93). Honest priors in registration notes.
- FULL DECOMPOSITION ("why not 90%"): information IS in the features (top-10 95.8) but NOT
  top-1-separable (NCM≈head, Fisher 0.6) → representation coarse for top-1; head is NOT the
  bottleneck; data axis saturates ~79.5 < 90 → recipe/capacity binds; regularization knobs only
  trade bias↔variance, val flat within noise → structural. The model is FIT-LIMITED / at its
  capacity ceiling; ~5% consistently-wrong tail → mislabel/ambiguity (interpretable ceiling ~95 > 90,
  so data-ceiling-below-target NOT supported). Consistent with the capacity/schedule diagnosis.

## Mechanisms that SURVIVED (the winners)
- LR 1.75e-3 + GRAD_CLIP 1.0 + PCT_START 0.3 = the promoted recipe (exp_5 → exp_11). Clip trims
  spikes and holds the gap ≤+0.5 at moderate LR; the LR frontier peaks at 1.75e-3.
- Sharp/standard attention (ATTN_SCALE_BY_HEAD_DIM=True, HEAD_DIM=32) — the model needs it.
- BN_MOMENTUM 0.01 — the balance between noisy (0.1) and stale (0.005).
- AdamW betas (0.9, 0.999) — the long-window 2nd moment stabilises the short run.
- 3.74M params exactly matched to the 40-ep schedule (the capacity↔schedule sweet spot).

## Ruled OUT (do NOT retry)
- LR past 1.75e-3 (2e-3: val FALLS, gap +1.03 even with clip, +1.69 no-clip). LR below 1.5e-3
  (flat frontier, gap grows). PCT_START (0.2 → -1.0; >0.3 at 2e-3 → killed).
- Capacity BOTH ways (add → underfit exp_14; remove → lower ceiling exp_15). BLOCK_CHANNELS /
  STEM / layers / sub-ratios (EXPANSION/MLP/SQUEEZE) are the same closed axis.
- Attention capacity (HEAD_DIM → gap, not val) and sharpness (cooler → underfit).
- Occlusion/removal augmentation (exp_12: the model is info-hungry; erasing underfits).
- Regularization knobs as a val lever (frontier: aug×wd only trade bias↔variance, val flat within
  noise; less aug raises train_clean+val but widens gap > tolerance; wd 0.5 underfits).
- BN_MOMENTUM both directions; AdamW betas; input normalization; loss fn (nothing to fix).
- Optimizer switch (expected negative); weight init (dead_frac 0.0 + converged → no mechanism).
- DIV_FACTOR / FINAL_DIV_FACTOR (below noise floor / flat frontier — untestable or not promotable).
- EMA/SWA/TTA (code_hash gate + lab rules; expected gain below the bar regardless).
- GRAD_CLIP 0.5 (slower convergence hurts a schedule-limited model) / 2.0 (≈ removing the clip →
  gap blowup).

## Key measurement facts
- Probe floor ±1.56 pts (branch 20, 5 ep, paired rms 0.521 over 6); full-run seed Δ 0.31;
  promotion: mean Δval > 0 AND Δ > 0.62 single-seed (or the both-seeds-beat-master path) AND
  Δgap ≤ +0.5.
- 2 GPU DDP, ~22s/epoch, full run ~12.2 min. KILL_FROM_EPOCH=20, KILL_PATIENCE=3, KILL_MARGIN=1.0
  (vs the master curve). Probe underpowered for effects < 1.56 → go straight to full confirm.
- metrics.json val_acc is percent; final_val_acc = last-epoch val (the decision metric).
- Do NOT judge before epoch 35 (runs cross over late).
- exp_1..4 dirs remain "UNPROBED" in `lab status` — stale vs the current master; ignore/reuse.
- FROZEN: WD 0.1, STOCHASTIC_DEPTH 0.2, MLP/ATTENTION dropout 0, MIXUP_*, CUTMIX_ALPHA,
  LABEL_SMOOTHING 0.1, JITTER, BATCH_SIZE, EPOCHS, TRAIN_IMAGES_PER_CLASS, all data keys.
  NOT FROZEN: BASE_LEARNING_RATE, PCT_START, DIV_FACTOR, FINAL_DIV_FACTOR, GRAD_CLIP,
  BLOCK_CHANNELS, STEM_CHANNELS, BLOCK_LAYERS, SQUEEZE/EXPANSION/MLP ratios, BN_MOMENTUM,
  ATTN_SCALE_BY_HEAD_DIM, HEAD_DIM, STRIDES, PARTITION_SIZES.
- S7/S8 harness bugs (canonical analysis/ scripts — do NOT edit): (1) errors.py uint8 input +
  superclass typo → wrapper analysis/errors_run.py fixes both in-memory; (2) curves.py steps fit
  degenerates; (3) errors.json val_ceiling_estimate formula inverted; (4) frontier.py a0.0 corner
  crashes (timm Mixup asserts alpha>0). Report to operator.
- The ONLY material-gain paths within old rules: relax EPOCHS or TRAIN_IMAGES_PER_CLASS (operator
  decision) → re-base the cached control → re-open the capacity/data axis. Framework winners (if
  any) go probe → confirm → promote; frozen knobs need operator unfreezing first.