# Memory digest — memory.md compressed at session start (Session 6, Round 1)

Source: memory.md (856 lines, append-only log). This digest is the working knowledge of the
experiments; memory.md remains the full record. Current state: master 68.56 final (code
9916ca44817c), 0 open hypotheses, belief registry empty. STOP pattern (confirmed 3x): written in
Session 3 R1, removed by the harness at each subsequent session start (S4, S5, S6), re-evaluated
and re-written each time — the condition "nothing left to test within the rules" has held every
session; each fresh session must re-evaluate it from scratch.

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

## Audit rounds 21-26 — consolidation at 5+ evidence levels; no experiments fired
- R21 (behavioural/per-class): worst classes = fine-grained animals (seal 0.28, otter 0.34, bear
  0.38, mouse 0.40); best = distinct objects (road 0.97, skunk 0.94). Typical CIFAR-100 shape,
  NO pathology, NO targeted fix. Late dynamics: val flat ~68.5 over 6 ep, LR 1.56e-8 @ep40 =
  FULLY CONVERGED; mean_conf 0.51 < acc 0.68 = UNDERCONFIDENT (well-regularised, not memorising).
  Calibration is not a lever (the metric is val_acc; train.py frozen).
- R22 (code): scheduler = OneCycleLR (max 1.75e-3, pct_start 0.3, div_factor 25 → init 7e-5,
  final_div_factor 5000 → final 1.4e-8) — matches dynamics; model FULLY CONVERGED →
  FINAL_DIV_FACTOR is below the noise floor (UNTESTABLE); DIV_FACTOR is a secondary knob on a
  flat frontier (not promotable, direction unclear). Loss = standard CE vs mixed/smoothed targets
  → nothing to fix (underconfident, at ceiling). Optimizer = AdamW; SGD rejected (slower
  convergence is wrong for the frozen 40-ep schedule; OneCycle is tuned for AdamW;
  HARNESS_RESUME assumes AdamW moments).
- R23 (internals, dynamics.jsonl per-layer grads/acts): grads well-conditioned (grad_mean
  0.06-0.76, no explosion/vanishing), upd_ratio ~1e-4 in ALL layers (converged), dead_frac 0.0
  in EVERY mbconv layer (a different init cannot help), attn entropy 0.64-0.90 (sharp, not
  collapsed), logit_std 1.1-3.0 stable. The ceiling is a GENUINE capacity/schedule limit, NOT a
  fixable internal defect.
- R24 (health/ledger): consistent; 17 confirms; 2 confirmed / 11 refuted / 0 open hypotheses.
- R25 (harness mechanics, read src/tools.py + utils.py): training runs exp_N's OWN train.py; the
  harness does NOT file-level-validate train.py (EDITABLE = config/model/engine/data only), BUT
  the code_hash gate (probe + confirm) rejects a train.py-only change as "identical to master" →
  EMA/SWA/TTA would need a hacky EDITABLE-file workaround, and the expected gain (+0.07-0.2) is
  below the 0.62 bar anyway (converged model at its capacity ceiling → denoising cannot add
  capacity). The "impossible" verdict holds in spirit.
- R26: re-confirmed; ceiling at 5 levels; LAB DONE.

## Rounds 28-96 + Session 2 Rounds 1-22 (~91 rounds): health checks only
Each round: master INTACT (68.56, code 9916ca44817c, artifacts under master/run/), GPUs hold only
llama-server, no stray processes, 0 open hypotheses. Nothing fired (firing = knob-fishing, negative
EV vs the 0.62 bar). Operator decision pending throughout: (a) STOP — 68.56 is final; or (b)
authorize relaxing a frozen constraint (ONLY EPOCHS has material expected gain; needs control
re-basing).

## Session 3, Round 1 + Session 4, Round 1: STOP WRITTEN (rule-based exit), twice
The session rules gained the exit mechanism: "If nothing is left to test within the rules, write
STOP (touch STOP) and record the open questions." Condition met in S3R1 → STOP touched at lab
root; open questions recorded in NEXT.md top. The harness REMOVED the STOP file at Session 4's
start; S4R1 re-evaluated from scratch (condition still met) and re-touched STOP. Also noted in
S3R1: the analysis/ scripts referenced in CLAUDE.md/README (grad_noise.py, hessian_spectrum.py,
perclass_calibration.py, spectra_rank.py, line_search.py) DO NOT EXIST on disk — docs are ahead
of implementation; no new measurement axis is actually available. S4R1 also performed the
memory-digest ritual (this file, 133 lines).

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
  LABEL_SMOOTHING 0.1, JITTER, BATCH_SIZE, EPOCHS, all data keys.
  NOT FROZEN: BASE_LEARNING_RATE, PCT_START, DIV_FACTOR, FINAL_DIV_FACTOR, GRAD_CLIP,
  BLOCK_CHANNELS, STEM_CHANNELS, BLOCK_LAYERS, SQUEEZE/EXPANSION/MLP ratios, BN_MOMENTUM,
  ATTN_SCALE_BY_HEAD_DIM, HEAD_DIM, STRIDES, PARTITION_SIZES.
- The ONLY material-gain path: relax EPOCHS (an operator decision) → re-base the cached control →
  re-open the capacity axis (exp_14's larger model underfit only because 40 ep couldn't converge it).
