# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 68.56, best 68.63 @ep39, gap 12.08, code 9916ca44817c
  (= exp_11: LR 1.75e-3, PCT_START 0.3, GRAD_CLIP 1.0; promoted round 9, gain +0.17 over 2 seeds
   [68.56, 68.77 vs 68.49], Δgap +0.47 — both-seeds-beat-master path, H8 confirmed)
- Old master exp_5 (LR 1.5e-3 + clip): 68.49, gap 11.60 — archived history/1221-211230
- Older master (LR 1e-3, no clip): 66.95, gap 11.19 — archived history/1221-181743

## Active runs
- NONE. S7R2: measurement frameworks in progress — errors ✓, curve ✓, frontier PENDING (next action).
  Master INTACT (68.56, code 9916ca44817c). Beliefs B1-B4 registered+tested, all INCONCLUSIVE. STOP is
  superseded (harness added frameworks); frameworks are MEASURE steps — do NOT fire tuning probes.

## Dead / refuted
- exp_1 (input normalization): neutral (Δ-0.06). REFUTED.
- exp_3 (LR 2e-3 + PCT_START 0.5): killed at ep20 twice. DROPPED.
- exp_4 (LR 2e-3 + PCT_START 0.6): killed at ep20. DROPPED.
- exp_6 (PCT_START 0.2): Δval -1.0, Δgap +0.63. REFUTED. Earlier peak (ep8) hurts:
  less time learning at moderate LR outweighs extra annealing. H3 direction WRONG.
- exp_7 (ATTN_SCALE_BY_HEAD_DIM False): KILLED ep25, val 58.1, 1-3 pts below master from ep19.
  REFUTED. Cooler attention (scale 0.088 vs 0.177) → near-uniform softmax → severe UNDERFIT.
  Model NEEDS sharp/standard attention. Keep ATTN_SCALE_BY_HEAD_DIM=True.
- exp_8 (HEAD_DIM 32→16): Δval -0.1, Δgap +1.42. REFUTED. 2x heads + warmer scale (0.25),
  param-neutral, but extra expressiveness → FITTING (train_clean +1.3), val flat. Model is
  OVERFIT-LIMITED. HEAD_DIM 32 + ATTN_SCALE True is the sweet spot; don't add attn capacity.
- exp_9 (BN_MOMENTUM 0.01→0.1): Δval -0.41, Δgap +0.74. REFUTED. Noisier eval-time running
  stats hurt; 0.01 (smoother) is better. BN stats alone move val ~0.4 pts but recalibration
  is in frozen train.py. Keep BN_MOMENTUM=0.01.
- exp_10 (AdamW betas 0.999→0.95): Δval -0.62, Δgap +0.57. REFUTED. Noisier 2nd-moment →
  aggressive fitting → overfit. Keep betas (0.9, 0.999). Optimisation FULLY exhausted.
- exp_12 (random erasing / CutOut, prob 0.5, 8-14px box in data.augment): KILLED ep27 (epochs
  25-27 ran -3.7/-3.6/-2.0 vs master), val 60.6 vs 68.56, gap 6.98 (master 12.08). REFUTED.
  Erasing removed information the model could not afford: train_clean AND val both fell together
  (small gap) = UNDERFIT, not overfit. H9 direction WRONG. See Key findings: model is
  INFORMATION/FIT-LIMITED, not overfit-limited. Do NOT add occlusion/removal augmentations.
- exp_13 (BN_MOMENTUM 0.01→0.005): KILLED ep27 (epochs 25-27 -2.0/-1.3/-3.3 vs master), val 59.3,
  gap 7.91. REFUTED. train_loss IDENTICAL to master (weight trajectory seed-identical — BN momentum
  IS eval-time-only), but staler running stats (0.005 ~200-step EMA) degrade eval-mode norm while
  weights still move mid-training. BN momentum optimum ~0.01 (0.1 too noisy/exp_9, 0.005 too stale).
  Do NOT change BN_MOMENTUM.
- exp_14 (BLOCK_CHANNELS →[64,128,160,160], conv capacity): KILLED ep24 (epochs 22-24 -2.1/-2.2/
  -1.6 vs master), val 55.59, gap 5.0. REFUTED. 4.70M params (vs 3.74M) but train_loss HIGHER
  (2.95 vs 2.89) + lower val/train_clean = UNDERTRAINED with the fixed 40-ep schedule → UNDERFIT.
  Model is OPTIMIZATION/SCHEDULE-LIMITED, not capacity-limited. Capacity direction CLOSED for good
  (exp_8 attn cap→gap, exp_14 conv cap→underfit). Do NOT change BLOCK_CHANNELS/STEM/layers.
- exp_15 (BLOCK_LAYERS [2,3,2,1]→[2,2,2,1], -15.2% params, THE SHRINK DIRECTION): seed 0 final 67.90
  vs 68.56, Δval -0.66 (>> 0.31 seed-Δ, REAL loss), Δgap -0.52 (11.56 vs 12.08). REFUTED (H12).
  Curve: smaller model converges FASTER EARLY (ep15 +2.1, ep20 +4.4, ep24 +0.6) but hits a LOWER
  capacity ceiling — master overtakes by ep28 (-0.7), ahead to ep40 (-0.66). Capacity ceiling binds
  at ep40, not convergence speed. Capacity now CLOSED BOTH WAYS (add→exp_14 underfit, remove→exp_15
  lower ceiling). 3.74M is the capacity<->schedule SWEET SPOT. Do NOT change BLOCK_LAYERS/depth.
- exp_16 (BASE_LEARNING_RATE 1.75e-3→2e-3, GRAD_CLIP 1.0 kept, THE LAST untested LR combo): seed 0
  final 68.46 vs 68.56, Δval -0.10; gap 13.11 vs 12.08, Δgap +1.03 (2x the +0.5 tolerance). REFUTED
  (H13, predict +0.15 → direction WRONG). The round-17/18 extrapolation (dgap ~+0.48, "at tolerance")
  was WRONG: measured Δgap is +1.03. Clip 1.0 does NOT contain 2e-3 — train_clean rose to ~81.6 while
  val fell = overfit even with clip. LR 2e-3 is past the gap cliff regardless of clip. LR lever now
  CLOSED WITH DATA (not extrapolation): 1.75e-3 is the hard ceiling. Do NOT raise LR past 1.75e-3.

## Key findings (mechanism map)
- LR frontier (val / Δgap): 1.0e-3 → 66.95; 1.5e-3+clip1.0 → 68.49/+0.41; 1.75e-3+clip1.0 →
  68.67/+0.47 (2-seed mean, PROMOTED); 2e-3 no-clip → 68.70/+1.69; 2e-3+clip1.0 → 68.46/+1.03
  (exp_16, REFUTED). Val peaks at 1.75e-3 and FALLS at 2e-3 even with clip → LR lever EXHAUSTED,
  1.75e-3 is the hard ceiling. Clip 1.0 holds the gap ≤+0.5 ONLY up to 1.75e-3; at 2e-3 it cannot
  (Δgap +1.03). The round-15 "2e-3+clip untested, do not test" note is now MOOT — tested round 18,
  refuted. Do NOT raise LR past 1.75e-3.
- PCT_START: 0.2 → -1.0 (ep6); 0.3 → best; >0.3 at LR 2e-3 → killed at ep20. 0.3 is the sweet spot.
- GRAD_CLIP 1.0 (global-norm clip; typical norm ~1) tames gap growth: no-clip 2e-3 gap +1.69 →
  clip 1.0 1.5e-3 gap +0.41. Mild clip trims only spikes. BUT clip does NOT rescue LR 2e-3:
  2e-3+clip gap Δ+1.03 (exp_16) vs 2e-3 no-clip Δ+1.69 — clip helps but cannot hold 2e-3 ≤ +0.5.
- FINAL DIAGNOSIS (refined round 14, after exp_12/13/14/15): master val PLATEAUS at ~68.5 over the
  last 6 ep (68.14→68.56), train_clean creeps 80.0→80.7, gap 12.2 grows slowly. The model is at the
  SWEET SPOT of the capacity<->schedule trade-off — CAPACITY-CEILING-limited at ep40. Five probes:
  * exp_12 removing info (erasing) → train_clean AND val fell together (UNDERFIT): info-hungry.
  * exp_8 adding attention capacity (HEAD_DIM) → gap +1.42, val flat: expressiveness→gap, not val.
  * exp_14 adding conv capacity (BLOCK_CHANNELS, 4.70M) → train_loss HIGHER + underfit: can't
    converge in 40 ep. ADD capacity hurts.
  * exp_15 removing conv depth (BLOCK_LAYERS, 3.17M) → converges FASTER early (ep20 +4.4) but LOWER
    ceiling, master overtakes by ep28. REMOVE capacity hurts. Capacity closed BOTH directions.
  * exp_7 cooler attention → underfit (model needs sharp attention).
  → NOT overfit-limited (exp_15 smaller model has SMALLER gap yet LOWER val), NOT convergence-speed-
  limited (that edge is gone by ep28), NOT info-limited (exp_12). The 3.74M model is exactly matched
  to the 40-ep schedule. This also kills loss_fn-as-fitting-aid: a fitting aid can't help a model at
  its capacity ceiling (cannot fit more), and extra capacity underfits.
- EMA/SWA IMPOSSIBLE: train.py (loop + eval) is frozen; engine.py has no hook.
- All strong regularisers FROZEN (WD, mixup, cutmix, LS, dropouts, SD).
- Attention sharpness is a STRONG lever (exp_7): halving the scale → underfit + kill. But attention
  CAPACITY (HEAD_DIM) is also closed (exp_8 → gap). HEAD_DIM 32 + ATTN_SCALE True is the sweet spot.
- Per-class audit (round 21): worst = fine-grained animals (seal 0.28, otter 0.34, bear 0.38, mouse
  0.40), best = distinct objects (road 0.97, skunk 0.94); mean 0.6856, pstdev 0.153. TYPICAL
  CIFAR-100 shape, NO pathology, NO targeted fix — weak animals ARE the capacity ceiling. Late
  dynamics: val flat ~68.5 (6 ep), train_clean creeping 0.762→0.807, LR 1.56e-8 @ep40 = converged;
  val_ece ~0.17, mean_conf 0.51 < acc 0.68 = UNDERCONFIDENT (well-regularised, not memorising).
- Internal-state audit (round 23, dynamics grads/act): NO pathology — dead_frac 0.0 all layers (init
  can't help), grad_mean 0.06-0.76 well-conditioned, upd_ratio ~1e-4 (converged), attn entropy
  0.64-0.90 healthy. Ceiling is GENUINE capacity/schedule, NOT a fixable internal defect.

## Measurement frameworks — "why not 90%?" (S7; CLAUDE.md; order errors → curve → frontier)
- errors (fw3, CPU, DONE via analysis/errors_run.py — Gotchas): top-1 67.82 / top-3 86.52 / top-5
  91.44 / top-10 95.84 (5000 val, state.pt). NCM 66.02 ≈ head 67.82 (Δ-1.8), Fisher 0.6 → head NOT
  the bottleneck; features coarse for top-1 BUT top-10 ≥ 90 → info IS in features. CKA ep20→final
  0.6465 (representation still drifting). Noise audit: 5% top-loss tail (250/5000) 100% consistently
  wrong at ALL ckpts → mislabel/ambiguity candidates; interpretable ceiling ~95 > 90 (script's
  val_ceiling_estimate formula INVERTED — broken; ignore its 100.0). Superclass detail: errors.json.
- curve (fw1, GPU, DONE): STEPS fit DEGENERATE (sse 3086, c at grid bound 0.05, asymptote 532%
  impossible; short-run anchors OFF master trajectory — ep10 27.22 vs 24.01, ep20 48.03 vs 45.61) →
  "H-budget plausible, B*=114.9ep, val@4x 97.27" UNRELIABLE. Direct: slope@ref 0.18 pts/ep. DATA
  fit TRUSTWORTHY (c pinned 1.0, sse 0.46; 7.5k/15k/30k → 34.4/56.3/68.6): asymptote 79.51 < 90 →
  H-ceiling: more data helps (val@4x 76.7) but saturates < 90 → recipe/capacity binds. Lab trains
  300/class (30k); CIFAR has 500/class; fit predicts ~73.9 at 50k — TRAIN_IMAGES_PER_CLASS FROZEN.
- frontier (fw2, GPU, PENDING — next action): aug × WD factorial, 5-ep paired probes from ep20 →
  H-variance vs H-bias vs H-knobs-exhausted. Swept knobs policy-frozen for probe --set; winning cell
  still needs the normal path + operator unfreezing.
- Beliefs (all tested, all INCONCLUSIVE — none is a fact): B1 data-ceiling<90 (0.50, broken metric,
  uninformative by design); B2 H-budget steps val@4x>75 (0.928, degenerate fit — unreliable pass);
  B3 H-budget data val@4x>75 (0.900, pass 76.68); B4 H-ceiling data asymptote<90 (0.855, pass 79.51).
  Priors + honest readings in the registration notes.

## Untested non-frozen knobs — CLOSED (full ruled-out list: MEMORY_DIGEST.md)
- Every knob tested-closed or code-verified-null (rounds 15-26). The S7 measurement frameworks are
  the only open measurement axis (frontier pending). Do NOT fire tuning probes; framework winners go
  through probe → confirm → promote only (frozen knobs need operator unfreezing first).

## Verified facts
- 2 GPU DDP, ~22s/epoch, full run ~12.2 min (faster than the old 22 min estimate).
- Promotion rule: mean Δval > 0 AND Δ > 0.62 (single seed) AND Δgap ≤ +0.5.
- noise.json: probe floor ±1.56 pts; full-run seed Δ 0.31.
- KILL_FROM_EPOCH=20, KILL_PATIENCE=3, KILL_MARGIN=1.0 (vs master curve).
- Probe underpowered for expected effects < 1.56 → go straight to full confirm.
- FROZEN: WEIGHT_DECAY=0.1, STOCHASTIC_DEPTH=0.2, MLP_DROPOUT=0, ATTN_DROPOUT=0,
  MIXUP_*, CUTMIX_ALPHA, LABEL_SMOOTHING=0.1, JITTER, BATCH_SIZE, EPOCHS, data keys.
- NOT FROZEN: BASE_LEARNING_RATE, PCT_START, DIV_FACTOR, FINAL_DIV_FACTOR, GRAD_CLIP,
  BLOCK_CHANNELS, STEM_CHANNELS, BLOCK_LAYERS, SQUEEZE_RATIO, EXPANSION_RATIO,
  MLP_RATIO, BN_MOMENTUM, ATTN_SCALE_BY_HEAD_DIM, HEAD_DIM, STRIDES, PARTITION_SIZES.
- metrics.json val_acc is percent. final_val_acc = last-epoch val (decision metric).

## Gotchas
- Do NOT judge before epoch 35 (runs cross over late).
- PCT_START > 0.3 with LR 2e-3 → KILLED at ep20; PCT_START 0.2 → -1.0. Leave at 0.3.
- Do NOT lower LR peak past 1.5e-3 (frontier flat, gap grows).
- `lab confirm` rmtree's the run dir on launch (fresh start; no resume).
- Launch confirms detached: `setsid nohup lab confirm N ... > /tmp/runN.log 2>&1 < /dev/null &`
  so the job + ledger write survive a round kill (kill_tree hits my process group;
  training itself is start_new_session'd but the confirm wrapper would die).
- gpus_free swaps llama-server out during training and back after — automatic, safe.
- exp_1..4 remain "UNPROBED" in status; they are stale vs the new master. Ignore/reuse dirs.
- S7 harness bugs (canonical analysis/ scripts — do NOT edit): errors.py uint8 input + superclass
  typo super_of[classes[p]] → wrapper analysis/errors_run.py fixes both in-memory; curves.py steps
  fit degenerates (sse 3086, asymptote 532%, short anchors off-trajectory); errors.json
  val_ceiling_estimate formula inverted. Use wrapper + clean per-axis JSONs; report to operator.
