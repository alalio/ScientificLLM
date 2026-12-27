# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 68.56, best 68.63 @ep39, gap 12.08, code 9916ca44817c
  (= exp_11: LR 1.75e-3, PCT_START 0.3, GRAD_CLIP 1.0; promoted round 9, gain +0.17 over 2 seeds
   [68.56, 68.77 vs 68.49], Δgap +0.47 — both-seeds-beat-master path, H8 confirmed)
- Old master exp_5 (LR 1.5e-3 + clip): 68.49, gap 11.60 — archived history/1221-211230
- Older master (LR 1e-3, no clip): 66.95, gap 11.19 — archived history/1221-181743

## Active runs
- NONE. S11R1: ALL THREE measurement frameworks COMPLETE — errors ✓, curve ✓, frontier ✓. Master
  INTACT (68.56, code 9916ca44817c). Beliefs B1-B5 registered+tested, all INCONCLUSIVE. STOP condition
  ("nothing left to test within the rules") is MET — STOP re-touched at lab root; open questions in
  NEXT.md. Frameworks are MEASURE steps — do NOT fire tuning probes; the only material-gain paths
  (EPOCHS / TRAIN_IMAGES_PER_CLASS / regularisers) are operator decisions.
- NEW harness mechanism (S11): `NO_EXP_STOP_ROUNDS = 3` (src/utils.py:121, src/claude_code.py). The
  session loop stops after 3 consecutive rounds with no new experiment (no probe/confirm/promote
  ledger record AND no training active), even if every round edits docs — the explicit fail-safe
  against the endless health-check loop. The loop also honors the STOP file. A no-experiment session
  now self-terminates after 3 rounds regardless of STOP.

## Dead / refuted (full detail: MEMORY_DIGEST.md + Key findings below)
- exp_1 input norm: neutral (Δ-0.06). REFUTED.
- exp_3/4 LR 2e-3 + PCT_START 0.5/0.6: killed at ep20. DROPPED (PCT_START>0.3 at 2e-3 unstable).
- exp_6 PCT_START 0.2: Δval -1.0, Δgap +0.63. REFUTED — earlier peak (ep8) hurts.
- exp_7 ATTN_SCALE False (cooler attn, 0.088 vs 0.177): KILLED ep25, val 58.1. REFUTED — near-
  uniform softmax → severe UNDERFIT; model NEEDS sharp attention. Keep ATTN_SCALE=True.
- exp_8 HEAD_DIM 32→16 (2x heads, param-neutral): Δval -0.1, Δgap +1.42. REFUTED — expressiveness
  → FITTING (train_clean +1.3), val flat. Don't add attention capacity.
- exp_9 BN_MOMENTUM 0.1: Δval -0.41, Δgap +0.74. REFUTED — noisier eval-time running stats. Keep 0.01.
- exp_10 AdamW betas (0.9,0.95): Δval -0.62, Δgap +0.57. REFUTED — noisier 2nd moment → overfit.
- exp_12 random erasing/CutOut (data.augment): KILLED ep27, val 60.6, gap 6.98. REFUTED — erasing
  REMOVES info → UNDERFIT (train_clean AND val fell; model info-hungry). No occlusion/removal aug.
- exp_13 BN_MOMENTUM 0.005: KILLED ep27, val 59.3. REFUTED — staler eval stats while weights move.
  BN optimum ~0.01 (0.1 noisy/exp_9, 0.005 stale).
- exp_14 BLOCK_CHANNELS →[64,128,160,160] (4.70M): KILLED ep24, val 55.59, gap 5.0. REFUTED —
  larger model UNDERTRAINED in 40 ep (train_loss HIGHER 2.95 vs 2.89). ADD capacity hurts.
- exp_15 BLOCK_LAYERS →[2,2,2,1] (3.17M): Δval -0.66, Δgap -0.52. REFUTED — converges FASTER early
  (ep20 +4.4) but LOWER ceiling (master overtakes ep28). REMOVE capacity hurts. Capacity CLOSED BOTH
  WAYS; 3.74M is the capacity↔schedule sweet spot.
- exp_16 LR 2e-3 + GRAD_CLIP 1.0 (last untested LR combo): Δval -0.10, Δgap +1.03. REFUTED — clip
  does NOT contain 2e-3 (gap cliff non-linear); LR 1.75e-3 is the HARD ceiling, proven with data.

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
- frontier (fw2, GPU, DONE — 9 cells, measured in interrupted S7R3, consumed S8R1): aug × WD
  factorial, 5-ep paired probes from ep20. Master cell a1.0_w0.1: val 58.51, train_clean 65.49, gap
  6.98. PEAK a0.5_w0.01: val 59.44 (+0.93), train_clean 67.51 (+2.02), gap 8.07 (Δgap +1.09). aug
  axis MONOTONIC (less aug → more fit AND more val, bigger gap: val 59.29→58.51→56.87 for
  a0.5→a1.0→a2.0 at wd 0.1); wd axis FLAT within noise (w0.01 ≈ w0.1); w0.5 COLLAPSES (underfit,
  train_clean 55.85-57.04). Pareto front = [a0.5_w0.01] only. Only H-knobs-exhausted FIRED (peak
  beside master, knobs trade bias↔variance, structural); H-variance NOT fired (margin +0.93 < floor
  1.56); H-bias NOT fired (train_clean varies 55.85-67.51, not capped). Peak NOT promotable: margin
  < floor, Δgap +1.09 > +0.5, swept knobs policy-frozen, single-seed mid-training probe. HARNESS BUG
  #4: a0.0 corner CRASHES (timm Mixup asserts alpha>0; default grid --aug 0,0.5,1,2 includes an
  unrunnable value) → least-augmented corner UNMEASURABLE (needs frozen train.py edited).
- Beliefs (all 5 tested, all INCONCLUSIVE — none is a fact): B1 data-ceiling<90 (0.50, broken metric,
  uninformative by design); B2 H-budget steps val@4x>75 (0.928, degenerate fit — unreliable pass);
  B3 H-budget data val@4x>75 (0.900, pass 76.68); B4 H-ceiling data asymptote<90 (0.855, pass 79.51);
  B5 H-knobs-exhausted peak_margin<1.56 (0.819, pass 0.93, via analysis/frontier_belief.py). Priors +
  honest readings in the registration notes.

## Untested non-frozen knobs — CLOSED (full ruled-out list: MEMORY_DIGEST.md)
- Every knob tested-closed or code-verified-null (rounds 15-26). The S7/S8 measurement frameworks
  were the only open measurement axis — ALL NOW CONSUMED (errors ✓, curve ✓, frontier ✓). Do NOT fire
  tuning probes; framework winners go through probe → confirm → promote only (frozen knobs need
  operator unfreezing first). No framework winner exists (frontier peak is sub-floor + fails gap rule).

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
- S7/S8 harness bugs (canonical analysis/ scripts — do NOT edit): errors.py uint8 input + superclass
  typo super_of[classes[p]] → wrapper analysis/errors_run.py fixes both in-memory; curves.py steps
  fit degenerates (sse 3086, asymptote 532%, short anchors off-trajectory); errors.json
  val_ceiling_estimate formula inverted; frontier.py a0.0 corner CRASHES (timm Mixup asserts
  mixup_alpha>0 or cutmix_alpha>0 — default grid --aug 0,0.5,1,2 includes an unrunnable value; the
  least-augmented corner is unmeasurable without editing frozen train.py). Use wrapper + clean
  per-axis JSONs; report all four to operator.
- analysis/frontier_belief.py (mine): extracts frontier peak_margin to top level for belief.py
  (frontier.json nests peak/master_cell; a bare 'val_acc' would resolve to the first cell).
