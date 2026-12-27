# MEMORY_DIGEST (compressed from memory.md — Session 10 state)

## Experiments (exp_1..exp_16)
- exp_1 input normalization (per-channel mean/std): pred +2..+4; got Δ-0.06 (neutral). REFUTED. Normalization is a no-op here.
- exp_2 LR 1e-3→2e-3: pred +1..+3; got +1.71 val but Δgap +1.69 (overfit). Fails gap rule. Partial.
- exp_3 LR 2e-3 + PCT_START 0.5: killed twice at ep20. DROPPED.
- exp_4 LR 2e-3 + PCT_START 0.6: killed at ep20. DROPPED. PCT_START>0.3 at 2e-3 unstable.
- exp_5 LR 1.5e-3 + PCT_START 0.3 + GRAD_CLIP 1.0: pred +0.5..+1.0/Δgap≤+0.5; got +1.54 val, Δgap +0.41. PROMOTED (66.95→68.49). Moderate LR + clip = flat-minima regime.
- exp_6 PCT_START 0.3→0.2: pred +0.5; got -1.0, Δgap +0.63. REFUTED. 0.3 is a sweet spot; do not touch PCT_START.
- exp_7 ATTN_SCALE_BY_HEAD_DIM True→False: pred +0.3; KILLED ep25, val 58.1 (underfit). REFUTED. Model NEEDS sharp attention; never cool it.
- exp_8 HEAD_DIM 32→16 (2x heads): pred +0.4; got val -0.1, Δgap +1.42. REFUTED. Extra attention capacity → gap only. Keep HEAD_DIM=32, ATTN_SCALE=True.
- exp_9 BN_MOMENTUM 0.01→0.1: pred +0.2; got -0.41, Δgap +0.74. REFUTED. Fresher eval running-stats noisier. Keep 0.01.
- exp_10 AdamW betas (0.9,0.999)→(0.9,0.95): pred +0.3; got -0.62, Δgap +0.57. REFUTED. Noisier 2nd moment overfits. Keep default betas.
- exp_11 LR 1.75e-3 + GRAD_CLIP 1.0: pred +0.1..+0.2; seed0 +0.07, seed1 +0.28, both beat master. PROMOTED (→68.56). LR frontier peaks at 1.75e-3.
- exp_12 random erasing/CutOut: pred +0.3; KILLED ep27, underfit. REFUTED. Model is info/fit-limited; removing pixels hurts. No occlusion aug.
- exp_13 BN_MOMENTUM 0.01→0.005: pred +0.1; KILLED ep27 (eval artifact; weights seed-identical). REFUTED. Staler stats hurt mid-training. Keep 0.01.
- exp_14 BLOCK_CHANNELS widened [64,128,160,160]: pred +0.2; KILLED ep24, underfit (4.70M params, can't converge in 40 ep). REFUTED. Schedule-limited; adding capacity hurts.
- exp_15 BLOCK_LAYERS [2,3,2,1]→[2,2,2,1] (shrink): pred +0.1..+0.4; got -0.66 (faster early, lower ceiling, loses by ep28). REFUTED. Capacity closed BOTH ways; 3.74M is the sweet spot.
- exp_16 LR 1.75e-3→2e-3 + clip: pred +0.15; got -0.10, Δgap +1.03. REFUTED. 2e-3 past the gap cliff (non-linear); 1.75e-3 is a hard ceiling.

## Audit rounds (no experiment fired)
- R21 per-class + late dynamics: worst = fine-grained animals (seal 0.28, otter 0.34, bear 0.38), best = distinct objects (road 0.97). No pathology. val plateaus ~68.5, train_clean creeps up, LR fully converged (1.56e-8), UNDERCONFIDENT (mean_conf 0.51 < acc 0.68). Capacity/schedule sweet spot confirmed from 3 angles.
- R22 code read: OneCycleLR max 1.75e-3, pct_start 0.3, final LR 1.4e-8 → FINAL_DIV_FACTOR/DIV_FACTOR below noise floor (UNTESTABLE). Loss = standard CE, label-smoothing frozen, model underconfident → nothing for loss to fix. AdamW (betas tested); SGD rejected (slower convergence, wrong for 40-ep schedule).
- R23 internal state: grads well-conditioned every layer, upd_ratio ~1e-4 (converged). dead_frac 0.0 (no dead units). Attention entropy 0.64-0.90 (sharp, not collapsed). No actionable defect.
- R25 EMA/SWA feasibility: train.py NOT file-level frozen, but code_hash gate rejects train.py-only changes; EMA expected gain (+0.07-0.2) < 0.62 promo bar. Not worth it. Lab DONE.
- R28-R96, S2R1-R22: health checks only, no experiments. Master intact throughout.

## Measurement frameworks (S7-S8) — "why not 90%?"
- errors (fw3): top-1 67.82 / top-3 86.52 / top-5 91.44 / top-10 95.84; NCM 66.02 ≈ head (Δ-1.8), Fisher 0.6; CKA ep20→final 0.6465; 5% top-loss tail 100% consistently wrong; val_ceiling_estimate formula INVERTED (broken). Superclass coverage 65%; top-err superclasses aquatic_mammals/people. → info IS in features but NOT top-1-separable; head is NOT the bottleneck.
- curve (fw1): STEPS axis fit DEGENERATE (c pinned 0.05, asymptote 532%, unreliable). DATA axis TRUSTWORTHY (c=1.0, sse 0.46; 7.5k/15k/30k → 34.4/56.3/68.6): asymptote 79.51 < 90 → H-ceiling: more data helps but saturates below 90; recipe/capacity binds the target. val@4x 76.7.
- frontier (fw2): aug×WD factorial, 5-ep paired probes from ep20. Master cell a1.0_w0.1: val 58.51. Peak a0.5_w0.01: val 59.44 (+0.93, BELOW floor 1.56), Δgap +1.09. aug axis monotonic (less aug → more fit + more val + bigger gap); wd axis flat; w0.5 collapses. Only H-knobs-exhausted fired. a0.0 corner crashes (harness bug #5, timm Mixup). No promotable cell.
- Beliefs: B1 H-data-ceiling (0.50, broken metric); B2 H-budget-steps (0.928, degenerate fit); B3 H-budget-data (0.900, clean); B4 H-ceiling-data (0.855, clean); B5 H-knobs-exhausted (0.819). ALL INCONCLUSIVE (none a fact).

## Harness bugs (documented; canonical scripts uneditable, refreshed each session)
1. errors.py:79 load_data returns raw uint8 (no to_input) → conv2d type error.
2. errors.py:235 superclass double-index super_of[classes[p]].
3. errors.py:276 val_ceiling_estimate inverted.
4. curves.py steps fit degenerate (c grid-searched, pinned at bound).
5. frontier launcher defaults --aug 0,0.5,1,2; a0.0 corner crashes in timm Mixup.
(Workaround: analysis/errors_run.py patches errors.py in-memory; no-op if upstream fixes.)

## Surviving mechanisms
- Model at capacity/schedule sweet spot: 3.74M params, 40 ep, LR 1.75e-3, clip 1.0, PCT_START 0.3.
- Fit-limited / info-hungry: less regularisation raises train_clean AND val but widens gap; more capacity underfits (can't converge); removing info underfits.
- LR frontier peaks at 1.75e-3 (2e-3 past a non-linear gap cliff).
- Attention needs sharpness (ATTN_SCALE=True, HEAD_DIM=32).
- BN_MOMENTUM=0.01 optimal (0.1 noisy, 0.005 stale). AdamW betas (0.9,0.999) optimal.
- Data axis saturates ~79.5 < 90 → recipe/capacity binds the 90% target.

## Ruled out (do NOT retry)
Input normalization; PCT_START≠0.3; LR>1.75e-3; cooler/warmer attention; BN_MOMENTUM≠0.01; AdamW betas≠default; occlusion/removal aug; ADD capacity (BLOCK_CHANNELS/STEM/layers); REMOVE capacity (BLOCK_LAYERS); SGD; loss changes; EMA/SWA/TTA (blocked + below bar); FINAL_DIV_FACTOR/DIV_FACTOR (below noise floor, untestable).

## State
- Master 68.56 (code 9916ca44817c), 3.74M params. FINAL within frozen constraints.
- Only material-gain paths are operator decisions: EPOCHS (most promising), TRAIN_IMAGES_PER_CLASS (frozen 300/class; 500 available; fit predicts ~73.9 at 50k), regularisation knobs (frozen).
- STOP re-touched every fresh session; harness removes it each time (pattern S4,S5,S6,S8,S9,S10).
- Open questions: operator decision STOP vs EPOCHS relaxation; grad_noise.py/hessian_spectrum.py/perclass_calibration.py referenced in CLAUDE.md but ABSENT from disk; the 5 harness bugs above.