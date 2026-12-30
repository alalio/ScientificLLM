# MEMORY_DIGEST — compressed from memory.md (≤300 lines)

Generated: round 3 (resuming). Source memory.md now has 3 experiment entries.

## Baseline → current master
- Old master 539fc780b93b: final_val_acc 66.88, gap 11.42, 3.74M params,
  BLOCK_LAYERS [2,3,2,1], BLOCK_CHANNELS [64,128,128,128].
- Current master 70824a4bc4bc (promoted exp_3): BLOCK_LAYERS [3,4,3,2],
  5.60M params; seed 0 68.45 (gap 12.07), seed 1 68.80 (gap 11.63);
  mean Δ +1.75, mean Δgap +0.43. master/run has NO checkpoints → branch
  probes blocked; confirm-only until a master run regenerates them.
- Recipe (both): AdamW lr 1e-3 OneCycle (pct_start 0.3, div 25, final_div
  5000), wd 0.1, batch 512, Mixup 0.8 / CutMix 1.0 (switch 0.5, prob 1.0),
  smoothing 0.1, jitter 0.2, flip+4px pad, no normalization, BN_MOMENTUM
  0.01, STOCHASTIC_DEPTH 0.2. Data 30k train / 10k val.
- Noise floor: probe ±1.51 (1 seed, ep20+5ep, paired rms 0.504, n=6);
  k-seed mean vs floor/sqrt(k). Full-run seed Δ 0.39; promotion Δ>0.78
  (or two seeds both > master) and Δgap ≤ +0.5.

## Experiments
1. exp_1 — LR 1e-3→2e-3, probe ep20+5, 2 seeds. Predicted >+1.51.
   Result Δval −5.27/−4.29. **WRONG.** H3 refuted, H4 confirmed.
   Conclusion: low-aug gain is mixup-specific, not generic LR pressure.
2. exp_2 — BN_MOMENTUM 0.01→0.1, probe ep20+5, 2 seeds. Predicted >+1.51.
   Result +1.24/+0.60, mean +0.92 (within 2-seed floor ±1.07).
   H5 inconclusive, H6 confirmed. Conclusion: no >floor effect.
3. exp_3 — BLOCK_LAYERS [2,3,2,1]→[3,4,3,2], confirm seeds 0,1.
   Predicted >+0.78. Result 68.45/68.80 (Δ +1.57/+1.92), mean Δgap +0.43.
   B5 ESTABLISHED (0.985). **PROMOTED.**

## Measurements (frameworks, master 539fc780b93b)
- errors: top1 66.82, top3 85.30, top5 90.76, top10 95.54; NCM 65.28 ≈
  head 66.82; errors diffuse (entropy 0.97), 43% within-superclass;
  CKA ep20→final 0.68. Use errors_fixed.py (seeded copy crashes).
- curve: steps fit degenerate (asymptote 520, c=0.05); slope +0.127/ep at
  ep40, rising. Data asymptote 80.16 (3 pts, c fixed) — both hints weak.
- frontier: aug 0.5–2.0 peak Δ +0.96 (within floor); low-aug (0.125)
  peak +2.25/+2.74 → **B1 ESTABLISHED (0.985)**. wd irrelevant at low aug.
  aug=0 crashes (timm assert). Peak knobs frozen → unpromotable.

## Mechanisms that survived
- Depth helps: +12 blocks (8→12) → +1.75 mean val, gap widening +0.43.
- Less mixup/cutmix/jitter helps at the branch point (+2.3–2.7 probe Δ),
  mixup-specific (not LR pressure). Frozen knobs — needs operator unfreeze.

## Ruled out
- Head-capacity bottleneck (NCM ≈ head; top-10 95.5%).
- Doubling peak LR at ep20 (Δ −4.8 mean).
- BN_MOMENTUM 0.1 >floor effect (mean +0.92, within noise).
- Data-ceiling evidence from noise_audit (hint degenerate).
- Knobs-exhausted in general (B1: low-aug beats master cell > floor).

## Open questions
1. Does width (BLOCK_CHANNELS ×1.5) help on the deeper master? → exp_4 confirm.
2. Does more depth ([4,5,4,3]) help further, or does the gap blow up?
3. Low-aug recipe (+2.3–2.7 probe Δ) — only promotable if operator
   unfreezes MIXUP_ALPHA/CUTMIX_ALPHA/JITTER/WEIGHT_DECAY.
4. Curve hints (H-budget vs H-ceiling) still unproven; revisit only if a
   confirm shows budget sensitivity.
