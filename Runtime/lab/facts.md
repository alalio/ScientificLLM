# facts.md — lab state (HARD LIMIT 150 lines: rewrite and compress, never append history)

## Setup (verified against master/config.py)
- CIFAR-100, 300 train / 100 val images per class (30k / 10k). No Normalize.
- BATCH_SIZE=512 (~59 steps/epoch). EPOCHS=40 (frozen). ~12 min/run on 2 GPUs.
- OneCycle, pct_start 0.3 (peak LR ~ep12), div_factor 25, final_div 5000.
- AdamW wd 0.1; BN/LN gains decayed; biases + rel-pos tables exempt.
- Loss: soft-target CE on timm Mixup/CutMix (alpha 0.8/1.0, switch 0.5, smoothing 0.1).
- Model: MaxViT-style, BLOCK_CHANNELS [64,128,128,128], BLOCK_LAYERS [2,3,2,1],
  PARTITION_SIZES [8,8,8,8], HEAD_DIM 32, STOCHASTIC_DEPTH 0.2, 3.74M params.
- Master: final_val_acc 66.9 (seed 0 only), gap 11.31, code 539fc780b93b.
- Probe floor ±1.81 pts (branch 20, 5 ep, paired rms 0.603); promotion needs
  mean EWMA Δval > 0 with CI excluding 0 AND mean Δgap ≤ +0.5.

## ESTABLISHED mechanism (B1, posterior 0.991, code 2a803b6093cd)
- Mixup-off clean-target decay phase (clean after ep20) improves val:
  probe ΔEWMA +2.26/+4.04; full confirm 69.09/69.40 vs master 66.9
  (ΔEWMA +2.34/+2.58). Cost: train_clean 93.4, gap ~24.1 (Δgap +12.8) —
  promotion blocked by gap rule. Soft mixed targets blunt within-superclass
  margins; clean targets sharpen rank-1 decisions (top-10 95.7 vs top-1 66.9).

## Best promotable candidate (B3, posterior 0.914; B9 0.834)
- Mixup-alpha decay ep20→40: floor 0.25× gives 67.86/68.25 (mean Δ +1.16,
  mean Δgap +0.48 — inside the gap rule). Floor 0.1× gives 68.34/68.44
  (mean Δ +1.49, mean Δgap +0.53 — just over). Dose-response confirmed.
- Promotion of exp_2 REFUSED: gate needs matched full master runs for ≥2
  seeds; only master seed 0 exists and no supported path generates seed ≥1
  (confirm refuses master/identical exps; early-kill kills lagging seeds).
  Harness issue filed.

## Ruled out (full-run evidence)
- Late-stage capacity [64,128,192,256]×[2,3,3,2] (10.3M): underfits, both
  seeds early-killed ep22-23 at ΔEWMA −4.1/−4.8 (B4).
- pct_start 0.1: no warmup benefit, worse early val_loss (B5).
- BN_MOMENTUM 0.1: branch probe +0.88 inverts on full run (66.69/67.22) (B6).
- ATTN_SCALE_BY_HEAD_DIM False: null probe (B7).
- PARTITION_SIZES [4,4,4,4]: seed 0 Δ −0.32, seed 1 early-killed (B8).
- Aug × wd regularisation knobs: frontier peak within noise of master cell (F10).

## Diagnosis (three frameworks, Round 1)
- errors: head ≈ NCM (66.86 vs 65.12, Fisher 0.61) — features bind, not head.
  42.7% of mapped errors within-superclass. Naive ceiling 71.88 is
  recipe-dependent: exp_1 learned 4.4 pts master never learned (ceiling 76.28).
- curve: still rising at ep40 (0.10 pt/ep) but steps fit degenerate
  (asymptote 522); data-axis asymptote 79.9 < 90. 90% unreachable in this family.
- frontier: train_clean caps 60-66 across all cells; val tracks train_clean —
  the gap is fitting/bias, not variance.

## Gotchas
- Checkpoints: torch.load(p, map_location="cpu", weights_only=False); keys "model0.".
- metrics.json val_acc is a fraction (0.68), not a percentage.
- train_loss on mixed batches not comparable across mixup settings; use val_loss.
- Branch probes fast-forward the rebuilt OneCycle schedule; arch changes need --from 0.
- Branch probes can invert on full runs (BN_MOMENTUM case) — only confirms establish.
- exp_0 is a dead-end master replica (comment-only); do not probe it.
