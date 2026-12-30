# facts.md — lab state (HARD LIMIT 150 lines: rewrite and compress, never append history)

## Setup (verify by reading config.py on first visit)
- CIFAR-100, TRAIN_IMAGES_PER_CLASS=300 (30k train), VAL_IMAGES_PER_CLASS=100 (10k val). No Normalize.
- BATCH_SIZE=512 → ~59 steps/epoch. EPOCHS=40.
- OneCycle, pct_start 0.3 → peak LR at epoch ~12, div_factor 25, final_div 5000.
- AdamW wd 0.1; BN/LN gains are decayed; biases + rel-pos tables exempt.
- Loss: soft-target CE on timm Mixup/CutMix (alpha 0.8/1.0, switch 0.5, smoothing 0.1).
- Model: MaxViT-style, STOCHASTIC_DEPTH 0.2. 3.74M params.

## Run costs
- 2 GPUs (DDP): ~32 s/epoch, ~22 min/run, ~11.5 min/seed confirm. Probe ~2 min.

## Gotchas
- Checkpoints: torch.load(p, map_location="cpu", weights_only=False); keys start with "model0.".
- metrics.json val_acc is a fraction (0.68), not a percentage. curve_val_acc / curve_train_clean_acc are percentages.
- train_loss on mixed batches is not comparable across mixup settings; compare val_loss.
- Kill guard (tools.py): val >1.0 pt below master's curve for 3 consecutive ep from ep20 → KILLED.
- Promotion (promote.py): mean Δ>0 AND mean Δ>0.84 unless 2 seeds both beat master; AND mean
  tail_gap Δ ≤ +0.5. tail_gap = mean(train_clean−val) over last 3 ep.

## Current bottleneck hypothesis — RECIPE AT ITS CEILING (round 7 diagnosis)
The model is UNDER-TRAINED (val AND train_clean still rising at ep40 in every run) and
GENERALISATION-LIMITED. Every lever that lifts val also lifts train_clean more, widening the
train-val gap beyond the +0.5 tolerance, so the gap rule (correctly) blocks all of them:
- Peak LR 2e-3: val +1.9 (2 seeds, real) but Δgap +0.84 (B6/B7 ESTABLISHED). Gap cost is
  INTRINSIC memorisation — it builds from ~ep25, not a tail artifact (R7 gap-trajectory).
- Frontier peak (lower aug+wd): val +1.39 (< floor) and Δgap +0.71 — same direction.
- Capacity 1.5x width: wider model generalises WORSE (wider gap, ~2-3 pts behind from ep20,
  killed) → leans H4, refutes H3.
- Tail LR (FINAL_DIV_FACTOR): no effect (B2 ESTABLISHED). Aug/wd knobs: exhausted (B3 ESTABLISHED).
All generalisation levers (mixup/cutmix/wd/dropout/stoch-depth) are FROZEN. The editable surface
(schedule shape, GRAD_CLIP, BN_MOMENTUM, capacity, arch) affects optimisation speed / FITTING, not
generalisation — so under the gap rule it cannot produce a promotable gain. Probing it without a
measurement-explaining hypothesis would be tuning (forbidden).
R7b (dynamics.jsonl): grad norms FLAT to ep40 (no instability → GRAD_CLIP not motivated); upd_ratio
collapses to 1e-4 (frozen by anneal, gradients still present) BUT B2 showed 100x tail-LR doesn't lift
val → binding constraint is generalisation, not optimisation speed. train_clean_loss 0.99 vs val_loss
1.35; val_ece 0.03→0.17 (miscalibration from memorising). Confirms the ceiling.

## ESTABLISHED facts (belief.py; code 539fc780b93b master)
- B2 (post 0.998): tail-LR probe (FINAL_DIV_FACTOR 5000→50, ep30 branch, 10ep, 2 seeds) d_val
  -0.04/-0.01 → plateau is structural, not an anneal artifact.
- B3 (post 0.970): frontier peak − master = +1.39 < floor 1.89 → regularisation knobs exhausted.
- B6 (post 0.996): BASE_LEARNING_RATE 2e-3 lifts final_val_acc Δ>0.84 (s0 +1.78, s1 +2.02).
- B7 (post 0.995): same widens train-val gap Δgap>0.5 (s0 +0.58, s1 +1.09) → NOT promotable.
- Inconclusive: B1 (tail-LR lifts val, post 0.13), B4/B5 (capacity, post 0.653, 1 seed killed),
  B8 (1.5x LR promotable on gap, post 0.540, s0 d_gap 0.84 FAIL).

## Key numbers
- master: final_val_acc 66.87, best 66.87@ep40, tail_gap 11.21 (train_clean ~77.9, val ~66.7).
- Noise: probe floor ±1.89 (branch20, 5ep, paired rms 0.629 over 6); full-run seed Δ 0.42;
  promotion threshold = max(0.6, 2·seedΔ) = 0.84; GAP_TOL 0.5.
- LR ladder (full runs, last-3): 1e-3 val 66.87/gap 11.21; 1.5e-3 val 67.77/gap 12.05 (Δ+0.90/+0.84);
  2e-3 val 68.65-68.89/gap 11.79-12.30 (Δ+1.78..+2.02/+0.58..+1.09). Gap cost ~constant ~0.84.
- errors.json: top1 66.8, top3 85.3, top5 91.0, top10 95.7; NCM 64.9 (Δ vs head −1.9);
  val_ceiling_estimate 100 (tail hard-but-learnable, not mislabels).
- curves.json: steps-axis budget@90 = 122 ep (3.0× current), rising@ref True (but raw tail flat =
  anneal artifact); data-axis asymptote 79.84 < 90.

## Next experiments (ranked; top = next run)
NONE within the rules. The recipe is at its ceiling: the only val gain (peak LR +1.9) is
gap-blocked by intrinsic memorisation, and no generalisation lever is editable. Remaining
editable knobs (GRAD_CLIP, BN_MOMENTUM, PCT_START, DIV_FACTOR, ATTN_SCALE_BY_HEAD_DIM, arch)
are optimisation/fitting levers with no measurement-explaining hypothesis → probing = tuning.
→ Wrote STOP. Open questions for the operator below.