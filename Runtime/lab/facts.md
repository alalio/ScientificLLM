# facts.md — lab state (HARD LIMIT 150 lines: rewrite and compress, never append history)

## Current master
- code 70824a4bc4bc (promoted from exp_3, 2026-12-30): BLOCK_LAYERS [3,4,3,2]
  (12 blocks, 5.60M params), all else = old master 539fc780b93b.
- seed 0: final_val_acc 68.45, gap 12.07; seed 1: 68.80, gap 11.63.
  Mean Δ vs old master (66.88) +1.75, mean Δgap +0.43 (promotion rule met).
- GOTCHA: master/run has NO checkpoints (promotion copy lost them; full_s0
  also lacks them; exp_3/runs/full_s1 still has ckpt_ep{10,20,30}.pt).
  Branch probes (`--from 20`) are BLOCKED until a master run regenerates
  them; `lab probe` precheck refuses. Confirm-only work until then.
  Restoring checkpoints into master/run was permission-denied — do not retry.

## ESTABLISHED facts (belief.py; state claim + code/settings with it)
- B1 (posterior 0.985): low-aug cell MIXUP_ALPHA 0.1 / CUTMIX_ALPHA 0.125 /
  JITTER 0.025 / WEIGHT_DECAY 0.001 beats master cell by +2.25 (seed 0) and
  +2.74 (seed 1) in 5-epoch probes from ep20. Measured on master
  539fc780b93b. Knobs are FROZEN — unpromotable without operator unfreeze.
- B5 (posterior 0.985): BLOCK_LAYERS [3,4,3,2] improves full-run
  final_val_acc by +1.57 (seed 0) / +1.92 (seed 1) over master 539fc780b93b
  (66.88). Promoted → master 70824a4bc4bc.
- B7 (posterior 0.985): BLOCK_LAYERS [4,5,4,3] improves full-run
  final_val_acc by +1.15 (seed 0) / +0.90 (seed 1) over master 70824a4bc4bc
  (68.45) — but mean Δgap +1.15 > +0.5, so NOT promotable. Depth saturates.

## Setup
- CIFAR-100, TRAIN_IMAGES_PER_CLASS=300 (30k train), VAL_IMAGES_PER_CLASS=100
  (10k val). No Normalize. BATCH_SIZE=512 (~59 steps/ep). EPOCHS=40.
- OneCycle pct_start 0.3 (peak ~ep12), div 25, final_div 5000; AdamW lr 1e-3,
  wd 0.1 (norm gains decayed). Mixup alpha 0.8 / CutMix 1.0 (switch 0.5,
  prob 1.0), label smoothing 0.1, jitter 0.2, flip + 4px crop pad.
- Model: MaxViT-style, STOCHASTIC_DEPTH 0.2, BN_MOMENTUM 0.01 (quirk),
  ATTN_SCALE_BY_HEAD_DIM True, DECAY_NORM_WEIGHTS True.
- Branch probes: optimizer+schedule rebuilt from config, AdamW moments kept,
  schedule fast-forwarded to branch epoch (train.py load_branch).

## Measurements (frameworks)
- errors (master 539fc780b93b, 5000 val imgs): top1 66.82 / top3 85.30 /
  top5 90.76 / top10 95.54 → info in features, ranking binds. NCM 65.28 ≈
  head 66.82 → head NOT the bottleneck. Errors diffuse (entropy 0.97),
  43% within-superclass. CKA ep20→final 0.68. Noise-audit hint degenerate —
  ignore. Use analysis/errors_fixed.py (seeded errors.py crashes: uint8 +
  superclass indexing).
- curve: steps fit degenerate (asymptote 520, c=0.05); slope at ep40
  +0.127 pt/ep, rising. Data axis (3 pts, c fixed 1.0): asymptote 80.16.
  Both hints weak — do not quote as fact.
- frontier (539fc780b93b, ep20+5ep): aug 0.5–2.0 × wd 0.01–0.5 peak Δ only
  +0.96 (within floor). Low-aug extension (aug 0.125–0.25): peak +2.25/+2.74
  (B1); wd nearly irrelevant at low aug. aug=0 cells crash (timm Mixup
  assert). Frontier master_ref falls back to first cell when no master cell
  in grid → its H-bias hint is a labeling bug; compare vs cached control.

## Noise floor
- Probe floor ±1.51 pts (1 seed, branch 20, 5 ep, paired rms 0.504, n=6);
  k-seed mean vs floor/sqrt(k). Full-run seed Δ 0.39; promotion threshold
  0.78; gap widening ≤ +0.5.

## Ruled out (probes, master 539fc780b93b, branch ep20, 5 ep, 2 seeds)
- Doubling BASE_LEARNING_RATE 1e-3→2e-3: Δval −5.27 / −4.29 (H3 refuted,
  H4 confirmed: low-aug gain is mixup-specific, not generic LR pressure).
- BN_MOMENTUM 0.01→0.1: Δval +1.24 / +0.60, mean +0.92 — within 2-seed
  floor ±1.07 (H5 inconclusive, H6 confirmed: no >floor effect).
- Head-capacity bottleneck (NCM ≈ head, top-10 95.5%).
- Width BLOCK_CHANNELS [96,192,192,192] (exp_4, seed 0): 69.80 (Δ +1.35)
  but gap +3.19 — promotion blocked; width buys train fit, not generalization.
- Depth [4,5,4,3] (exp_5, seeds 0,1): 69.60/69.35 (Δ +1.15/+0.90) but mean
  Δgap +1.15 — promotion blocked. Depth saturating.
- Errors re-run on new master (exp_3/runs/full_s1): top1 68.06/top10 95.88,
  NCM 66.90 ≈ head 68.06, CKA 0.69 — error structure unchanged by depth.

## Gotchas
- Checkpoints: torch.load(p, map_location="cpu", weights_only=False); keys
  start with "model0.". metrics.json val_acc is a fraction.
- train_loss on mixed batches not comparable across mixup settings.
- belief.py state_dir() can resolve to nested Runtime/Runtime/agent_state/;
  verify `python3 belief.py show` matches harness state before probing
  (--belief precheck reads the real agent_state/beliefs.json).
- Architecture changes cannot branch (ARCH MISMATCH) — confirm-only.
  EMA impossible (train.py harness-owned, no hook). HARNESS_SYNC_BN not
  passable via lab probe (probe_env sets only seed/stop/resume/set).

## STOP — nothing left to test within the rules (2026-12-30)
All justified non-frozen levers tested: LR (harmful), BN momentum
(sub-floor), depth (promoted once, then saturating/gap), width (gap).
Remaining known lever (low-aug, B1) is frozen. Branch probes blocked by
missing master checkpoints. Open questions for a future operator:
1. Unfreeze MIXUP_ALPHA/CUTMIX_ALPHA/JITTER/WEIGHT_DECAY → promote the
   low-aug cell (MIXUP 0.1 / CUTMIX 0.125 / JITTER 0.025 / WD 0.001,
   probe Δ +2.25/+2.74 on old master; re-confirm on new master).
2. Regenerate a master run with checkpoints to unblock branch probes.
3. Curve hints (H-budget vs H-ceiling) still unproven; 90% target likely
   unreachable at 30k train images under this recipe (data-axis asymptote
   80.16, weak fit).
