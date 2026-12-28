# MEMORY_DIGEST — compressed from memory.md (≤300 lines)

Generated: round 1 (fresh conversation). Source memory.md has no experiment
entries yet (header only). This digest is rewritten each fresh session;
it is not append-only. Measurements below come from harness frameworks,
not probes — no hypotheses/beliefs registered yet.

## Baseline (master, code 539fc780b93b, seed 0, 40 epochs, 2 GPUs)
- final_val_acc 66.88 (= best @ ep40), test_acc 66.53, final_val_loss 1.347.
- Train-clean acc at ep40: 78.32; train-val gap 11.42 pts (last 3 ep).
- Val curve still creeping up at ep40 (66.45 → 66.88 over last 5 ep,
  ~0.1 pt/ep); train-clean also still rising slowly. Not a hard plateau.
- Params 3.74M. MaxViT-style: BLOCK_CHANNELS [64,128,128,128],
  BLOCK_LAYERS [2,3,2,1], STRIDES [1,2,1,1], PARTITION_SIZES all 8,
  HEAD_DIM 32, STOCHASTIC_DEPTH 0.2, EXPANSION_RATIO 4.
- Recipe: AdamW lr 1e-3 OneCycle (pct_start 0.3, div 25, final_div 5000),
  wd 0.1 (norm gains decayed, biases/rel-pos exempt), batch 512 (~59
  steps/ep), Mixup alpha 0.8 / CutMix 1.0 (switch 0.5, prob 1.0),
  label smoothing 0.1, jitter 0.2, flip + 4px crop pad. Inputs [0,1],
  no normalization. BN_MOMENTUM 0.01 (quirk), ATTN_SCALE_BY_HEAD_DIM True,
  DECAY_NORM_WEIGHTS True.
- Data: 30k train (300/class), 10k val (100/class, images 300..399).

## Noise floor (agent_state/noise.json, branch ep20, 5-epoch probes)
- Paired RMS 0.504 over 6 null seeds; probe floor ±1.51 pts (1 seed).
  k-seed mean compared with floor/sqrt(k). Full-run seed Δ 0.39 pts;
  promotion threshold 0.78; promotion requires Δ>0 and gap widening ≤ +0.5.

## Measurements (frameworks, no probes yet)
### `lab curve` (agent_state/analysis/curves.json)
- Steps axis: fit degenerate (asymptote 520, c=0.05); slope at ep40
  +0.127 pt/ep, rising=True. Hint H-budget (weak — fit unreliable).
- Data axis: 3 points (7.5k→29.12, 15k→55.68, 30k→66.88), c fixed 1.0,
  asymptote 80.16 < 90 → hint H-ceiling (weak — 3 points, c assumed).
  Treat both hints as unproven; do not quote 119.7-epoch or 80.16 as fact.
### `lab errors` (agent_state/analysis/errors.json, fixed script — see below)
- top-k @ep40 (5000 val imgs): top1 66.82, top3 85.30, top5 90.76,
  top10 95.54. @ep20: 49.44/70.0/78.56/87.44; @ep30: 63.72/83.14/89.04/94.58.
  → Information IS in the features; ranking (top-5→top-1) binds.
- NCM val_acc 65.28 vs head 66.82 (Δ −1.54): head ≈ nearest-mean.
  → "head is the bottleneck" REFUTED as stated; feature quality binds.
- Errors diffuse: normalised entropy 0.97, top-10 classes = 18.8% of
  errors (uniform 10%); 43% of mapped errors within-superclass.
- CKA ep20→final 0.68: representation still moving substantially late.
- Noise audit hint (ceiling 100.0) is degenerate: tail defined by final
  model's top loss, so "wrong at all ckpts" is near-tautological. IGNORE.
- Gotcha: seeded `analysis/errors.py` crashes (uint8 input, superclass
  indexing bug). Use `analysis/errors_fixed.py` with cmd_errors' args.

## Experiments
None yet. No hypotheses registered, no beliefs registered, no probes,
no confirms, no promotions.

## Mechanisms that survived
None — nothing tested yet.

## Ruled out
- Head-capacity bottleneck (NCM ≈ head, top-10 95.5%): the head is not
  leaving accuracy on the table vs nearest-class-mean.
- Data-ceiling evidence from noise_audit: the hint is degenerate (see above).

## Open questions (round 1)
1. Is the 11.4-pt train-val gap fixable with aug×wd knobs, or structural?
   → `lab frontier` (next).
2. If knobs exhausted: architecture / schedule / EMA probes (non-frozen
   levers only: model.py, engine.py, data.py).
3. Curve hints (H-budget vs H-ceiling) remain unproven — revisit only if
   a probe/confirm shows budget sensitivity.
