# MEMORY_DIGEST — compressed from memory.md (≤300 lines)

Generated: round 1, fresh conversation. Source memory.md contains no
experiment entries yet (header only). This digest is rewritten each fresh
session; it is not append-only.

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

## Experiments
None yet. No hypotheses registered, no beliefs registered, no probes,
no confirms, no promotions.

## Mechanisms that survived
None — nothing tested yet.

## Ruled out
Nothing — no idea has been tested yet. Do not treat any plausible
explanation (capacity, budget, regularization, head, data ceiling) as
refuted; all are open until a registered belief is tested.

## Open questions (round 1)
1. Where does the 33-pt gap to 90% live: head, representation, or data
   ceiling? → `lab errors` (framework 3, first).
2. Is 90% reachable with more budget under this recipe? → `lab curve`.
3. Is the 11.4-pt train-val gap fixable with regularization knobs, or
   structural? → `lab frontier`.
Run in order 3 → 1 → 2; register a belief per hint before probing.
