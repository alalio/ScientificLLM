# Memory digest — memory.md compressed at session start

## State at this digest (2026-12-31, round 1)
- memory.md is EMPTY (header only). This is a fresh A/B slate: the Runtime was
  cleaned to the baseline (commit 069974b). No experiments, findings, beliefs,
  or hypotheses exist yet. There is nothing to compress.

## What is known (from facts.md / lab status, not from experiments)
- Master: MaxViT-style CNN+attention hybrid, 40 epochs, val_acc 66.9 (best
  66.9 @ ep40), train-val gap 11.31 pts (last 3 ep), val_ece 0.171.
- CIFAR-100, 300 train img/class (30k), 100 val/class (10k), 32x32, no
  normalize, batch 512 (~59 steps/epoch), AdamW wd 0.1, OneCycle pct_start 0.3.
- Loss: soft-target CE on timm Mixup(0.8)/CutMix(1.0), switch 0.5, smoothing 0.1.
- Model: MBConv + PartitionAttention (MaxViT), stochastic depth 0.2,
  STEM 64ch, blocks [64,128,128,128] x [2,3,2,1], strides [1,2,1,1].
- Run cost: 2 GPUs DDP, ~32 s/epoch, ~22 min/full run. Probe floor ±1.26 pts
  (branch 20, 5 epochs, paired rms 0.421 over 6); promotion threshold 0.6.
- Code version 539fc780b93b.

## Mechanisms that survived
- (none — no experiments yet)

## Ruled out
- (none — no experiments yet)

## Open questions for this session
- Where does the error live: head/optimisation, representation, or data ceiling?
  (`lab errors` running now)
- Is the gap variance (memorisation) or bias (optimisation)? (`lab frontier`)
- Is 90% reachable with more budget? (`lab curve`)
- Is the error fine-grained WITHIN-superclass or across superclasses?