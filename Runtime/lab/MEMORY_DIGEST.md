# Memory digest — memory.md compressed at session start

Compressed 2027-01-01 (Round 1, fresh conversation). Source `memory.md` was an
empty placeholder ("# Experiment log (append-only)") — this is a re-cleaned
baseline slate. No prior experiments, hypotheses, beliefs, findings, or
mechanisms exist yet.

## Experiments
(none)

## Surviving mechanisms
(none — K empty; theory.md shows no biases, problem facts, mechanisms, ruled-outs, or open questions)

## Ruled out
(none)

## Setup (from facts.md, verify against master/config.py on first visit)
- CIFAR-100, 300 train / 100 val images per class (30k / 10k). No Normalize.
- BATCH_SIZE=512 (~59 steps/epoch), EPOCHS=40.
- OneCycle, pct_start 0.3 (peak LR ~epoch 12), div_factor 25, final_div 5000.
- AdamW wd 0.1; BN/LN gains decayed; biases + rel-pos tables exempt.
- Loss: soft-target CE on timm Mixup/CutMix (alpha 0.8/1.0, switch 0.5, smoothing 0.1).
- Model: MaxViT-style, STOCHASTIC_DEPTH 0.2.
- Run cost: 2 GPUs (DDP) ~32 s/epoch, ~22 min/run.

## Gotchas (from facts.md)
- Checkpoints: `torch.load(p, map_location="cpu", weights_only=False)`; keys start with "model0.".
- metrics.json val_acc is a fraction (0.68), not a percentage.
- train_loss on mixed batches is not comparable across mixup settings; compare val_loss.
