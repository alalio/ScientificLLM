# facts.md — lab state (HARD LIMIT 150 lines: rewrite and compress, never append history)

## Setup (verify by reading config.py on first visit)
- CIFAR-100, TRAIN_IMAGES_PER_CLASS=300 (30k train), VAL_IMAGES_PER_CLASS=100 (10k val). No Normalize.
- BATCH_SIZE=512 → ~59 steps/epoch. EPOCHS=40.
- OneCycle, pct_start 0.3 → peak LR at epoch ~12, div_factor 25, final_div 5000.
- AdamW wd 0.1; BN/LN gains are decayed; biases + rel-pos tables exempt.
- Loss: soft-target CE on timm Mixup/CutMix (alpha 0.8/1.0, switch 0.5, smoothing 0.1).
- Model: MaxViT-style, STOCHASTIC_DEPTH 0.2.

## Run costs
- 2 GPUs (DDP): ~32 s/epoch, ~22 min/run.

## Gotchas
- Checkpoints: torch.load(p, map_location="cpu", weights_only=False); keys start with "model0.".
- metrics.json val_acc is a fraction (0.68), not a percentage.
- train_loss on mixed batches is not comparable across mixup settings; compare val_loss.

## Current bottleneck hypothesis
(update each DECIDE episode)

## Next experiments (ranked; top = next run)
1. ...
