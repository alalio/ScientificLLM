# Memory digest — memory.md compressed at session start

## Session state (2026-12-31, fresh A/B slate)
- memory.md was EMPTY (header only) at session start — commit `ec5fc13` "run: clean
  Runtime to the baseline only (fresh A/B slate)". There is no experiment history
  to compress. This file will be rewritten each fresh conversation from memory.md.
- No experiments run yet this slate. No probes, no confirmations, no promotions.
- knowledge.json / theory.md: no biases, problems, mechanisms, ruleouts, or open
  questions registered yet.
- facts.md: setup facts only (CIFAR-100, 300 img/class, 40 epochs, MaxViT-style,
  OneCycle, AdamW wd 0.1, mixup/cutmix, stochastic depth 0.2, DDP ~32s/epoch).

## Mechanisms that survived
(none — nothing measured yet)

## Ruled out
(none)

## Noise floor
(unknown — not yet measured this slate; `lab status` shows it)