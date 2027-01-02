# theory.md — rendered from knowledge.json (do NOT hand-edit; use `lab know`)

## Model inductive biases
- [MB1] Trained linear head (66.86) barely beats nearest-centroid on the same features (65.12, Fisher ratio 0.61): the head is not the binding constraint; feature geometry is  (findings ['F2'])
- [MB2] At ep40 the model is still fitting (train_clean_acc 78.2 and rising, CKA ep20->final 0.68) yet val is flat with an 11.3pt gap: late training moves the representation without improving generalisation  (findings ['F5'])

## Problem structure
- [PS1] CIFAR-100 errors are fine-grained: 42.7% of mapped errors fall within the same superclass, so the discriminative signal needed is within-superclass detail, not coarse category  (findings ['F3'])
- [PS2] Only 300 train images/class at 32x32; the true class is in the top-10 of the final model for 95.7% of val but rank-1 only 66.9%, so ranking information exists but fine-grained separation at rank 1 fails  (findings ['F1'])

## Mechanisms (the mismatch; status derived from its belief)
- [M1] Soft Mixup/CutMix targets blunt within-superclass margins in the decay phase: switching to clean label-smoothed targets from ep20 raises val (+3.1 mean over 2 seeds) and fitting together, at the cost of a wider train-val gap  (belief B1=ESTABLISHED, explains 0.4)

## Ruled out (monotone)
(none yet)

## Open questions (the ignorance frontier — `lab next` ranks these)
- [Q1] Is 90% reachable with more budget (power-law asymptote) or is the recipe/capacity ceiling below it?  (metric val_acc, info 0.9)
- [Q2] Does the 28.1% never-learned val tail reflect label noise/ambiguity (hard ceiling) or under-training of hard examples?  (metric val_ceiling, info 0.8)
- [Q3] Is the 11.3pt gap variance (regularisation) or bias (features cannot separate within-superclass classes)?  (metric train_val_gap, info 0.8)

## Loss (learning curve): unexplained=0.6 established=1 open=3
