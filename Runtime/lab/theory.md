# theory.md — rendered from knowledge.json (do NOT hand-edit; use `lab know`)

## Model inductive biases
- [MB1] Trained linear head (66.86) barely beats nearest-centroid on the same features (65.12, Fisher ratio 0.61): the head is not the binding constraint; feature geometry is  (findings ['F2'])
- [MB2] At ep40 the model is still fitting (train_clean_acc 78.2 and rising, CKA ep20->final 0.68) yet val is flat with an 11.3pt gap: late training moves the representation without improving generalisation  (findings ['F5'])
- [MB3] The 11.3pt gap is fitting/bias, not variance: frontier train_clean caps at 60-66 across all aug x wd cells and val tracks train_clean; removing mixup raises train_clean and val together; extra capacity underfits  (findings ['F10', 'F12', 'F16'])

## Problem structure
- [PS1] CIFAR-100 errors are fine-grained: 42.7% of mapped errors fall within the same superclass, so the discriminative signal needed is within-superclass detail, not coarse category  (findings ['F3'])
- [PS2] Only 300 train images/class at 32x32; the true class is in the top-10 of the final model for 95.7% of val but rank-1 only 66.9%, so ranking information exists but fine-grained separation at rank 1 fails  (findings ['F1'])
- [PS3] The never-learned val tail is partly under-training, not pure label noise: a clean-target decay phase learned ~4.4pts of val that master never learned at any checkpoint (ceiling estimate is recipe-dependent: 71.88 master -> 76.28 exp_1)  (findings ['F21'])

## Mechanisms (the mismatch; status derived from its belief)
- [M1] Soft Mixup/CutMix targets blunt within-superclass margins in the decay phase: switching to clean label-smoothed targets from ep20 raises val (+3.1 mean over 2 seeds) and fitting together, at the cost of a wider train-val gap  (belief B1=ESTABLISHED, explains 0.4)
- [M2] Partial softening (mixup-alpha decay ep20->40 to 0.25x) retains about half the clean-phase val gain (+1.2 vs +2.3) with no gap cost (+0.48) - the margin-sharpening benefit is dose-dependent, not binary  (belief B3=inconclusive, explains 0.25)

## Ruled out (monotone)
- Late-stage capacity (widen [64,128,192,256], deepen [2,3,3,2]) under the frozen 40-epoch recipe  (killed by B4)
- Earlier OneCycle peak (pct_start 0.1) as a fitting fix  (killed by B5)
- BN_MOMENTUM 0.1 as a final-val fix (branch probe gain inverts on full run)  (killed by B6)
- ATTN_SCALE_BY_HEAD_DIM False (original feat_dim scaling)  (killed by B7)
- Regularisation knobs (aug x wd) as a gap fix - frontier peak within noise of master cell  (killed by F10)
- Partition size 4 (finer local attention) as a fine-grained fix  (killed by B8)

## Open questions (the ignorance frontier — `lab next` ranks these)
- [Q4] Can alpha-decay + a second orthogonal lever (e.g. partition size) stack to >+2 val with gap <= +0.5?  (metric val_acc, info 0.6)

## Loss (learning curve): unexplained=0.6 established=1 open=1
