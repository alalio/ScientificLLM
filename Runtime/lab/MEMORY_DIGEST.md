# MEMORY_DIGEST (rewritten each session start; ≤300 lines)

## Experiments
(none yet — fresh lab as of round 1, 2026-12-28)

## Surviving mechanisms
(none measured yet)

## Ruled out
(none)

## Known state
- master: final_val_acc 66.87, best 66.87@ep40, train-val gap 11.21 pts, code 539fc780b93b
- noise: probe floor ±1.89 pts (branch 20, 5 epochs, paired rms 0.629 over 6); full-run seed Δ 0.42; promotion threshold 0.84
- controls: 539fc780b93b_f20_e5_s0 (cached master branch-20 control)
- No analysis JSONs yet (errors/curves/frontier not run)