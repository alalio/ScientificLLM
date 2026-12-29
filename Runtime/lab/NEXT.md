# Next action
1. Register H7 and B6 before looking at any candidate result. Test `exp_3` with only `ATTN_SCALE_BY_HEAD_DIM=False`, smoke it, then run a paired branch20+5 probe (seeds 0,1) with a stated prediction.
2. Use the master attention measurements as the diagnosis; the competing structural-representation explanation predicts no improvement beyond the noise floor.
3. Keep master unchanged unless a full confirmation beats the promotion threshold with acceptable gap. Do not probe frozen frontier knobs through `--set`.
