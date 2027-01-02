# Next action

1. **Operator unblock (highest value):** fix the matched-master-seed path so
   `lab promote 2` can run — exp_2 (alpha-decay floor 0.25×) is the best
   promotable candidate (67.86/68.25, mean Δ +1.16, mean Δgap +0.48). Issue
   filed in Round 1. Fix suggestion: allow `lab confirm master --seed N` or
   exempt master-equivalent exps from the identical-code precheck, and make
   early-kill compare against a same-seed control, not master seed 0.
2. If promotion stays blocked, the next science question is the dose optimum:
   floor 0.15× confirm (between exp_2 +1.16/Δgap +0.48 and exp_8 +1.49/+0.53)
   — only if the operator wants a gap-safe +1.5 candidate.
3. Do NOT re-test: capacity, pct_start, BN_MOMENTUM, attention scale,
   partition 4, aug×wd knobs (all ruled out in K).
4. Remaining open question Q4 (stacking) has no positive second lever left;
   close it if no new mechanism emerges.
