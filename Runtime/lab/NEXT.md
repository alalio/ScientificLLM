# Next action
1. Edit exp_1/data.py:
   - to_input(x) → x/255 then (x - NORM_MEAN)/NORM_STD
   - augment(): work in [0,1] (call x/255 first, NOT to_input), apply flip/crop/jitter, then normalize at end
   - This keeps jitter clamped to [0,1] before normalization
2. Launch: nohup lab confirm 1 --seed 0 --why "Add input normalization" --predict "+3.0" > /tmp/run1.log 2>&1 &
