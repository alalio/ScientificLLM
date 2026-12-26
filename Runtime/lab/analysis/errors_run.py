"""Wrapper around the harness-owned analysis/errors.py (Framework 3, `lab errors`).

WHY THIS EXISTS
The canonical errors.py (src/analysis/errors.py, refreshed into analysis/ at
every session start — do not edit either copy) has TWO bugs that make
`lab errors` die before writing its JSON:

  1. PREPROCESSING: load_data() returns raw uint8 CIFAR tensors (tr.data), but
     the model expects the training-space input produced by data.to_input() =
     x.float().div_(255). Crash:
       RuntimeError: Input type (unsigned char) and bias type (float) ...
  2. SUPERCLASS TYPO (main(), the `psup` line): `super_of[classes[p]]` —
     super_of is a list indexed by class ID, but classes[p] is a NAME string
     (double indexing). The ground-truth line directly above indexes
     super_of[c] with the ID; the prediction line must match: super_of[p].
     Crash: TypeError: list indices must be integers or slices, not str

CLAUDE.md sanctions adding own scripts alongside the harness ones, so this
wrapper applies BOTH fixes IN MEMORY (the on-disk copies stay untouched):
it reads errors.py, patches the typo if present (tripwire-free: if a future
refresh fixes upstream, the patch is a no-op), execs the source as a module,
conditionally converts uint8->float/255 (no-op if upstream fixes that too),
and calls main(). All analysis code, JSON schema, and decision-rule hints
stay the harness's.

Preprocessing matches master/data.py to_input() exactly (float, /255, no
channel norm — consistent with exp_1: per-channel norm is neutral).

Usage (same contract as `lab errors`, explicit paths + CPU env):
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
  python3 analysis/errors_run.py \
      --run /kaggle/working/ScientificLLM/Runtime/lab/master/run \
      --code /kaggle/working/ScientificLLM/Runtime/lab/master \
      --images 5000 --out /kaggle/working/ScientificLLM/Runtime/agent_state/analysis/errors.json
"""
import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SRC_PATH = HERE / "errors.py"
SRC = SRC_PATH.read_text()

# --- Fix 2 (in-memory source patch; no-op if a future refresh fixes upstream)
BUG = "super_of[classes[p]]"
FIX = "super_of[p]"
FIXED = SRC.replace(BUG, FIX) if BUG in SRC else SRC

spec = importlib.util.spec_from_loader("errors_patched", loader=None)
errors = importlib.util.module_from_spec(spec)
errors.__file__ = str(SRC_PATH)  # keep main()'s __file__-based path resolution
exec(compile(FIXED, str(SRC_PATH), "exec"), errors.__dict__)

# --- Fix 1 (conditional preprocessing patch; no-op if upstream fixes it)
_orig_load_data = errors.load_data


def _patched_load_data(code_dir, images):
    d, config = _orig_load_data(code_dir, images)
    if d["val_x"].dtype == torch.uint8:  # harness bug 1: raw uint8 from tr.data
        d["val_x"] = d["val_x"].float().div_(255)
    if d["train_x"].dtype == torch.uint8:
        d["train_x"] = d["train_x"].float().div_(255)
    return d, config


errors.load_data = _patched_load_data

if __name__ == "__main__":
    errors.main()
