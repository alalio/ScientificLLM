#!/usr/bin/env bash
# Serves Mistral (NemoChonk Compact) with Strata on two T4s.
# Called by setup_claude_qwen.sh when PRESET=mistral. Returns once the model is loaded.
set -euo pipefail

CTX="${CTX:-65536}"
PORT="${PORT:-8001}"
KEEP="${KEEP:-/kaggle/working/ScientificLLM/Runtime/claude-qwen}"
log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
mkdir -p "$KEEP"

log "Starting Strata (NemoChonk Compact on 2 GPUs, context $CTX)"
LOG="$KEEP/strata.log"
STRATA="$HOME/.local/bin/strata"
CFG="$HOME/.local/share/strata/install/strata-nemochonk-compact.json"
VRAM_RESERVE="${VRAM_RESERVE:-3}"   # GiB left free on each GPU for training
if [ ! -x "$STRATA" ]; then
  curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o /tmp/strata-install.sh
  sh /tmp/strata-install.sh
fi
LAUNCH=("$STRATA" launch --family nemochonk --model compact --gpu 0,1
  --context "$CTX" --vision off --tune skip --access local --port "$PORT"
  --data-dir /kaggle/tmp/strata --yes --no-tui)
# first run of a session: a normal launch installs the model and writes the config
if [ ! -f "$CFG" ]; then
  "${LAUNCH[@]}" >"$LOG" 2>&1 </dev/null || true
fi
[ -f "$CFG" ] || { tail -n 40 "$LOG" >&2; die "Strata config not found: $CFG"; }
python3 - "$CFG" "$VRAM_RESERVE" <<'PY'
import json, sys
path, reserve = sys.argv[1], sys.argv[2]
cfg = json.load(open(path))
cfg.update(gpu=[0, 1], gpus_asked=True, gpu_order="as_given",
           gpu_roles={"0": "main", "1": "helper"},
           user_args=["--peer-device", "1", "--peer-pool", "--vram-reserve", reserve])
json.dump(cfg, open(path, "w"), indent=2)
PY
setsid nohup "${LAUNCH[@]}" >>"$LOG" 2>&1 </dev/null &
log "Waiting for the model to load"
READY=0
for _ in $(seq 1 360); do
  if curl -fs "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -Eq '"loaded": *true'; then READY=1; break; fi
  sleep 5
done
if [ "$READY" != 1 ]; then
  tail -n 40 "$LOG" >&2
  die "Strata did not start. Full log: $LOG"
fi

