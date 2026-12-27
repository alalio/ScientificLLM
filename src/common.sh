# Shared by run.sh and the setup scripts. Source it, don't run it.
PRESET="${PRESET:-qwen4}"
PORT="${PORT:-8001}"
REPO="${REPO:-/kaggle/working/ScientificLLM}"
KEEP="${KEEP:-$REPO/Runtime/claude-qwen}"        # builds, binaries, claude-config
BIN_DIR="${BIN_DIR:-/usr/local/bin}"
ALIAS="qwen-local"
KEEP_BIN="$KEEP/bin"

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

case "$PRESET" in
  qwen3.6|mistral) CTX="${CTX:-65536}" ;;
  qwen3.8)         CTX="${CTX:-32768}" ;;
  qwen4|glimmer)   CTX="${CTX:-262144}" ;;
  *) die "Unknown PRESET '$PRESET' (use qwen3.6, qwen3.8, qwen4, glimmer or mistral)" ;;
esac
export PRESET PORT CTX REPO KEEP

mkdir -p "$KEEP_BIN" "$KEEP/claude-config"
# both T4s must stay visible to the model server
unset CUDA_VISIBLE_DEVICES
[[ ":$PATH:" == *":$KEEP_BIN:"* ]] || export PATH="$KEEP_BIN:$HOME/.local/bin:$PATH"

check_gpus() {
  log "Checking the machine"
  command -v nvidia-smi >/dev/null || die "No GPU. Set Accelerator to 'GPU T4 x2'."
  local n; n=$(nvidia-smi -L | wc -l)
  nvidia-smi --query-gpu=index,name,memory.total --format=csv
  [ "$n" -ge 2 ] || die "Found $n GPU. This setup needs 'GPU T4 x2'."
}

# Strata is several processes: the "strata launch" client, the Python server
# (python -m serve.server) and the strata-nemochonk engine that holds the GPUs.
STRATA_PROCS='launch --family nemochonk|-m serve\.server|serve/server\.py|strata_control|strata-nemochonk'
stop_strata() {
  pkill -f -- "$STRATA_PROCS" 2>/dev/null || true
  for _ in $(seq 1 30); do pgrep -f -- "$STRATA_PROCS" >/dev/null || break; sleep 1; done
  pkill -9 -f -- "$STRATA_PROCS" 2>/dev/null || true
  # anything of Strata's still on a GPU under another name
  local pid
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
    if tr '\0' ' ' 2>/dev/null <"/proc/$pid/cmdline" | grep -qi strata; then kill -9 "$pid" 2>/dev/null || true; fi
  done
}

# stop any old model server (either backend) and wait for the GPU memory
free_gpus() {
log "Stopping any old llama-server and waiting for GPU memory to free up"
pkill -x llama-server 2>/dev/null || true
stop_strata
for _ in $(seq 1 30); do
  pgrep -x llama-server >/dev/null || break
  sleep 1
done
pkill -9 -x llama-server 2>/dev/null || true

BUSY=0
for _ in $(seq 1 30); do
  BUSY=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>500' | wc -l)
  [ "$BUSY" -eq 0 ] && break
  sleep 2
done
if [ "$BUSY" -ne 0 ]; then
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv || true
  die "GPU memory is still in use by another process (often PyTorch/TensorFlow in this notebook). Free it or restart the session."
fi
}
