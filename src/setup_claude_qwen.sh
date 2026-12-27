#!/usr/bin/env bash
# Installs llama.cpp, downloads the Qwen/Glimmer GGUF and starts llama-server.
# Server only: run.sh handles the repo, Claude Code and the harness.
# The harness also calls this script to restart the server.
#   PRESET=qwen4|qwen3.6|qwen3.8|glimmer  CTX=...  THINKING=on|off  REBUILD=1  FRESH=1
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ "$PRESET" != mistral ] || die "PRESET=mistral is served by build_mistral_strata.sh"

THINKING="${THINKING:-on}"
REBUILD="${REBUILD:-0}"
FRESH="${FRESH:-0}"
LLAMA_REF="${LLAMA_REF:-77d428c}"
WORK="${WORK:-/kaggle/tmp/claude-qwen}"          # model, outside the repo
SRC="$KEEP/llama.cpp"
SERVER="$KEEP_BIN/llama-server"
LOG="$KEEP/llama-server.log"
GPU_ARGS=()
CACHE_RAM=4096

case "$PRESET" in
  qwen3.6)
    HF_REPO="unsloth/Qwen3.6-35B-A3B-GGUF"
    INCLUDE="Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"    # 22.4 GB
    PATTERN="Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
    NEED_GB=30
    EXTRA=()
    SAMPLING=(--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;
  qwen3.8)
    HF_REPO="unsloth/Qwen3.8-27B-GGUF"
    INCLUDE="Qwen3.8-27B-UD-Q4_K_XL.gguf"       # 17.7 GB
    PATTERN="Qwen3.8-27B-UD-Q4_K_XL.gguf"
    NEED_GB=24
    EXTRA=()
    SAMPLING=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;
  qwen4)
    HF_REPO="unsloth/Qwen4-35B-A3B-GGUF"
    INCLUDE="UD-Q4_K_XL/*"                       # ~32 GB download, ~20.5 GB resident
    PATTERN="*UD-Q4_K_XL-00001-of-*.gguf"
    NEED_GB=34
    EXTRA=()
    SAMPLING=(--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;
  glimmer)
    HF_REPO="unsloth/Muse-Glimmer-1.5-30B-GGUF"
    INCLUDE="*UD-Q4_K_XL*.gguf"
    PATTERN="*UD-Q4_K_XL*.gguf"
    NEED_GB=24
    EXTRA=()
    SAMPLING=(--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0)   # starting guess
    ;;
esac

case "$THINKING" in
  on)  EXTRA+=(--reasoning-effort low) ;;
  off) EXTRA+=(--reasoning off); SAMPLING=(--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0) ;;
  *)   die "THINKING must be on or off" ;;
esac

check_gpus
mkdir -p "$WORK/models/$PRESET"
HAVE_MODEL=$(find "$WORK/models/$PRESET" -name "$PATTERN" -print -quit)
FREE_GB=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')
if [ -z "$HAVE_MODEL" ] && [ "$FREE_GB" -lt "$NEED_GB" ]; then
  die "Need about ${NEED_GB} GB free in $WORK, found ${FREE_GB} GB. Delete old model files in $WORK/models to make room."
fi

# ---------------------------------------------------------------- llama.cpp
usable() { [ -x "$1" ] && "$1" --version >/dev/null 2>&1; }

if [ "$REBUILD" != 1 ] && [ "$FRESH" != 1 ] && ! usable "$SERVER" && [ -d /kaggle/input ]; then
  FOUND=$(find /kaggle/input -type f -name llama-server -print -quit 2>/dev/null || true)
  if [ -n "$FOUND" ]; then
    log "Restoring llama-server from $FOUND"
    cp "$FOUND" "$SERVER"; chmod +x "$SERVER"
  fi
fi

if [ "$REBUILD" = 1 ] || [ "$FRESH" = 1 ] || ! usable "$SERVER"; then
  log "Building llama.cpp with CUDA in $SRC (first build can take 25+ minutes)"
  apt-get update -qq
  apt-get install -y -qq build-essential cmake git curl libcurl4-openssl-dev libssl-dev >/dev/null

  if [ -e /usr/local/nvidia/lib64/libcuda.so ] && [ -d /usr/local/cuda/lib64 ] \
     && [ ! -e /usr/local/cuda/lib64/libcuda.so ]; then
    ln -s /usr/local/nvidia/lib64/libcuda.so /usr/local/cuda/lib64/libcuda.so
  fi

  if [ "$FRESH" = 1 ]; then rm -rf "$SRC"; fi

  if [ -d "$SRC/.git" ]; then
    log "Checking out pinned llama.cpp $LLAMA_REF (incremental rebuild)"
    git -C "$SRC" cat-file -e "$LLAMA_REF^{commit}" 2>/dev/null || git -C "$SRC" fetch --unshallow origin || git -C "$SRC" fetch origin
    git -C "$SRC" reset --hard "$LLAMA_REF"
  else
    rm -rf "$SRC"
    git clone https://github.com/ggml-org/llama.cpp "$SRC"
    git -C "$SRC" reset --hard "$LLAMA_REF"
  fi

  cmake -S "$SRC" -B "$SRC/build" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
    -DCMAKE_PREFIX_PATH=/usr/local/nvidia -DLLAMA_BUILD_TESTS=OFF
  cmake --build "$SRC/build" --config Release --target llama-server -j "$(nproc)"
  cp "$SRC/build/bin/llama-server" "$SERVER"
  git -C "$SRC" log -1 --format='%H %cd' >"$KEEP/llama-build.info" 2>/dev/null || true
else
  log "Reusing saved llama-server ($(cat "$KEEP/llama-build.info" 2>/dev/null | cut -c1-12 || echo unknown build))"
fi
usable "$SERVER" || die "llama-server does not run. Retry with FRESH=1."

# ---------------------------------------------------------------- model
if [ -z "$HAVE_MODEL" ]; then
  log "Downloading $HF_REPO"
  pip install -q -U huggingface_hub
  hf download "$HF_REPO" --include "$INCLUDE" --local-dir "$WORK/models/$PRESET"
fi
MODEL=$(find "$WORK/models/$PRESET" -name "$PATTERN" -print -quit)
[ -n "$MODEL" ] || die "Model file not found. Check the file list on huggingface.co/$HF_REPO"
log "Using model: $MODEL"

mkdir -p "$BIN_DIR"
ln -sf "$SERVER" "$BIN_DIR/llama-server"

# ---------------------------------------------------------------- server
free_gpus
log "Starting llama-server ($PRESET, context $CTX, thinking $THINKING)"

# --tensor-split 1,1 forces an even split across both T4s instead of
# splitting by whatever memory happens to be free at startup.
setsid nohup "$SERVER" \
  --model "$MODEL" --alias "$ALIAS" \
  --host 127.0.0.1 --port "$PORT" \
  --jinja --ctx-size "$CTX" --parallel 1 \
  --n-gpu-layers 99 --split-mode layer --tensor-split 1,1 --main-gpu 0 \
  --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --cache-ram "$CACHE_RAM" \
  "${GPU_ARGS[@]}" \
  "${EXTRA[@]}" "${SAMPLING[@]}" \
  >"$LOG" 2>&1 </dev/null &
SERVER_PID=$!

log "Waiting for the model to load"
READY=0
for _ in $(seq 1 360); do
  if curl -fs "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then READY=1; break; fi
  kill -0 "$SERVER_PID" 2>/dev/null || break
  sleep 5
done
if [ "$READY" != 1 ]; then
  tail -n 40 "$LOG" >&2
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv >&2
  die "Server did not start. Full log: $LOG  (out of memory? try CTX=32768)"
fi
