#!/usr/bin/env bash
# Claude Code + quantised Qwen on a Kaggle "GPU T4 x2" session.
# Notebook settings needed: Accelerator = GPU T4 x2, Internet = On.
#
#   bash setup_claude_qwen.sh                  # default preset (qwen4 UD-IQ4_XS)
#   PRESET=qwen3.6 bash setup_claude_qwen.sh   # Qwen3.6-35B-A3B (mature)
#   PRESET=qwen4 bash setup_claude_qwen.sh     # Qwen4-35B-A3B UD-IQ4_XS (~20.5 GB resident)
#
#   PRESET=mistral bash setup_claude_qwen.sh   # Mistral 5 Nano 95B UD-IQ3_XXS (GPU + RAM)
#     NCMOE=14  (if mistral fails to load: keep experts of the first 14 layers on CPU)
#
# Optional: CTX=65536  THINKING=off  PORT=8001
#           REBUILD=1  (git update + incremental rebuild of llama.cpp)
#           FRESH=1    (wipe the build dir, full rebuild)
#
# Everything small and expensive to recreate (llama-server binary, llama.cpp
# build tree, Claude Code binary, launcher, config) lives in /kaggle/working,
# so later runs skip compiling and installing. Only the big model is in /kaggle/tmp.
# The model server listens on 127.0.0.1 only. No public tunnel is opened.
set -euo pipefail




PRESET="${PRESET:-qwen4}"
THINKING="${THINKING:-on}"
PORT="${PORT:-8001}"
REBUILD="${REBUILD:-0}"
FRESH="${FRESH:-0}"
# Mistral 5 Nano (arch "nemochonk") needs llama.cpp b13445 or newer
if [ "$PRESET" = mistral ]; then
  LLAMA_REF="${LLAMA_REF:-b13667}"
else
  LLAMA_REF="${LLAMA_REF:-77d428c}"
fi
WORK="${WORK:-/kaggle/tmp/claude-qwen}"          # model — outside the repo, never pushed
REPO="${REPO:-/kaggle/working/ScientificLLM}"
KEEP="${KEEP:-$REPO/Runtime/claude-qwen}"        # builds, binaries, claude-config — all u
BIN_DIR="${BIN_DIR:-/usr/local/bin}"
ALIAS="qwen-local"

KEEP_BIN="$KEEP/bin"
SRC="$KEEP/llama.cpp"
SERVER="$KEEP_BIN/llama-server"
RESTORE_MATCH=(-name llama-server)
if [ "$PRESET" = mistral ]; then
  # separate binary, so the saved Qwen build is never reused for Mistral
  SERVER="$KEEP_BIN/$LLAMA_REF/llama-server"
  RESTORE_MATCH=(-path "*/$LLAMA_REF/llama-server")
fi
CLAUDE_BIN="$KEEP_BIN/claude"
LAUNCHER="$KEEP_BIN/claude-qwen"

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

mkdir -p "$KEEP_BIN" "$(dirname "$SERVER")" "$KEEP/claude-config" "$WORK/models/$PRESET"

# Both T4s must be visible to llama-server (nvidia-smi ignores this variable,
# so a stray CUDA_VISIBLE_DEVICES=0 would silently hide GPU 1).
unset CUDA_VISIBLE_DEVICES

# ---------------------------------------------------------------- PATH
export PATH="$KEEP_BIN:$HOME/.local/bin:$PATH"
cat >"$KEEP/env.sh" <<EOF
export PATH="$KEEP_BIN:\$HOME/.local/bin:\$PATH"
EOF

GPU_ARGS=()
CACHE_RAM=4096

case "$PRESET" in
  qwen3.6)
    HF_REPO="unsloth/Qwen3.6-35B-A3B-GGUF"
    INCLUDE="Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"    # 22.4 GB
    PATTERN="Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
    NEED_GB=30
    CTX="${CTX:-65536}"
    EXTRA=()
    SAMPLING=(--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;
  qwen3.8)
    HF_REPO="unsloth/Qwen3.8-27B-GGUF"
    INCLUDE="Qwen3.8-27B-UD-Q4_K_XL.gguf"       # 17.7 GB
    PATTERN="Qwen3.8-27B-UD-Q4_K_XL.gguf"
    NEED_GB=24
    CTX="${CTX:-32768}"
    EXTRA=()
    SAMPLING=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;
  qwen4)
    HF_REPO="unsloth/Qwen4-35B-A3B-GGUF"
    INCLUDE="UD-Q4_K_XL/*"                       # ~32 GB download, ~20.5 GB resident
    PATTERN="*UD-Q4_K_XL-00001-of-*.gguf"
    NEED_GB=34
    CTX="${CTX:-262144}"
    EXTRA=()
    SAMPLING=(--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;
  mistral)
    HF_REPO="unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
    INCLUDE="*UD-IQ3_XXS*.gguf"                  # ~41.4 GB
    PATTERN="*UD-IQ3_XXS*.gguf"
    NEED_GB=46
    CTX="${CTX:-65536}"
    EXTRA=()
    SAMPLING=(--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005)
    CACHE_RAM=1024                               # RAM is needed for the experts
    GPU_ARGS=()
    if [ -n "${NCMOE:-}" ]; then
      GPU_ARGS=(--n-cpu-moe "$NCMOE")
    else
      GPU_ARGS=(--cpu-moe --moe-cache-fit --fit-target 1024)
    fi
    ;;
  glimmer)
    HF_REPO="unsloth/Muse-Glimmer-1.5-30B-GGUF"
    INCLUDE="*UD-Q4_K_XL*.gguf"
    PATTERN="*UD-Q4_K_XL*.gguf"
    NEED_GB=24
    CTX="${CTX:-262144}"
    EXTRA=()
    SAMPLING=(--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0)   # starting guess
    ;;
  *) die "Unknown PRESET '$PRESET' (use qwen3.6, qwen3.8, qwen4, or mistral)" ;;
esac

case "$THINKING" in
  on)  EXTRA+=(--reasoning-effort low) ;;
  off) EXTRA+=(--reasoning off); SAMPLING=(--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0) ;;
  *)   die "THINKING must be on or off" ;;
esac


# ---------------------------------------------------------------- repo
# Clone/fetch ScientificLLM so that state from the previous session is
# restored BEFORE the rest of setup runs. This makes claude/llama-server
# reuse hit (skip rebuild) and the harness resume (skip baseline/noise).
if [ -n "${GITHUB_REMOTE:-}" ]; then
  URL="$GITHUB_REMOTE"
  if [ -n "${GITHUB_TOKEN:-}" ] && [[ "$URL" != *"@"* ]]; then
    URL="${URL/https:\/\//https://$GITHUB_TOKEN@}"
  fi
  if [ -d "$REPO/.git" ]; then
    echo "Pulling state from GitHub into $REPO …"
    git -C "$REPO" remote set-url origin "$URL" 2>/dev/null || true
    git -C "$REPO" fetch origin "${GITHUB_BRANCH:-main}" || true
    git -C "$REPO" reset --hard "origin/${GITHUB_BRANCH:-main}" || true
  else
    echo "Cloning ScientificLLM into $REPO …"
    git clone --branch "${GITHUB_BRANCH:-main}" "$URL" "$REPO" || {
      mkdir -p "$REPO"
      git -C "$REPO" init -q
      git -C "$REPO" config user.email Elhmimdi@local
      git -C "$REPO" config user.name Elhmimdi
      git -C "$REPO" remote add origin "$URL"
      git -C "$REPO" fetch origin || true
      git -C "$REPO" checkout -B "${GITHUB_BRANCH:-main}" \
          --track "origin/${GITHUB_BRANCH:-main}" 2>/dev/null || true
    }
  fi
fi

# ---------------------------------------------------------------- checks
log "Checking the machine"
command -v nvidia-smi >/dev/null || die "No GPU. Set Accelerator to 'GPU T4 x2'."
GPUS=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=index,name,memory.total --format=csv
[ "$GPUS" -ge 2 ] || die "Found $GPUS GPU. This setup needs 'GPU T4 x2'."

HAVE_MODEL=$(find "$WORK/models/$PRESET" -name "$PATTERN" -print -quit)
FREE_GB=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')
if [ -z "$HAVE_MODEL" ] && [ "$FREE_GB" -lt "$NEED_GB" ]; then
  die "Need about ${NEED_GB} GB free in $WORK, found ${FREE_GB} GB. Delete old model files in $WORK/models to make room."
fi

# ---------------------------------------------------------------- llama.cpp
usable() { [ -x "$1" ] && "$1" --version >/dev/null 2>&1; }

if [ "$REBUILD" != 1 ] && [ "$FRESH" != 1 ] && ! usable "$SERVER" && [ -d /kaggle/input ]; then
  FOUND=$(find /kaggle/input -type f "${RESTORE_MATCH[@]}" -print -quit 2>/dev/null || true)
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

# ---------------------------------------------------------------- Claude Code
if ! [ -x "$CLAUDE_BIN" ] && [ -d /kaggle/input ]; then
  FOUND=$(find /kaggle/input -type f -path '*claude-qwen/bin/claude' -print -quit 2>/dev/null || true)
  if [ -n "$FOUND" ]; then cp "$FOUND" "$CLAUDE_BIN"; chmod +x "$CLAUDE_BIN"; fi
fi

if ! { [ -x "$CLAUDE_BIN" ] && "$CLAUDE_BIN" --version >/dev/null 2>&1; }; then
  if ! command -v claude >/dev/null || [ "$(command -v claude)" = "$CLAUDE_BIN" ]; then
    log "Installing Claude Code"
    curl -fsSL https://claude.ai/install.sh | bash
  fi
  SYS_CLAUDE=$(command -v claude) || die "Claude Code install failed."
  log "Saving Claude Code to $CLAUDE_BIN"
  cp -L "$SYS_CLAUDE" "$CLAUDE_BIN"
  chmod +x "$CLAUDE_BIN"
else
  log "Reusing saved Claude Code ($("$CLAUDE_BIN" --version 2>/dev/null | head -1))"
fi

# ---------------------------------------------------------------- free the GPUs
log "Stopping any old llama-server and waiting for GPU memory to free up"
pkill -x llama-server 2>/dev/null || true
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

# ---------------------------------------------------------------- server
log "Starting llama-server ($PRESET, context $CTX, thinking $THINKING)"
LOG="$KEEP/llama-server.log"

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

# ---------------------------------------------------------------- launcher
log "Writing the claude-qwen launcher"
cat >"$LAUNCHER" <<EOF
#!/usr/bin/env bash
# Runs Claude Code against the local Qwen server. Pass any claude arguments.
unset ANTHROPIC_API_KEY
export PATH="$KEEP_BIN:\$HOME/.local/bin:\$PATH"
export ANTHROPIC_BASE_URL="http://127.0.0.1:$PORT"
export ANTHROPIC_AUTH_TOKEN="local"
export ANTHROPIC_MODEL="$ALIAS"
export ANTHROPIC_DEFAULT_OPUS_MODEL="$ALIAS"
export ANTHROPIC_DEFAULT_SONNET_MODEL="$ALIAS"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$ALIAS"
export CLAUDE_CODE_SUBAGENT_MODEL="$ALIAS"
export CLAUDE_CONFIG_DIR="$KEEP/claude-config"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=$CTX
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=\${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-20000}
# Stops a changing header from breaking llama.cpp's prompt cache
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1
# T4s are slow on long prompts, so allow long waits
export API_TIMEOUT_MS=3600000
export API_FORCE_IDLE_TIMEOUT=0
export CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000
exec "$CLAUDE_BIN" --exclude-dynamic-system-prompt-sections "\$@"
EOF
chmod +x "$LAUNCHER"

mkdir -p "$BIN_DIR"
ln -sf "$LAUNCHER" "$BIN_DIR/claude-qwen"
ln -sf "$CLAUDE_BIN" "$BIN_DIR/claude"
ln -sf "$SERVER" "$BIN_DIR/llama-server"

# ---------------------------------------------------------------- smoke test
log "Testing a tool call through the Anthropic-style API"
REPLY=$(curl -s --max-time 600 "http://127.0.0.1:$PORT/v1/messages" \
  -H 'content-type: application/json' \
  -d '{"model":"'"$ALIAS"'","max_tokens":2048,
       "tools":[{"name":"list_files","description":"List files in a directory",
         "input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}],
       "messages":[{"role":"user","content":"Use the list_files tool on /tmp."}]}' || true)
if grep -Eq '"type" *: *"tool_use"' <<<"$REPLY"; then
  echo "Tool calling works."
else
  echo "WARNING: no tool call came back. Claude Code may not be able to edit files."
  echo "${REPLY:0:600}"
fi

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv


if [ "${SKIP_HARNESS:-0}" != "1" ]; then
  log "Starting the harness"
  exec python3 "$REPO/src/harness.py"
fi
cat <<EOF

Ready. Saved in $KEEP (survives restarts, no rebuild needed):
  llama-server, claude, claude-qwen  ->  $KEEP_BIN

A bash script can't change your notebook's PATH, so run this once in a Python cell
(on every new session, after the script finishes):

  import os; os.environ["PATH"] = "$KEEP_BIN:" + os.environ["PATH"]

Or in a terminal:  source $KEEP/env.sh

Then, in a notebook cell:

  !mkdir -p /kaggle/working/project
  !cd /kaggle/working/project && claude-qwen -p "Write hello.py and run it" \\
       --allowedTools "Read,Write,Edit,Bash" < /dev/null

In a terminal, if your session has one:  cd /kaggle/working/project && claude-qwen

Update llama.cpp later:  REBUILD=1 bash setup_claude_qwen.sh
Clean rebuild:           FRESH=1 bash setup_claude_qwen.sh
Server log:  $LOG
Stop server: pkill -x llama-server
EOF
