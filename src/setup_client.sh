#!/usr/bin/env bash
# Installs Claude Code, writes the claude-qwen launcher and tests the running
# model server. Same for both backends.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CLAUDE_BIN="$KEEP_BIN/claude"
LAUNCHER="$KEEP_BIN/claude-qwen"
cat >"$KEEP/env.sh" <<EOF
export PATH="$KEEP_BIN:\$HOME/.local/bin:\$PATH"
EOF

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

cat <<EOF

Ready. Saved in $KEEP (survives restarts, no rebuild needed):
  claude, claude-qwen  ->  $KEEP_BIN

A bash script can't change your notebook's PATH, so run this once in a Python cell
(on every new session, after the script finishes):

  import os; os.environ["PATH"] = "$KEEP_BIN:" + os.environ["PATH"]

Or in a terminal:  source $KEEP/env.sh

Then, in a notebook cell:

  !mkdir -p /kaggle/working/project
  !cd /kaggle/working/project && claude-qwen -p "Write hello.py and run it" \\
       --allowedTools "Read,Write,Edit,Bash" < /dev/null

In a terminal, if your session has one:  cd /kaggle/working/project && claude-qwen

Update llama.cpp later:  REBUILD=1 bash run.sh
Clean rebuild:           FRESH=1 bash run.sh
Server logs: $KEEP/llama-server.log or $KEEP/strata.log
EOF
