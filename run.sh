#!/usr/bin/env bash

# One-shot: clone + setup + start harness. Invoke from a notebook cell:
#   !GITHUB_REMOTE=https://github.com/you/ScientificLLM.git \
#    GITHUB_TOKEN=ghp_... bash /kaggle/working/ScientificLLM/run.sh
set -euo pipefail

export GITHUB_REMOTE="${GITHUB_REMOTE:?set GITHUB_REMOTE}"
export GITHUB_TOKEN="${GITHUB_TOKEN:?set GITHUB_TOKEN}"
export GITHUB_BRANCH="${GITHUB_BRANCH:-main}"

# Select engine: claude-code (default) or qwen
export HARNESS_ENGINE="${HARNESS_ENGINE:-claude-code}"
REPO="${REPO:-/kaggle/working/ScientificLLM}"

# Clone or pull FIRST, so every script below is the latest version.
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

source "$REPO/src/common.sh"

# pick the model server
if [ "$PRESET" = mistral ]; then
  bash "$REPO/src/build_mistral_strata.sh"
else
  bash "$REPO/src/setup_claude_qwen.sh"
fi

bash "$REPO/src/setup_client.sh"

if [ "${SKIP_HARNESS:-0}" != 1 ]; then
  log "Starting the harness"
  exec python3 "$REPO/src/harness.py"
fi
