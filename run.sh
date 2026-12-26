#!/usr/bin/env bash
# One-shot: clone + setup + start harness. Invoke from a notebook cell:
#   !GITHUB_REMOTE=https://github.com/you/ScientificLLM.git \
#    GITHUB_TOKEN=ghp_... bash /kaggle/working/ScientificLLM/run.sh
set -euo pipefail

export GITHUB_REMOTE="${GITHUB_REMOTE:?set GITHUB_REMOTE}"
export GITHUB_TOKEN="${GITHUB_TOKEN:?set GITHUB_TOKEN}"
export GITHUB_BRANCH="${GITHUB_BRANCH:-diagnosis-first}"

# Select engine: claude-code (default) or qwen
export HARNESS_ENGINE="${HARNESS_ENGINE:-claude-code}"
REPO="${REPO:-/kaggle/working/ScientificLLM}"

# If not cloned yet, clone (bootstrap); else rely on setup's own pull.
if [ ! -d "$REPO/.git" ]; then
  URL="$GITHUB_REMOTE"
  [[ "$URL" != *"@"* ]] && URL="${URL/https:\/\//https://$GITHUB_TOKEN@}"
  git clone --branch "$GITHUB_BRANCH" "$URL" "$REPO"
fi

exec bash "$REPO/src/setup_claude_qwen.sh"