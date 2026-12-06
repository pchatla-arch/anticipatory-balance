#!/usr/bin/env bash
# One-command pod launcher: clone/update, bootstrap, authenticate, run, publish, self-stop.
#
# On a fresh RunPod GPU pod, set a token once and pipe this script in:
#
#   export GH_TOKEN=<your GitHub token with contents:write on this repo>
#   curl -fsSL https://raw.githubusercontent.com/pchatla-arch/anticipatory-balance/oaa/claude-bench/scripts/pod_run.sh | bash -s -- replication
#
# MODE (first argument): replication | seed2 | seed3
#   replication  held-out confirm split, all methods, n=EPISODES (default 64)   ~2 h
#   seed2        training seed 2 (fine-tuned + history walkers), SKIP_P2         ~3.5 h
#   seed3        training seed 3                                                 ~3.5 h
#
# The token is written only to ~/.git-credentials on this pod (chmod 600), never printed.
# Each run publishes results to the foresight/experiment-results branch and stops the pod itself.
set -euo pipefail

MODE=${1:-}
case "$MODE" in replication|seed2|seed3|video|wmseed) ;; *)
  echo "usage: pod_run.sh <replication|seed2|seed3|video|wmseed>   (got '${MODE:-}')"; exit 2 ;; esac

if [ -z "${GH_TOKEN:-}" ]; then
  echo "GH_TOKEN is not set. Results could not be pushed and would be lost when the pod stops."
  echo "Set a GitHub token with contents:write on pchatla-arch/anticipatory-balance, then rerun:"
  echo "  export GH_TOKEN=<token>"
  exit 3
fi

WS=${WS:-/workspace}
REPO="$WS/anticipatory-balance"
BRANCH=oaa/claude-bench
URL=https://github.com/pchatla-arch/anticipatory-balance.git
say() { echo; echo "=== [$(date -u +%H:%M:%S)Z] $*"; }

# --- credentials: token -> credential store, so no prompt and no token on any command line ---
git config --global credential.helper store
git config --global user.name  "${GIT_NAME:-Prasuna Chatla}"
git config --global user.email "${GIT_EMAIL:-jiljilvadi@gmail.com}"
umask 077; printf 'https://x-access-token:%s@github.com\n' "$GH_TOKEN" > "$HOME/.git-credentials"

# --- code: clone if absent, else force the working tree to match the remote branch exactly ---
say "Code on $BRANCH"
if [ ! -d "$REPO/.git" ]; then git clone -q "$URL" "$REPO"; fi
git -C "$REPO" fetch -q origin "$BRANCH"
git -C "$REPO" checkout -q -B "$BRANCH" "origin/$BRANCH"
git -C "$REPO" reset -q --hard "origin/$BRANCH"
echo "head: $(git -C "$REPO" log --oneline -1)"

# --- environment: uv, Playground venv, Menagerie assets (idempotent; seconds if already present) ---
say "Bootstrap"
BRANCH="$BRANCH" bash "$REPO/scripts/bootstrap_pod.sh"

# shellcheck disable=SC1091
source "$WS/mujoco_playground/rss2025/.venv/bin/activate"
cd "$REPO"

say "Run: $MODE"
case "$MODE" in
  replication) EPISODES=${EPISODES:-64} bash scripts/run_gpu_replication.sh ;;
  seed2)       SEED=2 SKIP_P2=1 bash scripts/run_weekend_chain.sh ;;
  seed3)       SEED=3 SKIP_P2=1 bash scripts/run_weekend_chain.sh ;;
  video)       bash scripts/run_video.sh ;;
  wmseed)      bash scripts/run_wmseed.sh ;;
esac
