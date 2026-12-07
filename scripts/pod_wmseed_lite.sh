#!/usr/bin/env bash
# Lightweight multi-seed world-model trainer for a fresh pod.
#
# Why this exists: pod_run.sh gates EVERY mode (wmseed included) behind bootstrap_pod.sh, which
# reinstalls the full GPU simulator stack (jax-cuda, torch-cuda, mujoco, warp; ~5 GB) from scratch
# on each pod. That install is what killed the wmseed/video/replication jobs before any work ran.
# The WM trainer (scripts/world_model.py) needs only torch + numpy + jax[cpu] on recorded tensors,
# so this script skips the simulator bootstrap entirely.
#
#   export GH_TOKEN=<token with contents:write on pchatla-arch/anticipatory-balance>
#   SEEDS="1 2 3" curl -fsSL .../scripts/pod_wmseed_lite.sh | bash -s
#
# Env knobs: SEEDS (default "1 2 3"), EPOCHS (30), MAXMIN per-seed ceiling (130), THREADS (8),
#            P2 (results/wm_data_20261205T200414Z). Publishes results/wm1_v0_seed<N>/ to the branch.
set -uo pipefail

[ -z "${GH_TOKEN:-}" ] && { echo "GH_TOKEN not set; results could not be pushed. Aborting."; exit 3; }

WS=${WS:-/workspace}; REPO="$WS/anticipatory-balance"; BRANCH=oaa/claude-bench
URL=https://github.com/pchatla-arch/anticipatory-balance.git
SEEDS=${SEEDS:-"1 2 3"}; EPOCHS=${EPOCHS:-30}; MAXMIN=${MAXMIN:-130}; THREADS=${THREADS:-8}
P2=${P2:-results/wm_data_20261205T200414Z}
DEV=results/bench_dev_cpu_v1_frozen; TEST=results/bench_test_cpu_v1_frozen
LE1=results/learned_estimator_v0/metrics.json
say(){ echo; echo "=== [$(date -u +%H:%M:%S)Z] $*"; }

git config --global credential.helper store
git config --global user.name  "${GIT_NAME:-Prasuna Chatla}"
git config --global user.email "${GIT_EMAIL:-jiljilvadi@gmail.com}"
umask 077; printf 'https://x-access-token:%s@github.com\n' "$GH_TOKEN" > "$HOME/.git-credentials"

say "Clone/update $BRANCH (carries P2 + dev + test + le1)"
if [ ! -d "$REPO/.git" ]; then git clone -q "$URL" "$REPO"; fi
git -C "$REPO" fetch -q origin "$BRANCH"
git -C "$REPO" checkout -q -B "$BRANCH" "origin/$BRANCH"
git -C "$REPO" reset -q --hard "origin/$BRANCH"
cd "$REPO"
echo "head: $(git log --oneline -1)"

say "Install torch + jax[cpu] (no simulator stack)"
pip -q install --no-input numpy "jax[cpu]" scipy 2>&1 | tail -1
pip -q install --no-input torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -1 \
  || pip -q install --no-input torch 2>&1 | tail -1
python -c "import torch, jax, numpy; print('torch', torch.__version__, '| jax', jax.__version__)" \
  || { echo "import check failed"; exit 4; }

mkdir -p logs
STATUS=()
publish(){  # publish <dir under results/>
  git add -f "$1"
  git commit -q -m "World-model seed results: $(basename "$1") (lite CPU run, epochs ${EPOCHS})

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>" || { STATUS+=("nothing to commit for $1"); return 0; }
  for _ in 1 2 3; do
    git pull -q --rebase origin "$BRANCH" && git push -q origin "$BRANCH" && { STATUS+=("published $1"); return 0; }
    sleep 8
  done
  STATUS+=("PUBLISH FAILED (kept local): $1")
}

for s in $SEEDS; do
  OUT=results/wm1_v0_seed${s}
  say "Train WM seed $s -> $OUT (epochs ${EPOCHS}, threads ${THREADS}, ceiling ${MAXMIN} min)"
  rm -rf "$OUT"
  python scripts/world_model.py --dev "$DEV" --test "$TEST" --p2 "$P2" --le1 "$LE1" \
    --out "$OUT" --seed "$s" --epochs "$EPOCHS" --threads "$THREADS" --max-minutes "$MAXMIN" \
    2>&1 | tee "logs/wmseed_${s}.txt"
  mkdir -p "$OUT"; cp "logs/wmseed_${s}.txt" "$OUT/" 2>/dev/null || true
  if [ -f "$OUT/weights.npz" ]; then STATUS+=("seed $s: weights ok"); else STATUS+=("seed $s: NO weights (ceiling/error)"); fi
  publish "$OUT"
done

say "Summary"; printf '%s\n' "${STATUS[@]}"
touch "$WS/WMSEED_DONE"
echo "WMSEED_DONE"
