#!/usr/bin/env bash
# Train the per-servo RSSM world model at additional seeds from the committed P2 data, so the belief's
# "trained once at one seed" limitation can be removed. Publishes weights + metrics per seed and stops.
#   SEEDS="2 3" bash scripts/run_wmseed.sh
# Each seed: train (torch, CPU) with a time ceiling, then publish results/wm1_v0_seed<N>/.
set -uo pipefail
cd "$(dirname "$0")/.."
RESULTS_BRANCH=foresight/experiment-results
WT=/workspace/results-wt
SEEDS=${SEEDS:-"2 3"}
P2=${P2:-results/wm_data_20261205T200414Z}
MAXMIN=${MAXMIN:-150}
say() { echo; echo "=== [$(date -u +%H:%M:%S)Z] $*"; }
STATUS=()

VENV=/workspace/mujoco_playground/rss2025/.venv/bin/activate
[ -z "${VIRTUAL_ENV:-}" ] && [ -f "$VENV" ] && source "$VENV"
python -c "import torch" 2>/dev/null || { say "installing torch (CPU) for the world-model trainer"; pip -q install --no-input torch --index-url https://download.pytorch.org/whl/cpu || pip -q install torch; }

git fetch -q origin "$RESULTS_BRANCH" || true
git push --dry-run origin HEAD:oaa/claude-bench >/dev/null 2>&1 || { echo "cannot push: store the token first"; exit 1; }
echo "push access ok"

# P2 lives on the results branch; fetch it into the working tree if absent.
if [ ! -d "$P2" ]; then
  say "fetching P2 data $P2 from the results branch"
  git fetch -q origin "$RESULTS_BRANCH"
  git checkout "origin/$RESULTS_BRANCH" -- "$P2" || { echo "P2 data $P2 not found on $RESULTS_BRANCH"; exit 1; }
fi

publish() {  # publish <dir under results/>
  if [ ! -d "$WT/.git" ]; then git worktree add --track -b "$RESULTS_BRANCH" "$WT" "origin/$RESULTS_BRANCH" 2>/dev/null \
    || git worktree add "$WT" "$RESULTS_BRANCH"; fi
  git -C "$WT" pull -q --rebase origin "$RESULTS_BRANCH" || true
  mkdir -p "$WT/results" && rm -rf "$WT/results/$(basename "$1")" && cp -r "$1" "$WT/results/"
  git -C "$WT" add "results/$(basename "$1")" \
    && git -C "$WT" commit -q -m "World-model seed: $(basename "$1")" \
    && for _ in 1 2 3; do git -C "$WT" pull -q --rebase origin "$RESULTS_BRANCH"; \
         git -C "$WT" push -q origin "$RESULTS_BRANCH" && { STATUS+=("published $1"); return 0; }; sleep 8; done
  STATUS+=("PUBLISH FAILED (kept local): $1")
}

for s in $SEEDS; do
  OUT=results/wm1_v0_seed${s}
  say "Training world model seed $s -> $OUT (ceiling $MAXMIN min)"
  python scripts/world_model.py --p2 "$P2" --out "$OUT" --seed "$s" --max-minutes "$MAXMIN" 2>&1 | tee "logs/wmseed_${s}.txt"
  mkdir -p "$OUT" && cp "logs/wmseed_${s}.txt" "$OUT/" 2>/dev/null || true
  if [ -f "$OUT/weights.npz" ]; then STATUS+=("seed $s: weights ok"); else STATUS+=("seed $s: NO weights (ceiling/error)"); fi
  publish "$OUT"
done

say "Summary"; printf '%s\n' "${STATUS[@]}"
if [ "${NO_STOP:-0}" != 1 ] && command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  say "Stopping the pod"; runpodctl stop pod "$RUNPOD_POD_ID" || echo "stop failed: stop from the console"
fi
