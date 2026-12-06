#!/usr/bin/env bash
# Render the submission video on a GPU pod (EGL): frozen walker with no correction vs the proposed
# world-model correction, same fault scenario. Publishes the mp4 to the results branch and stops the pod.
#   bash scripts/run_video.sh            # proposed=wm_rollout, family=gain_055
# Env: PROPOSED (wm_rollout|wm_cautious), FAMILY, NO_STOP=1 to keep the pod up.
set -uo pipefail
cd "$(dirname "$0")/.."
TS=$(date -u +%Y%m%dT%H%M%SZ)
RESULTS_BRANCH=foresight/experiment-results
WT=/workspace/results-wt
PROPOSED=${PROPOSED:-wm_rollout}
FAMILY=${FAMILY:-gain_055}
OUT=results/improvement_video_${PROPOSED}_${TS}
say() { echo; echo "=== [$(date -u +%H:%M:%S)Z] $*"; }

VENV=/workspace/mujoco_playground/rss2025/.venv/bin/activate
[ -z "${VIRTUAL_ENV:-}" ] && [ -f "$VENV" ] && source "$VENV"
export MUJOCO_GL=egl
python -c "import jax; assert any(d.platform=='gpu' for d in jax.devices()), 'no GPU'" \
  || { echo "no GPU; run bootstrap first"; exit 1; }

git fetch -q origin "$RESULTS_BRANCH" || true
git push --dry-run origin HEAD:oaa/claude-bench >/dev/null 2>&1 || { echo "cannot push: store the token first"; exit 1; }
echo "push access ok"

say "Rendering $PROPOSED on $FAMILY"
python scripts/render_improvement_video.py --proposed "$PROPOSED" --family "$FAMILY" \
    --impl warp --episodes 16 --steps 300 --out "$OUT" 2>&1 | tee "logs/video_${TS}.txt"
mkdir -p "$OUT" && cp "logs/video_${TS}.txt" "$OUT/" 2>/dev/null || true

say "Publishing"
if [ ! -d "$WT/.git" ]; then git worktree add --track -b "$RESULTS_BRANCH" "$WT" "origin/$RESULTS_BRANCH" 2>/dev/null \
  || git worktree add "$WT" "$RESULTS_BRANCH"; fi
git -C "$WT" pull -q --rebase origin "$RESULTS_BRANCH" || true
mkdir -p "$WT/results" && rm -rf "$WT/$OUT" && cp -r "$OUT" "$WT/results/"
git -C "$WT" add "results/$(basename "$OUT")" \
  && git -C "$WT" commit -q -m "Improvement video: $PROPOSED vs none on $FAMILY ($TS)" \
  && for _ in 1 2 3; do git -C "$WT" pull -q --rebase origin "$RESULTS_BRANCH"; \
       git -C "$WT" push -q origin "$RESULTS_BRANCH" && { echo "published $OUT"; break; }; sleep 8; done

if [ "${NO_STOP:-0}" != 1 ] && command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  say "Stopping the pod"; runpodctl stop pod "$RUNPOD_POD_ID" || echo "stop failed: stop from the console"
fi
