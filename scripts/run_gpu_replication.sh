#!/usr/bin/env bash
# GPU replication of the paired bench at n = 32 (four times the CPU protocol's 8), for the
# six belief-to-action maps on the frozen walker and for the two adapted walkers. No new
# method, no retuning: the same families, presets, bound, frozen gate and world-model weights
# (results/wm1_v0/weights.npz, committed) as the CPU runs. Each run is published on the
# results branch as it finishes; the pod stops itself at the end.
#
#   cd /workspace/anticipatory-balance && git pull origin oaa/claude-bench
#   tmux new -s rep
#   bash scripts/run_gpu_replication.sh 2>&1 | tee logs/replication.txt
# EPISODES=64 bash scripts/run_gpu_replication.sh   (default 32; the directory name records the count)
set -uo pipefail
cd "$(dirname "$0")/.."
EPISODES=${EPISODES:-32}
TS=$(date -u +%Y%m%dT%H%M%SZ)
RESULTS_BRANCH=foresight/experiment-results
CODE_BRANCH=oaa/claude-bench
WT=/workspace/results-wt
mkdir -p logs
say() { echo; echo "=== [$(date -u +%H:%M:%S)Z] $*"; }
STATUS=()
# STAGES selects which stages run (space-separated: nominal_declared nominal_exact finetuned memory); default all.
want() { case " ${STAGES:-all} " in *" all "*|*" $1 "*) return 0;; *) return 1;; esac; }

VENV=/workspace/mujoco_playground/rss2025/.venv/bin/activate
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$VENV" ]; then
  # shellcheck disable=SC1090
  source "$VENV"
fi
python -c "import jax; d=jax.devices(); print('jax devices', d); assert any(x.platform=='gpu' for x in d), 'no GPU device'" \
  || { echo "JAX with a GPU is not available: run BRANCH=$CODE_BRANCH bash scripts/bootstrap_pod.sh first"; exit 1; }
say "Checking push access"
git fetch -q origin "$CODE_BRANCH" "$RESULTS_BRANCH" || { echo "fetch failed"; exit 1; }
git push --dry-run origin "HEAD:$CODE_BRANCH" >/dev/null 2>&1 || { echo "cannot push: store the token first (git config --global credential.helper store), then rerun"; exit 1; }
echo "push access ok"
[ -f results/wm1_v0/weights.npz ] || { echo "results/wm1_v0/weights.npz missing: git pull origin $CODE_BRANCH"; exit 1; }

results_wt() {
  if [ ! -e "$WT/.git" ]; then
    if git show-ref -q --verify "refs/heads/$RESULTS_BRANCH"; then git worktree add -q "$WT" "$RESULTS_BRANCH"
    else git worktree add -q --track -b "$RESULTS_BRANCH" "$WT" "origin/$RESULTS_BRANCH"; fi
  fi
  git -C "$WT" pull -q --rebase origin "$RESULTS_BRANCH" || true
}
publish_results() {  # publish_results <dir under results/> <message>
  results_wt || { STATUS+=("publish $1: worktree failed"); return 1; }
  mkdir -p "$WT/results" && rm -rf "$WT/results/$1" && cp -r "results/$1" "$WT/results/" \
    && git -C "$WT" add "results/$1" && git -C "$WT" commit -q -m "$2" || { STATUS+=("publish $1: nothing to commit"); return 1; }
  for _ in 1 2 3; do
    git -C "$WT" pull -q --rebase origin "$RESULTS_BRANCH"; git -C "$WT" push -q origin "$RESULTS_BRANCH" && { STATUS+=("published: $1"); return 0; }
    sleep 10
  done
  STATUS+=("PUBLISH FAILED (kept locally): $1"); return 1
}

HEUR=results/tune_heuristic_dev_cpu_v0/heuristic.json
WM=results/wm1_v0/weights.npz
FAM=healthy,gain_085,gain_070,gain_055,gain_070_return,stale_telemetry,sensor_scale_080,sensor_bias,damping_x3
SIX=none,oracle,estimated_inverse,heuristic_gate,wm_inverse,wm_rollout,wm_cautious
BASE=none,oracle,estimated_inverse,heuristic_gate
ROOT=results/gpu_${SPLIT:-confirm}_n${EPISODES}_$TS
SPLIT=${SPLIT:-confirm}   # fresh held-out split; set SPLIT=dev only for development reruns
run() {  # run <subdir> <ceiling minutes> <bench args...>
  local sub=$1 mins=$2; shift 2
  local common=(--split "$SPLIT" --impl warp --episodes "$EPISODES" --batch "$EPISODES" --steps 300 --heuristic "$HEUR")
  local reg=()
  if [ "$SPLIT" != dev ]; then
    # Register the exact configuration and publish it BEFORE any physics runs on the held-out split.
    say "$sub: registering"
    python scripts/eval_adaptive_bench.py --out "$ROOT/$sub/registered" --register-only "${common[@]}" "$@" \
      || { STATUS+=("$sub: registration failed, not run"); return 1; }
    publish_results "$(basename $ROOT)" "Registration before run: $sub ($SPLIT split, n=$EPISODES)" \
      || { STATUS+=("$sub: registration not published, not run"); return 1; }
    reg=(--registration "$ROOT/$sub/registered/registration.json")
  fi
  say "$sub (ceiling $mins min)"
  timeout "${mins}m" python scripts/eval_adaptive_bench.py --out "$ROOT/$sub" "${common[@]}" "${reg[@]}" "$@" 2>&1 | tee "logs/rep_${sub//\//_}.txt"
  if [ -f "$ROOT/$sub/summary.json" ]; then STATUS+=("$sub: done"); else STATUS+=("$sub: NO summary (ceiling or error)"); fi
}
want nominal_declared && { run nominal/declared 40 --families $FAM --methods $SIX --telemetry declared --wm-weights $WM; publish_results "$(basename $ROOT)" "GPU run n=$EPISODES: nominal walker, six methods, declared"; }
want nominal_exact && { run nominal/exact 40 --families $FAM --methods $SIX --telemetry exact --wm-weights $WM; publish_results "$(basename $ROOT)" "GPU run n=$EPISODES: nominal walker, six methods, exact"; }
want finetuned && { run finetuned/declared 30 --families $FAM --methods $BASE --telemetry declared --checkpoint checkpoints/finetune_dr_055; publish_results "$(basename $ROOT)" "GPU run n=$EPISODES: fine-tuned walker, declared"; }
want memory && { run memory/declared 60 --families $FAM --methods $SIX --telemetry declared --checkpoint checkpoints/memory_dr_055 --history-len 5 --wm-weights $WM; publish_results "$(basename $ROOT)" "GPU run n=$EPISODES: memory walker, six methods, declared"; }

say "Summary"
printf '%s\n' "${STATUS[@]}" | tee "logs/replication_status_$TS.txt"
mkdir -p "$ROOT" && cp logs/rep_*.txt "logs/replication_status_$TS.txt" "$ROOT/" 2>/dev/null
nvidia-smi --query-gpu=name --format=csv,noheader > "$ROOT/gpu.txt" 2>/dev/null
publish_results "$(basename $ROOT)" "GPU run n=$EPISODES $TS: logs and status"
if [ "${NO_STOP:-0}" != 1 ]; then
  say "Stopping the pod"
  if command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
    runpodctl stop pod "$RUNPOD_POD_ID" || echo "runpodctl stop failed: stop the pod from the RunPod console"
  else echo "runpodctl or RUNPOD_POD_ID not available: stop the pod from the RunPod console"; fi
fi
