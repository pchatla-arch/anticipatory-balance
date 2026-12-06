#!/usr/bin/env bash
# One-command weekend chain for a fresh pod. Checks push access first (nothing runs if the push
# would fail), then: P2 world-model data (generated here unless a finished results/wm_data_*
# directory exists) -> published; P1 fine-tuning, three stages, each checkpoint pushed as soon as
# its stage ends; P1b memory walker, two stages, same; training logs and a status file
# published; pod stopped. A failed phase is logged and the chain goes on.
#
# Fresh pod:
#   git config --global credential.helper store
#   git clone https://github.com/pchatla-arch/anticipatory-balance.git /workspace/anticipatory-balance
#   cd /workspace/anticipatory-balance && git checkout oaa/claude-bench && BRANCH=oaa/claude-bench bash scripts/bootstrap_pod.sh
#   source /workspace/mujoco_playground/rss2025/.venv/bin/activate && tmux new -s chain
#   bash scripts/run_weekend_chain.sh 2>&1 | tee logs/chain.txt
# Skip phases with SKIP_P1=1, SKIP_P1B=1, SKIP_P2=1; keep the pod up with NO_STOP=1.
# SEED=2 trains a second seed of P1 and P1b (logdirs and checkpoints get the suffix _s2).
set -uo pipefail
cd "$(dirname "$0")/.."
TS=$(date -u +%Y%m%dT%H%M%SZ)
RESULTS_BRANCH=foresight/experiment-results
CODE_BRANCH=oaa/claude-bench
WT=/workspace/results-wt
SEED=${SEED:-1}
SFX=$([ "$SEED" = 1 ] && echo "" || echo "_s$SEED")
mkdir -p logs
say() { echo; echo "=== [$(date -u +%H:%M:%S)Z] $*"; }
STATUS=()

# --- 0. environment and push access: fail fast ------------------------------------------------
VENV=/workspace/mujoco_playground/rss2025/.venv/bin/activate
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$VENV" ]; then
  # shellcheck disable=SC1090
  source "$VENV"
fi
python -c "import jax; d=jax.devices(); print('jax devices', d); assert any(x.platform=='gpu' for x in d), 'no GPU device'" \
  || { echo "JAX with a GPU is not available: run BRANCH=$CODE_BRANCH bash scripts/bootstrap_pod.sh first"; exit 1; }
# --- 0. push access: fail fast ---------------------------------------------------------------
say "Checking push access (the first attempt asks for your GitHub username and token once)"
git fetch -q origin "$CODE_BRANCH" "$RESULTS_BRANCH" || { echo "fetch failed"; exit 1; }
if ! git push --dry-run origin "HEAD:$CODE_BRANCH" >/dev/null 2>&1; then
  echo "cannot push to origin: enter the token when prompted (git config --global credential.helper store), then rerun"; exit 1
fi
echo "push access ok"

# --- helpers ----------------------------------------------------------------------------------
sync_code() { git pull -q --rebase origin "$CODE_BRANCH" || { git rebase --abort 2>/dev/null; echo "rebase failed"; return 1; }; }
push_code() {  # push_code <message> <paths...>
  local msg=$1; shift
  git add "$@" && git commit -q -m "$msg" || { STATUS+=("commit '$msg': nothing to commit"); return 1; }
  for _ in 1 2 3; do
    sync_code && git push -q origin "$CODE_BRANCH" && { STATUS+=("pushed: $msg"); return 0; }
    sleep 10
  done
  STATUS+=("PUSH FAILED (kept locally): $msg"); return 1
}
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
latest_ckpt() { ls -d "logs/$1"/G1ActuatorDR-*/checkpoints 2>/dev/null | tail -1; }
save_ckpt() {  # save_ckpt <logdir name>
  local run step; run=$(latest_ckpt "$1"); [ -n "$run" ] || return 1
  step=$(ls -d "$run"/[0-9]* 2>/dev/null | sort | tail -1); [ -n "$step" ] || return 1
  rm -rf "checkpoints/$1" && mkdir -p "checkpoints/$1" && cp -r "$step" "checkpoints/$1/" \
    && cp "logs/$1/manifest.json" "logs/${1}_train.txt" "checkpoints/$1/" 2>/dev/null; true
}

# --- P2: generate unless a finished directory exists, then publish ----------------------------
if [ "${SKIP_P2:-0}" != 1 ]; then
  OUT=$(ls -d results/wm_data_*/ 2>/dev/null | sed 's:/$::' | sort | tail -1)
  if [ -z "$OUT" ] || [ ! -f "$OUT/summary.json" ]; then
    OUT=results/wm_data_$TS
    say "P2: generating world-model data -> $OUT (ceiling 60 min)"
    python scripts/gen_wm_data.py --impl warp --episodes 256 --batch 256 \
        --telemetry exact,declared_fast,declared --arms none,estimated_inverse,excite \
        --out "$OUT" --max-minutes 60 2>&1 | tee "logs/p2_run.txt"
  fi
  if [ -f "$OUT/summary.json" ]; then
    cp logs/p2_run.txt "$OUT/run.txt" 2>/dev/null
    say "P2: publishing $OUT"
    publish_results "$(basename "$OUT")" "P2: world-model training data ($(basename "$OUT"))"
  else
    STATUS+=("P2: no finished wm_data directory")
  fi
fi

# --- P1: fine-tuning, three stages, pushed one by one ------------------------------------------
if [ "${SKIP_P1:-0}" != 1 ]; then
  run_ft() { local S=$1 G=$2 LOAD=$3
    say "P1 stage $S (g_min $G) from $LOAD"
    python scripts/finetune_actuator_dr.py --impl warp --domain_randomization \
      --load_checkpoint_path "$LOAD" --dr_g_min "$G" \
      --num_timesteps 20000000 --num_envs 2048 --seed "$SEED" --use_tb --num_videos 0 \
      --max_minutes 60 --logdir "logs/finetune_dr_$S$SFX" 2>&1 | tee "logs/finetune_dr_${S}${SFX}_train.txt"
    if save_ckpt "finetune_dr_$S$SFX"; then
      STATUS+=("P1 $S: checkpoint saved"); push_code "P1: fine-tuned walker checkpoint, stage $G, seed $SEED" "checkpoints/finetune_dr_$S$SFX"
    else STATUS+=("P1 $S: NO checkpoint"); fi
  }
  run_ft 085 0.85 checkpoints/nominal_s1
  L=$(latest_ckpt finetune_dr_085$SFX); [ -n "$L" ] && run_ft 070 0.70 "$L" || STATUS+=("P1 070: skipped")
  L=$(latest_ckpt finetune_dr_070$SFX); [ -n "$L" ] && run_ft 055 0.55 "$L" || STATUS+=("P1 055: skipped")
fi

# --- P1b: memory walker, two stages, pushed one by one ------------------------------------------
if [ "${SKIP_P1B:-0}" != 1 ]; then
  run_mem() { local S=$1 G=$2 LOADFLAG=$3
    say "P1b stage $S (g_min $G) $LOADFLAG"
    # shellcheck disable=SC2086
    python scripts/finetune_actuator_dr.py --impl warp --domain_randomization --history_len 5 \
      $LOADFLAG --dr_g_min "$G" \
      --num_timesteps 100000000 --num_envs 4096 --seed "$SEED" --use_tb --num_videos 0 \
      --max_minutes 90 --logdir "logs/memory_dr_$S$SFX" 2>&1 | tee "logs/memory_dr_${S}${SFX}_train.txt"
    if save_ckpt "memory_dr_$S$SFX"; then
      STATUS+=("P1b $S: checkpoint saved"); push_code "P1b: memory walker checkpoint (history 5), stage $G, seed $SEED" "checkpoints/memory_dr_$S$SFX"
    else STATUS+=("P1b $S: NO checkpoint"); fi
  }
  run_mem 085 0.85 ""
  L=$(latest_ckpt memory_dr_085$SFX); [ -n "$L" ] && run_mem 055 0.55 "--load_checkpoint_path $L" || STATUS+=("P1b 055: skipped")
fi

# --- logs and status, then stop ------------------------------------------------------------------
say "Summary"
printf '%s\n' "${STATUS[@]}" | tee "logs/chain_status_$TS.txt"
mkdir -p "results/pod_chain_$TS" && cp logs/*_train.txt logs/chain*.txt logs/p2_run.txt "results/pod_chain_$TS/" 2>/dev/null
nvidia-smi --query-gpu=name --format=csv,noheader > "results/pod_chain_$TS/gpu.txt" 2>/dev/null
publish_results "pod_chain_$TS" "pod chain $TS: training logs and status"
if [ "${NO_STOP:-0}" != 1 ]; then
  say "Stopping the pod"
  if command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
    runpodctl stop pod "$RUNPOD_POD_ID" || echo "runpodctl stop failed: stop the pod from the RunPod console"
  else
    echo "runpodctl or RUNPOD_POD_ID not available: stop the pod from the RunPod console"
  fi
fi
