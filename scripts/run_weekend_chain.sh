#!/usr/bin/env bash
# Unattended weekend chain on the pod: wait for a running P2 (gen_wm_data.py) to finish,
# publish its data on the results branch, run P1 (fine-tuning, three stages) and P1b
# (memory walker, two stages), push the checkpoints after each, publish the training logs,
# then stop the pod. Each phase is independent: a failed phase is logged and the chain
# goes on, so the pod is stopped and the logs are pushed whatever happens.
#
# From the repo root inside tmux, with the rss2025 venv active:
#   bash scripts/run_weekend_chain.sh 2>&1 | tee logs/chain.txt
# Skip phases with SKIP_P1=1, SKIP_P1B=1, SKIP_P2=1; keep the pod up with NO_STOP=1.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
TS=$(date -u +%Y%m%dT%H%M%SZ)
RESULTS_BRANCH=foresight/experiment-results
CODE_BRANCH=oaa/claude-bench
WT=/workspace/results-wt
mkdir -p logs
say() { echo; echo "=== [$(date -u +%H:%M:%S)Z] $*"; }
STATUS=()

# --- results-branch worktree (no branch switching in the working tree) -----------------
results_wt() {
  if [ ! -d "$WT/.git" ] && [ ! -f "$WT/.git" ]; then
    git fetch -q origin "$RESULTS_BRANCH" || return 1
    if git show-ref -q --verify "refs/heads/$RESULTS_BRANCH"; then
      git worktree add -q "$WT" "$RESULTS_BRANCH"
    else
      git worktree add -q --track -b "$RESULTS_BRANCH" "$WT" "origin/$RESULTS_BRANCH"
    fi
  fi
  git -C "$WT" pull -q --ff-only origin "$RESULTS_BRANCH" || true
}
publish_results() {  # publish_results <dir under results/> <message>
  results_wt || { STATUS+=("publish $1: worktree failed"); return 1; }
  mkdir -p "$WT/results" && cp -r "results/$1" "$WT/results/" \
    && git -C "$WT" add "results/$1" \
    && git -C "$WT" commit -q -m "$2" \
    && git -C "$WT" push -q origin "$RESULTS_BRANCH" \
    && STATUS+=("publish $1: pushed") || STATUS+=("publish $1: FAILED")
}
push_code() {  # push_code <paths...> -- <message>
  local paths=(); while [ "$1" != "--" ]; do paths+=("$1"); shift; done; shift
  git add "${paths[@]}" && git commit -q -m "$1" && git push -q origin "$CODE_BRANCH" \
    && STATUS+=("push $1: ok") || STATUS+=("push $1: FAILED")
}

# --- P2: wait for a running generator, then publish ----------------------------------
if [ "${SKIP_P2:-0}" != 1 ]; then
  say "P2: waiting for any running gen_wm_data.py"
  while pgrep -f scripts/gen_wm_data.py >/dev/null; do sleep 60; done
  OUT=$(ls -d results/wm_data_* 2>/dev/null | sort | tail -1)
  if [ -n "$OUT" ] && [ -f "$OUT/summary.json" ]; then
    [ -f "${OUT}_run.txt" ] && mv "${OUT}_run.txt" "$OUT/run.txt"
    say "P2: publishing $OUT"
    publish_results "$(basename "$OUT")" "P2: world-model training data ($(basename "$OUT"))"
  else
    STATUS+=("P2: no finished wm_data_* directory (summary.json missing)")
  fi
fi

# --- P1: fine-tuning, three stages ------------------------------------------------------
latest_ckpt() { ls -d "logs/$1"/G1ActuatorDR-*/checkpoints 2>/dev/null | tail -1; }
save_ckpt() {  # save_ckpt <logdir name>
  local run step; run=$(latest_ckpt "$1"); [ -n "$run" ] || return 1
  step=$(ls -d "$run"/[0-9]* 2>/dev/null | sort | tail -1); [ -n "$step" ] || return 1
  mkdir -p "checkpoints/$1" && cp -r "$step" "checkpoints/$1/" \
    && cp "logs/$1/manifest.json" "logs/${1}_train.txt" "checkpoints/$1/" 2>/dev/null; true
}
if [ "${SKIP_P1:-0}" != 1 ]; then
  run_ft() { local S=$1 G=$2 LOAD=$3
    say "P1 stage $S (g_min $G) from $LOAD"
    python scripts/finetune_actuator_dr.py --impl warp --domain_randomization \
      --load_checkpoint_path "$LOAD" --dr_g_min "$G" \
      --num_timesteps 20000000 --num_envs 2048 --seed 1 --use_tb --num_videos 0 \
      --max_minutes 60 --logdir "logs/finetune_dr_$S" 2>&1 | tee "logs/finetune_dr_${S}_train.txt"
    save_ckpt "finetune_dr_$S" && STATUS+=("P1 $S: checkpoint saved") || STATUS+=("P1 $S: NO checkpoint")
  }
  run_ft 085 0.85 checkpoints/nominal_s1
  L=$(latest_ckpt finetune_dr_085); [ -n "$L" ] && run_ft 070 0.70 "$L" || STATUS+=("P1 070: skipped, no 085 checkpoint")
  L=$(latest_ckpt finetune_dr_070); [ -n "$L" ] && run_ft 055 0.55 "$L" || STATUS+=("P1 055: skipped, no 070 checkpoint")
  ls -d checkpoints/finetune_dr_* >/dev/null 2>&1 && push_code checkpoints/finetune_dr_* -- "P1: fine-tuned walker checkpoints, stages 0.85 / 0.70 / 0.55"
fi

# --- P1b: memory walker, two stages ------------------------------------------------------
if [ "${SKIP_P1B:-0}" != 1 ]; then
  run_mem() { local S=$1 G=$2 LOADFLAG=$3
    say "P1b stage $S (g_min $G) $LOADFLAG"
    # shellcheck disable=SC2086
    python scripts/finetune_actuator_dr.py --impl warp --domain_randomization --history_len 5 \
      $LOADFLAG --dr_g_min "$G" \
      --num_timesteps 100000000 --num_envs 4096 --seed 1 --use_tb --num_videos 0 \
      --max_minutes 90 --logdir "logs/memory_dr_$S" 2>&1 | tee "logs/memory_dr_${S}_train.txt"
    save_ckpt "memory_dr_$S" && STATUS+=("P1b $S: checkpoint saved") || STATUS+=("P1b $S: NO checkpoint")
  }
  run_mem 085 0.85 ""
  L=$(latest_ckpt memory_dr_085); [ -n "$L" ] && run_mem 055 0.55 "--load_checkpoint_path $L" || STATUS+=("P1b 055: skipped, no 085 checkpoint")
  ls -d checkpoints/memory_dr_* >/dev/null 2>&1 && push_code checkpoints/memory_dr_* -- "P1b: memory walker checkpoints (history 5), stages 0.85 / 0.55"
fi

# --- logs and status to the results branch, then stop ------------------------------------
say "Summary"
printf '%s\n' "${STATUS[@]}" | tee "logs/chain_status_$TS.txt"
mkdir -p "results/pod_chain_$TS" && cp logs/*_train.txt logs/chain*.txt "results/pod_chain_$TS/" 2>/dev/null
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
