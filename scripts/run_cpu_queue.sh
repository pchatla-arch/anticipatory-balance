#!/usr/bin/env bash
# Saturday CPU queue (Claude's machine): P4 world model, P5 closed-loop benches (dev, then the
# registered test split), P6 fine-tuned walker benches, P6b memory walker benches (alone and with
# the world-model methods). Sequential; every stage writes its manifest first and has a ceiling;
# results/ is append-only (a stage whose output directory exists is skipped).
#
#   P2=results/wm_data_20261205T073913Z bash scripts/run_cpu_queue.sh 2>&1 | tee logs/cpu_queue.txt
set -uo pipefail
cd "$(dirname "$0")/.."
export JAX_PLATFORMS=cpu
P2=${P2:?path to the P2 data directory}
HEUR=results/tune_heuristic_dev_cpu_v0/heuristic.json
GAIN=gain_085,gain_070,gain_055,gain_070_return
DEVFAM=$GAIN,healthy,sensor_scale_080,sensor_bias,damping_x3,stale_telemetry
BASE=none,oracle,estimated_inverse,heuristic_gate
WM=results/wm1_v0
say() { echo; echo "=== [$(date -u +%H:%M:%S)Z] $*"; }
bench() {  # bench <out> <split> <families> <methods> <preset> [extra args...]
  local out=$1 split=$2 fams=$3 methods=$4 preset=$5; shift 5
  [ -d "$out" ] && { echo "skip $out (exists)"; return 0; }
  python scripts/eval_adaptive_bench.py --out "$out" --split "$split" --families "$fams" --methods "$methods" \
      --telemetry "$preset" --episodes 8 --steps 300 --impl jax --allow-cpu --trace --heuristic $HEUR "$@"
}

say "P4: world model on recorded + P2 data"
[ -d $WM ] || python scripts/world_model.py --p2 "$P2" --out $WM --epochs 30 --batch 128 --max-minutes 150 --threads 2
[ -f $WM/weights.npz ] || { echo "no weights; stopping"; exit 1; }

say "P5 dev: world-model methods, three presets, all nine families"
for pr in declared exact declared_fast; do
  bench results/bench_dev_wm_v0/$pr dev $DEVFAM wm_inverse,wm_rollout $pr --wm-weights $WM/weights.npz
done

say "P5 test: register, then run once"
for pr in declared exact declared_fast; do
  out=results/bench_test_wm_v0/$pr
  [ -d "$out" ] && { echo "skip $out"; continue; }
  python scripts/eval_adaptive_bench.py --out "$out" --split test --families $GAIN --methods wm_inverse,wm_rollout \
      --telemetry $pr --episodes 8 --steps 300 --impl jax --allow-cpu --heuristic $HEUR --wm-weights $WM/weights.npz --register-only
  sleep 2
  python scripts/eval_adaptive_bench.py --out "$out" --split test --families $GAIN --methods wm_inverse,wm_rollout \
      --telemetry $pr --episodes 8 --steps 300 --impl jax --allow-cpu --trace --heuristic $HEUR --wm-weights $WM/weights.npz \
      --registration "$out/registration.json"
done

say "P6: fine-tuned walker (stage 0.55) through the paired bench, dev split"
if [ -d checkpoints/finetune_dr_055 ]; then
  for pr in declared exact; do
    bench results/bench_dev_finetuned_v0/$pr dev $DEVFAM $BASE $pr --checkpoint checkpoints/finetune_dr_055
  done
else
  echo "checkpoints/finetune_dr_055 missing; P6 skipped"
fi

say "P6b: memory walker (history 5) through the paired bench, alone and with the world-model methods"
if [ -d checkpoints/memory_dr_055 ]; then
  for pr in declared exact; do
    bench results/bench_dev_memory_v0/$pr dev $DEVFAM $BASE,wm_inverse,wm_rollout $pr \
        --checkpoint checkpoints/memory_dr_055 --history-len 5 --wm-weights $WM/weights.npz
  done
else
  echo "checkpoints/memory_dr_055 missing; P6b skipped"
fi
say "queue done"
