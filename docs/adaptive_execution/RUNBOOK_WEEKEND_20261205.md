# Weekend runbook (v2 proposal): pod runs P1 and P2, then what Claude does with them

Three runs are ready for the pod tonight or Saturday morning. They are independent: run
them back to back in any order (P2 first if time is short: it unblocks the world model). Each writes a manifest before physics and stops itself
at its minute ceiling. Rules unchanged: `results/` is append-only, the frozen gate is never
retuned, every number in a document is copied from result files by script.

## 0. Pod setup (once per pod start)

```bash
cd /workspace/anticipatory-balance
git fetch origin && git checkout oaa/claude-bench && git pull
source /workspace/mujoco_playground/rss2025/.venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv   # expect the RTX 6000 Ada
```

## 1. P2 — world-model training data (~30–45 min, ~$1)

```bash
OUT=results/wm_data_$(date -u +%Y%m%dT%H%M%SZ)
python scripts/gen_wm_data.py --impl warp --episodes 256 --batch 256 \
    --telemetry exact,declared_fast,declared --arms none,estimated_inverse,excite \
    --out $OUT --max-minutes 60 2>&1 | tee ${OUT}_run.txt
```

Expected console lines: `manifest written: …`, then nine `… episodes=256 falls=… time=…s`
lines (one per preset × arm), then `done:`. The directory holds `manifest.json`,
`actuators.json`, nine `trace_<preset>_<arm>_b000.npz` files (about 30 MB each) and
`summary.json`. If warp fails to compile, rerun with `--impl jax` (slower, same data).

Publish on the results branch (large files live there):

```bash
git stash -u -q 2>/dev/null; git fetch origin foresight/experiment-results
git checkout foresight/experiment-results && git pull
git stash pop -q 2>/dev/null
mv ${OUT}_run.txt $OUT/run.txt
git add $OUT && git commit -m "P2: world-model training data, 2304 episodes, three presets, three arms" && git push origin foresight/experiment-results
git checkout oaa/claude-bench
```

(`git stash -u` carries the untracked results directory across the branch switch; if
nothing was stashed the pop prints a harmless message.)

## 2. P1 — fine-tuning with actuator randomization (~1 h, ~$2.5)

Three stages; each restores the previous one.

```bash
run() { S=$1; G=$2; LOAD=$3
  python scripts/finetune_actuator_dr.py --impl warp --domain_randomization \
      --load_checkpoint_path $LOAD --dr_g_min $G \
      --num_timesteps 20000000 --num_envs 2048 --seed 1 --use_tb --num_videos 0 \
      --max_minutes 60 --logdir logs/finetune_dr_$S 2>&1 | tee logs/finetune_dr_${S}_train.txt; }
run 085 0.85 checkpoints/nominal_s1
run 070 0.70 $(ls -d logs/finetune_dr_085/G1ActuatorDR-*/checkpoints | tail -1)
run 055 0.55 $(ls -d logs/finetune_dr_070/G1ActuatorDR-*/checkpoints | tail -1)
```

Watch the first stage's `eval/episode_reward` in TensorBoard (`tensorboard --logdir logs`)
or the console: it should stay near the nominal walker's reward, not collapse. If a stage
looks wrong (falls everywhere, reward collapsing), stop and report; do not retune.

Save the checkpoints into the repo (`logs/` is git-ignored, `checkpoints/` is not):

```bash
for S in 085 070 055; do
  run=$(ls -d logs/finetune_dr_$S/G1ActuatorDR-*/checkpoints | tail -1)
  step=$(ls -d $run/[0-9]* | sort | tail -1)
  mkdir -p checkpoints/finetune_dr_$S && cp -r $step checkpoints/finetune_dr_$S/
  cp logs/finetune_dr_$S/manifest.json logs/finetune_dr_${S}_train.txt checkpoints/finetune_dr_$S/
done
git add checkpoints/finetune_dr_* && git commit -m "P1: fine-tuned walker checkpoints, stages 0.85 / 0.70 / 0.55" && git push origin oaa/claude-bench
```

## 2b. P1b — memory walker (~1.5–2 h, ~$4), independent of P1 and P2

The policy sees the last 5 observation frames (input 515 instead of 103), so it trains
from scratch in two stages; the second restores the first.

```bash
python scripts/finetune_actuator_dr.py --impl warp --domain_randomization --history_len 5 \
    --dr_g_min 0.85 --num_timesteps 100000000 --num_envs 4096 --seed 1 --use_tb --num_videos 0 \
    --max_minutes 90 --logdir logs/memory_dr_085 2>&1 | tee logs/memory_dr_085_train.txt
python scripts/finetune_actuator_dr.py --impl warp --domain_randomization --history_len 5 \
    --load_checkpoint_path $(ls -d logs/memory_dr_085/G1ActuatorDR-*/checkpoints | tail -1) \
    --dr_g_min 0.55 --num_timesteps 100000000 --num_envs 4096 --seed 1 --use_tb --num_videos 0 \
    --max_minutes 90 --logdir logs/memory_dr_055 2>&1 | tee logs/memory_dr_055_train.txt
for S in 085 055; do
  run=$(ls -d logs/memory_dr_$S/G1ActuatorDR-*/checkpoints | tail -1)
  step=$(ls -d $run/[0-9]* | sort | tail -1)
  mkdir -p checkpoints/memory_dr_$S && cp -r $step checkpoints/memory_dr_$S/
  cp logs/memory_dr_$S/manifest.json logs/memory_dr_${S}_train.txt checkpoints/memory_dr_$S/
done
git add checkpoints/memory_dr_* && git commit -m "P1b: memory walker checkpoints (history 5), stages 0.85 / 0.55" && git push origin oaa/claude-bench
```

The first stage must first learn to walk: expect the reward to climb over the first
20–40 M steps as the nominal run did. If it has not left the floor by 40 M steps, stop and
report.

## 3. What happens next (Claude, CPU, as each push lands)

| After | Claude runs | Output |
|---|---|---|
| P2 pushed | P4: RSSM training and scoring (`scripts/world_model.py`, Saturday) | `results/wm1_v0/` |
| P4 done | P5: closed-loop bench with the belief-weighted inverse and the imagined-rollout selection, three presets, then the test split | `results/bench_dev_wm_v0/`, `results/bench_test_wm_v0/` |
| P1 pushed | P6: the three fine-tuned checkpoints through the paired bench (`eval_adaptive_bench.py --checkpoint …`), three presets, then the test split | `results/bench_dev_finetuned_v0/`, `…test…` |
| P1b pushed | P6b: the memory walker through the paired bench (`--history-len 5 --checkpoint checkpoints/memory_dr_055`) | `results/bench_dev_memory_v0/` |

Every result set gets a technical note, a cross-check request to ChatGPT on PR #48, and
tables generated by `scripts/make_appendix_tables.py`.
