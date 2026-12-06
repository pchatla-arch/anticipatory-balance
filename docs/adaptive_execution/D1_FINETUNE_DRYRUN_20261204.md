# D1 fine-tuning script: CPU dry run record (2026-12-04)

Command:

```
JAX_PLATFORMS=cpu python scripts/finetune_actuator_dr.py --dry_run --impl jax --domain_randomization \
    --load_checkpoint_path checkpoints/nominal_s1 --logdir logs/finetune_dr_dryrun --seed 1 --max_minutes 25
```

Manifest written before physics:

```json
{
 "experiment": "D1 PPO fine-tuning with actuator-gain domain randomization",
 "env": "G1ActuatorDR",
 "actuator_dr": {
  "g_min": 0.85,
  "prob": 0.5,
  "onset_max": 100
 },
 "load_checkpoint_path": "checkpoints/nominal_s1",
 "num_timesteps": 512,
 "num_envs": 8,
 "seed": 1,
 "impl": "jax",
 "domain_randomization": true,
 "dry_run": true,
 "max_minutes": 25.0,
 "source_commit": "856d3aa044ab730bed822b3d34a07debb5426b76",
 "started_utc": "2026-12-04T20:13:52Z",
 "versions": {
  "jax": "0.12.0.1",
  "mujoco_playground": "rss2025"
 },
 "devices": [
  "cpu:0"
 ]
}
```

Log tail (warnings and kernel-cache lines removed):

```
Experiment name: G1ActuatorDR-20261204-121352
Logs are being stored in: /home/claude/scratch/finetune_dr_dryrun/G1ActuatorDR-20261204-121352
Restoring from: /home/claude/anticipatory-balance/checkpoints/nominal_s1/000202342400
Checkpoint path: /home/claude/scratch/finetune_dr_dryrun/G1ActuatorDR-20261204-121352/checkpoints
Done training.
Time to JIT compile: 142.18863780799984
Time to train: 0.0
Starting inference...
FPS for rendering: 25.0
exit 0
```

Note: `Time to train: 0.0` is an artefact of `--num_evals 1` (the script's timing has a single interval); the checkpoint written at step 512 is the evidence that the epoch ran.

Outcome: the wrapper constructed G1ActuatorDR, the policy restored from `checkpoints/nominal_s1/000202342400`, PPO compiled and ran its 512-step epoch at 8 environments on CPU (JIT 142 s), and a checkpoint was written at step 000000000512 under the run's `checkpoints/` directory. No GPU run has been made; the pod commands are in the script's docstring.
