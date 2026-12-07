# Recovery and primary-seed scientific review — Dec 6, 2026 PT

Owner authorized temporary recovery-only resumes. No additional physics or training. Reference-shard pod ld95fuhtf8jwrq resumed; all 320 saved rows and 40 full-rate NPZ traces independently checked, checksums matched; raw CSV, trace audit (including selected sampled trajectories and source hash inventory), manifest, status, logs and other text metadata published and read back. Pod stopped and EXITED verified. Primary u6lrn7uhr1avs6 and replica mwxat1sfoav4jd resume requests rejected: no free GPUs on their respective original hosts. CPU-only mode is not exposed by connected start_pod action. Retain both 40GB disks, no deletion or replacement. Raw binary NPZ files remain on original retained volumes; not all copied to GitHub. No user credentials needed. 

## Primary union
[CSV cell table](seed61050_cells.csv), [detailed audit](seed61050_union_audit.json), [rendered chart](seed61050_controllers.svg), [reference raw CSV](61050-references/episodes.csv), [full-rate audit](61050-references/trace_audit.json), [reference text artifacts](61050-references/raw_text_artifacts.json).

Original snapshot 328 rows + recovered shard 320 rows - 48 overlapping rows = 600 unique rows / 75 cells × 8 paired scenarios; zero missing cells, all compared scientific manifest settings equal, pairing metadata consistent, no recorded nonfinite/pre-fault/bounds issues. Primary snapshot takes precedence for duplicate healthy cells; six duplicate cells, no termination disagreement, maximum per-episode loss difference .00380431, consistent with possible cross-pod numerical variation (cause not proved). Full-rate replay validated 320 reference rows only; original primary snapshot remains CSV/manifest checked, not fully trace-replayed. This is a complete metadata-compatible first-seed union, not a recovered complete primary run or an independent confirmation. 

Reference replay: every tick scored from stored original command, velocity, terminal and observed masks; full original command schedule, scheduled policy command, gain/sensor schedule, requested amplitude/slew, healthy correction offset, and termination fields checked. Maximum episode-loss difference 2.042537459168159e-7, per-tick difference 0, max slew difference 2.384185791015625e-7. All original file checksums match. 

## Main result
Equal family weights, 8 paired IDs per family (40 rows/method):
| Method | Mean loss | Terminations |
|---|---:|---:|
| Known gain oracle | 0.028917 | 0/40 |
| Classical RLS inverse | 0.030459 | 0/40 |
| RSSM cautious CE | 0.031318 | 0/40 |
| Fault-trained PPO | 0.032293 | 0/40 |
| History PPO | 0.039785 | 0/40 |
| Analytical minimax | 0.042790 | 0/40 |
| Heuristic gate | 0.351453 | 5/40 |
| No adapter | 0.516287 | 8/40 |
| 75% scheduled compensation | 0.030126 | 0/40 |
| Per-family scheduled minimum | 0.029010 | 0/40 |

The strongest nonprivileged fixed causal reference, RLS inverse (.030459), is only .000333 above the onset-informed 75% rule (.030126). The optimistic per-family minimum (.029010) reduces fixed scheduled loss by .001116 (3.70%). Maximum per-family advantage .004445, no fall difference. Severe matched sensor fault: physical-best .75 applied to sensor fault raises loss .003452 over no correction with zero extra terminations; matched .70 - .000616. Neither registered .01 loss/one termination screen nor stricter .02/two termination screen met. Physical .55 unadapted 8/8 terminations, RLS inverse and RSSM cautious CE 0/8. RSSM cautious CE is learned estimation plus cautious decision, not a purely classical controller. Training seed 2/3 checkpoints are not interchangeable with these scenario seeds. No timing sweep or causal critic training. 

**Research recommendation: HOLD, provisional negative for the core DECIDE hypothesis on this intervention bank.** The full primary union does not support investing in learned action allocation; second seed full results must be recovered and assessed before closing. Retain strong comparative evidence for coursework, including offset reduction, and separate all claims. No attempt to tune thresholds or add post-hoc stress scenarios. 

Remaining recovery: CPU-only start of the two original pods in the RunPod console, if offered, or retry normal resume when original host capacity is free; read-only audit and verified export, then stop. Do not terminate the volumes. Exact final paths in prior recovery records. 
