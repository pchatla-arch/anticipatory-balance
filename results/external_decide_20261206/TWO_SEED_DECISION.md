# Two-seed recovery decision — Dec 6, 2026 PT

## Verified recovery
Reference pod ld95fuhtf8jwrq: 320/320 rows, 40/40 cells, all raw file checksums, independent full-rate trace reconstruction passed. Replica pod mwxat1sfoav4jd: 448/600 rows, 56/75 cells, all completed rows independently trace-validated and checksums matched. Raw CSVs, audits, sampled trajectories, file inventories and original text metadata published with readback. Both pods stopped and EXITED verified. Primary pod u6lrn7uhr1avs6 still EXITED; resume rejected due to unavailable GPUs on its original host. Its 328-row snapshot includes the complete action grid. The primary snapshot plus recovered reference shard has 600 unique rows (75 cells, 48 duplicate rows retained separately in audit, primary takes precedence), compatible scientific metadata. First-seed scheduled traces still require recovery; no claim of full-rate audit of those 280 rows. Original NPZ bytes retained on their persistent volumes, not uploaded wholesale. No training or simulation restarted.

## Results
| Scenario seed | Fixed best weight | Fixed loss | Optimistic per-family minimum | Headroom | Relative headroom |
|---|---|---:|---:|---:|---:|
| 61050 (A6000) | 75% | 0.030126 | 0.029010 | 0.001116 | 3.70% |
| 62050 (A40) | 75% | 0.027757 | 0.026913 | 0.000844 | 3.04% |
| Equal-seed aggregate | 75% | 0.028941 | 0.027962 | 0.000980 | 3.39% |

Both seeds have complete seven-action grids and zero terminations for the best fixed rule and per-family best rules. Applying the motor-optimal .75 correction to matched sensor .55 increases loss over no correction by .003452 and .003088, respectively, with zero extra terminations. Neither meets the registered .01 loss/one termination or stricter .02/two termination screen. Across the first-seed 5-family reference grid, RLS inverse mean .030459, RSSM cautious CE .031318, fault-trained PPO .032293, all 0/40; oracle .028917. Scheduled .75 rule is onset-informed and not a causal deployed controller. Scenario seeds are not independent training seeds; hardware differs. Second seed reference grid still lacks 19 cells (152 rows never executed). Timing not investigated beyond smoke. No claim of novel algorithm or generalized absence of headroom.

**Decision recommendation: NO-GO for learned DECIDE critic on the current core benchmark, conditional on remaining primary trace recovery; retain as a negative diagnostic result and preserve coursework.** This is not a recommendation to stop humanoid adaptation research. Avoid expensive additional runs to rescue a negative result. The reference and replica data substantively strengthen the conclusion. Recover remaining primary raw traces before final archival and release; no new physics required. 

[Full numerical audit](two_seed_scientific_audit.json) · [Rendered headroom comparison](two_seed_headroom.svg) · [Primary cell table](seed61050_cells.csv) · [Reference data](61050-references/episodes.csv) · [Replica data](62050/episodes.csv).