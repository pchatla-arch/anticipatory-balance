# Attempt 3: complete seed-44 block, fixed review cutoff

**Result revision:** [`0bf477581c83ad6fd596921774a067a516f8ef0c`](https://github.com/pchatla-arch/anticipatory-balance/tree/0bf477581c83ad6fd596921774a067a516f8ef0c/results/g3_b2_20261129T195331Z_2da9b7), published **November 29, 2026, 12:16:06 PT**. This readback stops at that immutable revision; later snapshots are outside this review.

The first complete seven-cell block contains **five goals and two falls**, with **6,396 independently reread control ticks and five eligible primary windows**. There are no early acquisition stops, timeouts, configured contacts or nonfinite ticks. Source, plan, configuration and status checks return **zero errors**. All 37 consumed result blobs are hash-verified. The two previously reviewed healthy trace blobs are unchanged; the five new full trace hashes are recorded in the [summary and provenance](attempt3_seed44_0bf4775.summary.json). [Complete readback JSON](attempt3_seed44_0bf4775.json), [CSV](attempt3_seed44_0bf4775.csv).

## Outcomes and tracking

| Seed-44 cell | Outcome | Control ticks | Window coverage | Primary forward MSE (m²/s²) | Capped planar loss | Final goal distance (m) |
|---|---|---:|---:|---:|---:|---:|
| Healthy, off | Goal | 1,070 | 700/700 | 0.00565310 | 0.01371494 | 0.192127 |
| Healthy, gate | Goal | 1,071 | 700/700 | 0.00539213 | 0.01326128 | 0.189226 |
| Gain 0.70, off | Goal | 1,201 | 700/700 | 0.01604054 | 0.02903686 | 0.189559 |
| Gain 0.70, gate | Goal | 1,138 | 700/700 | 0.01228799 | 0.02401430 | 0.194728 |
| Gain 0.55, off | Fall | 287 | 87/700 | — | 3.69449069 | 4.049240 |
| Gain 0.55, gate | Fall | 307 | 107/700 | — | 3.65160985 | 4.670280 |
| Gain 0.55, inverse | Goal | 1,322 | 700/700 | 0.00909832 | 0.02416119 | 0.189749 |

The healthy gate has **4.62% lower forward MSE** than off in this one seed: the registered gate-minus-off difference is **−0.00026097884244887654 m²/s²**. At gain 0.70, both methods reach the goal and the gate has **23.39% lower forward MSE**, a gate-minus-off difference of **−0.003752549383107942 m²/s²**. These are descriptive same-seed comparisons with **one eligible pair each**; no uncertainty interval or population claim is warranted. The table rounds goal distances to six decimals; the JSON and CSV retain full precision.

At gain 0.55, **both off and the gate fall**, whereas the inverse reaches the goal. The gate therefore does not recover this severe-fault scenario. Both falling arms have incomplete windows, so neither has an eligible primary and **no severe off-baseline primary difference is computable**. Their capped planar losses include penalties for missing post-termination window ticks; these values must not be presented as observed forward-tracking MSE. Preserve both falls as valid experimental outcomes.

## What this checkpoint establishes

The aligned starting geometry resolves the immediate perception-acquisition failure for all seven cells of the first registered seed, allowing actual fault-response and recovery outcomes to be observed. It does not establish the outcomes of the remaining four seeds. At this snapshot, **7/35 episodes are published and 28 scheduled cells are not yet published**. Primary evidence is still **n = 1 scenario per eligible cell**. The complete cohort remains unfinished, and this receipt contains no final provider EXITED or billing assertion.

The [selected-pose verification](attempt3_pose_verification_ff30e21.json) independently checks the five published poses and seed-44 initial trace geometry. The complete candidate scan remains unarchived; the five-smallest-bearing selection is the plan's stated procedure, not an independently reconstructed ranking. This aligned-start development cohort remains separate from attempt 2 and from the held-out CPU test.

## Provenance and eligibility

- Runtime source: `c122f96ec179c8bc71775872c3018909b4c57786`.
- Executed plan SHA-256: `b703a89d2b6a7fb820175d24e23f8ca582ff386a58a9ae715f09da8b68989a56`; exact source-plan/manifest comparison passes.
- Independent implementation SHA-256: `0954af477e831006187c49ee7e4dab5665dc1d2b463bfaf43b7d3e2f478efeb9`.
- Eligibility requires complete, finite, fall-free, configured-contact-free `[200,900)` coverage. Timeout does not withhold a valid primary; no timeout occurs in this block.
- Contact coverage is four configured body pairs at control endpoints, not full-body or substep clearance.
- No physics rerun, pod operation, executing-source modification or billing-readiness refresh was performed.

```bash
python3 scripts/readback_g3_primary.py \
  --revision 0bf477581c83ad6fd596921774a067a516f8ef0c \
  --run-path results/g3_b2_20261129T195331Z_2da9b7 \
  --output docs/adaptive_execution/review_audits/2026-11-29/g3_b2/attempt3_seed44_0bf4775.json
# Expected exit 2: 28 scheduled episodes are not yet published; errors=[]
```
