# Held-out bench and gate-rule diagnostic: independent CSV readback

**November 28, 2026 (Pacific).** This audit reads published `episodes.csv` files directly and imports no controller or original summarizer. It aggregates the saved episode measurements; it does not re-run simulation or reconstruct each bench loss from per-tick state. The complete machine-readable record is [bench_test_gate_diagnostic_audit.json](bench_test_gate_diagnostic_audit.json).

## Sources and scope

The readback snapshot is [`53e724b3cb365d902c0b77d2ef15e1466e548dd7`](https://github.com/pchatla-arch/anticipatory-balance/tree/53e724b3cb365d902c0b77d2ef15e1466e548dd7). Every source file's Git blob ID is recorded in the JSON audit. The [test registration](https://github.com/pchatla-arch/anticipatory-balance/blob/1b0c7657a3e67432716319f9d354eec537ce2918/results/bench_test_cpu_v1_frozen/declared/registration.json) was published at `1b0c7657a3e67432716319f9d354eec537ce2918`, with recorded time `2026-11-29T03:33:21Z`, split seed 13000, frozen estimator/gate settings, four gain families and eight scenarios per family. Its `git_commit` field names the pre-registration source `4f9c4fbdfd967e01da936f64498b82fb6fbbc9f1`; the later results registration file also adds provenance fields. The audit checks the original pre-run file separately rather than treating the later file as the first registration.

The diagnostic was published at [`70d919c489b16dfd5a32c969f5aaccaf1683b550`](https://github.com/pchatla-arch/anticipatory-balance/tree/70d919c489b16dfd5a32c969f5aaccaf1683b550/results/diag_gate_rules_dev_cpu_v1). Its README and all four variant directory Git tree IDs are unchanged at the readback snapshot. The [issue #53 diagnostic comment](https://github.com/pchatla-arch/anticipatory-balance/issues/53#issuecomment-7250183693) and [held-out follow-up](https://github.com/pchatla-arch/anticipatory-balance/issues/53#issuecomment-7251121682) are consistent with the raw-row readback.

## Held-out split

The test contains **384 episode records**, 128 per telemetry preset and 48 family/method/preset cells. Each cell has eight rows. All 48 mean losses and fall counts reproduce the published summaries exactly; no test row has a nonfinite flag. The records reuse 32 distinct family/scenario IDs across methods and telemetry presets. Those IDs have **zero overlap** with the 72 development IDs. The split tests new scenario seeds within four specified gain families, not unseen fault types.

| Gain 0.55 test preset | No correction: falls / loss | Oracle: falls / loss | Inverse: falls / loss | Frozen gate: falls / loss |
| --- | ---: | ---: | ---: | ---: |
| Declared | 8/8 / 2.707405 | 0/8 / 0.047242 | 0/8 / 0.040062 | 5/8 / 1.655186 |
| Noisy zero-latency (`declared_fast`) | 8/8 / 2.707405 | 0/8 / 0.047242 | 0/8 / 0.037436 | 3/8 / 0.960307 |
| Exact | 8/8 / 2.707405 | 0/8 / 0.047242 | 0/8 / 0.039451 | 1/8 / 0.457721 |

The gain-0.70 declared test means are 0.073323 without correction, 0.031761 for the oracle, 0.033851 for the inverse and 0.038202 for the gate. All four cells have zero observed falls. `declared_fast` retains declared measurement noise and 2% dropout, but sets additional packet latency to zero. Exact telemetry removes those errors and dropout as well. The gate's severe-fault failures persist on held-out seeds; eight observations per cell do not establish population reliability.

## Gate-rule diagnostic

All **128 diagnostic rows and 16 cells** were read: 24 declared-telemetry rows and eight exact rows for each of four configurations. The frozen configuration matches the corresponding 32 bench-v1 records exactly when paired by scenario ID, method and telemetry and compared on loss, fall flag, healthy-plant offset, applied offset and termination step.

| Gate configuration | Gain 0.55 declared loss / falls | Gain 0.55 exact loss / falls | Sensor ×0.8 declared loss / healthy-plant offset (rad) | Stale declared loss / offset (rad) |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 1.854721 / 6/8 | 1.076968 / 3/8 | 0.032638 / 0.046561 | 0.057043 / 0.000000 |
| Age rule disabled | 1.153714 / 3/8 | 1.076968 / 3/8 | 0.034788 / 0.071518 | 0.035383 / 0.001572 |
| Residual rule disabled | 0.246536 / 1/8 | 0.041003 / 0/8 | 0.031681 / 0.065950 | 0.057043 / 0.000000 |
| Both disabled | 0.036863 / 0/8 | 0.041003 / 0/8 | 0.032399 / 0.104067 | 0.032117 / 0.086961 |

Removing the residual rule accounts for most avoided severe-fault falls in these paired scenarios. Removing the age rule also helps under declared latency, while having no effect in the exact condition. Both rules disabled recover all eight severe-fault cases but increase unnecessary offsets on the confound families. This is a **post-hoc explanatory development experiment**. No configuration is selected as a new method, and the frozen gate remains unchanged for the reported comparisons.

## Reproduce the arithmetic

With the pinned result commit available in a local Git clone, the following standard-library Python readback reconstructs the cell metrics, checks the held-out summaries and split separation, and checks the frozen diagnostic against bench v1. Its inputs are the immutable Git objects, so it does not require checking out or running the controller.

```python
import csv
import io
import json
import subprocess
from collections import defaultdict

REF = "53e724b3cb365d902c0b77d2ef15e1466e548dd7"

def raw(path):
    return subprocess.check_output(["git", "show", f"{REF}:{path}"], text=True)

def rows(path):
    return list(csv.DictReader(io.StringIO(raw(path))))

def cells(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["family"], row["telemetry"], row["method"])].append(row)
    result = {}
    for key, group in grouped.items():
        result[key] = {
            "n": len(group),
            "falls": sum(r["fell"] == "True" for r in group),
            "mean_postfault_loss": sum(float(r["postfault_loss"]) for r in group) / len(group),
            "mean_harmful_offset_rad": sum(float(r["harmful_offset_rad"]) for r in group) / len(group),
        }
    return result

test_ids = set()
test_count = 0
for preset in ("declared", "declared_fast", "exact"):
    base = f"results/bench_test_cpu_v1_frozen/{preset}"
    records = rows(f"{base}/episodes.csv")
    assert len(records) == 128
    assert all(r["nonfinite"] == "False" for r in records)
    test_count += len(records)
    test_ids.update(r["scenario_id"] for r in records)
    published = json.loads(raw(f"{base}/summary.json"))["cells"]
    for key, measured in cells(records).items():
        expected = published["|".join(key)]
        assert measured["n"] == expected["n"] == 8
        assert measured["falls"] == round(expected["fall_rate"] * 8)
        assert abs(measured["mean_postfault_loss"] - expected["mean_postfault_loss"]) <= 1e-12
        print(key, measured)

dev_ids = {r["scenario_id"] for r in rows("results/bench_dev_cpu_v1_frozen/declared/episodes.csv")}
assert test_count == 384 and len(test_ids) == 32 and len(dev_ids) == 72
assert not test_ids.intersection(dev_ids)

fields = ("postfault_loss", "fell", "harmful_offset_rad", "mean_applied_offset_rad", "termination_step")
for preset in ("declared", "exact"):
    original = {
        r["scenario_id"]: r
        for r in rows(f"results/bench_dev_cpu_v1_frozen/{preset}/episodes.csv")
        if r["method"] == "heuristic_gate"
    }
    for variant in ("frozen", "age_off", "residual_off", "both_off"):
        records = rows(f"results/diag_gate_rules_dev_cpu_v1/{variant}/{preset}/episodes.csv")
        assert len(records) == (24 if preset == "declared" else 8)
        for key, measured in cells(records).items():
            print(variant, key, measured)
        if variant == "frozen":
            for row in records:
                assert all(row[f] == original[row["scenario_id"]][f] for f in fields)
```

The committed JSON includes complete values rather than only rounded manuscript cells. This readback is separate arithmetic checking by ChatGPT; it is not external or blinded peer review.
