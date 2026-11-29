#!/bin/bash
# G3-B1 batch runner (docs/adaptive_execution/G3_BATCH_PROTOCOL.json). Seed-major order, wall ceiling,
# one directory per run, manifest written before the first run and updated after every run.
#
#   HEURISTIC=/path/to/frozen/heuristic.json ROOT=results/g3_batch_20261129_$(git rev-parse --short HEAD) \
#     scripts/run_g3_batch.sh
#
# Never overwrites a run directory (the evaluator refuses non-empty --out). A run that ends in a software
# exception may be relaunched once by deleting ITS directory only; an outcome is never a reason to relaunch.
set -u
ROOT=${ROOT:?set ROOT}
HEURISTIC=${HEURISTIC:?set HEURISTIC to the frozen heuristic.json (d756c37)}
CEILING_MIN=${CEILING_MIN:-135}
SEEDS=${SEEDS:-"11 12 13 14 15 16 17 18"}   # 11-15 committed; 16-18 only while the ceiling allows
ARMS="A0_none_g1.00:none:1.0 A1_none_g0.70:none:0.70 A2_gate_g0.70:heuristic_gate:0.70 A3_none_g0.55:none:0.55 A4_gate_g0.55:heuristic_gate:0.55"
mkdir -p "$ROOT"
SHA=$(git rev-parse HEAD)
START=$(date -u +%s)
MANIFEST="$ROOT/batch_manifest.json"
python3 - "$MANIFEST" "$SHA" "$CEILING_MIN" "$SEEDS" <<'EOF'
import json, sys, datetime
m = {"protocol": "G3-B1-20261129", "source_commit": sys.argv[2], "ceiling_minutes": int(sys.argv[3]),
     "seeds": [int(s) for s in sys.argv[4].split()], "started_utc": datetime.datetime.utcnow().isoformat() + "Z",
     "runs": []}
json.dump(m, open(sys.argv[1], "w"), indent=2)
EOF
for SEED in $SEEDS; do
  for SPEC in $ARMS; do
    ARM=${SPEC%%:*}; REST=${SPEC#*:}; ADAPTER=${REST%%:*}; GAIN=${REST#*:}
    ELAPSED=$(( ( $(date -u +%s) - START ) / 60 ))
    if [ "$ELAPSED" -ge "$CEILING_MIN" ]; then echo "ceiling reached after ${ELAPSED} min; not launching s${SEED}_${ARM}"; break 2; fi
    OUT="$ROOT/s${SEED}_${ARM}"
    if [ -d "$OUT" ]; then echo "exists, skipping $OUT"; continue; fi
    EXTRA=""
    [ "$ADAPTER" = heuristic_gate ] && EXTRA="--heuristic-json $HEURISTIC"
    echo "=== $(date -u +%FT%TZ) start s${SEED}_${ARM}"
    T0=$(date -u +%s)
    PYTHONPATH=. python scripts/eval_g3_depth_actuator.py --out "$OUT" --steps 1200 --seed "$SEED" \
      --depth-res 96 --capture-every 5 --goal-x 5.0 --obstacle-x 2.8 --adapter "$ADAPTER" \
      --fault-gain "$GAIN" --fault-onset 200 --fault-return 900 --tick-log $EXTRA > "$OUT.log" 2>&1
    RC=$?
    T1=$(date -u +%s)
    echo "=== $(date -u +%FT%TZ) end s${SEED}_${ARM} rc=$RC wall=$((T1-T0))s"
    python3 - "$MANIFEST" "s${SEED}_${ARM}" "$RC" "$((T1-T0))" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
m["runs"].append({"run": sys.argv[2], "rc": int(sys.argv[3]), "wall_s": int(sys.argv[4])})
json.dump(m, open(sys.argv[1], "w"), indent=2)
EOF
  done
done
python3 - "$MANIFEST" <<'EOF'
import json, sys, datetime
m = json.load(open(sys.argv[1])); m["finished_utc"] = datetime.datetime.utcnow().isoformat() + "Z"
m["attempted"] = len(m["runs"]); m["completed_rc0"] = sum(r["rc"] == 0 for r in m["runs"])
json.dump(m, open(sys.argv[1], "w"), indent=2)
EOF
echo BATCH_DONE
