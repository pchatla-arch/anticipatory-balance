#!/bin/bash
# G3-B2 multi-seed batch runner (docs/adaptive_execution/G3_B2_MULTISEED_20261129.json).
# Seed-major order, launch stop at CEILING_MIN, one directory per episode, manifest written before the first
# episode and updated after each. Uses ChatGPT's evaluator CLI (3e76c94+; --heuristic-json for every arm so the
# correction-off arms carry the shadow observer). Video only for seed 11.
#
#   ROOT=results/g3_b2_$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short HEAD) scripts/run_g3_b2.sh
#
# The evaluator refuses a non-empty --out, so nothing is ever overwritten. A run that ends in a software
# exception may be relaunched once by deleting ITS directory only; an outcome (fall, contact, timeout) never is.
set -u
ROOT=${ROOT:?set ROOT}
PLAN=${PLAN:-docs/adaptive_execution/G3_B2_MULTISEED_20261129.json}
FROZEN=${FROZEN:-docs/adaptive_execution/frozen/heuristic_d756c37.json}
CEILING_MIN=${CEILING_MIN:-225}
PY=${PY:-python}
mkdir -p "$ROOT"
SHA=$(git rev-parse HEAD)
START=$(date -u +%s)
MANIFEST="$ROOT/execution_manifest.json"
$PY - "$PLAN" "$MANIFEST" "$SHA" "$FROZEN" "$CEILING_MIN" <<'EOF'
import json, sys, hashlib, datetime
plan = json.load(open(sys.argv[1]))
m = dict(plan)
m.update(source_commit=sys.argv[3], plan_sha256=hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest(),
         frozen_sha256=hashlib.sha256(open(sys.argv[4], "rb").read()).hexdigest(),
         launch_stop_minutes=int(sys.argv[5]), created_utc=datetime.datetime.utcnow().isoformat() + "Z",
         status="FROZEN_BEFORE_PHYSICS", runs=[])
assert m["frozen_sha256"] == plan["heuristic_sha256"], "frozen heuristic file changed"
json.dump(m, open(sys.argv[2], "w"), indent=2)
EOF
[ $? -eq 0 ] || { echo "manifest refused"; exit 2; }
COUNT=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['arms']))" "$PLAN")
for ((i=0; i<COUNT; i++)); do
  read -r ID ADAPTER GAIN SEED VIDEO <<<"$($PY -c "
import json,sys; a=json.load(open(sys.argv[1]))['arms'][int(sys.argv[2])]
print(a['id'], a['adapter'], a['fault_gain'], a['seed'], int(bool(a.get('render_video'))))" "$PLAN" "$i")"
  ELAPSED=$(( ( $(date -u +%s) - START ) / 60 ))
  if [ "$ELAPSED" -ge "$CEILING_MIN" ]; then echo "launch stop after ${ELAPSED} min; not launching $ID"; break; fi
  OUT="$ROOT/$ID"
  if [ -d "$OUT" ]; then echo "exists, skipping $OUT"; continue; fi
  EXTRA=""; [ "$VIDEO" = 1 ] && EXTRA="--render-video"
  echo "=== $(date -u +%FT%TZ) start $ID"
  T0=$(date -u +%s)
  PYTHONPATH=. $PY scripts/eval_g3_depth_actuator.py --out "$OUT" --steps 1600 --seed "$SEED" \
    --depth-res 96 --capture-every 5 --goal-x 5.0 --obstacle-x 2.8 --adapter "$ADAPTER" \
    --fault-gain "$GAIN" --fault-onset 200 --fault-return 900 --heuristic-json "$FROZEN" $EXTRA > "$OUT.log" 2>&1
  RC=$?
  T1=$(date -u +%s)
  echo "=== $(date -u +%FT%TZ) end $ID rc=$RC wall=$((T1-T0))s"
  $PY - "$MANIFEST" "$ID" "$RC" "$((T1-T0))" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1])); m["runs"].append({"id": sys.argv[2], "rc": int(sys.argv[3]), "wall_s": int(sys.argv[4])})
json.dump(m, open(sys.argv[1], "w"), indent=2)
EOF
done
$PY - "$MANIFEST" <<'EOF'
import json, sys, datetime
m = json.load(open(sys.argv[1])); m["finished_utc"] = datetime.datetime.utcnow().isoformat() + "Z"
m["attempted"] = len(m["runs"]); m["completed_rc0"] = sum(r["rc"] == 0 for r in m["runs"]); m["status"] = "EXECUTED"
json.dump(m, open(sys.argv[1], "w"), indent=2)
EOF
echo BATCH_DONE
