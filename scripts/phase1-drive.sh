#!/usr/bin/env bash
# Phase 1 closed loop: the untrained brain steering through DNa02, against its controls, on three tracks.
# Runs PAR conditions at once (each process commits ~1-4 GB; keep PAR <= 3), gently.
#   MAXRATE=20 OUT=results/phase1/drive scripts/phase1-drive.sh
set -u
cd "$(dirname "$0")/.."
PY="data/flyvis-env/Scripts/python.exe -I -W ignore"
OUT=${OUT:-results/phase1/drive}
MAXRATE=${MAXRATE:-150}
INPUTS=${INPUTS:-photoreceptors}
PAR=${PAR:-3}
EPISODES=${EPISODES:-lighthouse:900001,zengarden:900002,hacienda:900003}
DEC=${DEC:-600}
mkdir -p "$OUT"
run() {  # name, extra args
  local name=$1; shift
  $PY python/flybrain/reflex_drive.py --episodes "$EPISODES" --decisions "$DEC" --inputs "$INPUTS" \
      --max-rate "$MAXRATE" --out "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
  grep -E "seed|Error" "$OUT/$name.log"
}
export -f run
export PY OUT MAXRATE INPUTS EPISODES DEC
conditions=(
  "flywire+ --policy brain --sign 1"
  "flywire- --policy brain --sign -1"
  "shuffle0+ --policy brain --sign 1 --wiring shuffle0"
  "shuffle0- --policy brain --sign -1 --wiring shuffle0"
  "shuffle1+ --policy brain --sign 1 --wiring shuffle1"
  "shuffle1- --policy brain --sign -1 --wiring shuffle1"
  "straight --policy straight"
  "expert --policy expert"
)
printf '%s\n' "${conditions[@]}" | legacy/stk-flyvis/scripts/gentle.sh xargs -P "$PAR" -I{} bash -c 'run {}'
