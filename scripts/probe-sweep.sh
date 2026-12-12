#!/usr/bin/env bash
# Probe sweep: record the brain under the expert at several eye inputs (1 episode of 4 races each), then fit the
# single-neuron probes. Gentle: idle priority, 50% duty cycle, one recording at a time.
#   scripts/probe-sweep.sh [wiring args...]      e.g. scripts/probe-sweep.sh --wiring shuffle0 --gain 2
set -u
cd "$(dirname "$0")/.."
PY="data/flyvis-env/Scripts/python.exe -I -W ignore"
export GENTLE_PRIORITY=Idle
G=legacy/stk-flyvis/scripts/gentle.sh
W=${1:+$(echo "$@" | sed 's/--wiring //; s/ --gain /x/')}
W=${W:-flywire}
CONDS=${CONDS:-"t4t5:20 t4t5:50 t4t5:100 lamina:100 photoreceptors:150 photoreceptors:300"}
for c in $CONDS; do
  in=${c%%:*}; rate=${c##*:}
  out=results/probe/sweep/$W/$in-$rate
  [ -f "$out/probe.npz" ] && continue
  $G $PY python/flybrain/probe_record.py "$@" --inputs "$in" --max-rate "$rate" --episodes 1 --duty 0.5 \
      --out "$out" 2>&1 | grep -E "episode|Traceback|Error:"
done
for c in $CONDS; do
  in=${c%%:*}; rate=${c##*:}
  out=results/probe/sweep/$W/$in-$rate
  [ -f "$out/single.txt" ] || CUDA_VISIBLE_DEVICES=-1 $G $PY python/flybrain/probe_single.py "$out" > "$out/single.txt" 2>&1
  echo "== $W $in $rate"; grep -v "^$\|^==" "$out/single.txt"
done
