#!/usr/bin/env bash
# Phase 2: PPO readouts on lighthouse for the FlyWire brain, the activity-matched shuffled brain and the
# no-brain pixel baseline, 300 updates (307,200 decisions) each, then 3-lap greedy races on 4 fresh seeds.
# One training at a time (at most 8 SuperTuxKart workers). LIGHT=1 runs the brains with 4 races and
# 256-decision rollouts (the same 1,024 decisions per update), idle priority and a 50% duty cycle. A step whose readout-300.pt exists is skipped, so it
# picks up after an interruption (or after a run started by hand).
#   scripts/phase2.sh
set -u
cd "$(dirname "$0")/.."
PY="data/flyvis-env/Scripts/python.exe -I -W ignore"
G=legacy/stk-flyvis/scripts/gentle.sh
BRAIN="--races 8"
if [ "${LIGHT:-0}" = 1 ]; then
  BRAIN="--races 4 --rollout 256 --duty 0.5"
  export GENTLE_PRIORITY=Idle
fi
R=results/phase2
train() {  # name, extra args
  local name=$1; shift
  mkdir -p "$R/$name"
  # Wait for a run of this name started elsewhere to finish.
  while [ -f "$R/$name/train.csv" ] && [ ! -f "$R/$name/readout-300.pt" ] && \
        [ "$(find "$R/$name/train.csv" -mmin -10 2>/dev/null)" ]; do sleep 60; done
  [ -f "$R/$name/readout-300.pt" ] && return
  local resume=()
  [ -f "$R/$name/readout.pt" ] && resume=(--resume "$R/$name/readout.pt")
  $G $PY python/flybrain/ppo.py --out "$R/$name" --updates 300 "${resume[@]}" "$@" >> "$R/$name/train.log" 2>&1
}
train flywire $BRAIN
train pixels --wiring none --races 4 --rollout 256 --gpu-share 0.1
# The control: shuffled wiring with every weight doubled, so its descending neurons fire about as much
# as FlyWire's at this input (results/phase2/calib).
train shuffle0x2 --wiring shuffle0 --gain 2 $BRAIN
for name in flywire shuffle0x2 pixels; do
  $G $PY python/flybrain/ppo.py --eval "$R/$name/readout-300.pt" --races 4 --decisions 1800 \
      --out "$R/$name/eval-300" --gpu-share 0.3 ${LIGHT:+--duty 0.5} 2>&1 | grep -E "seed|Traceback"
done
