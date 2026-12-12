#!/usr/bin/env bash
# Phase 2: PPO readouts on lighthouse for the FlyWire brain, the activity-matched shuffled brain and the
# no-brain pixel baseline, 300 updates (307,200 decisions) each, then 3-lap greedy races on 4 fresh seeds.
# One training at a time (8 SuperTuxKart workers). A step whose readout-300.pt exists is skipped, so it
# picks up after an interruption (or after a run started by hand).
#   scripts/phase2.sh
set -u
cd "$(dirname "$0")/.."
PY="data/flyvis-env/Scripts/python.exe -I -W ignore"
G=legacy/stk-flyvis/scripts/gentle.sh
R=results/phase2
train() {  # name, extra args
  local name=$1; shift
  mkdir -p "$R/$name"
  # Wait for a run of this name started elsewhere to finish.
  while [ -f "$R/$name/train.csv" ] && [ ! -f "$R/$name/readout-300.pt" ] && \
        [ "$(find "$R/$name/train.csv" -mmin -10 2>/dev/null)" ]; do sleep 60; done
  [ -f "$R/$name/readout-300.pt" ] && return
  $G $PY python/flybrain/ppo.py --out "$R/$name" --updates 300 "$@" >> "$R/$name/train.log" 2>&1
}
train flywire --races 8
train pixels --wiring none --races 4 --rollout 256 --gpu-share 0.1
# The control: shuffled wiring with every weight doubled, so its descending neurons fire about as much
# as FlyWire's at this input (results/phase2/calib).
train shuffle0x2 --wiring shuffle0 --gain 2 --races 8
for name in flywire shuffle0x2 pixels; do
  $G $PY python/flybrain/ppo.py --eval "$R/$name/readout-300.pt" --races 4 --decisions 1800 \
      --out "$R/$name/eval-300" --gpu-share 0.3 2>&1 | grep -E "seed|Traceback"
done
