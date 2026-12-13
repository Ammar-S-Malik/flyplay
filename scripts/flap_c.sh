#!/usr/bin/env bash
# Step C: train one readout, then evaluate it on FlappyFly's protocol (30 lives per condition).
#   scripts/flap_c.sh NAME --readout vpn --wiring flywire --gains results/flap/develop/flywire_photoreceptors.pt --seed 0
# Pass --resume to carry on from a saved readout. The log is appended to, never overwritten.
# Writes results/flap/train/NAME/ (lives.csv, readout.pt, eval/eval.csv) and results/flap/train_NAME.log.
set -u
cd "$(dirname "$0")/.."
name=$1; shift
py=data/flyvis-env/Scripts/python.exe
out=results/flap/train/$name
log=results/flap/train_$name.log
mkdir -p "$out"
scripts/gentle.sh $py -I -W ignore python/flybrain/flap/train.py --out "$out" --lr 1 --lives 600 --batch 16 "$@" >> "$log" 2>&1 \
  && scripts/gentle.sh $py -I -W ignore python/flybrain/flap/train.py --eval "$out/readout.pt" --batch 16 --out "$out/eval" >> "$log" 2>&1
echo "$name finished with exit code $?"
tail -n 5 "$log"
