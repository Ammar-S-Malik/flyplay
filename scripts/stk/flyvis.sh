#!/usr/bin/env bash
# Offline test of a trained optic lobe (flyvis) as the fly's eye, on the ten-track pipeline's seeds.
#   record: the expert at 50 fps (record.py --sub 5), with the 64 x 48 colour column view as well
#   eye:    flyvis features (python/stk/flyvis_eye.py, its own environment, GPU), one and two eyes
#   probe:  pixels, flyvis and the FlyWire column view, all on this one recording
#   bridge: flyvis driving FlyWire's T/Tm neurons, then the probe on FlyWire's descending neurons
# Run through scripts/gentle.sh.
cd "$(dirname "$0")/../.."
set -e
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-6}
R=results/stk-fv; mkdir -p $R/rec-parts
C=configs/stk-columns.toml
F=./target/m7/release/flyplay
TRAIN="abyss black_forest hacienda lighthouse minigolf ravenbridge_mansion scotland snowtuxpeak xr591 zengarden"
HELD="cornfield_crossing fortmagma sandtrack snowmountain"
HELDC=$(echo $HELD | tr ' ' ',')
P=${PAR:-6}
export FLYVIS_ROOT_DIR="$PWD/data/flyvis"
FV="data/flyvis-env/Scripts/python.exe -I python/stk/flyvis_eye.py"

for stage in ${@:-record eye probe}; do
  if [ $stage = record ] && [ ! -f $R/rec/fast.bin ]; then
    (cd python
     { for t in $TRAIN; do echo "$t 16"; done; for t in $HELD; do echo "$t 8"; done; } |
       xargs -P $P -L 1 sh -c '[ -f ../'$R'/rec-parts/$0/fast.bin ] || uv run python stk/record.py --tracks $0 --episodes $1 --side 96 --view rgb64x48 --sub 5 --out ../'$R'/rec-parts/$0 > ../'$R'/rec-parts/$0.log 2>&1'
     uv run python stk/merge_rec.py ../$R/rec-parts ../$R/rec $TRAIN $HELD)
  fi
  if [ $stage = eye ]; then
    [ -f $R/feat/fv2/all/features.bin ] || $FV --rec $R/rec --out $R/feat/fv2 --eyes 2 --pause ${FV_PAUSE:-0}
    [ -f $R/feat/fv1/all/features.bin ] || $FV --rec $R/rec --out $R/feat/fv1 --eyes 1 --pause ${FV_PAUSE:-0}
    for g in flywire random-1; do
      [ -f $R/feat/$g/features.bin ] || $F features --config $C --graph data/$g.bin --frames $R/rec/frames.bin --out $R/feat/$g 2>&1 | grep -E "taps|neurons x"
    done
  fi
  if [ $stage = bridge ]; then
    # flyvis cells drive FlyWire's T and Tm neurons (python/stk/fv_bridge.py, configs/stk-fvbridge.toml);
    # the probe then reads the expert's steering from FlyWire's descending neurons.
    [ -f $R/bridge-rec/frames.bin ] || data/flyvis-env/Scripts/python.exe -I python/stk/fv_bridge.py frames --rec $R/rec --out $R/bridge-rec
    for g in flywire random-1; do
      [ -f $R/feat/bridge-$g/features.bin ] || ./target/fv/release/flyplay features --config configs/stk-fvbridge.toml --graph data/$g.bin --frames $R/bridge-rec/frames.bin --out $R/feat/bridge-$g 2>&1 | grep -E "taps|neurons x"
    done
    (cd python
     for g in flywire random-1; do
       uv run python stk/probe.py --rec ../$R/rec --held-out $HELDC --lambdas 0.0001,0.001,0.01,0.1,1,10 --feat bridge-$g=../$R/feat/bridge-$g
     done)
  fi
  if [ $stage = probe ]; then
    # One feature set at a time keeps memory down (the two-eye set alone is 1.3 GB).
    PR="uv run python stk/probe.py --rec ../$R/rec --held-out $HELDC --lambdas 0.0001,0.001,0.01,0.1,1,10"
    (cd python
     $PR --pixels --pixel-shape 64,48,3 --pool 2
     for v in flyvis-2eyes=fv2/all flyvis-2eyes-motion=fv2/motion flyvis-1eye=fv1/all flyvis-1eye-motion=fv1/motion flywire=flywire random-1=random-1; do
       $PR --feat ${v%%=*}=../$R/feat/${v#*=}
     done)
  fi
done
