#!/usr/bin/env bash
# The 50 fps expert recording and its flyvis features, which round 0 of fv-dagger.sh fits on.
#   record: the centre-line expert on ten training and four held-out tracks, a grey frame every 0.02 s
#           (python/stk/record.py --sub 5), merged into results/stk-fv/rec
#   eye:    flyvis features of every recorded frame, two eyes (python/stk/flyvis_eye.py, GPU)
# Runs from the repo root in data/flyvis-env. Run through legacy/stk-flyvis/scripts/gentle.sh.
cd "$(dirname "$0")/../../.."
set -e
R=results/stk-fv; mkdir -p $R/rec-parts
TRAIN="abyss black_forest hacienda lighthouse minigolf ravenbridge_mansion scotland snowtuxpeak xr591 zengarden"
HELD="cornfield_crossing fortmagma sandtrack snowmountain"
P=${PAR:-6}
export FLYVIS_ROOT_DIR="$PWD/data/flyvis"
PY="data/flyvis-env/Scripts/python.exe -I"
S=legacy/stk-flyvis/python/stk

for stage in ${@:-record eye}; do
  if [ $stage = record ] && [ ! -f $R/rec/fast.bin ]; then
    { for t in $TRAIN; do echo "$t 16"; done; for t in $HELD; do echo "$t 8"; done; } |
      xargs -P $P -L 1 sh -c '[ -f '$R'/rec-parts/$0/fast.bin ] || '"$PY $S"'/record.py --tracks $0 --episodes $1 --side 96 --view rgb64x48 --sub 5 --out '$R'/rec-parts/$0 > '$R'/rec-parts/$0.log 2>&1'
    $PY $S/merge_rec.py $R/rec-parts $R/rec $TRAIN $HELD
  fi
  if [ $stage = eye ]; then
    [ -f $R/feat/fv2/all/features.bin ] || $PY $S/flyvis_eye.py --rec $R/rec --out $R/feat/fv2 --eyes 2 --pause ${FV_PAUSE:-0}
  fi
done
