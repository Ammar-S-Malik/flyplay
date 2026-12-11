#!/usr/bin/env bash
# The control for the flyvis laps: the same DAgger, but the readout sees the grey frame itself
# (fv_drive.py --eye pixels) instead of flyvis's cells. Round 0 fits on expert drives with steering
# noise on the same three tracks (16 per track, 30 s each, matching the flyvis run's expert data).
# Runs from the repo root. Run through legacy/stk-flyvis/scripts/gentle.sh.
cd "$(dirname "$0")/../../.."
set -e
export FLYVIS_ROOT_DIR="$PWD/data/flyvis"
O=results/stk-fv/pix
E=$O/expert
mkdir -p $E/n0.1 $E/n0.25
for nz in 0.1 0.25; do
  [ -s $E/n$nz/episodes.csv ] && continue
  for t in lighthouse zengarden hacienda; do
    echo "$t:$((760000)),$t:$((760001)),$t:$((760002)),$t:$((760003)),$t:$((760004)),$t:$((760005)),$t:$((760006)),$t:$((760007))"
  done | xargs -P 3 -I{} data/flyvis-env/Scripts/python.exe -I legacy/stk-flyvis/python/stk/fv_drive.py --eye pixels --policy expert \
      --noise $nz --decisions 300 --episodes {} --out $E/n$nz >> $E/log.txt 2>&1
done
EYE=pixels NOREC=1 EXTRA="--drive $E/n0.1 --drive $E/n0.25" ROUNDS=${ROUNDS:-10} PER=8 PAR=${PAR:-3} OUT=$O \
  ./legacy/stk-flyvis/scripts/fv-dagger.sh
