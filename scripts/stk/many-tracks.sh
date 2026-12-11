#!/usr/bin/env bash
# Revision after milestone 7: the same pipeline on ten training tracks, four held out
# (configs/stk-many.toml). Record the expert, probe, DAgger for the real graph and random-1, then
# score each on fresh races, the held-out tracks and a black screen. Run through scripts/gentle.sh.
cd "$(dirname "$0")/../.."
set -e
export RAYON_NUM_THREADS=6
R=results/stk-many; mkdir -p $R/rec-parts
C=configs/stk-many.toml
F=./target/m7/release/flyplay
TRAIN="abyss black_forest hacienda lighthouse minigolf ravenbridge_mansion scotland snowtuxpeak xr591 zengarden"
HELD="cornfield_crossing fortmagma sandtrack snowmountain"
HELDC=$(echo $HELD | tr ' ' ',')
if [ ! -f $R/rec/frames.bin ]; then
  (cd python
   { for t in $TRAIN; do echo "$t 16"; done; for t in $HELD; do echo "$t 8"; done; } |
     xargs -P 8 -L 1 sh -c 'uv run python stk/record.py --tracks $0 --episodes $1 --out ../'$R'/rec-parts/$0 > ../'$R'/rec-parts/$0.log 2>&1'
   uv run python stk/merge_rec.py ../$R/rec-parts ../$R/rec $TRAIN $HELD)
  for t in $TRAIN $HELD; do echo "$t: $(grep -o ': [0-9]* m' $R/rec-parts/$t.log | awk '{s+=$2;n++} END{printf "%.0f m", s/n}')"; done
fi
for g in flywire random-1; do
  [ -f $R/feat/$g/features.bin ] || $F features --config $C --graph data/$g.bin --frames $R/rec/frames.bin --out $R/feat/$g 2>&1 | tail -1
done
(cd python && uv run python stk/probe.py --rec ../$R/rec --held-out $HELDC --pixels --lambdas 0.0001,0.001,0.01,0.1,1 --feat flywire=../$R/feat/flywire --feat random-1=../$R/feat/random-1)

drv() { $F drive "$@" 2> $R/last-drive.err || { echo "  (drive failed, retrying)"; tail -5 $R/last-drive.err; $F drive "$@" 2> $R/last-drive.err; }; }
mixes=(0 0.5 0.25)
for g in flywire random-1; do
  D=$R/dagger-$g; mkdir -p $D
  DATA="--rec ../$R/rec:../$R/feat/$g"
  for r in $(seq 0 14); do
    if [ ! -f $D/val-$r/episodes.csv ]; then
      if [ $r -gt 0 ]; then
        drv --config $C --graph data/$g.bin --readout $D/readout-$((r-1)).bin --seed $((4000000 + 1000*r)) \
          --episodes 40 --decisions 300 --mix ${mixes[$r]:-0} --out $D/drive-$r
      fi
      [ $r -gt 0 ] && DATA="$DATA --drive ../$D/drive-$r"
      (cd python && uv run python stk/fit_readout.py $DATA --held-out $HELDC --out ../$D/readout-$r.bin) | tail -1
      echo -n "$g round $r validation: "
      drv --config $C --graph data/$g.bin --readout $D/readout-$r.bin --seed 600000 --episodes 40 --decisions 600 --out $D/val-$r
    else
      [ $r -gt 0 ] && DATA="$DATA --drive ../$D/drive-$r"
    fi
  done
  r=$(for f in $D/val-*/episodes.csv; do x=${f%/episodes.csv}; echo "$(tail -n +2 $f | awk -F, '{s+=$3;n++} END{print s/n}') ${x##*val-}"; done | sort -g | tail -1 | cut -d' ' -f2)
  echo "=== $g: round $r"
  for row in "fresh --seed 500000 --episodes 120" "held-out --held-out --seed 500000 --episodes 80" "blind --blind --seed 500000 --episodes 40"; do
    set -- $row; name=$1; shift
    echo -n "  $name: "; drv --config $C --graph data/$g.bin --readout $D/readout-$r.bin --decisions 600 "$@" --out $R/score-$g/$name
  done
done
echo done
