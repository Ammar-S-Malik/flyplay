#!/usr/bin/env bash
# Look-ahead cue (docs/notes/2026-12-11-stk-cue.md): the ten-track column-view pipeline
# (scripts/stk/columns.sh) with the bearings of two points ahead on the centre line fed to LC10a/LC10d
# (configs/stk-cue.toml), the input SuperFly64 gives its fly.
#   probe:          record the expert with the cue, then the offline probe (pixels, cue bytes alone,
#                   and each variant's descending neurons)
#   dagger VARIANT: DAgger and scoring for one variant:
#                     flywire   real graph, image + cue
#                     cue-only  real graph, cue only (configs/stk-cue-only.toml): what the image adds
#                     random-1  random graph, image + cue: what the wiring adds
#   Scoring rows: fresh races, held-out tracks, and blind (image and cue both blanked).
# Run through scripts/gentle.sh.
cd "$(dirname "$0")/../.."
set -e
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-6}
R=results/stk-cue; mkdir -p $R/rec-parts
F=./target/m7/release/flyplay
TRAIN="abyss black_forest hacienda lighthouse minigolf ravenbridge_mansion scotland snowtuxpeak xr591 zengarden"
HELD="cornfield_crossing fortmagma sandtrack snowmountain"
HELDC=$(echo $HELD | tr ' ' ',')
stage=${1:-probe}

variant() {  # name -> graph and config
  case $1 in
    flywire) G=flywire; C=configs/stk-cue.toml ;;
    cue-only) G=flywire; C=configs/stk-cue-only.toml ;;
    random-1) G=random-1; C=configs/stk-cue.toml ;;
    *) echo "unknown variant $1 (flywire, cue-only, random-1)"; exit 1 ;;
  esac
}

if [ $stage = probe ]; then
  if [ ! -f $R/rec/frames.bin ]; then
    (cd python
     { for t in $TRAIN; do echo "$t 16"; done; for t in $HELD; do echo "$t 8"; done; } |
       xargs -P ${JOBS:-8} -L 1 sh -c 'uv run python stk/record.py --tracks $0 --episodes $1 --side 97 --view rgb64x48 --cue 8 --out ../'$R'/rec-parts/$0 > ../'$R'/rec-parts/$0.log 2>&1'
     uv run python stk/merge_rec.py ../$R/rec-parts ../$R/rec $TRAIN $HELD)
  fi
  for v in flywire cue-only random-1; do
    variant $v
    [ -f $R/feat/$v/features.bin ] || $F features --config $C --graph data/$G.bin --frames $R/rec/frames.bin --out $R/feat/$v 2>&1 | grep -E "taps|neurons x"
  done
  (cd python && uv run python stk/probe.py --rec ../$R/rec --held-out $HELDC --pixels --pixel-shape 64,48,3 --pool 2 --cue 16 \
     --lambdas 0.0001,0.001,0.01,0.1,1 --feat flywire=../$R/feat/flywire --feat cue-only=../$R/feat/cue-only \
     --feat random-1=../$R/feat/random-1)
  exit 0
fi

v=$2; variant $v
drv() { $F drive "$@" 2> $R/last-drive.err || { echo "  (drive failed, retrying)"; tail -5 $R/last-drive.err; $F drive "$@" 2> $R/last-drive.err; }; }
mixes=(0 0.5 0.25)
D=$R/dagger-$v; mkdir -p $D
DATA="--rec ../$R/rec:../$R/feat/$v"
for r in $(seq 0 ${ROUNDS:-8}); do
  if [ ! -f $D/val-$r/episodes.csv ]; then
    if [ $r -gt 0 ]; then
      drv --config $C --graph data/$G.bin --readout $D/readout-$((r-1)).bin --seed $((4000000 + 1000*r)) \
        --episodes 40 --decisions 300 --mix ${mixes[$r]:-0} --out $D/drive-$r
    fi
    [ $r -gt 0 ] && DATA="$DATA --drive ../$D/drive-$r"
    (cd python && uv run python stk/fit_readout.py $DATA --held-out $HELDC --out ../$D/readout-$r.bin) | tail -1
    echo -n "$v round $r validation: "
    drv --config $C --graph data/$G.bin --readout $D/readout-$r.bin --seed 600000 --episodes 40 --decisions 600 --out $D/val-$r
  else
    [ $r -gt 0 ] && DATA="$DATA --drive ../$D/drive-$r"
  fi
done
r=$(for f in $D/val-*/episodes.csv; do x=${f%/episodes.csv}; echo "$(tail -n +2 $f | awk -F, '{s+=$3;n++} END{print s/n}') ${x##*val-}"; done | sort -g | tail -1 | cut -d' ' -f2)
echo "=== $v: round $r"
for row in "fresh --seed 500000 --episodes 120" "held-out --held-out --seed 500000 --episodes 80" "blind --blind --seed 500000 --episodes 40"; do
  set -- $row; name=$1; shift
  echo -n "  $name: "; drv --config $C --graph data/$G.bin --readout $D/readout-$r.bin --decisions 600 "$@" --out $R/score-$v/$name
done
echo done
