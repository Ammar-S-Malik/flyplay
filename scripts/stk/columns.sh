#!/usr/bin/env bash
# Richer view: the ten-track pipeline (scripts/stk/many-tracks.sh) with the image laid over the eye
# columns at 64 x 48 in colour (configs/stk-columns.toml) instead of scrambled 32 x 32 grey.
#   probe:  record the expert on the same seeds as the 32 x 32 run, then the offline probe
#   dagger: DAgger and scoring for one graph (second argument), as in many-tracks.sh
# Run through scripts/gentle.sh.
cd "$(dirname "$0")/../.."
set -e
export RAYON_NUM_THREADS=6
R=results/stk-cols; mkdir -p $R/rec-parts
C=configs/stk-columns.toml
F=./target/m7/release/flyplay
TRAIN="abyss black_forest hacienda lighthouse minigolf ravenbridge_mansion scotland snowtuxpeak xr591 zengarden"
HELD="cornfield_crossing fortmagma sandtrack snowmountain"
HELDC=$(echo $HELD | tr ' ' ',')
stage=${1:-probe}

if [ $stage = probe ]; then
  if [ ! -f $R/rec/frames.bin ]; then
    (cd python
     { for t in $TRAIN; do echo "$t 16"; done; for t in $HELD; do echo "$t 8"; done; } |
       xargs -P 8 -L 1 sh -c 'uv run python stk/record.py --tracks $0 --episodes $1 --side 96 --view rgb64x48 --out ../'$R'/rec-parts/$0 > ../'$R'/rec-parts/$0.log 2>&1'
     uv run python stk/merge_rec.py ../$R/rec-parts ../$R/rec $TRAIN $HELD)
  fi
  for v in "flywire $C" "flywire-grey configs/stk-columns-grey.toml" "random-1 $C"; do
    set -- $v; name=$1; g=${name%-grey}
    [ -f $R/feat/$name/features.bin ] || $F features --config $2 --graph data/$g.bin --frames $R/rec/frames.bin --out $R/feat/$name 2>&1 | grep -E "taps|neurons x"
  done
  # The 32 x 32 features join the probe only if the expert's steering matches episode for episode.
  OLD=""
  (cd python && uv run python -c "import numpy as n,sys; a,b=(n.load(f'../{d}/rec/labels.npz')['steer'] for d in sys.argv[1:]); sys.exit(0 if a.shape==b.shape and n.allclose(a,b) else 1)" $R results/stk-many) \
    && OLD="--feat flywire-32grey=../results/stk-many/feat/flywire" || echo "(the 32 x 32 recording differs; leaving it out)"
  (cd python && uv run python stk/probe.py --rec ../$R/rec --held-out $HELDC --pixels --pixel-shape 64,48,3 --pool 2 \
     --lambdas 0.0001,0.001,0.01,0.1,1 --feat flywire=../$R/feat/flywire --feat flywire-grey=../$R/feat/flywire-grey \
     --feat random-1=../$R/feat/random-1 $OLD)
  exit 0
fi

g=$2
drv() { $F drive "$@" 2> $R/last-drive.err || { echo "  (drive failed, retrying)"; tail -5 $R/last-drive.err; $F drive "$@" 2> $R/last-drive.err; }; }
mixes=(0 0.5 0.25)
D=$R/dagger-$g; mkdir -p $D
DATA="--rec ../$R/rec:../$R/feat/$g"
for r in $(seq 0 ${ROUNDS:-14}); do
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
echo done
