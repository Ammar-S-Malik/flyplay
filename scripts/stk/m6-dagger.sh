#!/usr/bin/env bash
# Milestone 6: behaviour cloning, then DAgger, for one graph. Usage: dagger.sh NAME GRAPH GAIN [ROUNDS]
# Round 0 fits the readout on the expert's own driving (milestone 5's recording). Each later round
# drives 24 training races with the current readout (the expert takes over a share of decisions in
# the first rounds), labels every state with the expert's action, adds it to the data, and refits.
# Every readout is scored in game on 32 validation races (seeds 600,000 up), 60 s each.
cd "$(dirname "$0")/../.."
set -e
export RAYON_NUM_THREADS=6
NAME=$1; GRAPH=$2; GAIN=$3; ROUNDS=${4:-6}
R=results/stk-m6/$NAME; mkdir -p $R
F=./target/m6/release/flyplay
C=results/stk-m5/stk8.toml
PY="uv --project python run python"
FEAT=results/stk-m5/feat/$GRAPH-g$GAIN
[ -d $FEAT ] || $F features --config $C --graph data/$GRAPH.bin --gain $GAIN --frames results/stk-m5/rec/frames.bin --out $FEAT 2>&1 | tail -1
DATA="--rec results/stk-m5/rec:$FEAT"
# A game worker occasionally dies (seen once in round 10): retry a drive once, keeping its errors.
drv() { $F drive "$@" 2> $R/last-drive.err || { echo "  (drive failed, retrying)"; tail -5 $R/last-drive.err; $F drive "$@" 2> $R/last-drive.err; }; }
mixes=(0 0.5 0.25 0 0 0 0 0 0 0)
for r in $(seq 0 $ROUNDS); do
  if [ -f $R/val-$r/episodes.csv ]; then  # finished earlier: reuse it
    [ $r -gt 0 ] && DATA="$DATA --drive $R/drive-$r"
    continue
  fi
  if [ $r -gt 0 ]; then
    drv --config $C --graph data/$GRAPH.bin --gain $GAIN --readout $R/readout-$((r-1)).bin \
      --seed $((4000000 + 1000*r)) --episodes 24 --decisions 300 --mix ${mixes[$r]:-0} --out $R/drive-$r
    DATA="$DATA --drive $R/drive-$r"
  fi
  (cd python && uv run python stk/fit_readout.py $(echo $DATA | sed 's#results/#../results/#g') --out ../$R/readout-$r.bin) | tail -1
  echo -n "round $r validation: "
  drv --config $C --graph data/$GRAPH.bin --gain $GAIN --readout $R/readout-$r.bin \
    --seed 600000 --episodes 32 --decisions 600 --out $R/val-$r
done
echo done
