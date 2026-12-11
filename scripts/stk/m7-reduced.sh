#!/usr/bin/env bash
# Milestone 7, reduced for this PC (8 workers): the real graph against two control graphs, each
# trained by the same DAgger pipeline (results/stk-m6/dagger.sh, 14 rounds), each scored with
# its best round by validation distance. Rows: fresh races (seeds 500,000 up, as Stage A's
# evaluation), held-out tracks, a black screen, and (real graph) mirrored images.
cd "$(dirname "$0")/../.."
export RAYON_NUM_THREADS=6
for spec in random-1 shuffle-1; do
  [ -f results/stk-m6/$spec-g2/val-14/episodes.csv ] || ./scripts/stk/m6-dagger.sh $spec-g2 $spec 2 14 > results/stk-m6/$spec-g2.log 2>&1
done
F=./target/m7/release/flyplay
C=results/stk-m5/stk8.toml
sed 's/^mirror = .*//; s/^\[stk\]$/[stk]\nmirror = true/' $C > results/stk-m7/stk8-mirror.toml
best() {  # best round by mean validation metres
  for f in results/stk-m6/$1/val-*/episodes.csv; do
    r=${f%/episodes.csv}; r=${r##*val-}
    echo "$(tail -n +2 $f | awk -F, '{s+=$3;n++} END{print s/n}') $r"
  done | sort -g | tail -1 | cut -d' ' -f2
}
for g in flywire random-1 shuffle-1; do
  r=$(best $g-g2); RO=results/stk-m6/$g-g2/readout-$r.bin; O=results/stk-m7/$g
  echo "=== $g: round $r"
  run() { echo -n "  $1: "; shift; $F drive --config $C --graph data/$g.bin --gain 2 --readout $RO --decisions 600 "$@" 2>&1 | grep "^drive" | sed 's/^drive: //'; }
  run fresh --seed 500000 --episodes 128 --out $O/fresh
  run held-out --held-out --seed 500000 --episodes 64 --out $O/held-out
  run blind --blind --seed 500000 --episodes 64 --out $O/blind
  [ $g = flywire ] && { echo -n "  mirror: "; $F drive --config results/stk-m7/stk8-mirror.toml --graph data/$g.bin --gain 2 --readout $RO --decisions 600 --seed 500000 --episodes 64 --out $O/mirror 2>&1 | grep "^drive" | sed 's/^drive: //'; }
done
echo done
