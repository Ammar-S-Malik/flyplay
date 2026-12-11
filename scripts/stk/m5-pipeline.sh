#!/usr/bin/env bash
# Milestone 5 with the gain-1.0 expert: record, merge, features, probe.
cd "$(dirname "$0")/../.."
export RAYON_NUM_THREADS=6
R=results/stk-m5
mkdir -p $R/rec-parts
sed "s/^batch = 16$/batch = 8/" configs/stk.toml > $R/stk8.toml  # 8 games at a time: light load
(cd python
 for t in lighthouse zengarden hacienda; do uv run python stk/record.py --tracks $t --episodes 24 --out ../$R/rec-parts/$t > ../$R/rec-parts/$t.log 2>&1 & done
 for t in cornfield_crossing snowmountain; do uv run python stk/record.py --tracks $t --episodes 8 --out ../$R/rec-parts/$t > ../$R/rec-parts/$t.log 2>&1 & done
 wait
 uv run python stk/merge_rec.py ../$R/rec-parts ../$R/rec lighthouse zengarden hacienda cornfield_crossing snowmountain)
for t in lighthouse zengarden hacienda cornfield_crossing snowmountain; do echo "$t: $(grep -o ': [0-9]* m' $R/rec-parts/$t.log | awk '{s+=$2;n++} END{printf "%.0f m", s/n}') stuck $(grep -o 'stuck [0-9]*' $R/rec-parts/$t.log | awk '{s+=$2;n++} END{printf "%.1f%%", s/n}')"; done
F=./target/stageb/release/flyplay
for spec in flywire:2 flywire:4 random-1:4 shuffle-1:4 random-1:2 shuffle-1:2; do
  g=${spec%%:*}; gain=${spec##*:}
  $F features --config $R/stk8.toml --graph data/$g.bin --gain $gain --frames $R/rec/frames.bin --out $R/feat/$g-g$gain 2>&1 | tail -1
done
(cd python && uv run python stk/probe.py --rec ../$R/rec --pixels --lambdas 0.0001,0.001,0.01,0.1,1 \
  $(for d in ../$R/feat/*; do echo "--feat $(basename $d)=$d"; done))
echo done
