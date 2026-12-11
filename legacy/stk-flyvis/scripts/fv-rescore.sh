#!/usr/bin/env bash
# Rescore readouts on the same fresh races with the final rescue rule (fv_drive.py, 2026-12-11):
#   training tracks: 12 races per track, 90 s, seeds 800000+; blind: 4 per track; held-out: 4 per track.
# Usage: fv-rescore.sh NAME READOUT EYE ...   (results in results/stk-fv/rescore/NAME)
cd "$(dirname "$0")/../../.."
export FLYVIS_ROOT_DIR="$PWD/data/flyvis"
PY="data/flyvis-env/Scripts/python.exe -I"
PAR=${PAR:-3}
run() {  # run OUT EYE READOUT TRACKS PER [args]
  local o=$1 eye=$2 r=$3 tr=$4 per=$5; shift 5
  rm -rf $o; mkdir -p $o
  for t in $(echo $tr | tr ',' ' '); do for k in $(seq 0 $((per - 1))); do echo "$t:$((800000 + k))"; done; done |
    awk -v p=$PAR '{ l[NR % p] = l[NR % p] (l[NR % p] ? "," : "") $0 } END { for (i in l) print l[i] }' |
    xargs -P $PAR -I{} sh -c "$PY legacy/stk-flyvis/python/stk/fv_drive.py --eye $eye --episodes {} --readout $r --decisions 900 --no-features --out $o $* >> $o/log.txt 2>&1"
}
while [ $# -ge 3 ]; do
  n=$1 r=$2 eye=$3; shift 3
  O=results/stk-fv/rescore/$n
  run $O/train $eye $r lighthouse,zengarden,hacienda 12
  run $O/blind $eye $r lighthouse,zengarden,hacienda 4 --blind
  run $O/held $eye $r cornfield_crossing,fortmagma,sandtrack,snowmountain 4
  for d in train blind held; do
    echo "$n $d"
    awk -F, '{t[$1]+=$3; l[$1]+=$4; r[$1]+=$5; c[$1]+=($5==0 && $4>0); n[$1]++} END {for (k in t) printf "  %-20s n=%d mean=%.0f laps=%d rescues=%d clean=%d\n", k, n[k], t[k]/n[k], l[k], r[k], c[k]}' $O/$d/episodes.csv
  done
done
