#!/usr/bin/env bash
# DAgger on a live flyvis eye (legacy/stk-flyvis/python/stk/fv_drive.py, fv_fit.py), aiming at laps.
#   TRACKS   training tracks (default lighthouse,zengarden,hacienda)
#   ROUNDS   DAgger rounds after round 0 (default 10); PER episodes per track per round (default 8)
#   OUT      results folder (default results/stk-fv/laps)
#   EYE      flyvis (default) or pixels (the control); NOREC=1 fits round 0 on EXTRA alone
#   EXTRA    more fv_fit.py data, e.g. "--drive DIR --drive DIR"; SEED0 base seed for rounds (default 700000)
# Round 0 fits on the 50 fps expert recording (legacy/stk-flyvis/scripts/flyvis.sh). Each later round drives the
# last readout on fresh seeds, labels every visited state with the expert, and refits on everything.
# The best readout by its rollouts' distance is then scored on fresh seeds for 90 s races, and blind.
# Runs from the repo root. Run through legacy/stk-flyvis/scripts/gentle.sh.
cd "$(dirname "$0")/../../.."
set -e
export FLYVIS_ROOT_DIR="$PWD/data/flyvis"
PY="data/flyvis-env/Scripts/python.exe -I"
TRACKS=${TRACKS:-lighthouse,zengarden,hacienda}
ROUNDS=${ROUNDS:-10}
PER=${PER:-8}
PAR=${PAR:-6}
O=${OUT:-results/stk-fv/laps}
mkdir -p $O
EXTRA=${EXTRA:-}
SEED0=${SEED0:-700000}
EYE=${EYE:-flyvis}
REC="--rec results/stk-fv/rec --rec-feat results/stk-fv/feat/fv2/all --tracks $TRACKS"
[ -n "$NOREC" ] && REC=""
FIT="$PY legacy/stk-flyvis/python/stk/fv_fit.py $REC $EXTRA"

# Episodes for one batch, split into PAR lines of track:seed lists.
plan() {  # plan BASE_SEED PER_TRACK
  local i=0
  for t in $(echo $TRACKS | tr ',' ' '); do
    for k in $(seq 0 $(($2 - 1))); do echo "$t:$(($1 + k))"; done
  done | awk -v p=$PAR '{ l[NR % p] = l[NR % p] (l[NR % p] ? "," : "") $0 } END { for (i in l) print l[i] }'
}
drive() {  # drive READOUT OUTDIR BASE_SEED PER_TRACK [extra args]
  local r=$1 d=$2 b=$3 n=$4; shift 4
  rm -rf $d; mkdir -p $d
  plan $b $n | xargs -P $PAR -I{} sh -c "$PY legacy/stk-flyvis/python/stk/fv_drive.py --eye $EYE --episodes {} --readout $r --out $d $* >> $d/log.txt 2>&1 || echo 'a driver failed' >> $d/log.txt"
  awk -F, '{ m += $3; l += $4; n++ } END { printf "%d races, %.1f m mean, %d laps\n", n, m / n, l }' $d/episodes.csv
}

[ -f $O/readout-0.npz ] || $FIT --out $O/readout-0.npz | tail -1
drives=""
for r in $(seq 1 $ROUNDS); do
  prev=$O/readout-$((r - 1)).npz
  if [ ! -f $O/round-$r/episodes.csv ] || [ $(wc -l < $O/round-$r/episodes.csv) -lt $((PER * 3)) ]; then
    echo "round $r: driving readout $((r - 1))"
    res=$(drive $prev $O/round-$r $((SEED0 + 1000 * r)) $PER)
  else
    res=$(awk -F, '{ m += $3; l += $4; n++ } END { printf "%d races, %.1f m mean, %d laps\n", n, m / n, l }' $O/round-$r/episodes.csv)
  fi
  echo "readout $((r - 1)): $res" | tee -a $O/rounds.txt
  drives="$drives --drive $O/round-$r"
  [ -f $O/readout-$r.npz ] || $FIT $drives --out $O/readout-$r.npz | tail -1
done

best=$(awk '{ gsub(":", "", $2); m = $5; if (m > bm) { bm = m; b = $2 } } END { print b }' $O/rounds.txt)
echo "best readout: $best" | tee $O/best.txt
echo "score, 90 s races, fresh seeds:"; drive $O/readout-$best.npz $O/score 800000 12 --decisions 900 --no-features
echo "blind:"; drive $O/readout-$best.npz $O/score-blind 800000 4 --decisions 900 --no-features --blind
