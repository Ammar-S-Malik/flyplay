#!/usr/bin/env bash
# Run a command gently: 6 brain threads, and every flyplay/python process kept at below-normal priority
# (or GENTLE_PRIORITY, e.g. Idle).
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-6}
P=${GENTLE_PRIORITY:-BelowNormal}
( while true; do powershell.exe -NoProfile -Command "Get-Process flyplay,python -ErrorAction SilentlyContinue | ? { \$_.PriorityClass -ne '$P' } | % { try { \$_.PriorityClass = '$P' } catch {} }" >/dev/null 2>&1; sleep 20; done ) &
watcher=$!
"$@"; status=$?
kill $watcher 2>/dev/null
exit $status
