#!/usr/bin/env bash
# Run a command gently: 6 brain threads, and every flyplay/python process kept at below-normal priority.
export RAYON_NUM_THREADS=6
( while true; do powershell.exe -NoProfile -Command "Get-Process flyplay,python -ErrorAction SilentlyContinue | ? { \$_.PriorityClass -ne 'BelowNormal' } | % { try { \$_.PriorityClass = 'BelowNormal' } catch {} }" >/dev/null 2>&1; sleep 20; done ) &
watcher=$!
"$@"; status=$?
kill $watcher 2>/dev/null
exit $status
