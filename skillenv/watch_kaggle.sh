#!/bin/bash
LOG=/workspace/skillenv/watch.log
K="lethipho/rlsteve-simpleenv-skills"
KAGGLE=/home/openhands/.local/bin/kaggle
for i in $(seq 1 120); do
  S=$($KAGGLE kernels status "$K" 2>&1)
  echo "$(date +%H:%M:%S) $S" >> "$LOG"
  case "$S" in
    *COMPLETE*|*ERROR*|*CANCEL*)
      echo "DONE: $S" >> "$LOG"
      mkdir -p /workspace/skillenv/kaggle_out
      $KAGGLE kernels output "$K" -p /workspace/skillenv/kaggle_out >> "$LOG" 2>&1
      exit 0
      ;;
  esac
  sleep 60
done
echo "watch timeout (2h)" >> "$LOG"