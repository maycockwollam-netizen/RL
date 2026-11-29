#!/bin/bash
LOG=/workspace/skillenv/watch_ppo_cpu.log
K="lethipho/rlsteve-ppo-level2-cpu"
KAGGLE=/home/openhands/.local/bin/kaggle
for i in $(seq 1 100); do
  S=$($KAGGLE kernels status "$K" 2>&1)
  echo "$(date +%H:%M:%S) $S" >> "$LOG"
  case "$S" in
    *COMPLETE*|*ERROR*|*CANCEL*)
      echo "DONE: $S" >> "$LOG"
      mkdir -p /workspace/ppo_kaggle_cpu/out
      $KAGGLE kernels output "$K" -p /workspace/ppo_kaggle_cpu/out >> "$LOG" 2>&1
      exit 0
      ;;
  esac
  sleep 60
done
echo "watch timeout" >> "$LOG"