#!/bin/bash
# Run N Mineflayer episodes with fresh random arenas; tally successes.
cd /workspace/mineflayer
N=${1:-6}
ok=0; fail=0
for i in $(seq 1 $N); do
  python3 /workspace/rcon.py "rl reset" > /dev/null
  OUT=$(timeout 100 node bot_controller.js 2>&1)
  if echo "$OUT" | grep -q "HOÀN THÀNH cuốc gỗ"; then
    STEP=$(echo "$OUT" | grep -oP 'sau \d+ bước' | grep -oP '\d+')
    ok=$((ok+1)); echo "ep $i: ✅ thành công (${STEP} bước)"
  else
    fail=$((fail+1)); echo "ep $i: ❌ fail"
  fi
done
RATE=$(awk -v o=$ok -v n=$N 'BEGIN{printf "%.0f%%", o/n*100}')
echo "===== $ok/$N thành công (rate=$RATE) ====="