# RLSteve — Minecraft RL bot (backup)

Học RL chơi Minecraft survival: **gỗ → ván → bàn → cuốc gỗ** (Level 1) và hướng tới
**sắt → kim cương** (Level 2, PPO). Back up để có thể tiếp tục nếu sandbox bị reset.

## Cấu trúc

| Thư mục | Nội dung | Trạng thái |
|---|---|---|
| `skillenv/` | Python: Q-learning vectorized + **PPO**, env simple, eval harness, trọng số đã train | ✅ chạy được |
| `mineflayer/` | Node bot (Mineflayer) điều khiển bot trên server PAPER THẬT | ✅ **ĐANG DÙNG** (15/15 = 100%) |
| `rlsteve-plugin/` | Java Paper plugin (arena + brain) | ⚠️ Java execution cũ có bug, KHÔNG dùng cho actuation |

## Môi trường cần có (nếu reset)

- **Paper server 1.21.4** local (superflat, RCON 25575 pass `steve123`), start: `/tmp/start_server.sh`
- Python: `torch`, `numpy`, `matplotlib` (`pip install torch numpy matplotlib`)
- Node: `npm install mineflayer mineflayer-pathfinder`
- Kaggle API cho train GPU: `~/.kaggle/kaggle.json` (username+key), kernel metadata dùng
  `"enable_gpu": true, "machine_shape": "NvidiaTeslaT4"` (GPU T4 x2)

## Cách làm tiếp

```bash
# 1) Train Q-learning Level 1 (randomized, có sẵn weights trong skillenv/qweights.txt)
cd skillenv && python3 train_vector_rand.py cpu 8000 120000000

# 2) Eval theo 5 tiêu chí (seed mới, spawn/cây ngẫu nhiên, success rate + avg steps)
python3 eval_plugin_mirror.py qtable_dist.pt

# 3) Chơi trên server thật (Mineflayer bot)
cd ../mineflayer
python3 ../skillenv/export_qtable.py            # xuất weights
cp /workspace/skillenv/qweights.txt /workspace/mcserver/plugins/RLSteve/qweights.txt
node bot_controller.js                          # bot tự chơi (reset arena giữa episode)

# 4) Train PPO Level 2 (gỗ→sắt→kim cương, có than + lò/action SMELT)
python3 train_ppo.py cpu 512 1024 120 5
```

## Bài học quan trọng (đã debug)

- **Actuator chuẩn là Mineflayer** (player thật), KHÔNG phải plugin Java giả-lập ô vuông
  (Java bị self-loop/oscillation khi di chuyển ảo).
- Q-learning: state phải có **hướng (dx,dz)** + **khoảng cách (d)** tới cây, và **action masking**
  để hết POMDP + self-loop. Kết quả Python mirror: 97.8% ; Mineflayer thật: 100%.
- Kaggle kernel: GPU là `NvidiaTeslaT4` (T4 x2); CPU chạy không queue.
- Kaggle kernels đã chạy: `lethipho/rlsteve-simpleenv-skills(-cpu)`, `lethipho/rlsteve-ppo-level2(-cpu)`.