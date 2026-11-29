# Endgame

## 📊 Bảng model đã train
| Model | Eval |
|---|---|
| `ppo_endgame.pt` | 100% (chain 500/500) |

## 🧪 Env tóm tắt
- **Obs**: per-piece: mine (pos+count) / craft (inventory)
- **Action**: per-piece: 4 move+MINE / lệnh craft
- **Reward**: tầng theo từng bậc đồ nghề

## 🎯 Hướng cải thiện
- Mở rộng thêm nguyên liệu (than/lò cho sắt đúng luật), sang kim cương→netherite; ghép Master router.

---
*(Chỉ số lấy từ Kaggle eval. Muốn load model xem PPO/README.md)*
