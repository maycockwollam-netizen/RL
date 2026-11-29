# PPO Models — RLSteve Factory 🧠

Kho model đã train (RL). Mỗi thư mục = 1 skill. Nếu skill có nhiều phiên bản -> giữ cả (v1 = môi trường DỄ, v2 = môi trường KHÓ hơn).

## VERSION BOARD

| Skill | Model | Eval | Ghi chú |
|---|---|---|---|
| Dodge/Directional | `directional_v1.pt` / `directional_v2.pt` | 73.2% / 69.7% | v1: 4 hướng · v2: 8 hướng, 55% nguy/lượt |
| Dodge/Terrain | `terrain_v1.pt` / `terrain_v2.pt` | 88.3% / 78.7% | v1: grid 6×6 · v2: 8×8, 5 loại hazard |
| Dodge/Movement | `movement_v1.pt` / `movement_v2.pt` | 88.0% / 83.7% | v1: khe cố định · v2: khe ngẫu nhiên, timing |
| Dodge/Explosion | `explosion.pt` | ~42% | creeper fuse+radius (sơ bộ) |
| Dodge/Environment | `environment.pt` | ~9% | lava+hố (sơ bộ, cần tune) |
| Dodge/Projectile | `projectile.pt` | 90.9% | né vật bay có quỹ đạo |
| Navigation | `nav.pt` | 99.6% | |
| Parkour | `parkour.pt` | 96.3% | |
| Swim | `swim.pt` | 93.0% | |
| Climb | `climb.pt` | 93.9% | |
| Aim | `aim.pt` | 99.9% | |
| PvE | `pve.pt` | 100% | |
| Farming | `farming.pt` | 100% | |
| Inventory | `inventory.pt` | 100% | |
| Exploration | `explore.pt` | 99.7% | |
| Endgame (8 mảnh craft) | `ppo_endgame.pt` | 100% chain | gỗ→đá→sắt→kim cương |

## 🗂️ Cách load 1 model (ví dụ)
```python
import torch, torch.nn as nn
def make_policy(in_dim, n_act, hidden=64):
    return nn.Sequential(nn.Linear(in_dim,hidden), nn.Tanh(),
                         nn.Linear(hidden,hidden), nn.Tanh(),
                         nn.Linear(hidden,n_act))
net = make_policy(8, 4)          # (obs_dim, n_act) của skill tương ứng
net.load_state_dict(torch.load("Dodge/directional_v2.pt"))
```
Obs/action/reward của từng skill: xem `skillenv/dodge_registry.json` (nếu skill Dodge) hoặc `skillenv/skill_factory*.py`.

## 💬 Ý kiến của agent (OpenHands) — mời cân nhắc

1. **V2 thấp hơn V1 là BÌNH THƯỜNG, không phải regression**: V2 train trên môi trường KHÓ hơn
   (nhiều hướng nguy, nhiều hazard, timing random...). V1 ghi điểm cao hơn trên môi trường DỄ.
   → Đã giữ CẢ v1 + v2: `*_v1.pt` (dễ) và `*_v2.pt` (khó). Field tốt cho cả 2 bối cảnh.

2. **`combat-dodge` (1.6%) bị drop khỏi kho model**: env cũ thiết kế kém (threat random thuần),
   model quá yếu không đáng ship. Kiến nghị thay bằng Dodge thật trong PvP self-play.

3. **Explosion/Environment còn sơ bộ** (điểm thấp) — sẽ nâng cấp V2 như nhóm kia khi làm tiếp.

4. `skillenv/` vẫn giữ nguyên (code + thí nghiệm + registry); **`PPO/` là kho model chính thức**.
> 📂 **Mỗi thư mục skill có `README.md` riêng** (chỉ số chi tiết + hướng cải thiện).
