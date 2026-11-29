# Dodge — Hệ thống Né Tránh 🥊

## 📊 Bảng model (v1 = môi trường DỄ, v2 = môi trường KHÓ hơn)

| Model | Eval | Env |
|---|---|---|
| `directional_v1.pt` / `directional_v2.pt` | 73.2% / 69.7% | 4 hướng nguy → 8 hướng + 55% nguy/lượt |
| `terrain_v1.pt` / `terrain_v2.pt` | 88.3% / 78.7% | grid 6×6 → 8×8 + 5 loại hazard |
| `movement_v1.pt` / `movement_v2.pt` | 88.0% / 83.7% | khe cố định → ngẫu nhiên + timing |
| `projectile.pt` | 90.9% | né vật bay có quỹ đạo |
| `explosion.pt` | ~42% | creeper fuse 3 + bán kính 2 (SƠ BỘ) |
| `environment.pt` | ~9% | dung nham dâng + né hố (SƠ BỘ) |

## 🧠 Ghi chú v1/v2
- V2 thấp hơn V1 KHÔNG phải regression — vì V2 train trên env KHÓ hơn.
- Giữ cả 2: V1 cho bối cảnh dễ, V2 cho bối cảnh khó.

## 🎯 Hướng cải thiện (ưu tiên)
1. **Explosion (~42%)**: nâng cấp v2 (nhiều nguồn nổ, blast radius thay đổi, timing ngẫu nhiên).
2. **Environment (~9%)**: v2 với nhiều loại môi trường (nước chảy, lava flow, powder snow, ngạt).
3. **Multi-threat / Predictive**: chưa có — mở nhóm khi đủ nền.
4. **Melee / Defensive / Combat Movement**: để dành **PvP self-play** (W-tap, circle-strafe tự bật ra).
5. **Unified Dodge PPO**: gộp 12 nhóm → 1 policy (giai đoạn cuối).

*(Obs/action/reward chi tiết từng micro-skill: `skillenv/dodge_registry.json`)*
