# Navigation

## 📊 Bảng model đã train
| Model | Eval |
|---|---|
| `nav.pt` | 99.6% |

## 🧪 Env tóm tắt
- **Obs**: grid 9x9: vị trí + toạ độ đích + hướng
- **Action**: 4 hướng di chuyển
- **Reward**: +1 tới đích · -0.01/bước

## 🎯 Hướng cải thiện
- Test trên map lớn hơn / địa hình có vật cản; thêm 'path planning' cho map nhiều chướng ngại.

---
*(Chỉ số lấy từ Kaggle eval. Muốn load model xem PPO/README.md)*
