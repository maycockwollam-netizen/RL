===== RLMaster Addon (MCPE Behavior Pack) =====
- Não PPO đã train (18 skill: dodge, navigation, aim, pve...) chạy trực tiếp
  bằng JavaScript trên thiết bị (GameTest scripting).
- scripts/rlbrain.js = MLP tanh + weights; scripts/Main.js = ví dụ infer.

CÀI VÀO MCPE:
1) Nén thư mục addon -> RLMaster_Addon.mcpack (đã có bản .mcpack gần đây)
2) CHẠM file .mcpack -> Minecraft import
3) World Settings -> bật "Experiments: GameTest Framework / Holiday Creator"
   (behavior pack cần experimental toggle)
4) Áp behavior pack "RLMaster Addon" cho world -> vào game thấy chat
   "[RLBrain] skill=dodge ... -> action=..."

GHI CHÚ:
- Main.js hiện chạy obs MẪU. Muốn bot hành động thật, cần ADAPTER:
  đọc dữ liệu thật (@minecraft/server: poderTyped...) -> obs -> infer -> làm hành động.
- Weights lấy từ repo PPO/ (update: chạy lại script export nếu train thêm).
