import { world, system } from '@minecraft/server';
import { infer, SKILLS } from './rlbrain.js';

// VÍ DỤ: mỗi 2 giây chạy não "dodge_directional_v1" trên obs mẫu (4 dims)
// => khác observer cần đổi bằng adapter đọc dữ liệu thật từ world.
system.runInterval(() => {
  try {
    const obs = [1, 0, 0, 1]; // mẫu: hướng nguy
    const res = infer('dodge_directional_v1', obs);
    world.sendMessage(`[RLBrain] skill=dodge obs=[1,0,0,1] -> action=${res.action}`);
  } catch (e) {
    world.sendMessage('[RLBrain] err: ' + e.message);
  }
}, 40);
