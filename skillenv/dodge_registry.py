#!/usr/bin/env python3
"""
Dodge Skill Registry — Bộ dữ liệu chuẩn hoá theo schema OpenHands.
12 nhóm Teacher, ~139 micro-skill. Mỗi micro-skill có 10 trường:
  id, description, trigger, observation, action_space, reward,
  environment, difficulty, evaluation, reference

Dùng chung cho: (1) OpenHands thu thập/nghiên cứu, (2) skill factory sinh notebook.
Flag `version_dependent=True` cho các skill phụ thuộc cơ chế combat theo Minecraft version.
"""
import json, re

# ---- 12 nhóm + danh sách micro-skill (từ taxonomy của user) ----
GROUPS = {
 "directional": dict(name="Directional Dodge", diff="easy", obs="threat direction (dx,dz), self pos, velocity", act="move 8 hướng (N,NE,E,SE,S,SW,W,NW) + stay", reward="+né thành công / -trúng đòn / -idle khi nguy", skills=[
   "Left Dodge","Right Dodge","Forward Dodge","Backward Dodge","Forward-Left Dodge","Forward-Right Dodge",
   "Backward-Left Dodge","Backward-Right Dodge","Side Switching","Random Direction Switching","Zigzag Movement",
   "Circular Evasion","Reverse Movement","Strafing Dodge"]),
 "projectile": dict(name="Projectile Dodge", diff="medium", obs="projectile pos/velocity, tới đích, self pos", act="move + jump/crouch", reward="+né/ -trúng / +giữ khoảng cách", skills=[
   "Arrow Dodge","Trident Dodge","Fireball Dodge","Ghast Fireball Dodge","Snowball Dodge","Egg Dodge",
   "Splash Projectile Awareness","Single Projectile Evasion","Multiple Projectile Evasion",
   "Fast Projectile Evasion","Slow Projectile Evasion","Projectile Tracking","Projectile Trajectory Prediction",
   "Projectile Impact Prediction","Projectile Direction Recognition"]),
 "melee": dict(name="Melee Dodge", diff="hard", obs="đối thủ pos/velocity, vũ khí, cooldown, khoảng cách", act="move + block + attack timing", reward="+tránh hit / -bị hit / +dmg trade thuận lợi", skills=[
   "Zombie Attack Dodge","Skeleton Melee Dodge","Player Melee Dodge","Spider Attack Dodge","Enderman Attack Dodge",
   "Creeper Explosion Avoidance","Attack Range Recognition","Enemy Reach Awareness","Attack Timing Recognition",
   "Knockback Recovery","Close-range Evasion","Surrounding Enemy Evasion","Front Attack Avoidance",
   "Rear Attack Awareness","Side Attack Awareness"]),
 "jump": dict(name="Jump Dodge", diff="easy", obs="hazard/projectile tới, độ cao, ground state", act="jump/sprint-jump/long-jump", reward="+nhảy qua / -rớt", skills=[
   "Basic Jump Evasion","Timed Jump","Short Jump","Long Jump","Sprint Jump","Diagonal Jump","Jump Over Obstacles",
   "Jump Over Projectiles","Jump Over Ground Hazards","Mid-air Direction Control","Landing Position Control",
   "Consecutive Jump Evasion"]),
 "movement": dict(name="Sprint & Movement Dodge", diff="medium", obs="velocity, momentum, input", act="sprint/đổi hướng/tap", reward="+giữ cơ động / -mất momentum", skills=[
   "Sprint Evasion","Sprint Direction Switching","Sprint Strafing","Acceleration Control","Deceleration Control",
   "Momentum Management","Sudden Direction Change","Stop-and-Go Movement","Backward Sprint Awareness",
   "Sprint Recovery","Movement Prediction","Velocity Control"]),
 "terrain": dict(name="Terrain Dodge", diff="easy", obs="local hazard mask, pos, goal", act="move 4-8 hướng", reward="+tới đích / -va hazard", skills=[
   "Hole Avoidance","Lava Avoidance","Fire Avoidance","Cactus Avoidance","Water Hazard Avoidance","Wall Avoidance",
   "Fence Avoidance","Trapdoor Avoidance","Falling Block Avoidance","Cliff Avoidance","Pit Avoidance",
   "Narrow Path Navigation","Uneven Terrain Avoidance","Moving Obstacle Avoidance"]),
 "explosion": dict(name="Explosion Dodge", diff="medium", obs="vật nổ pos, blast radius, thời gian", act="move ra ngoài bán kính + block/lo", reward="+sống qua nổ / -dính blast", skills=[
   "Creeper Explosion Avoidance","TNT Explosion Avoidance","Bed Explosion Avoidance","End Crystal Explosion Avoidance",
   "Blast Radius Recognition","Explosion Distance Estimation","Explosion Timing Recognition",
   "Blast Knockback Recovery","Multiple Explosion Avoidance"]),
 "multi_threat": dict(name="Multi-threat Dodge", diff="hard", obs="danh sách threat (pos/vel/loại)", act="chọn hướng an toàn + thoát", reward="+tránh tất cả / -trúng bất kỳ", skills=[
   "Two-direction Threat Avoidance","Multiple Enemy Avoidance","Multiple Projectile Avoidance",
   "Crossfire Avoidance","Enemy + Projectile Avoidance","Enemy + Terrain Hazard Avoidance",
   "Multi-source Threat Detection","Threat Prioritization","Safe Direction Selection","Escape Route Selection"]),
 "predictive": dict(name="Predictive Dodge", diff="hard", obs="lịch sử vị trí/đường bay các bên", act="dự đoán + di chuyển", reward="+dự đoán đúng hướng / -sai dự đoán", skills=[
   "Enemy Movement Prediction","Projectile Trajectory Prediction","Collision Prediction","Future Position Estimation",
   "Attack Timing Prediction","Threat Direction Prediction","Danger Zone Prediction","Adaptive Evasion",
   "Reaction Timing Optimization"]),
 "environmental": dict(name="Environmental Dodge", diff="easy", obs="khối nguy hiểm xung quanh, oxygen, trạng thái", act="di chuyển/thoát vùng nguy", reward="+tránh sát thương môi trường", skills=[
   "Water Current Awareness","Lava Flow Avoidance","Fire Spread Awareness","Powder Snow Avoidance",
   "Falling Sand Avoidance","Gravel Collapse Avoidance","Suffocation Prevention","Drowning Prevention",
   "Environmental Damage Avoidance"]),
 "defensive": dict(name="Defensive Dodge", diff="medium", obs="hướng tấn công, máu, cover quanh", act="block + move + lui + cover", reward="+sống sót / -mat máu", skills=[
   "Shield-assisted Evasion","Block-and-Move","Retreat Movement","Defensive Strafing","Distance Maintenance",
   "Safe Position Recovery","Cover Seeking","Line-of-sight Break","Emergency Escape","Health-aware Evasion"]),
 "combat_movement": dict(name="Advanced Combat Movement", diff="hard", obs="đối thủ pos/vel, cơ chế combat (version-dependent)", act="w-tap/s-tap/strafe/reset sprint", reward="+thắng trade / +knockback có lợi", skills=[
   "W-tap Movement","S-tap Movement","Circle Strafing","Counter-strafing","Sprint Reset Movement",
   "Knockback-aware Movement","Opponent-relative Positioning","Dynamic Distance Control",
   "Combat Position Recovery","Unpredictable Movement"]),
}

# skill phụ thuộc cơ chế combat theo version (W-tap/S-tap/knockback...)
VERSION_DEPENDENT = {
 "combat_movement": ["W-tap Movement","S-tap Movement","Sprint Reset Movement","Knockback-aware Movement"],
 "melee": ["Knockback Recovery","Attack Timing Recognition"],
}

TRIGGER_TMPL = {
 "directional": "Khi threat báo hướng tới, cần chọn hướng thoát an toàn.",
 "projectile": "Khi thấy vật thể bay nhắm mình.",
 "melee": "Khi đối thủ vào tầm đánh / có dấu hiệu ra chiêu.",
 "jump": "Khi có hazard/khe/vật bay buộc phải nhảy.",
 "movement": "Khi cần thay đổi momentum để né/áp sát.",
 "terrain": "Khi phải di chuyển qua vùng nguy hiểm địa hình.",
 "explosion": "Khi phát hiện nguồn nổ sắp/phát nổ.",
 "multi_threat": "Khi có >1 nguồn nguy hiểm cùng lúc.",
 "predictive": "Khi cần dự đoán vị trí tương lai để né trước.",
 "environmental": "Khi lọt vùng nguy hiểm môi trường.",
 "defensive": "Khi đang bị áp lực, cần bảo vệ bản thân.",
 "combat_movement": "Trong trade PvP, cần cơ động/control khoảng cách.",
}

DEFENSE_HINT = "(CẦN xác minh cơ chế theo Minecraft version — combat mechanics thay đổi giữa phiên bản)"

def slug(s):
    return re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')

def build_registry():
    reg = []
    for gkey, g in GROUPS.items():
        for name in g["skills"]:
            is_vd = name in VERSION_DEPENDENT.get(gkey, [])
            desc = name + " — " + (g["name"]) + ("." + DEFENSE_HINT if is_vd else ".")
            reg.append({
                "skill_id": f"dodge-{gkey}-{slug(name)}",
                "group": gkey,
                "group_name": g["name"],
                "description": desc,
                "trigger": TRIGGER_TMPL[gkey],
                "observation": g["obs"],
                "action_space": g["act"],
                "reward": g["reward"],
                "environment": f"minecraft 1.21.x · mini-env {gkey} · vectorized",
                "difficulty": g["diff"],
                "evaluation": "success rate over N rollout trials / survival time",
                "reference": "",
                "version_dependent": is_vd,
            })
    return {"groups": {k: v["name"] for k, v in GROUPS.items()}, "count": len(reg), "skills": reg}

if __name__ == "__main__":
    reg = build_registry()
    with open('/workspace/skillenv/dodge_registry.json', 'w', encoding='utf-8') as f:
        json.dump(reg, f, ensure_ascii=False, indent=1)
    print("registry:", reg["count"], "micro-skills /", len(reg["groups"]), "groups")
    print("version_dependent:", sum(1 for s in reg["skills"] if s["version_dependent"]))
    # in 1 ví dụ
    print("\nVÍ DỤ:", json.dumps(reg["skills"][0], ensure_ascii=False, indent=2))
    print("\nVÍ DỤ W-tap:", json.dumps(next(s for s in reg["skills"] if s["skill_id"].endswith("w-tap-movement")), ensure_ascii=False, indent=2))