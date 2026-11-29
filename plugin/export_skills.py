"""Export PPO models (make_policy 64-64 Tanh MLP) sang JSON cho Java."""
import torch, json, os, glob

# (obs_dim, n_act) cua tung skill (khớp factory)
DIMS = {
 # Dodge
 "dodge/directional_v1": (4,4), "dodge/directional_v2": (10,8),
 "dodge/terrain_v1": (8,4), "dodge/terrain_v2": (13,4),
 "dodge/movement_v1": (3,3), "dodge/movement_v2": (4,3),
 "dodge/projectile": (6,4), "dodge/explosion": (3,2), "dodge/environment": (4,3),
 # Skills khac
 "Navigation": (6,4), "Parkour": (2,2), "Swim": (2,2), "Climb": (2,2),
 "Aim": (2,3), "PvE": (1,2), "Farming": (3,3), "Inventory": (5,3), "Exploration": (6,4),
}
SRC = {
 "dodge/directional_v1": "/workspace/RL/PPO/Dodge/directional_v1.pt",
 "dodge/directional_v2": "/workspace/RL/PPO/Dodge/directional_v2.pt",
 "dodge/terrain_v1": "/workspace/RL/PPO/Dodge/terrain_v1.pt",
 "dodge/terrain_v2": "/workspace/RL/PPO/Dodge/terrain_v2.pt",
 "dodge/movement_v1": "/workspace/RL/PPO/Dodge/movement_v1.pt",
 "dodge/movement_v2": "/workspace/RL/PPO/Dodge/movement_v2.pt",
 "dodge/projectile": "/workspace/RL/PPO/Dodge/projectile.pt",
 "dodge/explosion": "/workspace/RL/PPO/Dodge/explosion.pt",
 "dodge/environment": "/workspace/RL/PPO/Dodge/environment.pt",
 "Navigation": "/workspace/RL/PPO/Navigation/nav.pt",
 "Parkour": "/workspace/RL/PPO/Parkour/parkour.pt",
 "Swim": "/workspace/RL/PPO/Swim/swim.pt",
 "Climb": "/workspace/RL/PPO/Climb/climb.pt",
 "Aim": "/workspace/RL/PPO/Aim/aim.pt",
 "PvE": "/workspace/RL/PPO/PvE/pve.pt",
 "Farming": "/workspace/RL/PPO/Farming/farming.pt",
 "Inventory": "/workspace/RL/PPO/Inventory/inventory.pt",
 "Exploration": "/workspace/RL/PPO/Exploration/explore.pt",
}
OUT = "/workspace/RLSkillPack/src/main/resources/skills"
os.makedirs(OUT, exist_ok=True)

def push_pol(sd, od):
    # make_policy: Sequential(0:Linear(in,64),2:Linear(64,64),4:Linear(64,out))
    keys = ["0.weight","0.bias","2.weight","2.bias","4.weight","4.bias"]
    if keys[0] not in sd:
        return None
    return {
      "w1": sd[keys[0]].t().tolist(), "b1": sd[keys[1]].tolist(),
      "w2": sd[keys[2]].t().tolist(), "b2": sd[keys[3]].tolist(),
      "w3": sd[keys[4]].t().tolist(), "b3": sd[keys[5]].tolist(),
    }

count = 0
for name, path in SRC.items():
    sd = torch.load(path, map_location='cpu')
    w = push_pol(sd, None)
    if w is None:
        print("SKIP (not MLP):", name); continue
    od, act = DIMS[name]
    w["in_dim"] = od; w["out_dim"] = act
    fname = name.replace("/","_") + ".json"
    with open(os.path.join(OUT, fname), "w") as f:
        json.dump(w, f, separators=(",",":"))
    count += 1
    print("exported", fname, "in", od, "act", act)
print("TOTAL", count)
