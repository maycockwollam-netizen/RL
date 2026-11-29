#!/usr/bin/env python3
"""Build a self-contained Kaggle notebook (.ipynb) for the vectorized skill-training run."""
import json

# ---- cell source strings ---------------------------------------------------
MD_INTRO = """# RLSteve: Dạy skills bằng env siêu đơn giản + song song GPU

Minecraft-like curriculum: **chặt cây -> ván gỗ -> bàn chế tạo -> cuốc gỗ**,
nhưng KHÔNG render. Env là numpy/torch thuần túy -> hàng trăm ngàn môi trường
chạy song song trên GPU T4 x2, học chung MỘT bảng Q duy nhất.

- State: `(logs, planks, sticks, hasTable, dx, dz)` — có **hướng tới cây** để hết POMDP
- Action: N/S/E/W, MINE, CRAFT
- Reward: đập cây +2, planks +8, sticks +10, bàn +20, **cuốc gỗ +150** + shaping đi tới cây
"""

CODE_ENV = '''import torch, time, json, os
import matplotlib.pyplot as plt

TREE_OFFSETS = [(3,0),(0,3),(-3,0),(0,-3),(2,2),(-2,2),(2,-2),(-2,-2)]
RADIUS = 10
NT = len(TREE_OFFSETS)
L_MAX, P_MAX, S_MAX = 3, 6, 4
N_STATES = (L_MAX+1)*(P_MAX+1)*(S_MAX+1)*2*3*3
N_ACTIONS = 6
MOVE_D = [(0,1),(0,-1),(1,0),(-1,0)]
MAX_STEPS = 200
ALPHA, GAMMA = 0.15, 0.95
EPS_FLOOR, EPS_PER_EP_NEG_LOG = 0.03, 0.005

def reset_env(N, device):
    t  = lambda dt: torch.zeros(N, dtype=dt, device=device)
    return dict(x=t(torch.int32), z=t(torch.int32),
                logs=t(torch.int32), planks=t(torch.int32), sticks=t(torch.int32),
                table=t(torch.int32), steps=t(torch.int32), pick=t(torch.bool),
                alive=torch.ones((N,NT), dtype=torch.bool, device=device))

def state_idx(env):
    x,z = env['x'], env['z']
    logs  = torch.minimum(env['logs'], torch.tensor(L_MAX, device=x.device))
    planks= torch.minimum(env['planks'], torch.tensor(P_MAX, device=x.device))
    sticks= torch.minimum(env['sticks'], torch.tensor(S_MAX, device=x.device))
    tx, tz = torch.zeros_like(x), torch.zeros_like(z)
    dist = torch.full_like(x, 10**9)
    for i,(ox,oz) in enumerate(TREE_OFFSETS):
        has = env['alive'][:,i]
        d = torch.maximum(torch.abs(torch.tensor(ox,device=x.device)-x),
                          torch.abs(torch.tensor(oz,device=x.device)-z))
        better = has & (d < dist)
        dist = torch.where(better,d,dist); tx=torch.where(better,ox,tx); tz=torch.where(better,oz,tz)
    exists = dist < 10**9
    dx = torch.where(exists, torch.sign(tx-x), torch.zeros_like(x))
    dz = torch.where(exists, torch.sign(tz-z), torch.zeros_like(z))
    return ((((((logs*(P_MAX+1)+planks)*(S_MAX+1)+sticks)*2+env['table'])*3+(dx+1))*3+(dz+1))).long()

def tree_dist(env):
    x,z = env['x'], env['z']; best = torch.full_like(x, 10**9)
    for i,(ox,oz) in enumerate(TREE_OFFSETS):
        has = env['alive'][:,i]
        d = torch.maximum(torch.abs(torch.tensor(ox,device=x.device)-x),
                          torch.abs(torch.tensor(oz,device=x.device)-z))
        best = torch.where(has & (d<best), d, best)
    return torch.where(best<=1,0,torch.where(best<=4,1,2))

def step(env, act, gen):
    N = env['x'].shape[0]; dev = env['x'].device; x,z = env['x'], env['z']
    r = torch.zeros(N, dtype=torch.float32, device=dev); d_old = tree_dist(env)
    for a in range(4):
        m = act == a
        if not m.any(): continue
        nx = torch.where(m, x + MOVE_D[a][0], x)
        nz = torch.where(m, z + MOVE_D[a][1], z)
        inside = (nx.abs()<=RADIUS) & (nz.abs()<=RADIUS)
        blocked = torch.zeros(N, dtype=torch.bool, device=dev)
        for i,(ox,oz) in enumerate(TREE_OFFSETS):
            blocked |= env['alive'][:,i] & (nx==ox) & (nz==oz)
        ok = inside & ~blocked
        env['x'] = torch.where(m & ok, nx, env['x']); env['z'] = torch.where(m & ok, nz, env['z'])
        r += torch.where(m & ok, -0.02, torch.zeros_like(r)) + torch.where(m & ~ok, -0.1, torch.zeros_like(r))
    m = act == 4
    if m.any():
        adj = torch.zeros((N,NT), dtype=torch.bool, device=dev)
        for i,(ox,oz) in enumerate(TREE_OFFSETS):
            adj[:,i] = env['alive'][:,i] & (torch.abs(x-ox)<=1) & (torch.abs(z-oz)<=1)
        adj &= m[:,None]; hit = adj.any(dim=1); first = adj.long().argmax(dim=1)
        for i in range(NT):
            c = hit & (first==i); env['alive'][c,i] = False
        env['logs'] += hit.int()
        r += torch.where(hit, 2.0, torch.zeros_like(r)) + torch.where(m & ~hit, -0.15, torch.zeros_like(r))
    m = act == 5
    if m.any():
        lc,pcs,sc,tb = env['logs'][m].clone(), env['planks'][m].clone(), env['sticks'][m].clone(), env['table'][m].clone()
        pk = (tb==1)&(pcs>=3)&(sc>=2); tb2 = ~pk&(tb==0)&(pcs>=4)
        st = ~pk&~tb2&(pcs>=2); pl = ~pk&~tb2&~st&(lc>=1)
        pcs = pcs - pk.int()*3 - st.int()*2 + pl.int()*4 - tb2.int()*4
        sc = sc - pk.int()*2 + st.int()*4; lc = lc - pl.int()
        tb = torch.where(tb2, torch.ones_like(tb), tb)
        rw = pk.int()*150.0 + tb2.int()*20.0 + st.int()*10.0 + pl.int()*8.0 + (~(pk|tb2|st|pl)).int()*-0.1
        env['logs'][m], env['planks'][m], env['sticks'][m], env['table'][m] = lc, pcs, sc, tb
        env['pick'][m] |= pk; r[m] += rw
    r += 1.5*(d_old - tree_dist(env))
    env['steps'] += 1
    return r, (env['pick'] | (env['steps']>=MAX_STEPS))

def finish_episodes(env, done):
    if not done.any(): return
    for k in ('x','z','logs','planks','sticks','table','steps'):
        env[k][done] = 0
    env['pick'][done] = False; env['alive'][done] = True

def valid_mask(env):
    N = env['x'].shape[0]; dev = env['x'].device; x,z = env['x'], env['z']
    m = torch.zeros((N, N_ACTIONS), dtype=torch.bool, device=dev)
    for a in range(4):
        nx = x + MOVE_D[a][0]; nz = z + MOVE_D[a][1]
        inside = (nx.abs()<=RADIUS) & (nz.abs()<=RADIUS)
        blocked = torch.zeros(N, dtype=torch.bool, device=dev)
        for i,(ox,oz) in enumerate(TREE_OFFSETS):
            blocked |= env['alive'][:,i] & (nx==ox) & (nz==oz)
        m[:,a] = inside & ~blocked
    adj = torch.zeros((N,NT), dtype=torch.bool, device=dev)
    for i,(ox,oz) in enumerate(TREE_OFFSETS):
        adj[:,i] = env['alive'][:,i] & (torch.abs(x-ox)<=1) & (torch.abs(z-oz)<=1)
    m[:,4] = adj.any(dim=1)
    l,p,ss,t = env['logs'], env['planks'], env['sticks'], env['table']
    m[:,5] = ((t==1)&(p>=3)&(ss>=2)) | ((t==0)&(p>=4)) | (p>=2) | (l>=1)
    m[~m.any(dim=1)] = True
    return m

def choose(Q, env, eps, gen):
    N = env['x'].shape[0]; dev = Q.device
    idx = state_idx(env); vm = valid_mask(env)
    greedy = torch.rand(N, device=dev, generator=gen) >= eps
    q = Q[idx].clone(); q[~vm] = -1e18
    best = q.argmax(dim=1)
    rnd = torch.rand(N, N_ACTIONS, device=dev, generator=gen); rnd[~vm] = -1.0
    return torch.where(greedy, best, rnd.argmax(dim=1))

def q_update(Q, env, s, a, r, s2, done):
    vm = valid_mask(env)
    qn = Q[s2].clone(); qn[~vm] = -1e18
    mx = qn.max(dim=1).values
    mx = torch.where(done, torch.zeros_like(mx), mx)
    Q[s, a] += ALPHA*(r + GAMMA*mx - Q[s, a])'''

CODE_TRAIN = '''# ---------- TRAIN: N env nhảy song song, 1 bảng Q duy nhất ----------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("device:", device, "| GPU count:", torch.cuda.device_count())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print("  GPU", i, torch.cuda.get_device_name(i))

N_ENVS = 200_000          # môi trường chạy song song trong 1 lần loop
TOTAL_UPDATES = 120_000_000
LOG_EVERY = 20_000_000
seed = 1

gen = torch.Generator(device=device).manual_seed(seed)
env = reset_env(N_ENVS, device)
Q = torch.zeros((N_STATES, N_ACTIONS), dtype=torch.float32, device=device)
total_ep, pick_ep, updates = 0, 0, 0
t0 = time.time(); hist = []

while updates < TOTAL_UPDATES:
    idx = state_idx(env)
    eps = max(EPS_FLOOR, float(torch.exp(torch.tensor(-EPS_PER_EP_NEG_LOG*total_ep))))
    act = choose(Q, env, eps, gen)
    r, done = step(env, act, gen)
    idx2 = state_idx(env)
    q_update(Q, env, idx, act, r, idx2, done)
    updates += N_ENVS
    nd = int(done.sum().item()); total_ep += nd; pick_ep += int(env['pick'][done].sum().item())
    finish_episodes(env, done)
    if updates % LOG_EVERY < N_ENVS:
        hist.append(dict(updates=updates, episodes=total_ep, pick_rate=pick_ep/max(total_ep,1), elapsed=round(time.time()-t0,1)))
        print(f"upd={updates:>12,} ep={total_ep:>9,} pickRate={pick_ep/max(total_ep,1):.3f} {time.time()-t0:6.1f}s", flush=True)

print("\\nTrain xong", TOTAL_UPDATES, "updates trong", round(time.time()-t0,1), "s")
print("Pickaxe rate:", pick_ep/max(total_ep,1))'''

CODE_EVAL = '''# ---------- EVAL: policy greedy (không explore) ----------
@torch.no_grad()
def evaluate(Q, n=10_000, seed=42):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gen = torch.Generator(device=dev).manual_seed(seed)
    env = reset_env(n, dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    steps = torch.zeros(n, dtype=torch.int32, device=dev)
    succ  = torch.zeros(n, dtype=torch.bool, device=dev)
    for t in range(MAX_STEPS):
        if not alive.any(): break
        vm = valid_mask(env)
        idx = state_idx(env)
        qv = Q[idx].clone(); qv[~vm] = -1e18
        act = qv.argmax(dim=1)
        _, done = step(env, act, gen)
        done_now = done & alive
        steps[done_now] = t+1
        succ[done_now] = env['pick'][done_now]
        alive &= ~done
        finish_episodes(env, done)
    print("Eval:", n, "episodes | success:", int(succ.sum().item()), f"({succ.float().mean().item()*100:.1f}%)")
    avg_steps = float(steps[succ].float().mean().item())
    print("Avg steps khi thành công:", round(avg_steps,1))
    return succ, steps

succ, steps = evaluate(Q)'''

CODE_PLOT = '''# ---------- Plot learning curve ----------
plt.figure(figsize=(8,5))
plt.plot([h['updates'] for h in hist], [h['pick_rate'] for h in hist], marker='o')
plt.xlabel("Total updates (N_envs x steps)")
plt.ylabel("Pickaxe success rate")
plt.title("Skill learn curve — 1 RL, many parallel envs")
plt.grid(alpha=.3); plt.savefig('/kaggle/working/learning_curve.png'); plt.show()'''

CODE_SAVE = '''# ---------- Save outputs ----------
os.makedirs('/kaggle/working', exist_ok=True)
torch.save(Q, '/kaggle/working/qtable.pt')
with open('/kaggle/working/history.json','w') as f:
    json.dump(hist, f, indent=2)
print("Saved /kaggle/working/qtable.pt + history.json + learning_curve.png")
'''

cells = [
    {"cell_type": "markdown", "metadata": {}, "source": [MD_INTRO]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [CODE_ENV]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [CODE_TRAIN]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [CODE_EVAL]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [CODE_PLOT]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [CODE_SAVE]},
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

with open('/workspace/skillenv/rlsteve_skills.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
print("notebook written:", '/workspace/skillenv/rlsteve_skills.ipynb')