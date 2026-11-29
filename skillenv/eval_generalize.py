#!/usr/bin/env python3
"""
Generalization eval for the trained Q-table:
  * new "worlds" (random tree layouts / random obstacles)
  * random spawn each trial
  * measures: success rate + avg steps to complete, across many independent trials
Batches are NOT shared: every trial is an independent seed/spawn/world.
"""
import torch, random, statistics, time, json, sys

# --- same constants / recipes as training so the eval is faithful ---
RADIUS = 10
L_MAX, P_MAX, S_MAX = 3, 6, 4
N_ACTIONS = 6
MOVE_D = [(0, 1), (0, -1), (1, 0), (-1, 0)]
MAX_STEPS = 400

Q = torch.load(sys.argv[1] if len(sys.argv) > 1 else '/workspace/skillenv_cpu/out/qtable.pt', map_location='cpu')
DEV = torch.device('cpu')


def new_env(sx, sz, trees, obstacles):
    """One agent. trees/obstacles are lists of (x,z)."""
    n = 1
    env = {
        'x': torch.tensor([sx]), 'z': torch.tensor([sz]),
        'logs': torch.zeros(n, dtype=torch.int32),
        'planks': torch.zeros(n, dtype=torch.int32),
        'sticks': torch.zeros(n, dtype=torch.int32),
        'table': torch.zeros(n, dtype=torch.int32),
        'steps': torch.zeros(n, dtype=torch.int32),
        'alive': torch.ones(n, len(trees), dtype=torch.bool),
        'pick': torch.zeros(n, dtype=torch.bool),
    }
    return env


def state_idx(env, trees):
    x, z = env['x'], env['z']
    logs = torch.minimum(env['logs'], torch.tensor(3))
    planks = torch.minimum(env['planks'], torch.tensor(6))
    sticks = torch.minimum(env['sticks'], torch.tensor(4))
    tx, tz = torch.zeros_like(x), torch.zeros_like(z)
    dist = torch.full_like(x, 10 ** 9, dtype=torch.int32)
    for i, (ox, oz) in enumerate(trees):
        has = env['alive'][:, i]
        d = torch.maximum(torch.tensor(abs(ox - int(x[0]))), torch.tensor(abs(oz - int(z[0]))))
        d = d.expand_as(dist) if dist.shape != d.shape else d
        better = has & (d < dist)
        dist = torch.where(better, d, dist)
        tx = torch.where(better, torch.tensor(ox), tx)
        tz = torch.where(better, torch.tensor(oz), tz)
    exists = dist < 10 ** 9
    dx = torch.where(exists, torch.sign(tx - x), torch.zeros_like(x))
    dz = torch.where(exists, torch.sign(tz - z), torch.zeros_like(z))
    d = tree_dist(env, trees)
    idx = ((((((logs * 7 + planks) * 5 + sticks) * 2 + env['table']) * 3 + d) * 3 + (dx + 1)) * 3 + (dz + 1))
    return idx.long()


def tree_dist(env, trees):
    x, z = int(env['x'][0]), int(env['z'][0])
    best = 10 ** 9
    for i, (ox, oz) in enumerate(trees):
        if env['alive'][0, i]:
            dst = max(abs(ox - x), abs(oz - z))
            best = min(best, dst)
    return 0 if best <= 1 else (1 if best <= 4 else 2)


def step(env, act, trees, obstacles):
    """Mirror of training `step`: same rewards, recipes, shaping. Returns r, done."""
    x, z = int(env['x'][0]), int(env['z'][0])
    r = 0.0
    d_old = tree_dist(env, trees)

    # moves
    if act < 4:
        dx, dz = MOVE_D[act]
        nx, nz = x + dx, z + dz
        inside = abs(nx) <= RADIUS and abs(nz) <= RADIUS
        on_tree = any(env['alive'][0, i].item() and trees[i] == (nx, nz) for i in range(len(trees)))
        on_obst = (nx, nz) in obstacles
        ok = inside and not on_tree and not on_obst
        if ok:
            env['x'][0] = nx; env['z'][0] = nz
            r = -0.02
        else:
            r = -0.1
    elif act == 4:
        hit = False
        for i, (ox, oz) in enumerate(trees):
            if env['alive'][0, i].item() and max(abs(ox - x), abs(oz - z)) <= 1:
                env['alive'][0, i] = False
                env['logs'][0] += 1
                hit = True
                break  # consume one log per mine (like training)
        r = 2.0 if hit else -0.15
    else:  # CRAFT
        l, p, s, t = int(env['logs'][0]), int(env['planks'][0]), int(env['sticks'][0]), int(env['table'][0])
        if t == 1 and p >= 3 and s >= 2:
            env['planks'][0] = p - 3; env['sticks'][0] = s - 2; env['pick'][0] = True
            r = 150.0
        elif t == 0 and p >= 4:
            env['planks'][0] = p - 4; env['table'][0] = 1
            r = 20.0
        elif p >= 2:
            env['planks'][0] = p - 2; env['sticks'][0] = s + 4
            r = 10.0
        elif l >= 1:
            env['logs'][0] = l - 1; env['planks'][0] = p + 4
            r = 8.0
        else:
            r = -0.1

    r += 1.5 * (d_old - tree_dist(env, trees))
    env['steps'][0] += 1
    done = bool(env['pick'][0]) or int(env['steps'][0]) >= MAX_STEPS
    return r, done


def run_trial(rng, n_trees=8, n_obst=0, min_tree_dist=2):
    # --- random world (seed/ml) ---
    if n_trees is None:
        n_trees = rng.randint(6, 17)
    if n_obst is None:
        n_obst = rng.randint(0, 6)
    placed = set()
    trees = []
    while len(trees) < n_trees:
        ox = int(rng.randint(-7, 8)); oz = int(rng.randint(-7, 8))
        if (ox, oz) in placed or (ox, oz) == (0, 0):
            continue
        if max(abs(ox), abs(oz)) < min_tree_dist:
            continue
        placed.add((ox, oz)); trees.append((ox, oz))
    # random spawn (not on a tree)
    while True:
        sx = int(rng.randint(-7, 8)); sz = int(rng.randint(-7, 8))
        if (sx, sz) not in placed:
            break
    obstacles = []
    while len(obstacles) < n_obst:
        ox = int(rng.randint(-7, 8)); oz = int(rng.randint(-7, 8))
        if (ox, oz) not in placed and (ox, oz) != (sx, sz):
            obstacles.append((ox, oz))
            placed.add((ox, oz))
    env = new_env(sx, sz, trees, obstacles)
    # --- greedy masked policy roll-out ---
    for t in range(MAX_STEPS):
        valid = masked_valid(env, trees, obstacles)
        szz = state_idx(env, trees)[0].item()
        q = Q[szz]
        best, bestv = -1, float('-inf')
        for a in range(N_ACTIONS):
            if valid[a] and q[a].item() > bestv:
                bestv = q[a].item(); best = a
        if best < 0:
            best = random.choice([a for a in range(N_ACTIONS) if valid[a]])
        _, done = step(env, best, trees, obstacles)
        if done:
            ok = bool(env['pick'][0])
            return ok, t + 1
    return bool(env['pick'][0]), MAX_STEPS


def masked_valid(env, trees, obstacles):
    x, z = int(env['x'][0]), int(env['z'][0])
    m = [False] * N_ACTIONS
    for a, (dx, dz) in enumerate(MOVE_D):
        nx, nz = x + dx, z + dz
        inside = abs(nx) <= RADIUS and abs(nz) <= RADIUS
        on_tree = any(env['alive'][0, i].item() and trees[i] == (nx, nz) for i in range(len(trees)))
        m[a] = inside and not on_tree and (nx, nz) not in obstacles
    for i in range(len(trees)):
        if env['alive'][0, i].item() and max(abs(trees[i][0] - x), abs(trees[i][1] - z)) <= 1:
            m[4] = True; break
    l, p, s, t = int(env['logs'][0]), int(env['planks'][0]), int(env['sticks'][0]), int(env['table'][0])
    m[5] = (t == 1 and p >= 3 and s >= 2) or (t == 0 and p >= 4) or (p >= 2) or (l >= 1)
    if not any(m):
        m = [True] * N_ACTIONS
    return m


def evaluate(config, n_trials=500, seed=1234):
    rng = random.Random(seed)
    ok_list, steps_list = [], []
    for _ in range(n_trials):
        seed_i = rng.randint(0, 10 ** 9)
        trial_rng = random.Random(seed_i)
        ok, steps = run_trial(trial_rng, n_trees=config['trees'], n_obst=config['obst'],
                              min_tree_dist=config['min_dist'])
        ok_list.append(ok)
        steps_list.append(steps)
    rate = sum(ok_list) / len(ok_list)
    succ_steps = [s for s, ok in zip(steps_list, ok_list) if ok]
    return {
        'config': config,
        'trials': n_trials,
        'success_rate': round(rate, 4),
        'avg_steps_success': round(statistics.mean(succ_steps), 1) if succ_steps else None,
        'min_steps': min(succ_steps) if succ_steps else None,
        'max_steps': max(succ_steps) if succ_steps else None,
    }


if __name__ == '__main__':
    configs = [
        {'trees': 8, 'obst': 0, 'min_dist': 2, 'label': '8 cây ngẫu nhiên, spawn ngẫu nhiên'},
        {'trees': 6, 'obst': 0, 'min_dist': 2, 'label': '6 cây (khan hiếm hơn)'},
        {'trees': 8, 'obst': 5, 'min_dist': 2, 'label': '8 cây + 5 vật cản'},
        {'trees': 16, 'obst': 0, 'min_dist': 2, 'label': '16 cây (rậm)'},
        {'trees': None, 'obst': None, 'min_dist': 0, 'label': 'FULL: 6-16 cây + 0-5 vật cản (như plugin)'},
    ]
    t0 = time.time()
    for cfg in configs:
        res = evaluate(cfg, n_trials=500, seed=1234)
        print(f"[{cfg['label']}]")
        print(f"    success_rate={res['success_rate']*100:.1f}%  avg_steps={res['avg_steps_success']} "
              f"min={res['min_steps']} max={res['max_steps']}")
    print(f"elapsed {time.time()-t0:.1f}s")