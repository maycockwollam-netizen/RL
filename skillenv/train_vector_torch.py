#!/usr/bin/env python3
"""
Same vectorized curriculum env as train_vector.py but in PyTorch, so it can run
tens/hundreds of thousands of parallel environments on a CUDA GPU (Kaggle T4 x2).
"""
import torch, time, json, sys

TREE_OFFSETS = [(3, 0), (0, 3), (-3, 0), (0, -3), (2, 2), (-2, 2), (2, -2), (-2, -2)]
RADIUS = 10
NT = len(TREE_OFFSETS)

L_MAX, P_MAX, S_MAX = 3, 6, 4
N_STATES = (L_MAX + 1) * (P_MAX + 1) * (S_MAX + 1) * 2 * 3 * 3
N_ACTIONS = 6
MOVE_D = [(0, 1), (0, -1), (1, 0), (-1, 0)]

MAX_STEPS = 200
ALPHA = 0.15
GAMMA = 0.95
EPS_FLOOR = 0.03
EPS_PER_EP_NEG_LOG = 0.005


def reset_env(N, device):
    def t(dtype):
        return torch.zeros(N, dtype=dtype, device=device)
    return {
        'x': t(torch.int32), 'z': t(torch.int32),
        'logs': t(torch.int32), 'planks': t(torch.int32), 'sticks': t(torch.int32),
        'table': t(torch.int32), 'steps': t(torch.int32),
        'alive': torch.ones((N, NT), dtype=torch.bool, device=device),
        'pick': t(torch.bool),
    }


def state_idx(env):
    x, z = env['x'], env['z']
    logs = torch.minimum(env['logs'], torch.tensor(L_MAX, device=x.device))
    planks = torch.minimum(env['planks'], torch.tensor(P_MAX, device=x.device))
    sticks = torch.minimum(env['sticks'], torch.tensor(S_MAX, device=x.device))
    tx = torch.zeros_like(x)
    tz = torch.zeros_like(z)
    dist = torch.full_like(x, 10 ** 9)
    for i, (ox, oz) in enumerate(TREE_OFFSETS):
        has = env['alive'][:, i]
        d = torch.maximum(torch.abs(torch.tensor(ox, device=x.device) - x),
                          torch.abs(torch.tensor(oz, device=x.device) - z))
        better = has & (d < dist)
        dist = torch.where(better, d, dist)
        tx = torch.where(better, torch.tensor(ox, device=x.device), tx)
        tz = torch.where(better, torch.tensor(oz, device=x.device), tz)
    exists = dist < 10 ** 9
    dx = torch.where(exists, torch.sign(tx - x), torch.zeros_like(x))
    dz = torch.where(exists, torch.sign(tz - z), torch.zeros_like(z))
    idx = (((((logs * (P_MAX + 1) + planks) * (S_MAX + 1) + sticks) * 2 + env['table']) * 3 + (dx + 1)) * 3 + (dz + 1))
    return idx.long()


def tree_dist(env):
    x, z = env['x'], env['z']
    best = torch.full_like(x, 10 ** 9)
    for i, (ox, oz) in enumerate(TREE_OFFSETS):
        has = env['alive'][:, i]
        d = torch.maximum(torch.abs(torch.tensor(ox, device=x.device) - x),
                          torch.abs(torch.tensor(oz, device=x.device) - z))
        best = torch.where(has & (d < best), d, best)
    return torch.where(best <= 1, torch.tensor(0, device=x.device),
                       torch.where(best <= 4, torch.tensor(1, device=x.device),
                                   torch.tensor(2, device=x.device)))


def step(env, act, gen):
    N = env['x'].shape[0]
    dev = env['x'].device
    x, z = env['x'], env['z']
    r = torch.zeros(N, dtype=torch.float32, device=dev)
    d_old = tree_dist(env)

    # ---- moves ----
    for a in range(4):
        m = act == a
        if not m.any():
            continue
        nx = torch.where(m, x + MOVE_D[a][0], x)
        nz = torch.where(m, z + MOVE_D[a][1], z)
        inside = (nx.abs() <= RADIUS) & (nz.abs() <= RADIUS)
        blocked = torch.zeros(N, dtype=torch.bool, device=dev)
        for i, (ox, oz) in enumerate(TREE_OFFSETS):
            blocked |= env['alive'][:, i] & (nx == ox) & (nz == oz)
        ok = inside & ~blocked
        env['x'] = torch.where(m & ok, nx, env['x'])
        env['z'] = torch.where(m & ok, nz, env['z'])
        r += torch.where(m & ok, torch.tensor(-0.02, device=dev), torch.tensor(0.0, device=dev))
        r += torch.where(m & ~ok, torch.tensor(-0.1, device=dev), torch.tensor(0.0, device=dev))

    # ---- mine ----
    m = act == 4
    if m.any():
        adj = torch.zeros((N, NT), dtype=torch.bool, device=dev)
        for i, (ox, oz) in enumerate(TREE_OFFSETS):
            adj[:, i] = env['alive'][:, i] & (torch.abs(x - ox) <= 1) & (torch.abs(z - oz) <= 1)
        adj &= m[:, None]
        hit = adj.any(dim=1)
        first = adj.long().argmax(dim=1)  # first adjacent tree index
        for i in range(NT):
            consume = hit & (first == i)
            env['alive'][consume, i] = False
        env['logs'] += hit.int()
        r += torch.where(hit, torch.tensor(2.0, device=dev), torch.tensor(0.0, device=dev))
        r += torch.where(m & ~hit, torch.tensor(-0.15, device=dev), torch.tensor(0.0, device=dev))

    # ---- craft ----
    m = act == 5
    if m.any():
        lc = env['logs'][m].clone()
        pc = env['planks'][m].clone()
        sc = env['sticks'][m].clone()
        tb = env['table'][m].clone()
        pk = (tb == 1) & (pc >= 3) & (sc >= 2)
        tb2 = ~pk & (tb == 0) & (pc >= 4)
        st = ~pk & ~tb2 & (pc >= 2)
        pl = ~pk & ~tb2 & ~st & (lc >= 1)
        pc = pc - pk.int() * 3 - st.int() * 2 + pl.int() * 4 - tb2.int() * 4
        sc = sc - pk.int() * 2 + st.int() * 4
        lc = lc - pl.int() * 1
        tb = torch.where(tb2, torch.tensor(1, device=dev), tb)
        rw = (pk.int() * 150.0 + tb2.int() * 20.0 + st.int() * 10.0 + pl.int() * 8.0
              + (~(pk | tb2 | st | pl)).int() * -0.1)
        env['logs'][m] = lc
        env['planks'][m] = pc
        env['sticks'][m] = sc
        env['table'][m] = tb
        env['pick'][m] |= pk
        r[m] += rw

    # ---- shaping ----
    r += 1.5 * (d_old - tree_dist(env))

    env['steps'] += 1
    done = env['pick'] | (env['steps'] >= MAX_STEPS)
    return r, done


def finish_episodes(env, done):
    if not done.any():
        return
    env['x'][done] = 0
    env['z'][done] = 0
    env['logs'][done] = 0
    env['planks'][done] = 0
    env['sticks'][done] = 0
    env['table'][done] = 0
    env['steps'][done] = 0
    env['pick'][done] = False
    env['alive'][done] = True


def valid_mask(env):
    """Which actions are physically legal in the current state (no self-loops)."""
    N = env['x'].shape[0]
    dev = env['x'].device
    x, z = env['x'], env['z']
    m = torch.zeros((N, N_ACTIONS), dtype=torch.bool, device=dev)
    for a in range(4):
        nx = x + MOVE_D[a][0]
        nz = z + MOVE_D[a][1]
        inside = (nx.abs() <= RADIUS) & (nz.abs() <= RADIUS)
        blocked = torch.zeros(N, dtype=torch.bool, device=dev)
        for i, (ox, oz) in enumerate(TREE_OFFSETS):
            blocked |= env['alive'][:, i] & (nx == ox) & (nz == oz)
        m[:, a] = inside & ~blocked
    adj = torch.zeros((N, NT), dtype=torch.bool, device=dev)
    for i, (ox, oz) in enumerate(TREE_OFFSETS):
        adj[:, i] = env['alive'][:, i] & (torch.abs(x - ox) <= 1) & (torch.abs(z - oz) <= 1)
    m[:, 4] = adj.any(dim=1)
    l, p, s, t = env['logs'], env['planks'], env['sticks'], env['table']
    m[:, 5] = ((t == 1) & (p >= 3) & (s >= 2)) | ((t == 0) & (p >= 4)) | (p >= 2) | (l >= 1)
    m[~m.any(dim=1)] = True  # safety fallback
    return m


def choose(Q, env, epsilon, gen):
    N = env['x'].shape[0]
    dev = Q.device
    idx = state_idx(env)
    vm = valid_mask(env)
    greedy = torch.rand(N, device=dev, generator=gen) >= epsilon
    q = Q[idx].clone()
    q[~vm] = -1e18
    best = q.argmax(dim=1)
    rnd = torch.rand(N, N_ACTIONS, device=dev, generator=gen)
    rnd[~vm] = -1.0
    act = torch.where(greedy, best, rnd.argmax(dim=1))
    return act


def q_update(Q, env, s, a, r, s2, done):
    vm = valid_mask(env)
    qn = Q[s2].clone()
    qn[~vm] = -1e18
    max_next = qn.max(dim=1).values
    max_next = torch.where(done, torch.tensor(0.0, device=Q.device), max_next)
    target = r + GAMMA * max_next
    Q[s, a] += ALPHA * (target - Q[s, a])


def train(N=100_000, total_updates=60_000_000, log_every=10_000_000, seed=1, device='cuda'):
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    env = reset_env(N, dev)
    Q = torch.zeros((N_STATES, N_ACTIONS), dtype=torch.float32, device=dev)
    total_episodes = 0
    pick_episodes = 0
    updates = 0
    t0 = time.time()
    hist = []

    while updates < total_updates:
        idx = state_idx(env)
        eps = max(EPS_FLOOR, float(torch.exp(torch.tensor(-EPS_PER_EP_NEG_LOG * total_episodes))))
        act = choose(Q, env, eps, gen)
        r, done = step(env, act, gen)
        idx2 = state_idx(env)
        q_update(Q, env, idx, act, r, idx2, done)
        updates += N

        n_done = int(done.sum().item())
        total_episodes += n_done
        pick_episodes += int(env['pick'][done].sum().item())
        finish_episodes(env, done)
        torch.cuda.synchronize() if dev.type == 'cuda' else None

        if updates % log_every < N:
            hist.append({
                'updates': updates, 'episodes': total_episodes, 'epsilon': eps,
                'pick_rate': pick_episodes / max(total_episodes, 1),
                'elapsed': round(time.time() - t0, 1),
            })
            print(f"upd={updates:>12,} ep={total_episodes:>9,} eps={eps:.3f} "
                  f"pickRate={pick_episodes/max(total_episodes,1):.3f} {time.time()-t0:6.1f}s", flush=True)

    return Q, hist


if __name__ == '__main__':
    device = sys.argv[1] if len(sys.argv) > 1 else ('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
    total = int(sys.argv[3]) if len(sys.argv) > 3 else 60_000_000
    print("device:", device, "N_envs:", N)
    Q, hist = train(N=N, total_updates=total, device=device)
    torch.save(Q, '/workspace/skillenv/qtable_torch.pt')
    with open('/workspace/skillenv/history_torch.json', 'w') as f:
        json.dump(hist, f, indent=2)
    print("\nFINAL pick rate:", hist[-1]['pick_rate'], "episodes:", hist[-1]['episodes'])