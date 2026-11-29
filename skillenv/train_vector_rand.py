#!/usr/bin/env python3
"""
Vectorized Q-learning with DOMAIN RANDOMIZATION.
Per episode, every agent gets a fresh random world:
  - 6..16 trees at random positions
  - random spawn
  - 0..5 random obstacles (impassable cells)
  - non-repeating world id (permutation pool)
State stays the same layout as before (logs, planks, sticks, table, dx, dz)
so the Q-table is still compatible with the Java plugin.
"""
import torch, time, json, sys

RADIUS = 10
L_MAX, P_MAX, S_MAX = 3, 6, 4
N_ACTIONS = 6
MOVE_D = [(0, 1), (0, -1), (1, 0), (-1, 0)]

NT_MAX = 16          # max number of tree slots
NO_MAX = 5           # max obstacles
W = 8192             # world pool size (fresh non-repeating world per episode)
N_DIST = 3           # distance tiers: 0=adjacent, 1=near(<=4), 2=far/none
N_STATES = (L_MAX + 1) * (P_MAX + 1) * (S_MAX + 1) * 2 * N_DIST * 3 * 3

MAX_STEPS = 250
ALPHA = 0.15
GAMMA = 0.95
EPS_FLOOR = 0.03
EPS_PER_EP_NEG_LOG = 0.005

_seed0 = 0


def _rng():
    global _seed0
    _seed0 += 1
    return torch.Generator(device='cpu').manual_seed(_seed0)


# ---- pre-generate a pool of random worlds ----
def make_worlds():
    rng = torch.Generator(device='cpu').manual_seed(2026)
    tree_pos = torch.zeros((W, NT_MAX, 2), dtype=torch.int32)
    tree_on = torch.zeros((W, NT_MAX), dtype=torch.bool)
    obst_pos = torch.zeros((W, NO_MAX, 2), dtype=torch.int32)
    obst_on = torch.zeros((W, NO_MAX), dtype=torch.bool)
    spawn = torch.zeros((W, 2), dtype=torch.int32)
    for w in range(W):
        n_trees = int(torch.randint(6, 17, (1,), generator=rng).item())
        cells = set()
        tries = 0
        while len(cells) < n_trees + 1 and tries < 400:  # +1 for spawn
            cx = int(torch.randint(-7, 8, (1,), generator=rng).item())
            cz = int(torch.randint(-7, 8, (1,), generator=rng).item())
            if (cx, cz) == (0, 0):
                continue
            cells.add((cx, cz))
            tries += 1
        cells = list(cells)
        # first cell is spawn; rest are trees
        sx, sz = cells[0]
        spawn[w, 0], spawn[w, 1] = sx, sz
        for i, (tx, tz) in enumerate(cells[1:1 + n_trees]):
            tree_on[w, i] = True
            tree_pos[w, i, 0], tree_pos[w, i, 1] = tx, tz
        used = set(cells[:1 + n_trees])
        n_ob = int(torch.randint(0, NO_MAX + 1, (1,), generator=rng).item())
        for i in range(n_ob):
            o = (int(torch.randint(-7, 8, (1,), generator=rng).item()),
                 int(torch.randint(-7, 8, (1,), generator=rng).item()))
            if o in used or o == (0, 0):
                continue
            used.add(o)
            obst_on[w, i] = True
            obst_pos[w, i, 0], obst_pos[w, i, 1] = o[0], o[1]
    return dict(tree_pos=tree_pos, tree_on=tree_on, obst_pos=obst_pos, obst_on=obst_on, spawn=spawn)


WORLDS = make_worlds()
_world_ctr = 0


def next_world_ids(N, dev):
    """Non-repeating world ids: cycle through the pool via a global permutation."""
    global _world_ctr
    n = _world_ctr
    _world_ctr += N
    start = n % W
    return torch.arange(start, start + N, device=dev) % W


def apply_world(env, ids):
    dev = env['x'].device
    env['world_id'] = ids
    env['tree_pos'] = WORLDS['tree_pos'][ids].to(dev)
    env['tree_on'] = WORLDS['tree_on'][ids].to(dev)
    env['alive'] = env['tree_on'].clone()
    env['obst_pos'] = WORLDS['obst_pos'][ids].to(dev)
    env['obst_on'] = WORLDS['obst_on'][ids].to(dev)
    env['x'] = WORLDS['spawn'][ids, 0].to(dev).int()
    env['z'] = WORLDS['spawn'][ids, 1].to(dev).int()


def reset_env(N, device):
    dev = torch.device(device)
    def t(dt):
        return torch.zeros(N, dtype=dt, device=dev)
    env = {
        'x': t(torch.int32), 'z': t(torch.int32),
        'logs': t(torch.int32), 'planks': t(torch.int32), 'sticks': t(torch.int32),
        'table': t(torch.int32), 'steps': t(torch.int32), 'pick': t(torch.bool),
        'tree_pos': torch.zeros(N, NT_MAX, 2, dtype=torch.int32, device=dev),
        'tree_on': torch.zeros(N, NT_MAX, dtype=torch.bool, device=dev),
        'alive': torch.zeros(N, NT_MAX, dtype=torch.bool, device=dev),
        'obst_pos': torch.zeros(N, NO_MAX, 2, dtype=torch.int32, device=dev),
        'obst_on': torch.zeros(N, NO_MAX, dtype=torch.bool, device=dev),
        'world_id': torch.zeros(N, dtype=torch.long, device=dev),
    }
    apply_world(env, next_world_ids(N, dev))
    return env


def state_idx(env):
    x, z = env['x'], env['z']
    dev = x.device
    logs = torch.minimum(env['logs'], torch.tensor(L_MAX, device=dev))
    planks = torch.minimum(env['planks'], torch.tensor(P_MAX, device=dev))
    sticks = torch.minimum(env['sticks'], torch.tensor(S_MAX, device=dev))
    tx = torch.zeros_like(x)
    tz = torch.zeros_like(z)
    dist = torch.full_like(x, 10 ** 9)
    for i in range(NT_MAX):
        active = env['tree_on'][:, i] & env['alive'][:, i]
        ox = env['tree_pos'][:, i, 0]
        oz = env['tree_pos'][:, i, 1]
        d = torch.maximum(torch.abs(ox - x), torch.abs(oz - z))
        better = active & (d < dist)
        dist = torch.where(better, d, dist)
        tx = torch.where(better, ox, tx)
        tz = torch.where(better, oz, tz)
    exists = dist < 10 ** 9
    dx = torch.where(exists, torch.sign(tx - x), torch.zeros_like(x))
    dz = torch.where(exists, torch.sign(tz - z), torch.zeros_like(z))
    d = tree_dist(env)
    idx = ((((((logs * (P_MAX + 1) + planks) * (S_MAX + 1) + sticks) * 2 + env['table']) * N_DIST + d) * 3 + (dx + 1)) * 3 + (dz + 1))
    return idx.long()


def tree_dist(env):
    x, z = env['x'], env['z']
    best = torch.full_like(x, 10 ** 9)
    for i in range(NT_MAX):
        active = env['tree_on'][:, i] & env['alive'][:, i]
        d = torch.maximum(torch.abs(env['tree_pos'][:, i, 0] - x),
                          torch.abs(env['tree_pos'][:, i, 1] - z))
        best = torch.where(active & (d < best), d, best)
    return torch.where(best <= 1, torch.tensor(0, device=x.device),
                       torch.where(best <= 4, torch.tensor(1, device=x.device),
                                   torch.tensor(2, device=x.device)))


def valid_mask(env):
    N = env['x'].shape[0]
    dev = env['x'].device
    x, z = env['x'], env['z']
    m = torch.zeros((N, N_ACTIONS), dtype=torch.bool, device=dev)
    for a in range(4):
        nx = x + MOVE_D[a][0]
        nz = z + MOVE_D[a][1]
        inside = (nx.abs() <= RADIUS) & (nz.abs() <= RADIUS)
        blocked = torch.zeros(N, dtype=torch.bool, device=dev)
        for i in range(NT_MAX):
            active = env['tree_on'][:, i] & env['alive'][:, i]
            blocked |= active & (nx == env['tree_pos'][:, i, 0]) & (nz == env['tree_pos'][:, i, 1])
        for i in range(NO_MAX):
            blocked |= env['obst_on'][:, i] & (nx == env['obst_pos'][:, i, 0]) & (nz == env['obst_pos'][:, i, 1])
        m[:, a] = inside & ~blocked
    adj = torch.zeros((N, NT_MAX), dtype=torch.bool, device=dev)
    for i in range(NT_MAX):
        active = env['tree_on'][:, i] & env['alive'][:, i]
        adj[:, i] = active & (torch.abs(x - env['tree_pos'][:, i, 0]) <= 1) & (torch.abs(z - env['tree_pos'][:, i, 1]) <= 1)
    m[:, 4] = adj.any(dim=1)
    l, p, s, t = env['logs'], env['planks'], env['sticks'], env['table']
    m[:, 5] = ((t == 1) & (p >= 3) & (s >= 2)) | ((t == 0) & (p >= 4)) | (p >= 2) | (l >= 1)
    m[~m.any(dim=1)] = True
    return m


def step(env, act, rng):
    N = env['x'].shape[0]
    dev = env['x'].device
    x, z = env['x'], env['z']
    r = torch.zeros(N, dtype=torch.float32, device=dev)
    d_old = tree_dist(env)

    for a in range(4):
        m = act == a
        if not m.any():
            continue
        nx = torch.where(m, x + MOVE_D[a][0], x)
        nz = torch.where(m, z + MOVE_D[a][1], z)
        inside = (nx.abs() <= RADIUS) & (nz.abs() <= RADIUS)
        blocked = torch.zeros(N, dtype=torch.bool, device=dev)
        for i in range(NT_MAX):
            active = env['tree_on'][:, i] & env['alive'][:, i]
            blocked |= active & (nx == env['tree_pos'][:, i, 0]) & (nz == env['tree_pos'][:, i, 1])
        for i in range(NO_MAX):
            blocked |= env['obst_on'][:, i] & (nx == env['obst_pos'][:, i, 0]) & (nz == env['obst_pos'][:, i, 1])
        ok = inside & ~blocked
        env['x'] = torch.where(m & ok, nx, env['x'])
        env['z'] = torch.where(m & ok, nz, env['z'])
        r += torch.where(m & ok, torch.tensor(-0.02, device=dev), torch.zeros_like(r))
        r += torch.where(m & ~ok, torch.tensor(-0.1, device=dev), torch.zeros_like(r))

    m = act == 4
    if m.any():
        adj = torch.zeros((N, NT_MAX), dtype=torch.bool, device=dev)
        for i in range(NT_MAX):
            active = env['tree_on'][:, i] & env['alive'][:, i]
            adj[:, i] = active & (torch.abs(x - env['tree_pos'][:, i, 0]) <= 1) & (torch.abs(z - env['tree_pos'][:, i, 1]) <= 1)
        adj &= m[:, None]
        hit = adj.any(dim=1)
        first = adj.long().argmax(dim=1)
        for i in range(NT_MAX):
            c = hit & (first == i)
            env['alive'][c, i] = False
        env['logs'] += hit.int()
        r += torch.where(hit, torch.tensor(2.0, device=dev), torch.zeros_like(r))
        r += torch.where(m & ~hit, torch.tensor(-0.15, device=dev), torch.zeros_like(r))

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
        lc = lc - pl.int()
        tb = torch.where(tb2, torch.ones_like(tb), tb)
        rw = (pk.int() * 150.0 + tb2.int() * 20.0 + st.int() * 10.0 + pl.int() * 8.0
              + (~(pk | tb2 | st | pl)).int() * -0.1)
        env['logs'][m], env['planks'][m], env['sticks'][m], env['table'][m] = lc, pc, sc, tb
        env['pick'][m] |= pk
        r[m] += rw

    r += 1.5 * (d_old - tree_dist(env))
    env['steps'] += 1
    done = env['pick'] | (env['steps'] >= MAX_STEPS)
    return r, done


def choose(Q, env, eps, gen):
    N = env['x'].shape[0]
    dev = Q.device
    idx = state_idx(env)
    vm = valid_mask(env)
    greedy = torch.rand(N, device=dev, generator=gen) >= eps
    q = Q[idx].clone()
    q[~vm] = -1e18
    best = q.argmax(dim=1)
    rnd = torch.rand(N, N_ACTIONS, device=dev, generator=gen)
    rnd[~vm] = -1.0
    return torch.where(greedy, best, rnd.argmax(dim=1))


def q_update(Q, env, s, a, r, s2, done):
    vm = valid_mask(env)
    qn = Q[s2].clone()
    qn[~vm] = -1e18
    mx = qn.max(dim=1).values
    mx = torch.where(done, torch.zeros_like(mx), mx)
    Q[s, a] += ALPHA * (r + GAMMA * mx - Q[s, a])


def train(N=8000, total_updates=120_000_000, log_every=20_000_000, seed=1, device='cuda'):
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    env = reset_env(N, dev)
    # finish reset only the done agents later: we keep x/z per env; easiest is to
    # re-apply worlds per-row. We'll handle it in the loop instead.
    Q = torch.zeros((N_STATES, N_ACTIONS), dtype=torch.float32, device=dev)
    total_ep, pick_ep, updates = 0, 0, 0
    t0 = time.time()
    hist = []

    while updates < total_updates:
        idx = state_idx(env)
        eps = max(EPS_FLOOR, float(torch.exp(torch.tensor(-EPS_PER_EP_NEG_LOG * total_ep))))
        act = choose(Q, env, eps, gen)
        r, done = step(env, act, gen)
        idx2 = state_idx(env)
        q_update(Q, env, idx, act, r, idx2, done)
        updates += N

        n_done = int(done.sum().item())
        total_ep += n_done
        pick_ep += int(env['pick'][done].sum().item())
        # re-randomize the done agents' worlds (apply per-row)
        if n_done:
            ids = done.nonzero(as_tuple=False).flatten()
            new_ids = next_world_ids(ids.numel(), dev)
            sub = {k: v[ids] for k, v in env.items()}
            apply_world(sub, new_ids)
            for k in ('tree_pos', 'tree_on', 'alive', 'obst_pos', 'obst_on', 'world_id', 'x', 'z'):
                env[k][ids] = sub[k]
            for k in ('logs', 'planks', 'sticks', 'table', 'steps', 'pick'):
                env[k][ids] = 0
        if updates % log_every < N:
            rate = pick_ep / max(total_ep, 1)
            hist.append(dict(updates=updates, episodes=total_ep, pick_rate=rate, elapsed=round(time.time() - t0, 1)))
            print(f"upd={updates:>12,} ep={total_ep:>9,} eps={eps:.3f} pickRate={rate:.3f} {time.time()-t0:6.1f}s", flush=True)

    return Q, hist


if __name__ == '__main__':
    device = sys.argv[1] if len(sys.argv) > 1 else ('cuda' if torch.cuda.is_available() else 'cpu')
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    total = int(sys.argv[3]) if len(sys.argv) > 3 else 120_000_000
    print("device:", device, "N_envs:", N)
    Q, hist = train(N=N, total_updates=total, device=device)
    torch.save(Q, '/workspace/skillenv/qtable_rand.pt')
    with open('/workspace/skillenv/history_rand.json', 'w') as f:
        json.dump(hist, f, indent=2)
    print("\nFINAL pick rate:", hist[-1]['pick_rate'], "episodes:", hist[-1]['episodes'])