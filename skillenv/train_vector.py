#!/usr/bin/env python3
"""
Vectorized Q-learning over a Minecraft-like curriculum (collect wood -> craft bench -> wooden pickaxe)
as a pure-numpy SIMPLE env (no rendering), mirroring the RLSteve Arena semantics.

Many parallel agents share ONE Q-table; every agent dumps experience into the same learner.
"""
import numpy as np
import time, json, sys

TREE_OFFSETS = [(3, 0), (0, 3), (-3, 0), (0, -3), (2, 2), (-2, 2), (2, -2), (-2, -2)]
RADIUS = 10
NT = len(TREE_OFFSETS)

L_MAX, P_MAX, S_MAX = 3, 6, 4
N_STATES = (L_MAX + 1) * (P_MAX + 1) * (S_MAX + 1) * 2 * 3 * 3
N_ACTIONS = 6
MOVE_D = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]], dtype=np.int32)  # N, S, E, W

MAX_STEPS = 200
ALPHA = 0.15
GAMMA = 0.95
EPS_FLOOR = 0.03
EPS_PER_EP_NEG_LOG = 0.005          # epsilon = max(floor, exp(-k * episodes))


def reset_env(N):
    return {
        'x': np.zeros(N, dtype=np.int32),
        'z': np.zeros(N, dtype=np.int32),
        'logs': np.zeros(N, dtype=np.int32),
        'planks': np.zeros(N, dtype=np.int32),
        'sticks': np.zeros(N, dtype=np.int32),
        'table': np.zeros(N, dtype=np.int32),
        'alive': np.ones((N, NT), dtype=bool),
        'steps': np.zeros(N, dtype=np.int32),
        'pick': np.zeros(N, dtype=bool),
    }


def state_idx(env):
    x, z = env['x'], env['z']
    logs = np.minimum(env['logs'], L_MAX)
    planks = np.minimum(env['planks'], P_MAX)
    sticks = np.minimum(env['sticks'], S_MAX)
    tx = np.zeros(x.shape, dtype=np.int32)
    tz = np.zeros(z.shape, dtype=np.int32)
    dist = np.full(x.shape, 10 ** 9, dtype=np.int32)
    for i, (ox, oz) in enumerate(TREE_OFFSETS):
        has = env['alive'][:, i]
        d = np.maximum(np.abs(ox - x), np.abs(oz - z))
        better = has & (d < dist)
        dist = np.where(better, d, dist)
        tx = np.where(better, ox, tx)
        tz = np.where(better, oz, tz)
    exists = dist < 10 ** 9
    dx = np.where(exists, np.sign(tx - x), 0)
    dz = np.where(exists, np.sign(tz - z), 0)
    idx = (((((logs * (P_MAX + 1) + planks) * (S_MAX + 1) + sticks) * 2 + env['table']) * 3 + (dx + 1)) * 3 + (dz + 1))
    return idx.astype(np.int64)


def tree_dist(env):
    x, z = env['x'], env['z']
    best = np.full(x.shape, 10 ** 9, dtype=np.int32)
    for i, (ox, oz) in enumerate(TREE_OFFSETS):
        has = env['alive'][:, i]
        d = np.maximum(np.abs(ox - x), np.abs(oz - z))
        best = np.where(has & (d < best), d, best)
    return np.where(best <= 1, 0, np.where(best <= 4, 1, 2))


def step(env, act, rng):
    """One vectorized env step for all agents. Returns reward, done."""
    N = env['x'].shape[0]
    x, z = env['x'], env['z']
    r = np.zeros(N)
    d_old = tree_dist(env)

    # ---- moves N/S/E/W ----
    for a in range(4):
        m = act == a
        if not m.any():
            continue
        nx = x[m] + MOVE_D[a, 0]
        nz = z[m] + MOVE_D[a, 1]
        inside = (np.abs(nx) <= RADIUS) & (np.abs(nz) <= RADIUS)
        blocked = np.zeros(nx.shape, dtype=bool)
        for i, (ox, oz) in enumerate(TREE_OFFSETS):
            blocked |= env['alive'][m, i] & (nx == ox) & (nz == oz)
        ok = inside & ~blocked
        env['x'][m] = np.where(ok, nx, x[m])
        env['z'][m] = np.where(ok, nz, z[m])
        r[m] += np.where(ok, -0.02, -0.1)

    # ---- mine ----
    m = act == 4
    if m.any():
        adj = np.zeros((N, NT), dtype=bool)
        for i, (ox, oz) in enumerate(TREE_OFFSETS):
            adj[:, i] = env['alive'][:, i] & (np.abs(ox - x) <= 1) & (np.abs(oz - z) <= 1)
        adj &= m[:, None]
        hit = adj.any(axis=1)
        first = adj.argmax(axis=1)  # consume the first adjacent tree
        for i in range(NT):
            consume = hit & (first == i)
            env['alive'][consume, i] = False
        env['logs'] += hit.astype(np.int32)
        r += np.where(hit, 2.0, 0.0)
        r[m] += np.where(hit[m], 0.0, -0.15)

    # ---- craft ----
    m = act == 5
    if m.any():
        lc = env['logs'][m].copy()
        pc = env['planks'][m].copy()
        sc = env['sticks'][m].copy()
        tb = env['table'][m].copy()
        pk = (tb == 1) & (pc >= 3) & (sc >= 2)
        tb2 = ~pk & (tb == 0) & (pc >= 4)
        st = ~pk & ~tb2 & (pc >= 2)
        pl = ~pk & ~tb2 & ~st & (lc >= 1)

        pc = pc - np.where(pk, 3, 0) - np.where(st, 2, 0) + np.where(pl, 4, 0) - np.where(tb2, 4, 0)
        sc = sc - np.where(pk, 2, 0) + np.where(st, 4, 0)
        lc = lc - np.where(pl, 1, 0)
        tb = np.where(tb2, 1, tb)
        rw = (np.where(pk, 150.0, 0) + np.where(tb2, 20.0, 0) + np.where(st, 10.0, 0)
              + np.where(pl, 8.0, 0) + np.where(~(pk | tb2 | st | pl), -0.1, 0))
        env['logs'][m] = lc
        env['planks'][m] = pc
        env['sticks'][m] = sc
        env['table'][m] = tb
        env['pick'][m] |= pk
        r[m] += rw

    # ---- shaping: reward closing distance to trees ----
    r += 1.5 * (d_old - tree_dist(env))

    env['steps'] += 1
    done = env['pick'] | (env['steps'] >= MAX_STEPS)
    return r, done


def finish_episodes(env, done):
    if not done.any():
        return
    for k in ('x', 'z', 'logs', 'planks', 'sticks', 'table', 'steps', 'pick'):
        env[k][done] = 0
    env['alive'][done] = True


def choose(Q, idx, epsilon, rng):
    N = idx.shape[0]
    act = rng.integers(0, N_ACTIONS, size=N)
    greedy = rng.random(N) >= epsilon
    if greedy.any():
        act[greedy] = Q[idx[greedy]].argmax(axis=1)
    return act


def q_update(Q, s, a, r, s2, done):
    max_next = Q[s2].max(axis=1)
    max_next[done] = 0.0
    Q[s, a] += ALPHA * (r + GAMMA * max_next - Q[s, a])


def train(N=8000, total_updates=30_000_000, log_every=1_500_000, seed=1):
    rng = np.random.default_rng(seed)
    env = reset_env(N)
    Q = np.zeros((N_STATES, N_ACTIONS))
    total_episodes = 0
    pick_episodes = 0
    updates = 0
    running_reward = np.zeros(N)
    t0 = time.time()
    hist = []

    while updates < total_updates:
        idx = state_idx(env)
        eps = max(EPS_FLOOR, np.exp(-EPS_PER_EP_NEG_LOG * total_episodes))
        act = choose(Q, idx, eps, rng)
        r, done = step(env, act, rng)
        idx2 = state_idx(env)
        q_update(Q, idx, act, r, idx2, done)
        running_reward += r
        updates += N

        n_done = int(done.sum())
        total_episodes += n_done
        pick_episodes += int(env['pick'][done].sum())
        finish_episodes(env, done)

        if updates % log_every < N:
            cur_eps = max(EPS_FLOOR, np.exp(-EPS_PER_EP_NEG_LOG * total_episodes))
            hist.append({
                'updates': updates,
                'episodes': total_episodes,
                'epsilon': cur_eps,
                'avg_ep_reward': float(running_reward.mean()),
                'pick_rate': float(pick_episodes / max(total_episodes, 1)),
                'elapsed': round(time.time() - t0, 1),
                'q_states': int((Q != 0).any(axis=1).sum()),
            })
            print(f"upd={updates:>10,} ep={total_episodes:>7,} eps={cur_eps:.3f} "
                  f"avgRew={running_reward.mean():7.2f} pickRate={pick_episodes/max(total_episodes,1):.3f} "
                  f"Q={int((Q!=0).any(1).sum()):>5} {time.time()-t0:6.1f}s", flush=True)
            running_reward[:] = 0

    return Q, hist


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    total = int(sys.argv[2]) if len(sys.argv) > 2 else 30_000_000
    Q, hist = train(N=N, total_updates=total)
    np.save('/workspace/skillenv/qtable.npy', Q)
    with open('/workspace/skillenv/history.json', 'w') as f:
        json.dump(hist, f, indent=2)
    print("\nFINAL pick rate:", hist[-1]['pick_rate'], "episodes:", hist[-1]['episodes'])
    print("saved qtable.npy + history.json")