#!/usr/bin/env python3
"""Faithful mirror of the Java plugin's arena generation + greedy rollout,
so we measure the TRUE success rate of the brain on the *plugin* distribution."""
import random, statistics, sys
import torch
import eval_generalize as eg

eg.Q = torch.load(sys.argv[1] if len(sys.argv) > 1 else '/workspace/skillenv/qtable_rand.pt')
Q = eg.Q
MAX_STEPS = 400


def run_once(rng):
    n_trees = rng.randint(6, 17)
    placed = set()
    trees = []
    while len(trees) < n_trees:
        ox = rng.randint(-7, 8); oz = rng.randint(-7, 8)
        if (ox, oz) == (0, 0) or (ox, oz) in placed:
            continue
        placed.add((ox, oz)); trees.append((ox, oz))
    while True:
        sx = rng.randint(-7, 8); sz = rng.randint(-7, 8)
        if (sx, sz) not in placed and (sx, sz) != (0, 0):
            break
    obstacles = []
    n_ob = rng.randint(0, 6)
    while len(obstacles) < n_ob:
        ox = rng.randint(-7, 8); oz = rng.randint(-7, 8)
        if (ox, oz) == (0, 0) or (ox, oz) in placed or (ox, oz) == (sx, sz):
            continue
        placed.add((ox, oz)); obstacles.append((ox, oz))

    env = eg.new_env(sx, sz, trees, obstacles)
    for t in range(MAX_STEPS):
        valid = eg.masked_valid(env, trees, obstacles)
        idx = eg.state_idx(env, trees)[0].item()
        q = Q[idx]
        best, bv = -1, float('-inf')
        for a in range(6):
            if valid[a] and q[a].item() > bv:
                bv = q[a].item(); best = a
        if best < 0:
            best = random.choice([a for a in range(6) if valid[a]])
        _, done = eg.step(env, best, trees, obstacles)
        if done:
            return bool(env['pick'][0]), t + 1
    return bool(env['pick'][0]), MAX_STEPS


if __name__ == '__main__':
    N = 400
    rng = random.Random(99)
    oks = []
    steps = []
    for _ in range(N):
        ok, st = run_once(rng)
        oks.append(ok)
        if ok:
            steps.append(st)
    rate = sum(oks) / len(oks)
    print(f"Plugin-distribution mirror eval: {sum(oks)}/{N} = {rate*100:.1f}%")
    if steps:
        print(f"avg_steps_success={statistics.mean(steps):.1f} min={min(steps)} max={max(steps)}")