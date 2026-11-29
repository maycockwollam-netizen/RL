#!/usr/bin/env python3
"""
PPO (clip) for a Minecraft-like survival curriculum in a vectorized SIMPLE env.
Level 2: wood -> stone -> iron (with coal + furnace smelting) -> diamond pickaxe.

Per agent: a random world each episode (trees, stone, coal/iron/diamond ore, obstacles).
Policy: small MLP over an 18-dim observation. Vectorized rollouts.
"""
import torch, torch.nn as nn, time, json, sys
import numpy as np

# ---------------- env constants ----------------
BLOCK_TYPES = ['log', 'stone', 'coal', 'iron', 'diamond']
SLOTS = {'log': 10, 'stone': 8, 'coal': 6, 'iron': 6, 'diamond': 4}
MINE_REQ = {'log': None, 'stone': 'woodpick', 'coal': 'stonepick', 'iron': 'stonepick', 'diamond': 'ironpick'}
RES = {'log': 'logs', 'stone': 'stone', 'coal': 'coal', 'iron': 'iron_ore', 'diamond': 'diamond'}
MINE_R = {'log': 1.0, 'stone': 1.0, 'coal': 1.0, 'iron': 2.0, 'diamond': 4.0}

N_ACTIONS = 7                      # N,S,E,W,MINE,CRAFT,SMELT
MOVE_D = [(0, 1), (0, -1), (1, 0), (-1, 0)]
RADIUS = 10
OBS_DIM = 18
MAX_STEPS = 400
NTYPE = len(BLOCK_TYPES)

WORLD_POOL = 4096


def make_worlds():
    rng = torch.Generator(device='cpu').manual_seed(777)
    def pick(n, occupied):
        out = []
        tries = 0
        while len(out) < n and tries < 500:
            x = int(torch.randint(-7, 8, (1,), generator=rng).item())
            z = int(torch.randint(-7, 8, (1,), generator=rng).item())
            if (x, z) == (0, 0) or (x, z) in occupied:
                tries += 1
                continue
            occupied.add((x, z))
            out.append((x, z))
        return out
    worlds = []
    for _ in range(WORLD_POOL):
        occ = set()
        blocks = {}
        blocks['log'] = pick(6 + int(torch.randint(0, 5, (1,), generator=rng).item()), occ)
        blocks['stone'] = pick(4 + int(torch.randint(0, 5, (1,), generator=rng).item()), occ)
        blocks['coal'] = pick(2 + int(torch.randint(0, 4, (1,), generator=rng).item()), occ)
        blocks['iron'] = pick(2 + int(torch.randint(0, 4, (1,), generator=rng).item()), occ)
        blocks['diamond'] = pick(1 + int(torch.randint(0, 3, (1,), generator=rng).item()), occ)
        n_ob = int(torch.randint(0, 6, (1,), generator=rng).item())
        obst = pick(n_ob, occ)
        # spawn
        while True:
            sx = int(torch.randint(-7, 8, (1,), generator=rng).item())
            sz = int(torch.randint(-7, 8, (1,), generator=rng).item())
            if (sx, sz) not in occ and (sx, sz) != (0, 0):
                break
        worlds.append((blocks, obst, (sx, sz)))
    return worlds


WORLDS = make_worlds()
_ctr = 0


class Env:
    def __init__(self, N, device='cpu'):
        self.N = N
        self.dev = torch.device(device)
        self.reset()

    def _world_ids(self):
        global _ctr
        start = _ctr % WORLD_POOL
        _ctr += self.N
        return (torch.arange(start, start + self.N, device=self.dev) % WORLD_POOL)

    def _apply(self, ids):
        dev = self.dev
        self.x = torch.zeros(self.N, dtype=torch.int32, device=dev)
        self.z = torch.zeros(self.N, dtype=torch.int32, device=dev)
        self.inv = {k: torch.zeros(self.N, dtype=torch.int32, device=dev)
                    for k in ['logs', 'planks', 'sticks', 'table', 'stone', 'furnace',
                              'coal', 'iron_ore', 'iron_ingot', 'diamond']}
        self.tools = {k: torch.zeros(self.N, dtype=torch.int32, device=dev)
                      for k in ['woodpick', 'stonepick', 'ironpick', 'diamondpick']}
        self.steps = torch.zeros(self.N, dtype=torch.int32, device=dev)
        self.alive = {t: torch.zeros(self.N, SLOTS[t], dtype=torch.bool, device=dev) for t in BLOCK_TYPES}
        self.bpos = {t: torch.zeros(self.N, SLOTS[t], 2, dtype=torch.int32, device=dev) for t in BLOCK_TYPES}
        self.obst = torch.zeros(self.N, 8, 2, dtype=torch.int32, device=dev)
        self.obst_on = torch.zeros(self.N, 8, dtype=torch.bool, device=dev)
        for i, w in enumerate(ids.tolist()):
            blocks, obst, (sx, sz) = WORLDS[w]
            for t in BLOCK_TYPES:
                for j, (bx, bz) in enumerate(blocks[t]):
                    self.alive[t][i, j] = True
                    self.bpos[t][i, j, 0] = bx
                    self.bpos[t][i, j, 1] = bz
            for j, (bx, bz) in enumerate(obst):
                self.obst_on[i, j] = True
                self.obst[i, j, 0] = bx
                self.obst[i, j, 1] = bz
            self.x[i] = sx
            self.z[i] = sz

    def reset(self):
        self._apply(self._world_ids())

    def _reset_done(self, done):
        ids = done.nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        global _ctr
        start = _ctr % WORLD_POOL
        _ctr += ids.numel()
        new_ids = (torch.arange(start, start + ids.numel(), device=self.dev) % WORLD_POOL)
        for i, j in enumerate(ids.tolist()):
            blocks, obst, (sx, sz) = WORLDS[new_ids[i].item()]
            self.alive['log'][j] = False; self.alive['stone'][j] = False
            self.alive['coal'][j] = False; self.alive['iron'][j] = False; self.alive['diamond'][j] = False
            self.obst_on[j] = False
            for t in BLOCK_TYPES:
                for k2, (bx, bz) in enumerate(blocks[t]):
                    self.alive[t][j, k2] = True
                    self.bpos[t][j, k2, 0] = bx
                    self.bpos[t][j, k2, 1] = bz
            for k2, (bx, bz) in enumerate(obst):
                self.obst_on[j, k2] = True
                self.obst[j, k2, 0] = bx
                self.obst[j, k2, 1] = bz
            self.x[j] = sx
            self.z[j] = sz
            for k in self.inv: self.inv[k][j] = 0
            for k in self.tools: self.tools[k][j] = 0
            self.steps[j] = 0

    # ---------- observation ----------
    def _nearest(self):
        x, z = self.x, self.z
        bestd = torch.full((self.N,), 1e9, dtype=torch.int32, device=self.dev)
        btype = torch.zeros((self.N,), dtype=torch.int32, device=self.dev)
        bdx = torch.zeros((self.N,), dtype=torch.int32, device=self.dev)
        bdz = torch.zeros((self.N,), dtype=torch.int32, device=self.dev)
        for ti, t in enumerate(BLOCK_TYPES):
            bx = self.bpos[t][:, :, 0]
            bz = self.bpos[t][:, :, 1]
            d = torch.maximum((bx - x[:, None]).abs(), (bz - z[:, None]).abs())
            d = torch.where(self.alive[t], d, torch.full_like(d, 10 ** 9))
            bd, bi = d.min(dim=1)
            better = bd < bestd
            bestd = torch.where(better, bd, bestd)
            btype = torch.where(better, torch.tensor(ti + 1, device=self.dev), btype)
            rows = torch.arange(self.N, device=self.dev)
            bdx = torch.where(better, torch.sign(bx[rows, bi] - x), bdx)
            bdz = torch.where(better, torch.sign(bz[rows, bi] - z), bdz)
        return btype, bdx, bdz, bestd

    def obs(self):
        inv = self.inv
        base = [inv[k].float() for k in ['logs', 'planks', 'sticks', 'table', 'stone', 'furnace',
                                         'coal', 'iron_ore', 'iron_ingot', 'diamond']]
        base += [self.tools[k].float() for k in ['woodpick', 'stonepick', 'ironpick', 'diamondpick']]
        btype, bdx, bdz, bestd = self._nearest()
        d = torch.where(bestd <= 1, torch.tensor(0, device=self.dev),
                        torch.where(bestd <= 4, torch.tensor(1, device=self.dev),
                                    torch.tensor(2, device=self.dev)))
        dt = torch.where(bestd < 1e8, d, torch.tensor(2, device=self.dev))
        return torch.stack(base + [btype.float(), bdx.float(), bdz.float(), dt.float()], dim=1)

    # ---------- step (vectorized) ----------
    def step(self, act):
        N = self.N
        r = torch.zeros(N, dtype=torch.float32, device=self.dev)
        x, z = self.x, self.z
        _, _, _, od = self._nearest()

        def blocked(nx, nz):
            bl = torch.zeros(N, dtype=torch.bool, device=self.dev)
            for t in BLOCK_TYPES:
                al = self.alive[t]
                bp = self.bpos[t]
                bl |= (al & (bp[:, :, 0] == nx[:, None]) & (bp[:, :, 1] == nz[:, None])).any(dim=1)
            bl |= (self.obst_on & (self.obst[:, :, 0] == nx[:, None]) & (self.obst[:, :, 1] == nz[:, None])).any(dim=1)
            return bl

        for a in range(4):
            m = act == a
            if not m.any():
                continue
            bx = torch.where(m, x + MOVE_D[a][0], x)
            bz = torch.where(m, z + MOVE_D[a][1], z)
            inside = (bx.abs() <= RADIUS) & (bz.abs() <= RADIUS)
            bl = blocked(bx, bz)
            ok = inside & ~bl
            self.x = torch.where(m & ok, bx, self.x)
            self.z = torch.where(m & ok, bz, self.z)
            r += torch.where(m & ok, torch.tensor(-0.02, device=self.dev), torch.zeros_like(r))
            r += torch.where(m & ~ok, torch.tensor(-0.1, device=self.dev), torch.zeros_like(r))

        m = act == 4
        if m.any():
            got = torch.zeros(N, dtype=torch.bool, device=self.dev)
            for t in BLOCK_TYPES:
                req = MINE_REQ[t]
                can = True if req is None else (self.tools[req] > 0)
                for s in range(SLOTS[t]):
                    adj = m & can & self.alive[t][:, s] & \
                          ((self.bpos[t][:, s, 0] - x).abs() <= 1) & ((self.bpos[t][:, s, 1] - z).abs() <= 1)
                    new = adj & ~got
                    self.alive[t][:, s][new] = False
                    self.inv[RES[t]][new] += 1
                    r[new] += MINE_R[t]
                    got |= adj
            # attempted mine but hit nothing / tool missing
            r[m & ~got] += -0.2

        m = act == 5
        did = torch.zeros(N, dtype=torch.bool, device=self.dev)
        if m.any():
            inv = self.inv; tl = self.tools

            def craft(c, cons, prod, tool, rew):
                nonlocal did
                c = c & m
                if not c.any():
                    return
                for k, amt in cons:
                    inv[k][c] -= amt
                for k, amt in prod:
                    inv[k][c] += amt
                if tool is not None:
                    if tool in tl:
                        tl[tool][c] = 1
                    else:
                        inv[tool][c] = 1
                r[c] += rew
                did |= c

            # priority order (each recipe only if the result is still needed)
            craft((inv['table'] == 1) & (tl['diamondpick'] == 0) & (inv['diamond'] >= 3) & (inv['sticks'] >= 2),
                  [('diamond', 3), ('sticks', 2)], [], 'diamondpick', 2000.0)
            craft((inv['table'] == 1) & (tl['ironpick'] == 0) & (tl['diamondpick'] == 0) & (inv['iron_ingot'] >= 3) & (inv['sticks'] >= 2),
                  [('iron_ingot', 3), ('sticks', 2)], [], 'ironpick', 800.0)
            craft((inv['table'] == 1) & (tl['stonepick'] == 0) & (tl['ironpick'] == 0) & (inv['stone'] >= 3) & (inv['sticks'] >= 2),
                  [('stone', 3), ('sticks', 2)], [], 'stonepick', 300.0)
            craft((inv['table'] == 1) & (tl['woodpick'] == 0) & (tl['stonepick'] == 0) & (inv['planks'] >= 3) & (inv['sticks'] >= 2),
                  [('planks', 3), ('sticks', 2)], [], 'woodpick', 150.0)
            craft((inv['furnace'] == 0) & (inv['stone'] >= 8), [('stone', 8)], [], 'furnace', 50.0)
            craft((inv['table'] == 0) & (inv['planks'] >= 4), [('planks', 4)], [], 'table', 12.0)
            craft(inv['planks'] >= 2, [('planks', 2)], [('sticks', 4)], None, 6.0)
            craft(inv['logs'] >= 1, [('logs', 1)], [('planks', 4)], None, 8.0)
            r[m & ~did] += -0.1

        m = act == 6
        if m.any():
            ok = (self.inv['furnace'] == 1) & (self.inv['coal'] >= 1) & (self.inv['iron_ore'] >= 1)
            ok = ok & m
            self.inv['coal'][ok] -= 1
            self.inv['iron_ore'][ok] -= 1
            self.inv['iron_ingot'][ok] += 1
            r[ok] += 40.0
            r[m & ~ok] += -0.2

        # shaping: approach nearest mineable
        _, _, _, nd = self._nearest()
        do = torch.where(od < 1e8, od, torch.tensor(2, device=self.dev))
        dn = torch.where(nd < 1e8, nd, torch.tensor(2, device=self.dev))
        r += 1.5 * (do - dn).float()

        self.steps += 1
        done = (self.tools['diamondpick'] > 0) | (self.steps >= MAX_STEPS)
        return r, done

    def done_positions(self):
        return None


# ---------- PPO ----------
def make_nets(obs_dim, n_actions, hidden=256, device='cpu'):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
            self.pol = nn.Linear(hidden, n_actions)
            self.val = nn.Linear(hidden, 1)
        def forward(self, x):
            h = self.net(x)
            return self.pol(h), self.val(h).squeeze(-1)
    return Net().to(device)


def train(num_envs=1024, steps=8192, iterations=120, lr=3e-4, gamma=0.995, lam=0.95, clip=0.2, epochs=4,
          seed=1, device='cpu', log_every=10, block_backprop=False):
    torch.manual_seed(seed)
    dev = torch.device(device)
    env = Env(num_envs, device)
    net = make_nets(OBS_DIM, N_ACTIONS, hidden=256, device=device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    t0 = time.time()
    total_ep = 0
    pick_ep = 0
    hist = []

    for it in range(iterations):
        obs = env.obs()
        buf_obs, buf_act, buf_r, buf_done, buf_logp, buf_val = [], [], [], [], [], []
        for s in range(steps):
            with torch.no_grad():
                logits, val = net(obs)
            dist = torch.distributions.Categorical(logits=logits)
            act = dist.sample()
            logp = dist.log_prob(act)
            buf_obs.append(obs); buf_act.append(act); buf_logp.append(logp); buf_val.append(val)
            r, done = env.step(act)
            buf_r.append(r); buf_done.append(done)
            total_ep += int(done.sum().item())
            pick_ep += int((env.tools['diamondpick'] > 0)[done].sum().item())
            env._reset_done(done)
            obs = env.obs()

        obs = torch.stack(buf_obs)
        act = torch.stack(buf_act)
        rew = torch.stack(buf_r)
        done = torch.stack(buf_done)
        old_logp = torch.stack(buf_logp)
        vals = torch.stack(buf_val)
        # GAE
        adv = torch.zeros_like(rew)
        lastgaelam = 0
        with torch.no_grad():
            last_val = vals[-1]
            for t in reversed(range(steps)):
                mask = 1.0 - done[t].float()
                delta = rew[t] + gamma * last_val * mask - vals[t]
                lastgaelam = delta + gamma * lam * mask * lastgaelam
                adv[t] = lastgaelam
                last_val = vals[t]
        ret = adv + vals
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # update
        for _ in range(epochs):
            logits, vpred = net(obs)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act)
            ratio = torch.exp(logp - old_logp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv
            loss_p = -torch.min(surr1, surr2).mean()
            loss_v = ((vpred - ret) ** 2).mean()
            loss = loss_p + 0.5 * loss_v
            opt.zero_grad()
            loss.backward()
            opt.step()

        if (it + 1) % log_every == 0:
            rate = pick_ep / max(total_ep, 1)
            hist.append(dict(iter=it + 1, pick_rate=rate, episodes=total_ep, elapsed=round(time.time() - t0, 1)))
            print(f"iter={it + 1:>4} ep={total_ep:>7,} pickRate={rate:.3f} {time.time() - t0:6.1f}s", flush=True)
    return net, hist



if __name__ == "__main__":
    import torch, time, os, json

    # ============ CẤU HÌNH (sửa thoải mái) ============
    NUM_ENVS  = 512          # số env song song
    STEPS     = 1024         # rollout length mỗi iter
    ITERS     = 120          # số vòng cập nhật PPO
    LR        = 3e-4
    LOG_EVERY = 20
    DEVICE    = 'cuda' if torch.cuda.is_available() else 'cpu'
    OUT_DIR   = '/kaggle/working'   # thư mục output trên Kaggle
    # ====================================================

    os.makedirs(OUT_DIR, exist_ok=True)
    print('device:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())
    t0 = time.time()
    net, hist = train(num_envs=NUM_ENVS, steps=STEPS, iterations=ITERS, lr=LR,
                      log_every=LOG_EVERY, device=DEVICE)
    print('train xong trong', round(time.time() - t0, 1), 's')
    torch.save(net.state_dict(), os.path.join(OUT_DIR, 'ppo_level2.pt'))
    with open(os.path.join(OUT_DIR, 'ppo_hist.json'), 'w') as f:
        json.dump(hist, f, indent=2)
    print('final pickRate:', hist[-1]['pick_rate'] if hist else 'n/a')
    print('Đã lưu ppo_level2.pt + ppo_hist.json vào', OUT_DIR)
