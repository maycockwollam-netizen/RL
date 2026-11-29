#!/usr/bin/env python3
"""
PPO trên env SIÊU ĐƠN GIẢN: grid 9x9, agent cần tới ô ĐÍCH.
Mục đích: chứng minh 1 PPO chung học RẤT NHANH khi chạy HÀNG NGHÌN env song song
(ultra-simple env => rẻ => scale được nhiều env).
"""
import torch, torch.nn as nn, time, sys

N_ACTIONS = 4        # N,S,E,W
GRID = 9

def make_env(N, device):
    rng = torch.randint(0, 999999, (1,)).item()
    g = torch.Generator(device='cpu').manual_seed(rng)
    x = torch.randint(0, GRID, (N,), generator=g)
    z = torch.randint(0, GRID, (N,), generator=g)
    gx = torch.randint(0, GRID, (N,), generator=g)
    gz = torch.randint(0, GRID, (N,), generator=g)
    return dict(x=x.to(device), z=z.to(device), gx=gx.to(device), gz=gz.to(device),
                steps=torch.zeros(N, dtype=torch.int32, device=device))

def obs(env):
    s = GRID - 1
    cols = [env['x'].float() / s, env['z'].float() / s, env['gx'].float() / s, env['gz'].float() / s,
            torch.sign(env['gx'].float() - env['x'].float()), torch.sign(env['gz'].float() - env['z'].float())]
    return torch.stack(cols, dim=1)

MOVE = [(0, 1), (0, -1), (1, 0), (-1, 0)]

def step(env, act):
    r = torch.zeros(env['x'].shape[0], device=env['x'].device)
    for a in range(4):
        m = act == a
        nx = env['x'] + MOVE[a][0]; nz = env['z'] + MOVE[a][1]
        nx = torch.clamp(nx, 0, GRID - 1); nz = torch.clamp(nz, 0, GRID - 1)
        env['x'] = torch.where(m, nx, env['x'])
        env['z'] = torch.where(m, nz, env['z'])
    reach = (env['x'] == env['gx']) & (env['z'] == env['gz'])
    r += reach.float() * 10.0 + (~reach).float() * -0.03
    env['steps'] += 1
    done = reach | (env['steps'] >= 50)
    return r, done

def reset_done(env, done):
    if not done.any():
        return
    g = torch.Generator(device='cpu').manual_seed(torch.randint(0, 999999, (1,)).item())
    n = int(done.sum())
    for k in ['x', 'z', 'gx', 'gz']:
        pass
    env['x'][done] = torch.randint(0, GRID, (n,), generator=g).to(env['x'].device)
    env['z'][done] = torch.randint(0, GRID, (n,), generator=g).to(env['z'].device)
    env['gx'][done] = torch.randint(0, GRID, (n,), generator=g).to(env['gx'].device)
    env['gz'][done] = torch.randint(0, GRID, (n,), generator=g).to(env['gz'].device)
    env['steps'][done] = 0

def make_net():
    return nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, N_ACTIONS))

def train(num_envs=5000, steps=64, iters=60, lr=3e-3, gamma=0.98, lam=0.95, clip=0.2, epochs=6,
          device='cpu', log_every=10):
    dev = torch.device(device)
    env = make_env(num_envs, dev)
    net = make_net().to(dev)
    val = nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, 1)).to(dev)
    opt = torch.optim.Adam(list(net.parameters()) + list(val.parameters()), lr=lr)
    t0 = time.time(); succ = 0; total = 0; hist = []

    for it in range(iters):
        o = obs(env)
        bo, ba, br, bd, bl, bv = [], [], [], [], [], []
        for s in range(steps):
            with torch.no_grad():
                logits = net(o); v = val(o).squeeze(-1)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample(); lp = dist.log_prob(a)
            bo.append(o); ba.append(a); bl.append(lp); bv.append(v)
            r, done = step(env, a)
            br.append(r); bd.append(done)
            succ += int((done & (env['x'] == env['gx']) & (env['z'] == env['gz'])).sum().item())
            total += int(done.sum().item())
            reset_done(env, done)
            o = obs(env)

        o = torch.stack(bo); a = torch.stack(ba); r = torch.stack(br); d = torch.stack(bd)
        oldl = torch.stack(bl); vals = torch.stack(bv)
        adv = torch.zeros_like(r); last = 0
        with torch.no_grad():
            lv = vals[-1]
            for t in reversed(range(steps)):
                m = 1 - d[t].float()
                delta = r[t] + gamma * lv * m - vals[t]
                last = delta + gamma * lam * m * last
                adv[t] = last; lv = vals[t]
        ret = adv + vals
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(epochs):
            dist = torch.distributions.Categorical(logits=net(o))
            lp = dist.log_prob(a)
            ratio = torch.exp(lp - oldl)
            loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean() + \
                   0.5 * ((val(o).squeeze(-1) - ret) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()

        if (it + 1) % log_every == 0:
            rate = succ / max(total, 1)
            sps = num_envs * steps / (time.time() - t0)
            hist.append({'iter': it + 1, 'success_rate': rate, 'steps_per_sec': int(sps)})
            print(f"iter={it+1:>3} N_env={num_envs} steps/s={int(sps):>9,} successRate={rate:.3f} {time.time()-t0:6.1f}s", flush=True)
    return hist

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    hist = train(num_envs=N, iters=iters, device=sys.argv[3] if len(sys.argv) > 3 else 'cpu')
    print("done. final:", hist[-1] if hist else 'n/a')