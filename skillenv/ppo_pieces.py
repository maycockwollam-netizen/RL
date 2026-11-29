#!/usr/bin/env python3
"""
PIECEWISE PPO cho "chặt gỗ → chế tạo cuốc gỗ".

Tách thành 3 MẢNH siêu đơn giản, mỗi mảnh 1 PPO nhỏ học nhanh:
  Mảnh 1 (TÌM):    di chuyển tới cây               (obs: tọa độ, 4 action)
  Mảnh 2 (ĐẬP):    đứng cạnh cây -> đập đủ gỗ      (5 action: 4 move + MINE)
  Mảnh 3 (CRAFT):  có gỗ -> craft ván/bàn/que/cuốc (obs: inventory, 4 lệnh craft)
Ghép = router: tới cây -> đập -> craft  (chạy full chain, đo success rate).
"""
import torch, torch.nn as nn, time, sys

# ---------------- MLP cho 1 policy ----------------
def make_policy(in_dim, n_act, hidden=64):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, n_act))

def make_value(in_dim, hidden=64):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, 1))

# ---------------- PPO nhỏ ----------------
def ppo_train(make_env_fn, in_dim, n_act, N=2000, steps=64, iters=40, lr=3e-3, log_every=10):
    dev = torch.device('cpu')
    net = make_policy(in_dim, n_act).to(dev)
    val = make_value(in_dim).to(dev)
    opt = torch.optim.Adam(list(net.parameters()) + list(val.parameters()), lr=lr)
    env = make_env_fn(N, dev)
    t0 = time.time(); done_tot = 0; succ_tot = 0
    for it in range(iters):
        o = env['o']()
        bo, ba, br, bd, bl, bv = [], [], [], [], [], []
        for s in range(steps):
            with torch.no_grad():
                logits = net(o); v = val(o).squeeze(-1)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample(); lp = dist.log_prob(a)
            bo.append(o); ba.append(a); bl.append(lp); bv.append(v)
            r, done, succ = env['step'](a)
            br.append(r); bd.append(done)
            succ_tot += int(succ.sum().item()); done_tot += int(done.sum().item())
            env['reset'](done)
            o = env['o']()
        o = torch.stack(bo); a = torch.stack(ba); r = torch.stack(br); d = torch.stack(bd)
        oldl = torch.stack(bl); vals = torch.stack(bv)
        adv = torch.zeros_like(r); last = 0
        with torch.no_grad():
            lv = vals[-1]
            for t in reversed(range(steps)):
                m = 1 - d[t].float()
                delta = r[t] + 0.98 * lv * m - vals[t]
                last = delta + 0.98 * 0.95 * m * last
                adv[t] = last; lv = vals[t]
        ret = adv + vals
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(6):
            dist = torch.distributions.Categorical(logits=net(o))
            lp = dist.log_prob(a)
            ratio = torch.exp(lp - oldl)
            loss = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean() + \
                   0.5 * ((val(o).squeeze(-1) - ret) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % log_every == 0:
            print(f"  iter={it+1:>3} done={done_tot:>6,} succRate={succ_tot/max(done_tot,1):.3f} {time.time()-t0:5.1f}s", flush=True)
    return net

# ---------------- MẢNH 1: TÌM CÂY ----------------
def env_find(N, dev):
    g = torch.Generator(device='cpu').manual_seed(1)
    env = {}
    def o():
        return torch.stack([env['x'].float()/8, env['z'].float()/8, env['tx'].float()/8, env['tz'].float()/8,
                            torch.sign(env['tx'].float()-env['x'].float()), torch.sign(env['tz'].float()-env['z'].float())], 1)
    def step(a):
        for k, (dx, dz) in enumerate([(0,1),(0,-1),(1,0),(-1,0)]):
            m = a == k
            env['x'] = torch.where(m, (env['x']+dx).clamp(0,8), env['x'])
            env['z'] = torch.where(m, (env['z']+dz).clamp(0,8), env['z'])
        reach = (env['x'] == env['tx']) & (env['z'] == env['tz'])
        r = reach.float()*1.0 - 0.01
        done = reach
        return r, done, reach
    def reset(done):
        n = int(done.sum())
        if n == 0: return
        env['x'][done] = torch.randint(0,9,(n,),generator=g)
        env['z'][done] = torch.randint(0,9,(n,),generator=g)
        env['tx'][done] = torch.randint(0,9,(n,),generator=g)
        env['tz'][done] = torch.randint(0,9,(n,),generator=g)
    env['x'] = torch.randint(0,9,(N,),generator=g); env['z'] = torch.randint(0,9,(N,),generator=g)
    env['tx'] = torch.randint(0,9,(N,),generator=g); env['tz'] = torch.randint(0,9,(N,),generator=g)
    env['o'] = o; env['step'] = step; env['reset'] = reset
    return env

# ---------------- MẢNH 2: ĐẬP GỖ ----------------
def env_mine(N, dev):
    g = torch.Generator(device='cpu').manual_seed(2)
    env = {}
    def o():
        return torch.stack([env['x'].float()/8, env['z'].float()/8, env['tx'].float()/8, env['tz'].float()/8,
                            env['logs'].float()/2.0], 1)
    def step(a):
        for k, (dx, dz) in enumerate([(0,1),(0,-1),(1,0),(-1,0)]):
            m = a == k
            env['x'] = torch.where(m, (env['x']+dx).clamp(0,8), env['x'])
            env['z'] = torch.where(m, (env['z']+dz).clamp(0,8), env['z'])
        mine = (a == 4) & (env['x'] == env['tx']) & (env['z'] == env['tz'])
        env['logs'] += mine.int()
        r = mine.float()*1.0 - 0.02
        env['steps'] += 1
        done = (env['logs'] >= 3) | (env['steps'] >= 60)
        return r, done, (env['logs'] >= 3)
    def reset(done):
        n = int(done.sum())
        if n == 0: return
        env['x'][done] = torch.randint(0,9,(n,),generator=g)
        env['z'][done] = torch.randint(0,9,(n,),generator=g)
        env['tx'][done] = torch.randint(0,9,(n,),generator=g)
        env['tz'][done] = torch.randint(0,9,(n,),generator=g)
        env['logs'][done] = 0
        env['steps'][done] = 0
    env['x'] = torch.randint(0,9,(N,),generator=g); env['z'] = torch.randint(0,9,(N,),generator=g)
    env['tx'] = torch.randint(0,9,(N,),generator=g); env['tz'] = torch.randint(0,9,(N,),generator=g)
    env['logs'] = torch.zeros(N, dtype=torch.int32)
    env['steps'] = torch.zeros(N, dtype=torch.int32)
    env['o'] = o; env['step'] = step; env['reset'] = reset
    return env

# ---------------- MẢNH 3: CRAFT CUỐC GỖ ----------------
def env_craft(N, dev):
    g = torch.Generator(device='cpu').manual_seed(3)
    env = {}
    def o():
        return torch.stack([env['logs'].float()/3, env['planks'].float()/6, env['sticks'].float()/4, env['table'].float()], 1)
    def step(a):
        # action: 0=planks, 1=table, 2=sticks, 3=pickaxe
        r = torch.zeros(N)
        c = a == 0
        ok = c & (env['logs'] >= 1)
        env['logs'] -= ok.int(); env['planks'] += ok.int()*4
        r += ok.float()*0.5 + (c&~ok).float()*-0.1
        c = a == 1
        ok = c & (env['table'] == 0) & (env['planks'] >= 4)
        env['planks'] -= ok.int()*4; env['table'] += ok.int()
        r += ok.float()*1.5 + (c&~ok).float()*-0.1
        c = a == 2
        ok = c & (env['planks'] >= 2)
        env['planks'] -= ok.int()*2; env['sticks'] += ok.int()*4
        r += ok.float()*1.0 + (c&~ok).float()*-0.1
        c = a == 3
        ok = c & (env['table'] == 1) & (env['planks'] >= 3) & (env['sticks'] >= 2)
        env['planks'] -= ok.int()*3; env['sticks'] -= ok.int()*2
        r += ok.float()*20.0
        env['steps'] += 1
        done = (ok & (a == 3)) | (env['steps'] >= 40)
        return r, done, (ok & (a == 3))
    def reset(done):
        n = int(done.sum())
        if n == 0: return
        env['logs'][done] = torch.full((n,), 3, dtype=torch.int32)
        env['planks'][done] = 0; env['sticks'][done] = 0; env['table'][done] = 0
        env['steps'][done] = 0
    env['logs'] = torch.full((N,), 3, dtype=torch.int32)
    env['planks'] = torch.zeros(N, dtype=torch.int32); env['sticks'] = torch.zeros(N, dtype=torch.int32)
    env['table'] = torch.zeros(N, dtype=torch.int32)
    env['steps'] = torch.zeros(N, dtype=torch.int32)
    env['o'] = o; env['step'] = step; env['reset'] = reset
    return env

# ---------------- GHÉP: chạy full chain bằng 3 policy ----------------
def full_chain(find_net, mine_net, craft_net, trials=500):
    tor = torch.Generator(device='cpu').manual_seed(99)
    g = torch.Generator(device='cpu').manual_seed(7)
    ok = 0
    with torch.no_grad():
        for _ in range(trials):
            x = torch.randint(0, 9, (1,), generator=g); z = torch.randint(0, 9, (1,), generator=g)
            tx = torch.randint(0, 9, (1,), generator=g); tz = torch.randint(0, 9, (1,), generator=g)
            # M1: tìm cây
            for _ in range(60):
                o = torch.stack([x.float()/8, z.float()/8, tx.float()/8, tz.float()/8,
                                 torch.sign(tx.float()-x.float()), torch.sign(tz.float()-z.float())], 1)
                a = torch.distributions.Categorical(logits=find_net(o)).sample().item()
                dx, dz = [(0,1),(0,-1),(1,0),(-1,0)][a]
                x = torch.clamp(x+dx, 0, 8); z = torch.clamp(z+dz, 0, 8)
                if int(x) == int(tx) and int(z) == int(tz): break
            if not (int(x) == int(tx) and int(z) == int(tz)): continue
            # M2: đập đủ gỗ (cây mới quanh đây)
            logs = torch.tensor([0]); tx2 = torch.randint(0,9,(1,),generator=g); tz2 = torch.randint(0,9,(1,),generator=g)
            for _ in range(60):
                o = torch.stack([x.float()/8, z.float()/8, tx2.float()/8, tz2.float()/8, logs.float()/2.0], 1)
                a = torch.distributions.Categorical(logits=mine_net(o)).sample().item()
                if a == 4 and int(x) == int(tx2) and int(z) == int(tz2):
                    logs += 1
                elif a < 4:
                    dx, dz = [(0,1),(0,-1),(1,0),(-1,0)][a]
                    x = torch.clamp(x+dx, 0, 8); z = torch.clamp(z+dz, 0, 8)
                if int(logs) >= 3: break
            if int(logs) < 3: continue
            # M3: craft
            logs_c = torch.tensor([int(logs)]); pl = torch.tensor([0]); st = torch.tensor([0]); tb = torch.tensor([0])
            for _ in range(30):
                o = torch.stack([logs_c.float()/3, pl.float()/6, st.float()/4, tb.float()], 1)
                a = torch.distributions.Categorical(logits=craft_net(o)).sample().item()
                if a == 0 and int(logs_c) >= 1: logs_c -= 1; pl += 4
                elif a == 1 and int(tb) == 0 and int(pl) >= 4: pl -= 4; tb = torch.tensor([1])
                elif a == 2 and int(pl) >= 2: pl -= 2; st += 4
                elif a == 3 and int(tb) == 1 and int(pl) >= 3 and int(st) >= 2: ok += 1; break
            # check pickaxe
    return ok, trials

if __name__ == '__main__':
    print("== Train MẢNH 1: TÌM CÂY ==")
    find_net = ppo_train(env_find, 6, 4, N=2000, iters=30, log_every=10)
    print("== Train MẢNH 2: ĐẬP GỖ ==")
    mine_net = ppo_train(env_mine, 5, 5, N=2000, iters=30, log_every=10)
    print("== Train MẢNH 3: CRAFT CUỐC ==")
    craft_net = ppo_train(env_craft, 4, 4, N=2000, iters=30, log_every=10)
    print("== GHÉP full chain ==")
    ok, n = full_chain(find_net, mine_net, craft_net, trials=500)
    print(f"FULL CHAIN (tìm→đập→craft): {ok}/{n} = {ok/n*100:.1f}%")