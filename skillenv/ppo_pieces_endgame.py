#!/usr/bin/env python3
"""
PIECEWISE PPO endgame: gỗ → cuốc gỗ → đá → cuốc đá → quặng sắt+than → cuốc sắt
→ kim cương → CUỐC KIM CƯƠNG 💎

Mỗi "mảnh" là 1 env SIÊU ĐƠN GIẢN + 1 PPO nhỏ:
  - MINE mảnh: đi tới block cần đào → đập đủ N khối   (obs: tọa độ + count)
  - CRAFT mảnh: có nguyên liệu → craft đúng dụng cụ   (obs: số nguyên liệu)
Ghép: chuỗi tuần tự các policy, đo full chain.
"""
import torch, torch.nn as nn, time

def make_policy(in_dim, n_act, hidden=64):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, n_act))

def make_value(in_dim, hidden=64):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, 1))

def ppo_train(env, in_dim, n_act, N=2000, steps=64, iters=40, lr=3e-3, log_every=10):
    net = make_policy(in_dim, n_act)
    val = make_value(in_dim)
    opt = torch.optim.Adam(list(net.parameters()) + list(val.parameters()), lr=lr)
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
            succ_tot += int(succ.sum()); done_tot += int(done.sum())
            env['reset'](done)
            o = env['o']()
        o = torch.stack(bo); a = torch.stack(ba); r = torch.stack(br); d = torch.stack(bd)
        oldl = torch.stack(bl); vals = torch.stack(bv)
        adv = torch.zeros_like(r); last = 0
        with torch.no_grad():
            lv = vals[-1]
            for t in reversed(range(steps)):
                m = 1 - d[t].float()
                dl = r[t] + 0.98 * lv * m - vals[t]
                last = dl + 0.98 * 0.95 * m * last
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
            print(f"    iter={it+1:>3} done={done_tot:>6,} succRate={succ_tot/max(done_tot,1):.3f} {time.time()-t0:5.1f}s", flush=True)
    return net

# ------------- MINE piece (generic) -------------
def make_mine_env(N, dev, target, key, seed=0):
    g = torch.Generator(device='cpu').manual_seed(seed)
    env = {'have': torch.zeros(N, dtype=torch.int32),
           'steps': torch.zeros(N, dtype=torch.int32)}
    def o():
        return torch.stack([env['x'].float()/8, env['z'].float()/8, env['tx'].float()/8, env['tz'].float()/8,
                            (env['have'].float()/target).clamp(0,1), torch.sign(env['tx'].float()-env['x'].float()),
                            torch.sign(env['tz'].float()-env['z'].float())], 1)
    def step(a):
        for k, (dx, dz) in enumerate([(0,1),(0,-1),(1,0),(-1,0)]):
            m = a == k
            env['x'] = torch.where(m, (env['x']+dx).clamp(0,8), env['x'])
            env['z'] = torch.where(m, (env['z']+dz).clamp(0,8), env['z'])
        mine = (a == 4) & (env['x'] == env['tx']) & (env['z'] == env['tz'])
        env['have'] += mine.int()
        r = mine.float()*1.0 - 0.02
        env['steps'] += 1
        done = (env['have'] >= target) | (env['steps'] >= 80)
        return r, done, (env['have'] >= target)
    def reset(done):
        n = int(done.sum())
        if n == 0: return
        env['x'][done] = torch.randint(0,9,(n,),generator=g)
        env['z'][done] = torch.randint(0,9,(n,),generator=g)
        env['tx'][done] = torch.randint(0,9,(n,),generator=g)
        env['tz'][done] = torch.randint(0,9,(n,),generator=g)
        env['have'][done] = 0; env['steps'][done] = 0
    env['x'] = torch.randint(0,9,(N,),generator=g); env['z'] = torch.randint(0,9,(N,),generator=g)
    env['tx'] = torch.randint(0,9,(N,),generator=g); env['tz'] = torch.randint(0,9,(N,),generator=g)
    env['o'] = o; env['step'] = step; env['reset'] = reset
    return env

# ------------- CRAFT piece (generic: craft 1 tool khi đủ nguyên liệu) -------------
def make_craft_env(N, dev, need_res, need_extra=2, seed=0):
    # need_res: số "nguyên liệu chính" cần; need_extra: số sticks cần
    g = torch.Generator(device='cpu').manual_seed(seed)
    env = {'res': torch.full((N,), need_res, dtype=torch.int32),
           'sticks': torch.full((N,), need_extra, dtype=torch.int32),
           'table': torch.ones(N, dtype=torch.int32),
           'steps': torch.zeros(N, dtype=torch.int32)}
    def o():
        return torch.stack([env['res'].float()/4, env['sticks'].float()/4, env['table'].float()], 1)
    def step(a):
        ok = (a == 0) & (env['res'] >= need_res) & (env['sticks'] >= need_extra) & (env['table'] == 1)
        r = ok.float()*1.0 - 0.05
        env['steps'] += 1
        done = ok | (env['steps'] >= 30)
        return r, done, ok
    def reset(done):
        n = int(done.sum())
        if n == 0: return
        env['res'][done] = need_res; env['sticks'][done] = need_extra
        env['table'][done] = 1; env['steps'][done] = 0
    env['o'] = o; env['step'] = step; env['reset'] = reset
    return env

# ------------- chạy 1 policy theo dấu (cho full chain) -------------
@torch.no_grad()
def act(net, o):
    return torch.distributions.Categorical(logits=net(o)).sample().item()

def run_mine(policy, trials_rng, x, z, n_target):
    tx = torch.randint(0,9,(1,),generator=trials_rng); tz = torch.randint(0,9,(1,),generator=trials_rng)
    have = 0
    for _ in range(80):
        o = torch.stack([x.float()/8, z.float()/8, tx.float()/8, tz.float()/8,
                         torch.tensor([min(have/n_target,1)]), torch.sign(tx.float()-x.float()),
                         torch.sign(tz.float()-z.float())], 1)
        a = act(policy, o)
        if a == 4 and int(x) == int(tx) and int(z) == int(tz):
            have += 1
        elif a < 4:
            dx, dz = [(0,1),(0,-1),(1,0),(-1,0)][a]
            x = torch.clamp(x+dx, 0, 8); z = torch.clamp(z+dz, 0, 8)
        if have >= n_target: break
    return x, z, have

def run_craft(policy, trials_rng, need_res, need_extra):
    res = need_res; sticks = need_extra; table = 1
    for _ in range(30):
        o = torch.stack([torch.tensor([res/4]), torch.tensor([sticks/4]), torch.tensor([table])], 1)
        a = act(policy, o)
        if a == 0 and res >= need_res and sticks >= need_extra and table == 1:
            return True
    return False

def full_chain(pieces, trials=300):
    g = torch.Generator(device='cpu').manual_seed(5)
    ok = 0
    for _ in range(trials):
        x = torch.randint(0,9,(1,),generator=g); z = torch.randint(0,9,(1,),generator=g)
        # 1) đào 3 gỗ
        x, z, logs = run_mine(pieces['mine_gỗ'][0], g, x, z, 3)
        if logs < 3: continue
        if not run_craft(pieces['craft_gỗ'], g, 3, 2): continue
        # 2) đào 3 đá
        x, z, stone = run_mine(pieces['mine_đá'][0], g, x, z, 3)
        if stone < 3: continue
        if not run_craft(pieces['craft_đá'], g, 3, 2): continue
        # 3) đào sắt + than (mảnh sắt: 1 quặng)
        x, z, iron = run_mine(pieces['mine_sắt'][0], g, x, z, 1)
        if iron < 1: continue
        if not run_craft(pieces['craft_sắt'], g, 1, 0): continue
        # 4) đào 3 kim cương
        x, z, dia = run_mine(pieces['mine_kc'][0], g, x, z, 3)
        if dia < 3: continue
        if not run_craft(pieces['craft_kc'], g, 3, 2): continue
        ok += 1
    return ok, trials

if __name__ == '__main__':
    t0 = time.time()
    pieces = {}
    print("== MINE GỖ (3) =="); pieces['mine_gỗ'] = (ppo_train(make_mine_env(2000,'cpu',3,'gỗ',1), 7, 5, iters=40, log_every=10), 3)
    print("== CRAFT GỖ ==");     pieces['craft_gỗ'] = ppo_train(make_craft_env(2000,'cpu',3,2,2), 3, 2, iters=40, log_every=10)
    print("== MINE ĐÁ (3) ==");  pieces['mine_đá'] = (ppo_train(make_mine_env(2000,'cpu',3,'đá',3), 7, 5, iters=40, log_every=10), 3)
    print("== CRAFT ĐÁ ==");     pieces['craft_đá'] = ppo_train(make_craft_env(2000,'cpu',3,2,4), 3, 2, iters=40, log_every=10)
    print("== MINE SẮT (1) =="); pieces['mine_sắt'] = (ppo_train(make_mine_env(2000,'cpu',1,'sắt',5), 7, 5, iters=40, log_every=10), 1)
    print("== CRAFT SẮT ==");    pieces['craft_sắt'] = ppo_train(make_craft_env(2000,'cpu',1,0,6), 3, 2, iters=40, log_every=10)
    print("== MINE KIM CƯƠNG (3) =="); pieces['mine_kc'] = (ppo_train(make_mine_env(2000,'cpu',3,'kc',7), 7, 5, iters=40, log_every=10), 3)
    print("== CRAFT KIM CƯƠNG ==");   pieces['craft_kc'] = ppo_train(make_craft_env(2000,'cpu',3,2,8), 3, 2, iters=40, log_every=10)
    print("== FULL CHAIN ==")
    ok, n = full_chain(pieces, trials=300)
    print(f"FULL CHAIN (gỗ→đá→sắt→kim cương): {ok}/{n} = {ok/n*100:.1f}% | {time.time()-t0:.1f}s")