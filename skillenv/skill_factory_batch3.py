#!/usr/bin/env python3
"""Batch 3 — Phase 1 Basic Dodge: directional, terrain, movement.
Áp dụng obs/reward schema của user:
  + né thành công, chọn hướng an toàn, giữ cơ động
  - trúng đòn, va vật cản, đứng yên khi nguy (không idle-reward)
"""
import sys, os
sys.path.insert(0, '/workspace/skillenv')
import skill_factory as sf

B3 = {
 # 1) Directional Dodge: mỗi lượt 1-2/4 hướng lân cận trở nên NGUY -> chọn ô an toàn
 'dodge_directional': dict(title="RLSteve Dodge Directional", obs=4, act=4, env=r'''
def make_env(N, dev, seed=11):
    g = torch.Generator(device='cpu').manual_seed(seed)
    env = {'x': torch.zeros(N,dtype=torch.int32), 'z': torch.zeros(N,dtype=torch.int32),
           'rounds': torch.zeros(N,dtype=torch.int32)}
    def o():
        return env['danger'].float()  # 4 bit: N,E,S,W (0 an toan, 1 nguy)
    def step(a):
        dirs = [(0,1),(1,0),(0,-1),(-1,0)]
        got = torch.zeros(N,dtype=torch.bool)
        for k,(dx,dz) in enumerate(dirs):
            m = a==k
            got |= m & (env['danger'][:,k]==1)
        r = (~got).float()*1.0 + got.float()*-1.0
        # randomize danger (1..2 of 4 neighbors dangerous)
        probs = torch.rand(N,4,generator=torch.Generator(device='cpu').manual_seed(int(torch.rand(1).item()*1e6)))
        env['danger'] = (probs < 0.45).int()
        # make sure not all 4 dangerous (at least 1 safe)
        nbad = env['danger'].sum(1,keepdim=True)
        allbad = (nbad == 4).expand_as(env['danger'])
        env['danger'][allbad] = 0
        env['rounds'] += 1
        done = got | (env['rounds'] >= 15)
        succ = (~got) & (env['rounds'] >= 15)
        return r, done, succ
    def reset(done):
        n=int(done.sum())
        if n==0: return
        env['x'][done]=0; env['z'][done]=0; env['rounds'][done]=0
        env['danger'][done]=0
    # init danger
    env['danger'] = (torch.rand(N,4,generator=torch.Generator(device='cpu').manual_seed(3)) < 0.45).int()
    env['o']=o; env['step']=step; env['reset']=reset
    return env
''', main="""env=make_env(2000,'cpu'); net,rate=ppo_train(env,4,4,N=2000,iters=40)
print(f"[[KQ]] dodge_directional surviveRate={rate:.3f}"); torch.save(net.state_dict(),'/kaggle/working/dodge_directional.pt')"""),

 # 2) Terrain Dodge: grid 6x6, hazards -> phải tói đich tránh hazard
 'dodge_terrain': dict(title="RLSteve Dodge Terrain", obs=8, act=4, env=r'''
def make_env(N, dev, seed=12):
    g = torch.Generator(device='cpu').manual_seed(seed)
    env = {'steps': torch.zeros(N,dtype=torch.int32)}
    def o():
        hz = torch.zeros(N,4,dtype=torch.int32)
        for k,(dx,dz) in enumerate([(0,1),(1,0),(0,-1),(-1,0)]):
            nx = torch.clamp(env['x']+dx,0,5); nz = torch.clamp(env['z']+dz,0,5)
            hz[:,k] = ((env['haz'][:,:,0]==nx[:,None])&(env['haz'][:,:,1]==nz[:,None])).any(1).int()
        return torch.stack([env['x'].float()/5, env['z'].float()/5,
                            env['gx'].float()/5, env['gz'].float()/5,
                            hz[:,0].float(), hz[:,1].float(), hz[:,2].float(), hz[:,3].float()],1)
    def step(a):
        for k,(dx,dz) in enumerate([(0,1),(1,0),(0,-1),(-1,0)]):
            m=a==k
            env['x']=torch.where(m,(env['x']+dx).clamp(0,5),env['x'])
            env['z']=torch.where(m,(env['z']+dz).clamp(0,5),env['z'])
        hit = ((env['haz'][:,:,0]==env['x'][:,None])&(env['haz'][:,:,1]==env['z'][:,None])).any(1)
        rch = (env['x']==env['gx'])&(env['z']==env['gz'])
        r = rch.float()*2.0 + (~hit & ~rch).float()*-0.03 + hit.float()*-1.0
        env['steps'] += 1
        done = hit | rch | (env['steps']>=40)
        return r, done, rch
    def reset(done):
        n=int(done.sum())
        if n==0: return
        env['x'][done]=torch.randint(0,6,(n,),generator=g); env['z'][done]=torch.randint(0,6,(n,),generator=g)
        env['gx'][done]=torch.randint(0,6,(n,),generator=g); env['gz'][done]=torch.randint(0,6,(n,),generator=g)
        env['haz'][done]=torch.randint(0,6,(n,3,2),generator=g)
        env['steps'][done]=0
    env['x']=torch.randint(0,6,(N,),generator=g); env['z']=torch.randint(0,6,(N,),generator=g)
    env['gx']=torch.randint(0,6,(N,),generator=g); env['gz']=torch.randint(0,6,(N,),generator=g)
    env['haz']=torch.randint(0,6,(N,3,2),generator=g)
    env['o']=o; env['step']=step; env['reset']=reset
    return env
''', main="""env=make_env(2000,'cpu'); net,rate=ppo_train(env,8,4,N=2000,iters=50)
print(f"[[KQ]] dodge_terrain succRate={rate:.3f}"); torch.save(net.state_dict(),'/kaggle/working/dodge_terrain.pt')"""),

 # 3) Movement Dodge (timing): track co gap, phai nhay dung luc
 'dodge_movement': dict(title="RLSteve Dodge Movement", obs=3, act=3, env=r'''
def make_env(N, dev, seed=13):
    g = torch.Generator(device='cpu').manual_seed(seed)
    env = {'x': torch.zeros(N,dtype=torch.int32), 'speed': torch.ones(N,dtype=torch.int32),
           'steps': torch.zeros(N,dtype=torch.int32)}
    GAPS = torch.tensor([3,6,9])
    def inGap(x): return (GAPS[:,None]==x[None,:]).any(0)
    def o():
        next_gap = torch.full((N,), 12, dtype=torch.int32)
        for gp in [3,6,9]:
            next_gap = torch.where(env['x'] <= gp, gp, next_gap)
        return torch.stack([env['x'].float()/12, next_gap.float()/12, env['speed'].float()],1)
    def step(a):
        run = a==0; jump = a==1; slow = a==2
        env['speed'] = torch.where(slow, torch.ones_like(env['speed']),
                                   torch.where(run, 2*torch.ones_like(env['speed']), env['speed']))
        step_dist = torch.where(slow, torch.ones_like(env['speed']), env['speed'])
        fall = (~jump) & inGap(env['x'])
        cleared = jump & inGap(env['x'])
        nxt = env['x'] + step_dist
        env['x'] = torch.where(cleared | (~inGap(env['x'])), nxt, env['x'])
        env['x'] = torch.clamp(env['x'],0,12)
        rch = env['x'] >= 12
        r = rch.float()*2.0 + cleared.float()*1.0 + jump.float()*-0.01
        env['steps'] += 1
        done = fall | rch | (env['steps']>=50)
        return r, done, rch
    def reset(done):
        n=int(done.sum())
        if n==0: return
        env['x'][done]=0; env['speed'][done]=1; env['steps'][done]=0
    env['o']=o; env['step']=step; env['reset']=reset
    return env
''', main="""env=make_env(2000,'cpu'); net,rate=ppo_train(env,3,3,N=2000,iters=50)
print(f"[[KQ]] dodge_movement succRate={rate:.3f}"); torch.save(net.state_dict(),'/kaggle/working/dodge_movement.pt')"""),
}

if __name__ == '__main__':
    which = sys.argv[1:] or list(B3.keys())
    for s in which:
        sf.build_and_push(s, B3[s])
    print("pushed phase1 dodge:", which)