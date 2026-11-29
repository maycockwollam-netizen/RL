#!/usr/bin/env python3
"""Build the PPO Level-2 Kaggle notebook from the local train_ppo.py source."""
import json

SRC = open('/workspace/skillenv/train_ppo.py').read().split("if __name__")[0]

cells = [
    {
        "cell_type": "markdown", "metadata": {}, "source": [
            "# RLSteve Level 2 — PPO (gỗ → sắt → kim cương)\n",
            "PPO (MLP) train trong simple-env vectorized: khai thác gỗ/đá/than/quặng sắt/kim cương,\n",
            "lò nung (SMELT cần than), leo tới CUỐC KIM CƯƠNG. Hàng nghìn env song song trên GPU."
        ]
    },
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [SRC]},
    {"cell_type": "markdown", "metadata": {}, "source": ["## Train on GPU"]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "import torch, time, os\n"
        "print('device:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())\n"
        "t0 = time.time()\n"
        "net, hist = train(num_envs=2048, steps=4096, iterations=250, lr=3e-4,\n"
        "                  log_every=25, device='cuda')\n"
        "print('train xong trong', round(time.time()-t0,1), 's')\n"
        "os.makedirs('/kaggle/working', exist_ok=True)\n"
        "torch.save(net.state_dict(), '/kaggle/working/ppo_level2.pt')\n"
        "with open('/kaggle/working/ppo_hist.json','w') as f:\n"
        "    json.dump(hist, f, indent=2)\n"
        "print('final pickRate:', hist[-1]['pick_rate'] if hist else 'n/a')"
    ]},
    {"cell_type": "markdown", "metadata": {}, "source": ["## Eval (greedy, nhiều trial độc lập)"]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "import torch, random\n"
        "def eval_greedy(net, trials=2000, max_steps=400):\n"
        "    env = Env(1, 'cuda')\n"
        "    ok = 0\n"
        "    for _ in range(trials):\n"
        "        env._apply(env._world_ids())\n"
        "        for t in range(max_steps):\n"
        "            obs = env.obs().float()\n"
        "            with torch.no_grad():\n"
        "                logits, _ = net(obs)\n"
        "            act = logits.argmax(dim=1)\n"
        "            r, done = env.step(act)\n"
        "            if done.item():\n"
        "                ok += int((env.tools['diamondpick']>0).item())\n"
        "                break\n"
        "            env._reset_done(done)\n"
        "    return ok, trials\n"
        "ok, n = eval_greedy(net)\n"
        "print(f'GREEDY eval: {ok}/{n} = {ok/n*100:.1f}%')"
    ]},
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

with open('/workspace/skillenv/rlsteve_ppo_level2.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
print("notebook written, cells:", len(cells))