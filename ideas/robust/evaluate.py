"""
Compares robust NeurComm (idea 3) with normal NeurComm trained on the same seeds.

    python ideas/robust/evaluate.py

Runs in the fault emulation of robust_nc.py (for delays it gives the same actions and rewards as
the MPI runs step for step; lost messages use the same rule but their own random draws):
  * no faults: 50 test seeds 100000..100490 (the report's evaluation seeds), best checkpoints;
  * delay 0.1..1 s and loss 10..50% with the "last value" fallback: 10 test seeds 100000..100090.
Writes ideas/results/robust_eval.csv.
"""
import csv
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
OUT = os.path.join(REPO, 'ideas', 'results')
SEEDS = [12, 13, 14]
# (name, training seeds): normal NeurComm, robust from scratch, and our best NeurComm (seed 13)
# fine-tuned 30k more steps with faults (ft_robust) or without (ft_control)
MODELS = [('normal', SEEDS), ('robust', SEEDS), ('ft_robust', [21, 22, 23]), ('ft_control', [21, 22, 23]),
          ('ft_robust_lr5e-05', [21, 22, 23]), ('ft_control_lr5e-05', [21, 22, 23])]
CLEAN = [100000 + 10 * k for k in range(50)]
FAULTY = [100000 + 10 * k for k in range(10)]
FAULTS = [('delay', d) for d in (1, 2, 3, 5, 10)] + [('drop', q) for q in (0.1, 0.2, 0.3, 0.5)]


def run_dir(kind, seed):
    if kind == 'normal':
        return os.path.join(REPO, 'demo', 'repro', 'nc_alpha0.9_seed%d' % seed, 'ma2c_nc_catchup')
    if kind == 'robust':
        return os.path.join(HERE, 'runs', 'seed%d' % seed, 'ma2c_nc_catchup')
    return os.path.join(HERE, 'runs', '%s_seed%d' % (kind, seed), 'ma2c_nc_catchup')


def evaluate(job):
    kind, seed, mode, value, test_seeds = job
    logging.disable(logging.INFO)
    import torch
    torch.set_num_threads(1)
    import main
    from simulator.controllers import load_model, read_config
    from robust_nc import make_robust
    run = run_dir(kind, seed)
    config = read_config(run)
    env = main.init_env(config['ENV_CONFIG'])
    env.name, env.train_mode = 'catchup', False
    env.init_test_seeds(test_seeds)
    model = load_model(env, config, run)
    faults = make_robust(env, model, 0)
    out = []
    for k, s in enumerate(test_seeds):
        faults.rng = np.random.default_rng([s, 99])       # same lost messages for every model
        faults.set_fixed(mode, value)
        ob = env.reset(test_ind=k)
        model.reset()
        done, rewards = True, []
        while True:
            pi = model.forward(ob, done, env.get_fingerprint())
            env.update_fingerprint(pi)
            ob, _, done, g = env.step([int(np.argmax(p)) for p in pi])
            rewards.append(g)
            if done:
                break
        out.append((float(np.mean(rewards)), bool(env.collision)))
    return job[:4], out


def main_():
    jobs = [(kind, seed, 'clean', 0, CLEAN) for kind, seeds in MODELS for seed in seeds]
    jobs += [(kind, seed, m, v, FAULTY) for kind, seeds in MODELS for seed in seeds for m, v in FAULTS]
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(evaluate, jobs))
    rows = []
    for (kind, seed, mode, value), out in results:
        rows.append({'model': kind, 'train_seed': seed, 'fault': mode, 'value': value, 'test_seeds': len(out),
                     'mean_reward': round(float(np.mean([r for r, _ in out])), 2),
                     'collisions': sum(c for _, c in out)})
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'robust_eval.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', path)
    cols = [('clean', 0)] + FAULTS
    print('%-18s' % 'model' + ''.join('%11s' % ('%s %s' % (m, v) if m != 'clean' else 'no faults') for m, v in cols))
    for kind, seeds in MODELS:
        for seed in seeds:
            cells = {(r['fault'], r['value']): r for r in rows if r['model'] == kind and r['train_seed'] == seed}
            print('%-18s' % ('%s s%d' % (kind, seed)) + ''.join(
                '%11s' % ('%.1f%s' % (cells[c]['mean_reward'], '*' * min(cells[c]['collisions'], 3))) for c in cols))
    print('(* = a collision, one star per crashed test seed, max 3)')


if __name__ == '__main__':
    main_()
