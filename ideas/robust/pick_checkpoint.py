"""
Picks one checkpoint per fine-tuning run (ideas/robust/runs/ft_*), the same way for robust and
control runs: the best mean reward on 5 validation seeds (90000..90040, never used for testing)
over no faults, 0.3 / 0.5 / 1 s delay and 30% loss. Copies it to model/best/.

    python ideas/robust/pick_checkpoint.py
"""
import glob
import logging
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
VAL_SEEDS = [90000 + 10 * k for k in range(5)]
VAL_FAULTS = [('clean', 0), ('delay', 3), ('delay', 5), ('delay', 10), ('drop', 0.3)]


def score(job):
    run, step = job
    logging.disable(logging.INFO)
    import torch
    torch.set_num_threads(1)
    import main
    from simulator.controllers import read_config
    from robust_nc import make_robust
    config = read_config(run)
    env = main.init_env(config['ENV_CONFIG'])
    env.name, env.train_mode = 'catchup', False
    env.init_test_seeds(VAL_SEEDS)
    model = main.init_agent(env, config['MODEL_CONFIG'], 0, 0)
    assert model.load(os.path.join(run, 'model', 'periodic', ''), global_step=step)
    faults = make_robust(env, model, 0)
    rewards = []
    for mode, value in VAL_FAULTS:
        for k, s in enumerate(VAL_SEEDS):
            faults.rng = np.random.default_rng([s, 98])
            faults.set_fixed(mode, value)
            ob = env.reset(test_ind=k)
            model.reset()
            done, rs = True, []
            while True:
                pi = model.forward(ob, done, env.get_fingerprint())
                env.update_fingerprint(pi)
                ob, _, done, g = env.step([int(np.argmax(p)) for p in pi])
                rs.append(g)
                if done:
                    break
            rewards.append(np.mean(rs))
    return run, step, float(np.mean(rewards))


def main_():
    runs = sorted(glob.glob(os.path.join(HERE, 'runs', 'ft_*', 'ma2c_nc_catchup')))
    if '--all' not in sys.argv:          # runs that already have a pick are skipped
        runs = [r for r in runs if not glob.glob(os.path.join(r, 'model', 'best', '*.pt'))]
    jobs = [(run, int(os.path.basename(f).split('-')[1].split('.')[0]))
            for run in runs for f in glob.glob(os.path.join(run, 'model', 'periodic', 'checkpoint-*.pt'))]
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(score, jobs))
    for run in runs:
        mine = sorted((step, s) for r, step, s in results if r == run)
        step, best = max(mine, key=lambda x: x[1])
        best_dir = os.path.join(run, 'model', 'best')
        shutil.rmtree(best_dir, ignore_errors=True)
        os.makedirs(best_dir)
        # the loader ignores step 0 (the unchanged starting model), so that one is stored as step 1
        shutil.copy(os.path.join(run, 'model', 'periodic', 'checkpoint-%d.pt' % step),
                    os.path.join(best_dir, 'checkpoint-%d.pt' % max(step, 1)))
        name = run.split(os.sep)[-2]
        print('%-22s picked step %5d (validation %.1f)   all: %s' % (
            name, step, best, '  '.join('%d:%.0f' % x for x in mine)))


if __name__ == '__main__':
    main_()
