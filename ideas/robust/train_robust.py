"""
Trains robust NeurComm (idea 3, see robust_nc.py). Same as `main.py train`, with the same config as
our best NeurComm (demo/repro/nc_alpha0.9_seed13: spatial discount 0.9, 60k steps), only the env and
the policy are swapped for the robust versions.

    python ideas/robust/train_robust.py --seed 13          # -> ideas/robust/runs/seed13/ma2c_nc_catchup
    python ideas/robust/train_robust.py --check            # clean mode must equal normal NeurComm

The run folder looks like a normal one, so the MPI cars load it with --nc-runs ideas/robust/runs/seed13.
"""
import argparse
import configparser
import logging
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import main  # noqa: E402
from utils import Counter, Trainer, init_dir, init_log  # noqa: E402
from robust_nc import make_robust  # noqa: E402

BASE_INI = os.path.join(REPO, 'demo', 'repro', 'nc_alpha0.9_seed13', 'ma2c_nc_catchup', 'data',
                        'ma2c_nc_catchup.ini')


def check():
    """With the fault process fixed to clean, the robust policy must act exactly like NeurComm."""
    from simulator.controllers import load_model, read_config
    run = os.path.dirname(os.path.dirname(BASE_INI))
    config = read_config(run)
    envs, models = [], []
    for robust in (False, True):
        env = main.init_env(config['ENV_CONFIG'])
        env.name, env.train_mode = 'catchup', False
        env.init_test_seeds([100000])
        model = load_model(env, config, run)
        if robust:
            make_robust(env, model, 0).set_fixed('clean')
        envs.append(env)
        models.append(model)
    obs = [e.reset(test_ind=0) for e in envs]
    for m in models:
        m.reset()
    done, worst = True, 0.0
    for t in range(600):
        pis = []
        for e, m, ob in zip(envs, models, obs):
            pis.append(m.forward(ob, done, e.get_fingerprint()))
            e.update_fingerprint(pis[-1])
        worst = max(worst, float(np.max(np.abs(np.array(pis[0]) - np.array(pis[1])))))
        acts = [int(np.argmax(p)) for p in pis[0]]
        steps = [e.step(acts) for e in envs]
        obs = [s[0] for s in steps]
        done = steps[0][2]
        assert len(envs[1].vs) == envs[1].t + 1
        if done:
            break
    print('clean robust vs normal NeurComm: largest policy difference over %d steps = %.2e' % (t + 1, worst))
    # a delayed episode must run and differ
    make_robust(envs[0], models[0], 0).set_fixed('delay', 5)
    ob = envs[0].reset(test_ind=0)
    models[0].reset()
    pi = models[0].forward(ob, True, envs[0].get_fingerprint())
    print('delay mode runs, first policy', np.round(np.array(pi[0]), 3))


def train(seed, total_step):
    base = os.path.join(HERE, 'runs', 'seed%d' % seed, 'ma2c_nc_catchup')
    os.makedirs(os.path.dirname(base), exist_ok=True)
    dirs = init_dir(base)
    init_log(dirs['log'])
    config = configparser.ConfigParser()
    config.read(BASE_INI)
    config['ENV_CONFIG']['seed'] = str(seed)
    config['TRAIN_CONFIG']['total_step'] = str(total_step)
    with open(os.path.join(dirs['data'], 'ma2c_nc_catchup.ini'), 'w') as f:
        config.write(f)
    env = main.init_env(config['ENV_CONFIG'])
    counter = Counter(total_step, int(config.getfloat('TRAIN_CONFIG', 'test_interval')),
                      int(config.getfloat('TRAIN_CONFIG', 'log_interval')))
    model = main.init_agent(env, config['MODEL_CONFIG'], total_step, seed)
    make_robust(env, model, seed)
    from torch.utils.tensorboard.writer import SummaryWriter
    writer = SummaryWriter(dirs['log'], flush_secs=10000)
    Trainer(env, model, counter, writer, output_path=dirs['data'], model_dir=dirs['model']).run()
    model.save(dirs['model'], counter.cur_step)
    writer.close()
    print('done: %s' % base)


class PeriodicTrainer(Trainer):
    """Saves a checkpoint every `every` steps (after the test episode), instead of only the best one."""
    every = 3000

    def _save_if_best(self, test_reward, global_step):
        if global_step // self.every > getattr(self, '_saved', 0):
            self._saved = global_step // self.every
            self.model.save(self.periodic_dir, global_step)


def finetune(seed, total_step, faults, init_from, lr=None):
    """Continue training a trained NeurComm (weights + optimizer) for total_step more steps,
    with faults (robust) or without (control). Checkpoints every 3000 steps go to model/periodic/;
    ideas/robust/pick_checkpoint.py picks one on validation seeds."""
    name = 'ft_%s%s_seed%d' % ('robust' if faults else 'control', '_lr%g' % lr if lr else '', seed)
    base = os.path.join(HERE, 'runs', name, 'ma2c_nc_catchup')
    os.makedirs(os.path.dirname(base), exist_ok=True)
    dirs = init_dir(base)
    init_log(dirs['log'])
    config = configparser.ConfigParser()
    config.read(BASE_INI)
    config['ENV_CONFIG']['seed'] = str(seed)
    config['TRAIN_CONFIG']['total_step'] = str(total_step)
    if lr:
        config['MODEL_CONFIG']['lr_init'] = str(lr)
    with open(os.path.join(dirs['data'], 'ma2c_nc_catchup.ini'), 'w') as f:
        config.write(f)
    env = main.init_env(config['ENV_CONFIG'])
    counter = Counter(total_step, int(config.getfloat('TRAIN_CONFIG', 'test_interval')),
                      int(config.getfloat('TRAIN_CONFIG', 'log_interval')))
    model = main.init_agent(env, config['MODEL_CONFIG'], total_step, seed)
    assert model.load(os.path.join(init_from, 'model', 'best', ''), train_mode=True)
    if lr:      # loading the optimizer state brings back the old rate, and 'constant' never resets it
        for group in model.optimizer.param_groups:
            group['lr'] = lr
    periodic = os.path.join(dirs['model'], 'periodic', '')
    os.makedirs(periodic, exist_ok=True)
    model.save(periodic, 0)                       # the starting model is a candidate too
    if faults:
        make_robust(env, model, seed)
    from torch.utils.tensorboard.writer import SummaryWriter
    writer = SummaryWriter(dirs['log'], flush_secs=10000)
    trainer = PeriodicTrainer(env, model, counter, writer, output_path=dirs['data'], model_dir=dirs['model'])
    trainer.periodic_dir = periodic
    trainer.run()
    model.save(periodic, counter.cur_step)
    writer.close()
    print('done: %s' % base)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=13)
    ap.add_argument('--steps', type=int, default=60000)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--finetune', choices=['robust', 'control'], default=None,
                    help='continue from our best NeurComm (seed 13) with or without faults')
    ap.add_argument('--lr', type=float, default=None, help='fine-tuning learning rate (default: the config\'s)')
    a = ap.parse_args()
    logging.disable(logging.INFO)
    torch.set_num_threads(1)
    if a.check:
        check()
    elif a.finetune:
        finetune(a.seed, a.steps, a.finetune == 'robust', os.path.dirname(os.path.dirname(BASE_INI)), a.lr)
    else:
        train(a.seed, a.steps)
