"""
Trains the learned message predictor for idea 2 (see ideas/predict/predictor.py).

    python ideas/predict/train_predictor.py

1. Records clean NeurComm drives (our best NeurComm, demo/repro/nc_alpha0.9_seed13) in the normal
   Python simulator on seeds 50000.. (far from the training seeds and from the 100000.. test seeds).
   For every car and step it keeps the message the car would send: observation, last policy and
   last LSTM hidden state.
2. Trains a small network: (neighbour's message from k steps ago, own observation now and then,
   k, front/behind) -> change of that message over the k steps.
3. Prints the error on held-out drives next to "reuse the old message" and saves
   ideas/predict/model/predictor.pt.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import logging  # noqa: E402
logging.disable(logging.INFO)

from envs.cacc_env import CACCEnv  # noqa: E402
from simulator.controllers import load_model, read_config  # noqa: E402
from predictor import MAX_AGE, build_net, predict_obs  # noqa: E402

NC_RUN = os.path.join(REPO, 'demo', 'repro', 'nc_alpha0.9_seed13', 'ma2c_nc_catchup')


def record(n_episodes, first_seed):
    config = read_config(NC_RUN)
    env = CACCEnv(config['ENV_CONFIG'])
    env.name, env.train_mode = 'catchup', False
    env.init_test_seeds(list(range(first_seed, first_seed + n_episodes)))
    model = load_model(env, config, NC_RUN)
    n_h = model.policy.n_h
    eps = []
    for e in range(n_episodes):
        ob = env.reset(test_ind=e)
        model.reset()
        done, rows = True, []
        while True:
            fp = env.get_fingerprint()
            h_prev = model.policy.states_fw[:, :n_h].numpy().copy()      # last hidden state of every car
            rows.append(np.concatenate([np.array(ob), np.array(fp), h_prev], axis=1))
            policy = model.forward(ob, done, fp)
            env.update_fingerprint(policy)
            ob, _, done, _ = env.step([int(np.argmax(p)) for p in policy])
            if done:
                break
        if not env.collision:
            eps.append(np.array(rows, dtype=np.float32))
        print('\rrecorded %d/%d drives' % (e + 1, n_episodes), end='', flush=True)
    print()
    T = min(len(x) for x in eps)
    return np.stack([x[:T] for x in eps]), env, n_h


def sample(E, n, rng, ages=None):
    """n random (receiver, neighbour, t, k) examples from the recorded drives E [ep, T, car, 73]."""
    n_ep, T, n_car, _ = E.shape
    ep = rng.integers(0, n_ep, n)
    i = rng.integers(0, n_car, n)
    side = rng.integers(0, 2, n)                           # 1: neighbour in front
    j = np.where(side == 1, i - 1, i + 1)
    ok = (j >= 0) & (j < n_car)
    ep, i, j, side = ep[ok], i[ok], j[ok], side[ok]
    k = rng.integers(1, MAX_AGE + 1, len(i)) if ages is None else np.full(len(i), ages)
    t = rng.integers(MAX_AGE, T, len(i))
    old, new = E[ep, t - k, j], E[ep, t, j]
    own_now, own_old = E[ep, t, i, :5], E[ep, t - k, i, :5]
    x = np.concatenate([old, own_now, own_old, (k / MAX_AGE)[:, None], side[:, None]], axis=1)
    return x.astype(np.float32), (new - old).astype(np.float32), old, new, k


def report(net, E, env, rng):
    print('held-out error (mean squared, lower is better):')
    print('  age    part   reuse old   physics   learned')
    for k in (1, 3, 5, 10):
        x, _, old, new, _ = sample(E, 20000, rng, ages=k)
        with torch.no_grad():
            pred = old + net(torch.from_numpy(x)).numpy()
        phys = np.array([predict_obs(env, o[:5], k) for o in old[:2000]])
        for name, sl in (('obs', slice(0, 5)), ('policy', slice(5, 9)), ('hidden', slice(9, 73))):
            reuse = np.mean((old[:, sl] - new[:, sl]) ** 2)
            learned = np.mean((pred[:, sl] - new[:, sl]) ** 2)
            p = '%9.5f' % np.mean((phys - new[:2000, :5]) ** 2) if name == 'obs' else '        -'
            print('  %3d  %7s   %9.5f %s %9.5f' % (k, name, reuse, p, learned))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=240)
    ap.add_argument('--iters', type=int, default=20000)
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    E, env, n_h = record(args.episodes, 50000)
    n_val = max(1, len(E) // 6)
    train, val = E[n_val:], E[:n_val]
    print('%d clean drives (%d for training, %d held out), %d steps each' % (len(E), len(train), len(val), E.shape[1]))
    x0, y0, *_ = sample(train, 10, rng)
    net = build_net(x0.shape[1], y0.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    for it in range(args.iters):
        x, y, *_ = sample(train, 1024, rng)
        loss = torch.mean((net(torch.from_numpy(x)) - torch.from_numpy(y)) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % 2000 == 0:
            print('  iter %d  loss %.5f' % (it + 1, loss.item()), flush=True)
    net.eval()
    report(net, val, env, np.random.default_rng(1))
    os.makedirs(os.path.join(HERE, 'model'), exist_ok=True)
    out = os.path.join(HERE, 'model', 'predictor.pt')
    torch.save({'state': net.state_dict(), 'n_in': x0.shape[1], 'n_out': y0.shape[1],
                'n_s': 5, 'n_a': 4, 'n_h': n_h}, out)
    print('saved %s' % out)


if __name__ == '__main__':
    main()
