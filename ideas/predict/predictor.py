"""
Idea 2: when a neighbour's message is late, predict what it would say now instead of reusing it.

Two predictors:
  * physics (predict_obs): moves the 5-number observation in an old message forward in time with
    simple kinematics (speed += accel * age, gap += relative speed * age). No training.
  * learned (MessagePredictor): a small network that turns a NeurComm message from k steps ago
    (observation + policy + LSTM hidden state, 73 numbers) into a guess of the message now. It also
    sees the receiver's own observation now and k steps ago, which is local information it has.
    Trained by ideas/predict/train_predictor.py on clean NeurComm drives.
"""
import numpy as np

MAX_AGE = 10        # the learned predictor is trained for ages 1..10 steps; older messages are clamped


def predict_obs(env, s, k, vdiff=5.0):
    """The neighbour's 5-number observation (see mpi/platoon_mpi.local_state), k steps later,
    assuming it keeps its acceleration and its own front car keeps its speed."""
    v = s[0] * env.v_star + env.v_star
    v_rel = s[1] * vdiff                                  # front car speed minus own speed
    u = s[4] * env.u_max
    h = s[3] * env.h_star + env.h_star - v_rel * env.dt   # undo the one-step look-ahead in h_state
    tau = k * env.dt
    v_new = max(0.0, v + u * tau)
    v_lead = v + v_rel
    h_new = h + (v_rel - 0.5 * u * tau) * tau
    v_state = (v_new - env.v_star) / env.v_star
    vdiff_state = np.clip((v_lead - v_new) / vdiff, -2, 2)
    vhdiff_state = np.clip((env.ovm.get_vh(h_new) - v_new) / vdiff, -2, 2)
    h_state = (h_new + (v_lead - v_new) * env.dt - env.h_star) / env.h_star
    return np.array([v_state, vdiff_state, vhdiff_state, h_state, s[4]])


def features(old, own_now, own_old, k, front):
    """Network input: old message (73) + own observation now and then (5 + 5) + age + side."""
    return np.concatenate([old['s'], old['p'], old['h'], own_now, own_old,
                           [min(k, MAX_AGE) / MAX_AGE, 1.0 if front else 0.0]]).astype(np.float32)


def build_net(n_in, n_out, n_hidden=128):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Linear(n_hidden, n_hidden), nn.ReLU(),
                         nn.Linear(n_hidden, n_out))


class MessagePredictor:
    def __init__(self, path):
        import torch
        self.torch = torch
        ck = torch.load(path, map_location='cpu')
        self.n_s, self.n_a, self.n_h = ck['n_s'], ck['n_a'], ck['n_h']
        self.net = build_net(ck['n_in'], ck['n_out'])
        self.net.load_state_dict(ck['state'])
        self.net.eval()

    def __call__(self, old, own_now, own_old, k, front):
        """The predicted message now (same keys as the old one)."""
        x = self.torch.from_numpy(features(old, own_now, own_old, k, front)).unsqueeze(0)
        with self.torch.no_grad():
            delta = self.net(x)[0].numpy()
        flat = np.concatenate([old['s'], old['p'], old['h']]) + delta
        s, p, h = np.split(flat, [self.n_s, self.n_s + self.n_a])
        p = np.clip(p, 1e-6, None)
        out = dict(old)
        out.update({'s': s, 'p': p / p.sum(), 'h': np.clip(h, -1, 1)})
        return out
