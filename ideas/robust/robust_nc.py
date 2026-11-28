"""
Idea 3: robust NeurComm. Same network as NeurComm, but during training the V2V messages are late
or lost, exactly the way they are on MPI with --delay / --drop and the "last value" fallback:

  * a car's own observation uses the front car's speed from the newest beacon it has (or its own
    speed if it has none yet), like mpi/platoon_mpi.py does;
  * each neighbour message (observation, last policy, last hidden state) is the newest one
    received, or the "silent" message (zeros, uniform policy) if none has arrived yet.

Each episode (training and the test episode after it) draws one fault setting:
clean (25%), every message d steps late with d in 1..10 (40%), or each message lost with
probability q in [0.1, 0.6] (35%).

The weights have the same shape as NeurComm's, so the MPI cars run a robust model unchanged
(mpi/platoon_mpi.py --nc-runs <run folder>).
"""
import numpy as np
import torch
import torch.nn.functional as F

from agents.policies import NCMultiAgentPolicy
from agents.utils import batch_to_seq
from envs.cacc_env import CACCEnv

NONE = -1     # no message received yet


class FaultProcess:
    """Message ages for one episode: state_age[t, i, j] = how old the newest message from j that
    i has at step t is (NONE if none), beacon_age[t, i] the same for i's front car (or leader)."""

    def __init__(self, n_agent, neighbor_mask, T, seed, p_clean=0.25, p_delay=0.40, max_delay=10,
                 drop_range=(0.1, 0.6)):
        self.n, self.mask, self.T = n_agent, neighbor_mask, T
        self.rng = np.random.default_rng(seed)
        self.p_clean, self.p_delay, self.max_delay, self.drop_range = p_clean, p_delay, max_delay, drop_range
        self.fixed = None
        self.new_episode()

    def set_fixed(self, mode, value=0):
        """Use one fault setting for every episode (for tests): ('clean'|'delay'|'drop', value)."""
        self.fixed = (mode, value)
        self.new_episode()

    def _ages(self, shape, delivered):
        """Ages from a delivered[t, ...] mask (newest delivered message, NONE before the first)."""
        ages = np.full(shape, NONE)
        last = np.full(shape[1:], NONE)
        for t in range(shape[0]):
            last = np.where(delivered[t], t, last)
            ages[t] = np.where(last >= 0, t - last, NONE)
        return ages

    def new_episode(self):
        T, n = self.T + 2, self.n
        if self.fixed is not None:
            mode, value = self.fixed
        else:
            u = self.rng.random()
            if u < self.p_clean:
                mode, value = 'clean', 0
            elif u < self.p_clean + self.p_delay:
                mode, value = 'delay', int(self.rng.integers(1, self.max_delay + 1))
            else:
                mode, value = 'drop', float(self.rng.uniform(*self.drop_range))
        self.mode, self.value = mode, value
        if mode == 'clean':
            self.state_age = np.zeros((T, n, n), dtype=int)
            self.beacon_age = np.zeros((T, n), dtype=int)
        elif mode == 'delay':
            ts = np.arange(T)
            a = np.where(ts >= value, value, NONE)
            self.state_age = np.broadcast_to(a[:, None, None], (T, n, n)).copy()
            self.beacon_age = np.broadcast_to(a[:, None], (T, n)).copy()
        else:
            self.state_age = self._ages((T, n, n), self.rng.random((T, n, n)) >= value)
            self.beacon_age = self._ages((T, n), self.rng.random((T, n)) >= value)


class RobustCACCEnv(CACCEnv):
    """CACC where each car knows its front car's speed only from the newest beacon received: both
    its observation and its OVM acceleration use that speed, as on MPI."""
    faults = None

    def _beacon_speed(self, i):
        a = 0 if self.faults is None else self.faults.beacon_age[self.t, i]
        if a == NONE:
            return self.vs_cur[i]               # no beacon yet: MPI falls back to the car's own speed
        return self.vs[self.t - a][i - 1] if i else self.v0s[self.t - a]

    def _get_accel(self, i, alpha, beta):
        return self.ovm.get_accel(self.vs_cur[i], self._beacon_speed(i), self.hs_cur[i], alpha, beta)

    def _get_veh_state(self, i_veh):
        a = 0 if self.faults is None else self.faults.beacon_age[self.t, i_veh]
        if a == 0:
            return super()._get_veh_state(i_veh)
        v = self.vs_cur[i_veh]
        v_lead = self._beacon_speed(i_veh)
        v_state = (v - self.v_star) / self.v_star
        vdiff_state = np.clip((v_lead - v) / 5.0, -2, 2)
        vhdiff_state = np.clip((self.ovm.get_vh(self.hs_cur[i_veh]) - v) / 5.0, -2, 2)
        h_state = (self.hs_cur[i_veh] + (v_lead - v) * self.dt - self.h_star) / self.h_star
        return np.array([v_state, vdiff_state, vhdiff_state, h_state, self.us_cur[i_veh] / self.u_max])


class RobustNCPolicy(NCMultiAgentPolicy):
    """NeurComm whose neighbour messages come from the fault process. Messages that are not fresh
    are the values sent at that earlier step (stored during acting, no gradient through them)."""
    env = None
    faults = None

    def _reset(self):
        super()._reset()
        self.hist = {}
        if self.faults is not None:
            self.faults.new_episode()

    def _run_comm_layers(self, obs, dones, fps, states):
        T = obs.shape[0]
        t0 = self.env.t if T == 1 else self.env.t - T      # acting: one step; training: the last batch
        acting = T == 1
        obs, dones, fps = batch_to_seq(obs), batch_to_seq(dones), batch_to_seq(fps)
        h, c = torch.chunk(states, 2, dim=1)
        silent = (torch.zeros(self.n_s), torch.ones(self.n_a) / self.n_a, torch.zeros(self.n_h))
        outputs = []
        for k, (x, p, done) in enumerate(zip(obs, fps, dones)):
            t = t0 + k
            x, p = x.squeeze(0), p.squeeze(0)
            if acting:
                self.hist[t] = (x.detach(), p.detach(), h.detach())
                self.hist.pop(t - 2 * self.n_step - 12, None)
            ages = self.faults.state_age[t]
            next_h, next_c = [], []
            for i in range(self.n_agent):
                js = np.where(self.neighbor_mask[i])[0]
                if len(js):
                    xs, ps, ms = [], [], []
                    for j in js:
                        a = ages[i, j]
                        if a == 0:
                            msg = (x[j], p[j], h[j])
                        elif a == NONE or (t - a) not in self.hist:
                            msg = silent
                        else:
                            old = self.hist[t - a]
                            msg = (old[0][j], old[1][j], old[2][j])
                        xs.append(msg[0])
                        ps.append(msg[1])
                        ms.append(msg[2])
                    s_i = torch.cat([F.relu(self.fc_x_layers[i](torch.cat([x[i]] + xs).unsqueeze(0))),
                                     F.relu(self.fc_p_layers[i](torch.cat(ps).unsqueeze(0))),
                                     F.relu(self.fc_m_layers[i](torch.cat(ms).unsqueeze(0)))], dim=1)
                else:
                    s_i = F.relu(self.fc_x_layers[i](x[i].unsqueeze(0)))
                h_i, c_i = h[i].unsqueeze(0) * (1 - done), c[i].unsqueeze(0) * (1 - done)
                next_h_i, next_c_i = self.lstm_layers[i](s_i, (h_i, c_i))
                next_h.append(next_h_i)
                next_c.append(next_c_i)
            h, c = torch.cat(next_h), torch.cat(next_c)
            outputs.append(h.unsqueeze(0))
        outputs = torch.cat(outputs)
        return outputs.transpose(0, 1), torch.cat([h, c], dim=1)


def make_robust(env, model, seed):
    """Turn a freshly built CACCEnv + MA2C_NC into the robust versions (same weights, same optimizer)."""
    faults = FaultProcess(env.n_agent, env.neighbor_mask, env.T, seed)
    env.__class__ = RobustCACCEnv
    env.faults = faults
    model.policy.__class__ = RobustNCPolicy
    model.policy.env, model.policy.faults = env, faults
    model.policy.hist = {}
    return faults
