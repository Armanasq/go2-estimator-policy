"""The trained policy without JAX: export a brax checkpoint to a plain .npz, a numpy forward pass, and an adapter that runs
it inside module 16's evaluation harness (learning.rollout) on CPU MuJoCo with the repository's scene.xml.

Forward pass (brax 0.14.2, read in brax/training/networks.py make_policy_network and acme/running_statistics.normalize):
  x = (o - mean) / std        (observation normaliser, Welford statistics; no clipping in PPO's default)
  h = swish(W_i h + b_i)      for the three hidden layers (512, 256, 128); swish(z) = z sigmoid(z)
  y = W_4 h + b_4             (24 numbers: 12 means, 12 std parameters)
  deterministic action a = tanh(y[:12])
The adapter rebuilds the 48-number observation of go2_env from MuJoCo state, at 50 Hz, and returns the PD torque every 4 ms
tick (module 16's rollout calls the policy every 4 ms and holds the torque for two 2 ms physics steps)."""
import pathlib
import numpy as np

Q_HOME = np.tile([0.0, 0.9, -1.8], 4)


def export(pkl, npz, dtype=np.float64, compressed=False):
    """Run in .venv-rl (needs brax to unpickle). Writes the normaliser and layer weights as plain arrays. The parameters
    are float32 in training, so dtype=np.float32 stores the same numbers in half the space (checked: 0.0 difference
    in every array and in the policy output on run C's final checkpoint, REPORT step 10)."""
    import pickle
    ck = pickle.load(open(pkl, 'rb'))
    norm, pol = ck['params'][0], ck['params'][1]['params']
    arrs = dict(mean=np.asarray(norm.mean['state'], dtype), std=np.asarray(norm.std['state'], dtype))
    for i in range(4):
        arrs[f'W{i}'] = np.asarray(pol[f'hidden_{i}']['kernel'], dtype); arrs[f'b{i}'] = np.asarray(pol[f'hidden_{i}']['bias'], dtype)
    env = ck['env']
    arrs |= dict(kp=env['kp'], kd=env['kd'], action_scale=env['action_scale'], ctrl_dt=env['ctrl_dt'], pd_dt=env['pd_dt'],
                 step=ck['step'], obs_linvel=bool(env.get('obs_linvel', True)), obs_history=int(env.get('obs_history', 1)))
    (np.savez_compressed if compressed else np.savez)(npz, **arrs)
    return npz


class NumpyPolicy:
    def __init__(self, npz):
        z = np.load(npz)
        self.mean, self.std = z['mean'].astype(np.float64), z['std'].astype(np.float64)
        self.W = [z[f'W{i}'].astype(np.float64) for i in range(4)]; self.b = [z[f'b{i}'].astype(np.float64) for i in range(4)]
        self.kp, self.kd, self.scale = float(z['kp']), float(z['kd']), float(z['action_scale'])
        self.ctrl_dt, self.pd_dt = float(z['ctrl_dt']), float(z['pd_dt'])
        self.linvel = bool(z['obs_linvel']) if 'obs_linvel' in z.files else True      # D17 options; older exports: defaults
        self.H = int(z['obs_history']) if 'obs_history' in z.files else 1
        self.reset_obs()

    def reset_obs(self):
        self.hist = np.zeros((self.H, 48 if self.linvel else 45))

    def obs(self, d, last_act, cmd):
        """The policy's observation with this export's options (go2_env._obs without noise): call reset_obs() at the start
        of every episode."""
        o = observation(d, last_act, cmd)
        if not self.linvel:
            o = o[3:]
        if self.H == 1:
            return o
        self.hist = np.vstack([o[None], self.hist[:-1]])
        return self.hist.ravel()

    def __call__(self, obs):
        h = (np.asarray(obs, np.float64) - self.mean) / self.std
        for i in range(3):
            z = h @ self.W[i] + self.b[i]
            h = z / (1.0 + np.exp(-z))
        y = h @ self.W[3] + self.b[3]
        return np.tanh(y[..., :12])


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def observation(d, last_act, cmd):
    """go2_env._obs 'state' without noise: v_body, gyro, gravity_body, q - q_home, dq, last action, command."""
    R = quat_R(d.qpos[3:7])
    return np.concatenate([R.T @ d.qvel[:3], d.qvel[3:6], R.T @ np.array([0, 0, -1.0]), d.qpos[7:19] - Q_HOME, d.qvel[6:18],
                           last_act, cmd])


class HarnessController:
    """Callable for module 16's rollout(m, d, policy, ...): policy(o) is called every 4 ms with module 16's 42-number
    observation o; o[34:37] is the command. Our policy runs on its own observation from MuJoCo state every ctrl_dt and the
    PD torque is recomputed every call. `d` is the MjData the rollout steps (same object). `log` keeps actions and torques.
    Set `cmd_override` to feed a command that is not module 16's (e.g. a push test)."""

    def __init__(self, npz, d, log=False):
        self.pi = NumpyPolicy(npz); self.d = d
        self.every = round(self.pi.ctrl_dt / self.pi.pd_dt)
        self.k = 0; self.a = np.zeros(12); self.target = Q_HOME.copy(); self.log = [] if log else None

    def reset(self):
        self.k = 0; self.a = np.zeros(12); self.target = Q_HOME.copy(); self.pi.reset_obs()

    def __call__(self, o):
        d = self.d
        if d.time < 1e-9:            # module 16's rollout resets d to the settled stand at t = 0: start a new episode
            self.reset()
        if self.k % self.every == 0:
            cmd = np.asarray(o[34:37], float)
            self.a = self.pi(self.pi.obs(d, self.a, cmd))
            self.target = Q_HOME + self.pi.scale * self.a
        self.k += 1
        tau = self.pi.kp * (self.target - d.qpos[7:19]) - self.pi.kd * d.qvel[6:18]
        if self.log is not None:
            self.log.append((d.time, *self.a, *tau))
        return tau
