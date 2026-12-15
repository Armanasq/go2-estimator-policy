"""Step 2 (PREREG): go2-rl's train.py, unchanged, with go2_env.Go2Joystick replaced by EkfJoystick, which adds a fitted EKF
velocity-error model to the policy's linear-velocity observation when env option `linvel_err` is given:
  e = g (G [vx, vy, |v_xy|] + c) + r,   r_k = phi r_{k-1} + a s w_k   (per axis, every 20 ms policy step)
  per episode g ~ U(g_lo, g_hi), a ~ U(a_lo, a_hi); r starts from its stationary distribution N(0, (a s)^2 / (1 - phi^2)).
Without `linvel_err` the environment is go2_env's (same code path). Runs are written to this repo's runs/<name>/.
usage: GO2_NAV_SIM=... CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python train_ekf.py --name X --env '{... "linvel_err": {...}}' ..."""
import json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
RL = HERE / 'third_party' / 'go2-rl'
sys.path.insert(0, str(RL))
import train as T  # noqa: E402            (go2-rl train.py: imports jax, go2_env, brax)
import go2_env  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402

go2_env.DEFAULTS.setdefault('linvel_err', None)


class EkfJoystick(go2_env.Go2Joystick):
    def __init__(self, **cfg):
        super().__init__(**cfg)
        le = self.cfg['linvel_err']
        self.le = None
        if le:
            m = json.loads((HERE / le['model']).read_text())
            self.le = dict(G=jp.array(m['G']), c=jp.array(m['c']), phi=jp.array(m['phi']), s=jp.array(m['s']),
                           sd0=jp.array(m['s']) / jp.sqrt(1 - jp.array(m['phi']) ** 2), g=tuple(le['g']), a=tuple(le['a']))

    def _mean_err(self, d, g):
        lin = go2_env.quat_rotate_inv(d.qpos[3:7], d.qvel[:3])
        f = jp.array([lin[0], lin[1], jp.linalg.norm(lin[:2])])
        return g * ((self.le['G'] * f).sum(1) + self.le['c'])      # not a matmul, because GPU TF32 rounds G @ f (smoke T2a)

    def reset(self, rng):
        st = super().reset(rng)
        if self.le is None:
            return st
        k1, k2, k3 = jax.random.split(jax.random.fold_in(rng, 0xE6F), 3)     # own stream: go2_env's draws unchanged
        info = dict(st.info)
        info['ve_g'] = jax.random.uniform(k1, (), minval=self.le['g'][0], maxval=self.le['g'][1])
        info['ve_a'] = jax.random.uniform(k2, (), minval=self.le['a'][0], maxval=self.le['a'][1])
        info['ve_r'] = info['ve_a'] * self.le['sd0'] * jax.random.normal(k3, (3,))
        obs = dict(st.obs)
        obs['state'] = obs['state'].at[:3].add(self._mean_err(st.pipeline_state, info['ve_g']) + info['ve_r'])
        return st.replace(info=info, obs=obs)

    def _obs(self, d, info, contact, foot_v_xy):
        out = super()._obs(d, info, contact, foot_v_xy)
        if self.le is None or 've_r' not in info:        # reset's first call: reset() adds the error itself
            return out
        k = jax.random.fold_in(info['rng'], 0xE6F)       # go2_env's stream stays untouched (smoke T3), and info['rng'] advances every step
        info['ve_r'] = self.le['phi'] * info['ve_r'] + info['ve_a'] * self.le['s'] * jax.random.normal(k, (3,))
        out['state'] = out['state'].at[:3].add(self._mean_err(d, info['ve_g']) + info['ve_r'])
        return out


go2_env.Go2Joystick = EkfJoystick
T.HERE = HERE                     # outputs to this repo's runs/, not the frozen copy

if __name__ == '__main__':
    assert json.loads(next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == '--env'), '{}')).get('obs_linvel', True)
    T.main()
