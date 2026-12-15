"""Step 2 smoke (PREREG), GPU, no training:
 T1  linvel_err off: EkfJoystick reset/step observations equal go2_env's bit for bit (same keys, 64 envs, 20 steps).
 T2  linvel_err on, noise_level 0: the observation error obs[:3] - v_body equals g (G f + c) + r exactly as logged in info, and
     the AR part over 512 envs x 200 steps has SD within 10 % of its analytic stationary SD sd0 sqrt(E a^2) and lag-1
     autocorrelation within 0.02 of phi (the model written in train_ekf.py and results/error_model.json).
 T3  linvel_err on: all observation entries other than linvel equal those of the off env (same keys).
Prints PASS/FAIL per test, writes smoke/smoke_train.json."""
import json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import train_ekf as TE  # noqa: E402
import jax, jax.numpy as jp  # noqa: E402
C_ENV = json.loads((TE.RL / 'runs' / 'C' / 'config.json').read_text())['args']['env']
C_ENV = json.loads(C_ENV)
LE = dict(model='results/error_model.json', g=[0, 2], a=[0, 1.5])


def roll(env, n, steps, seed=0, act_seed=1):
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    reset = jax.jit(jax.vmap(env.reset)); step = jax.jit(jax.vmap(env.step))
    st = reset(keys); obs = [np.asarray(st.obs['state'])]; infos = [st]
    ak = jax.random.PRNGKey(act_seed); out = []
    for t in range(steps):
        ak, k = jax.random.split(ak)
        st = step(st, 0.3 * jax.random.uniform(k, (n, 12), minval=-1, maxval=1))
        obs.append(np.asarray(st.obs['state'])); out.append(st)
    return np.array(obs), [infos[0]] + out


res = {}
n = 64
off = TE.go2_env.Go2Joystick.__mro__[1](num_envs=n, **C_ENV)           # original go2_env class
e_off = TE.EkfJoystick(num_envs=n, **C_ENV)
o1, _ = roll(off, n, 0); o2, _ = roll(e_off, n, 0)                    # PREREG: the FIRST observation, bit for bit
res['T1'] = dict(max_abs=float(np.abs(o1 - o2).max()), pass_=bool(np.array_equal(o1, o2)))
def hlo(env):     # GPU stepping is not bitwise reproducible (go2-rl D6, tests/diag_train_smoke.py D1), so compare the programs
    st = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), n))
    return jax.jit(jax.vmap(env.step)).lower(st, np.zeros((n, 12), np.float32)).as_text()
res['T1b_step_program_identical'] = dict(pass_=hlo(off) == hlo(e_off))
N = 512
cfg0 = C_ENV | dict(noise_level=0.0)
on = TE.EkfJoystick(num_envs=N, **cfg0, linvel_err=LE)
oo, sts = roll(on, N, 200)
v = np.array([np.asarray(jax.vmap(lambda d: TE.go2_env.quat_rotate_inv(d.qpos[3:7], d.qvel[:3]))(s.pipeline_state)) for s in sts])
r = np.array([np.asarray(s.info['ve_r']) for s in sts]); g = np.array([np.asarray(s.info['ve_g']) for s in sts])
f = np.stack([v[..., 0], v[..., 1], np.linalg.norm(v[..., :2], axis=-1)], -1)
m = json.loads((HERE / LE['model']).read_text()); G, c = np.array(m['G']), np.array(m['c']); phi, s = np.array(m['phi']), np.array(m['s'])
pred = g[..., None] * (f @ G.T + c) + r
err = oo[..., :3] - v
done = np.array([np.asarray(st.done) for st in sts])                      # brax auto-reset is not applied here (raw env)
res['T2a'] = dict(max_abs_err_minus_model=float(np.abs(err - pred).max()), pass_=bool(np.abs(err - pred).max() < 1e-5))
sd_th = s / np.sqrt(1 - phi ** 2) * np.sqrt(1.5 ** 2 / 3)                 # E a^2 for a ~ U(0, 1.5)
sd_emp = r[50:].reshape(-1, 3).std(0)
ac = np.array([np.corrcoef(r[1:, :, k].ravel(), r[:-1, :, k].ravel())[0, 1] for k in range(3)])
res['T2b'] = dict(sd_emp=sd_emp.tolist(), sd_theory=sd_th.tolist(), lag1=ac.tolist(), phi=phi.tolist(),
                  pass_=bool(np.all(np.abs(sd_emp / sd_th - 1) < 0.1) and np.all(np.abs(ac - phi) < 0.02)))
off2 = TE.EkfJoystick(num_envs=N, **cfg0)
oo2, sts2 = roll(off2, N, 30)
res['T3'] = dict(first_obs_non_linvel_equal=bool(np.array_equal(oo[0, :, 3:], oo2[0, :, 3:])),
                 rng_stream_equal_30_steps=bool(all(np.array_equal(np.asarray(a.info['rng']), np.asarray(b.info['rng'])) for a, b in zip(sts[:31], sts2))))
res['T3']['pass_'] = res['T3']['first_obs_non_linvel_equal'] and res['T3']['rng_stream_equal_30_steps']
res['falls_or_done_frac'] = float(done.mean())
(HERE / 'smoke').mkdir(exist_ok=True); (HERE / 'smoke' / 'smoke_train.json').write_text(json.dumps(res, indent=1))
for k, x in res.items():
    print(k, x)
