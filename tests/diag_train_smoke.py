"""Causes of smoke_train T1/T2a/T3 FAILs.
D1 (T1): the ORIGINAL go2_env run twice with the same keys: if it differs, GPU nondeterminism (go2-rl D6) explains T1; then
    compare compiled programs instead: HLO text of jit(vmap(step)) for go2_env vs EkfJoystick(off) must be identical.
D2 (T2a): where is |err - pred| largest: done (fallen, not reset) envs or live ones; relative size vs |v|.
D3 (T3): does EkfJoystick(on) change info['rng'] relative to off after one step (the stream go2_env draws from)?"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import smoke_train as S   # runs the smoke again (cheap) and gives its arrays
import jax
TE = S.TE; Orig = TE.EkfJoystick.__mro__[1]; n = 64; out = {}
a, _ = S.roll(Orig(num_envs=n, **S.C_ENV), n, 20); b, _ = S.roll(Orig(num_envs=n, **S.C_ENV), n, 20)
out['D1_orig_twice_max_abs'] = float(np.abs(a - b).max())
def hlo(env):
    st = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), n))
    return jax.jit(jax.vmap(env.step)).lower(st, np.zeros((n, 12), np.float32)).as_text()
h0, h1 = hlo(Orig(num_envs=n, **S.C_ENV)), hlo(TE.EkfJoystick(num_envs=n, **S.C_ENV))
out['D1_hlo_identical'] = h0 == h1
d = np.abs(S.err - S.pred).max(-1); done_any = np.cumsum(S.done, 0) > 0
out['D2_max_live'] = float(d[~done_any].max()); out['D2_max_done'] = float(d[done_any].max()) if done_any.any() else None
out['D2_max_rel_live'] = float((d / np.maximum(np.linalg.norm(S.v, axis=-1), 1e-3))[~done_any].max())
on = TE.EkfJoystick(num_envs=4, **S.cfg0, linvel_err=S.LE); off = TE.EkfJoystick(num_envs=4, **S.cfg0)
k = jax.random.split(jax.random.PRNGKey(3), 4)
s_on = jax.vmap(on.step)(jax.vmap(on.reset)(k), np.zeros((4, 12), np.float32)); s_off = jax.vmap(off.step)(jax.vmap(off.reset)(k), np.zeros((4, 12), np.float32))
out['D3_rng_equal_after_step'] = bool(np.array_equal(np.asarray(s_on.info['rng']), np.asarray(s_off.info['rng'])))
print(json.dumps(out, indent=1))
