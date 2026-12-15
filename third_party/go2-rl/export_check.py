"""Export a brax checkpoint to policy .npz and check the numpy forward pass against brax's own inference function.

Known answer (independent implementation): brax's make_inference_fn(deterministic=True) on 1000 observations drawn around the
normaliser statistics, against NumpyPolicy on the same inputs. Pass: max |difference| <= 1e-5 (float32 GPU against float64).
usage: CUDA_VISIBLE_DEVICES=1 .venv-rl/bin/python export_check.py runs/<name>/final.pkl [out.npz]"""
import functools, json, os, pathlib, pickle, sys
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('JAX_DEFAULT_MATMUL_PRECISION', 'highest')   # GPU default is TF32: 1.0e-3 action error (smoke), 5.7e-7 at highest
import numpy as np
import jax, jax.numpy as jp
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_np  # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks  # noqa: E402
from brax.training.acme import running_statistics  # noqa: E402


def check(pkl, npz=None):
    pkl = pathlib.Path(pkl); npz = pathlib.Path(npz or pkl.with_suffix('.npz'))
    policy_np.export(pkl, npz)
    ck = pickle.load(open(pkl, 'rb'))
    n_priv = int(np.asarray(ck['params'][0].mean['privileged_state']).shape[-1])     # 80, or 81/82 with DR (critic only)
    n_state = int(np.asarray(ck['params'][0].mean['state']).shape[-1])      # 48; 45 or 45 x H with the D17 options
    net = ppo_networks.make_ppo_networks({'state': (n_state,), 'privileged_state': (n_priv,)}, 12,
                                         preprocess_observations_fn=running_statistics.normalize, **ck['net'])
    infer = ppo_networks.make_inference_fn(net)(ck['params'][:2], deterministic=True)
    norm = ck['params'][0]
    rng = np.random.default_rng(0)
    obs = np.asarray(norm.mean['state']) + rng.normal(size=(1000, n_state)) * np.asarray(norm.std['state'])
    priv = np.zeros((1000, n_priv))
    a_jax = np.asarray(jax.vmap(lambda o, p: infer({'state': o, 'privileged_state': p}, jax.random.PRNGKey(0))[0])(
        jp.asarray(obs, jp.float32), jp.asarray(priv, jp.float32)))
    a_np = policy_np.NumpyPolicy(npz)(obs)
    err = float(np.abs(a_jax - a_np).max())
    res = dict(pkl=str(pkl), npz=str(npz), max_abs_diff=err, pass_=err <= 1e-5, action_abs_mean=float(np.abs(a_np).mean()))
    np.savez(npz.parent / 'export_check_vectors.npz', obs=obs[:64], a_brax=a_jax[:64])   # for test_m16b.py (no JAX there)
    (npz.parent / 'export_check.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return res


if __name__ == '__main__':
    check(*sys.argv[1:])
