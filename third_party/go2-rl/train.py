"""PPO from scratch on the Go2 velocity-tracking MDP (go2_env.py), brax's PPO on MJX/Warp, GPU1.

PPO settings: MuJoCo Playground's Go1JoystickFlatTerrain (rss2025/mujoco_playground/config/locomotion_params.py,
brax_ppo_config): unroll 20, 32 minibatches, 4 updates per batch, discount 0.97, Adam 3e-4 fixed, entropy cost 1e-2,
gradient clip 1.0, observation normalisation, policy and value MLPs 512-256-128 (swish), policy reads 'state' (48), value
reads 'privileged_state' (80), episode 1000 steps (20 s), 10 resets per eval. Network parameterisation: brax 0.14.2 defaults
for 'tanh_normal': the policy MLP outputs 24 numbers, 12 means and 12 std parameters (std = softplus(.) + 0.001, state
dependent), action = tanh(Gaussian sample); the deterministic action is tanh(mean). (A first version of this docstring said
"one learned std per action"; the checkpoint's last layer, 128 x 24, showed that was wrong.)

Writes runs/<name>/: config.json, progress.jsonl (one line per eval: env steps, wall time, every brax metric), ckpt_<steps>.pkl
(normaliser + policy + value parameters at every eval), final.pkl, and train.log (tee'd by the caller).
usage: XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=1 .venv-rl/bin/python train.py --name X [...]"""
import argparse, functools, json, os, pathlib, pickle, sys, time
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np
import jax
import jax.numpy as jnp


def _device_put_replicated(x, devices):
    """Shim for jax.device_put_replicated, removed in JAX 0.12 but still called by brax 0.14.2 (ppo/train.py:756,
    pmap.py:27). JAX's migration note (docs.jax.dev migrate_pmap) replaces it with device_put of a stacked copy; this module
    trains on one GPU, so the replica axis has length 1. Checked in smoke: output shape (1, ...) and equal values."""
    assert len(devices) == 1, 'shim written for one device'
    return jax.tree_util.tree_map(lambda a: jax.device_put(jnp.expand_dims(jnp.asarray(a), 0), devices[0]), x)


try:
    jax.device_put_replicated
except AttributeError:
    jax.device_put_replicated = _device_put_replicated
_t = jax.device_put_replicated({'a': np.arange(3.0)}, jax.local_devices()[:1])['a']
assert _t.shape == (1, 3) and np.array_equal(np.asarray(_t)[0], np.arange(3.0)), 'device_put_replicated shim'
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import go2_env  # noqa: E402
from brax.training.agents.ppo import train as ppo, networks as ppo_networks  # noqa: E402

PPO = dict(unroll_length=20, num_minibatches=32, num_updates_per_batch=4, discounting=0.97, learning_rate=3e-4,
           entropy_cost=1e-2, max_grad_norm=1.0, normalize_observations=True, reward_scaling=1.0, action_repeat=1,
           num_resets_per_eval=10)
NET = dict(policy_hidden_layer_sizes=(512, 256, 128), value_hidden_layer_sizes=(512, 256, 128), policy_obs_key='state',
           value_obs_key='privileged_state')


def to_np(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--num_timesteps', type=int, default=200_000_000)
    ap.add_argument('--num_envs', type=int, default=8192)
    ap.add_argument('--num_evals', type=int, default=21)
    ap.add_argument('--num_eval_envs', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--env', type=str, default='{}', help='JSON overrides of go2_env.DEFAULTS')
    ap.add_argument('--ppo', type=str, default='{}', help='JSON overrides of PPO')
    ap.add_argument('--graph_cache_max', type=int, default=None, help='cap on Warp CUDA graphs per FFI callable (D7)')
    ap.add_argument('--restore', type=str, default=None, help='pkl with params to start from (curriculum steps)')
    a = ap.parse_args()
    out = HERE / 'runs' / a.name; out.mkdir(parents=True, exist_ok=True)
    env_over = json.loads(a.env); ppo_over = json.loads(a.ppo)
    cfg = dict(args=vars(a), ppo=PPO | ppo_over, net=NET, env=go2_env.DEFAULTS | env_over, jax=jax.__version__,
               devices=str(jax.devices()), cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
               date_u=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (out / 'config.json').write_text(json.dumps(cfg, indent=1, default=str))
    env = go2_env.Go2Joystick(num_envs=a.num_envs, **env_over)
    eval_env = go2_env.Go2Joystick(num_envs=a.num_eval_envs, **env_over)
    bs = a.num_envs // PPO['num_minibatches'] if 'batch_size' not in ppo_over else ppo_over.pop('batch_size')
    t0 = time.time(); log = open(out / 'progress.jsonl', 'a')

    def mem():   # GPU memory accounting (added after run A died twice of Warp OOM at 6.88 M steps; DECISIONS D7)
        out = {}
        try:
            st = jax.local_devices()[0].memory_stats() or {}
            out |= {f'mem/xla_{k}_MB': st[k] / 2 ** 20 for k in ('bytes_in_use', 'peak_bytes_in_use', 'bytes_limit',
                                                                  'bytes_reserved', 'pool_bytes') if k in st}
            import warp as wp
            out |= {'mem/warp_pool_MB': wp.get_mempool_used_mem_current('cuda:0') / 2 ** 20,
                    'mem/warp_pool_high_MB': wp.get_mempool_used_mem_high('cuda:0') / 2 ** 20}
            from warp._src.jax import ffi as wffi     # Warp CUDA graphs cached per FFI callable (one per buffer-address set)
            caps = [len(getattr(c, 'captures', {}) or {}) for c in list(wffi._FFI_CALLABLE_REGISTRY.values())]
            out |= {'mem/warp_graphs_total': float(sum(caps)), 'mem/warp_graphs_max_per_callable': float(max(caps or [0])),
                    'mem/warp_callables': float(len(caps))}
        except Exception as e:  # noqa: BLE001  (accounting must never stop training)
            out['mem/error'] = repr(e)[:200]
        return out

    def cap_graphs():   # Warp keeps one CUDA graph per buffer-address set (default up to 32); cap it (DECISIONS D7)
        if a.graph_cache_max is None:
            return
        from warp._src.jax import ffi as wffi
        for c in list(wffi._FFI_CALLABLE_REGISTRY.values()):
            if c.graph_cache_max is None or c.graph_cache_max > a.graph_cache_max:
                c.graph_cache_max = a.graph_cache_max     # Warp's own setter; trims the oldest graphs

    def progress(step, metrics):
        cap_graphs()
        m = {k: float(np.asarray(v)) for k, v in metrics.items()}
        el = time.time() - t0; frac = step / a.num_timesteps
        eta = el / frac * (1 - frac) if frac > 0 else float('nan')
        rec = dict(step=int(step), wall_s=el, **m, **mem()); log.write(json.dumps(rec) + '\n'); log.flush()
        if 'eval/episode_reward' not in m:          # per-training-step episode metrics: logged, not printed
            return
        print(f'[{time.strftime("%H:%M:%SZ", time.gmtime())}] step {step:>11,d} ({100 * frac:5.1f}%) wall {el / 60:6.1f} min '
              f'ETA {eta / 60:6.1f} min | eval reward {m.get("eval/episode_reward", float("nan")):8.2f} '
              f'len {m.get("eval/avg_episode_length", float("nan")):6.1f} | sps {m.get("training/sps", float("nan")):9.0f} '
              f'std {m.get("training/policy_dist_mean_std", float("nan")):.3f} v_loss {m.get("training/v_loss", float("nan")):.4f}',
              flush=True)

    def save_params(step, make_policy, params):
        with open(out / f'ckpt_{int(step):011d}.pkl', 'wb') as f:
            pickle.dump(dict(step=int(step), params=to_np(params), net=NET, env=cfg['env']), f)

    restore = None
    if a.restore:
        restore = pickle.load(open(a.restore, 'rb'))['params']
    make_inference, params, metrics = ppo.train(
        environment=env, eval_env=eval_env, num_timesteps=a.num_timesteps, num_evals=a.num_evals, num_envs=a.num_envs,
        batch_size=bs, episode_length=cfg['env']['episode_length'], seed=a.seed, num_eval_envs=a.num_eval_envs,
        network_factory=functools.partial(ppo_networks.make_ppo_networks, **NET), progress_fn=progress,
        policy_params_fn=save_params, restore_params=restore, log_training_metrics=True, **(PPO | ppo_over))
    with open(out / 'final.pkl', 'wb') as f:
        pickle.dump(dict(step=a.num_timesteps, params=to_np(params), net=NET, env=cfg['env']), f)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
