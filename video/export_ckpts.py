"""Export every brax checkpoint of a run to go2-rl's numpy policy format, on CPU.
usage: JAX_PLATFORMS=cpu .venv-rl/bin/python video/export_ckpts.py runs/<run>
Writes runs/<run>/ckpt_<steps>.npz next to each ckpt_<steps>.pkl (skips ones already exported)."""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party' / 'go2-rl'))
import policy_np  # noqa: E402

run = pathlib.Path(sys.argv[1])
for pkl in sorted(run.glob('ckpt_*.pkl')):
    npz = pkl.with_suffix('.npz')
    if not npz.exists():
        policy_np.export(pkl, npz)
    print(npz.name)
