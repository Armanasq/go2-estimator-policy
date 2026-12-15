"""Export runs/<name>/final.pkl -> runs/<name>/final.npz with go2-rl's policy_np.export (needs .venv-rl for brax)."""
import pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'third_party' / 'go2-rl'))
import policy_np  # noqa: E402
for name in sys.argv[1:]:
    print(policy_np.export(HERE / 'runs' / name / 'final.pkl', HERE / 'runs' / name / 'final.npz'))
