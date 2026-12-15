"""S6 FAIL diagnosis: is the 5e-15 difference between ekf and self-replay P2 float rounding of v_true + (v_ekf - v_true)?
Measures that reconstruction error on the logged ekf episode, and whether the first policy input that differs differs only
at that level."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import swap as W
C = W.RL / 'runs' / 'C' / 'final.npz'; cm = [(0.5, 0, 0)]
_, L = W.run_arm(C, 'ekf', 1, cm); l = L[0]
e = l['v_given'] - l['v_true']; rec = l['v_true'] + e
_, L2 = W.run_arm(C, 'replay', 1, cm, replay=[e]); l2 = L2[0]
diff = np.abs(l2['v_given'] - l['v_given']).max(1); first = int(np.argmax(diff > 0)) if (diff > 0).any() else -1
out = dict(reconstruction_max_abs=float(np.abs(rec - l['v_given']).max()), n_inputs_bit_different=int((rec != l['v_given']).any(1).sum()),
           n_steps=len(rec), first_differing_policy_step=first, input_diff_at_first=float(diff[first]) if first >= 0 else 0.0,
           input_diff_max_episode=float(diff.max()))
print(json.dumps(out, indent=1))
