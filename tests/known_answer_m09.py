"""Known answer for the online EKF wiring (written before running, 2026-12-15): module 09's controller over module 11's own
course (m11 validate.COURSE, 20 s), this repo's online sensors + QEKF in shadow, sensor seed 1. Module 11 published QEKF
world IMU-velocity RMSE 0.0288 m/s (results.json qekf_vel_rmse_mps; offline, perturbed start, its own settle and gait phase).
PASS if the aligned RMSE (estimate vs truth of the same sample, m11's definition) is in [0.020, 0.040] m/s.
Also reports the per-axis mean error (the PPO smoke showed a -0.055 m/s vertical bias)."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import swap as W
sys.path.insert(0, str(W.MOD / 'm11_estimation'))
import importlib.util
sp = importlib.util.spec_from_file_location('v11', W.MOD / 'm11_estimation' / 'validate.py'); V11 = importlib.util.module_from_spec(sp); sp.loader.exec_module(V11)
m, d = W.S.build_model()
ctrl = W.SwapController(W.RL / 'runs' / 'C' / 'final.npz', m, d, 'truth', 1)
expert = W.Lr.Expert(m, 'm09'); E_al, E_now = [], []
def pol(o):
    if d.time < 1e-9:
        ctrl.reset()
    last = ctrl.buf[-1] if ctrl.buf else None
    ctrl.ekf_update()
    if last is not None:
        _, _, v_al = ctrl.truth_imu(last['qpos'], last['qvel']); _, _, v_now = ctrl.truth_imu(d.qpos, d.qvel)
        E_al.append(ctrl.flt.v - v_al); E_now.append(ctrl.flt.v - v_now)
    return expert(m, d, np.asarray(o[34:37], float))
dur = sum(s for s, _ in V11.COURSE)
ep = W.Lr.rollout(m, d, pol, W.Lr.rate_limited(V11.COURSE), dur, on_step=ctrl.on_step)
E_al, E_now = np.array(E_al), np.array(E_now)
r = float(np.sqrt((E_al ** 2).sum(1).mean()))
out = dict(fallen=bool(ep['fallen']), duration=ep['duration'], rmse_aligned=r, rmse_vs_current_truth=float(np.sqrt((E_now ** 2).sum(1).mean())),
           mean_err_xyz=E_al.mean(0).tolist(), rmse_xyz=np.sqrt((E_al ** 2).mean(0)).tolist(), published=0.028802555542120984,
           pass_=bool(0.020 <= r <= 0.040 and not ep['fallen']))
print(json.dumps(out, indent=1)); (pathlib.Path(__file__).parent / 'known_answer_m09.json').write_text(json.dumps(out, indent=1))
