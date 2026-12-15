"""S3 FAIL diagnosis: is the standing gyro mean a sensor error, or does the PPO policy rotate at command 0?
Compares the gyro sensor with MuJoCo's body angular velocity (qvel[3:6], body frame) of the same pre-step state, and the
yaw change of the base over the 2 s."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import swap as W
m, d = W.S.build_model(); C = W.RL / 'runs' / 'C' / 'final.npz'
ctrl = W.SwapController(C, m, d, 'truth', 1); sl = W.S.sensor_slices(m); g, w, yaw, foot = [], [], [], []
def grab(m_, d_):
    ctrl.on_step(m_, d_); b = ctrl.buf[-1]
    g.append(d_.sensordata[sl['gyro']].copy()); w.append(b['qvel'][3:6].copy())
    R = W.quat_to_R(b['qpos'][3:7]); yaw.append(np.arctan2(R[1, 0], R[0, 0])); foot.append(b['contact'].copy())
W.Lr.rollout(m, d, ctrl, W.Lr.rate_limited([(2.0, (0, 0, 0))]), 2.0, on_step=grab)
g, w, foot = np.array(g), np.array(w), np.array(foot)
out = dict(gyro_mean=g.mean(0).tolist(), qvel_w_mean=w.mean(0).tolist(), max_abs_gyro_minus_qvel=float(np.abs(g - w).max()),
           yaw_change_deg=float(np.degrees(np.unwrap(yaw)[-1] - yaw[0])), yaw_rate_from_yaw=float((np.unwrap(yaw)[-1] - yaw[0]) / 2.0),
           contact_switches=int(np.abs(np.diff(foot.astype(int), axis=0)).sum()))
print(json.dumps(out, indent=1))
