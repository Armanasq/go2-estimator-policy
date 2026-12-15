"""Fits the EKF body-velocity error model injected in training (step 2): per axis
e = G @ [vx, vy, |v_xy|] + c + r,  r_k = phi r_{k-1} + s w_k  (50 Hz policy steps), on ekf-arm logs (all 4 policies, sensor
seeds 1-3, all 10 commands, t >= 0.2 s). Held-out check: R^2 of the mean part on seeds 4-5. Writes results/error_model.json."""
import json
from multiprocessing import Pool
import numpy as np
import swap as W
def job(a):
    p, s = a; _, L = W.run_arm(W.RL / 'runs' / p / 'final.npz', 'ekf', s, W.V16.EVAL_CMDS)
    return s, [(l['v_true'][l['t'] >= 0.2], (l['v_ekf'] - l['v_true'])[l['t'] >= 0.2]) for l in L]
def feats(v):
    return np.c_[v[:, 0], v[:, 1], np.linalg.norm(v[:, :2], axis=1), np.ones(len(v))]
if __name__ == '__main__':
    with Pool(20) as pool:
        R = pool.map(job, [(p, s) for p in W.POLICIES for s in W.SEEDS])
    tr = [x for s, eps in R if s <= 3 for x in eps]; te = [x for s, eps in R if s > 3 for x in eps]
    V = np.vstack([v for v, _ in tr]); Er = np.vstack([e for _, e in tr])
    B, *_ = np.linalg.lstsq(feats(V), Er, rcond=None)            # (4, 3)
    res = [e - feats(v) @ B for v, e in tr]
    phi = np.array([sum((r[1:, a] * r[:-1, a]).sum() for r in res) / sum((r[:-1, a] ** 2).sum() for r in res) for a in range(3)])
    inn = np.vstack([r[1:] - phi * r[:-1] for r in res]); s = inn.std(0)
    Vt = np.vstack([v for v, _ in te]); Et = np.vstack([e for _, e in te]); P = feats(Vt) @ B
    r2 = 1 - ((Et - P) ** 2).sum(0) / ((Et - Et.mean(0)) ** 2).sum(0)
    out = dict(G=B[:3].T.tolist(), c=B[3].tolist(), phi=phi.tolist(), s=s.tolist(), stationary_sd=(s / np.sqrt(1 - phi ** 2)).tolist(),
               heldout_r2_mean_part=r2.tolist(), rmse_total_heldout=np.sqrt((Et ** 2).mean(0)).tolist(),
               note='rows of G = error axis x,y,z; columns = vx, vy, |v_xy| (body, m/s); 50 Hz AR(1) residual')
    (W.HERE / 'results' / 'error_model.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
