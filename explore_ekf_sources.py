"""EXPLORATORY: which error source makes the QEKF worse on PPO gaits? Shadow EKF (truth arm, policy unaffected), sensor seeds
1-3, all 10 commands. Module 09 is not included because the step-1 known answer covers it. Each configuration runs in its own
process, and the module constants of swap.py are patched before the run. Writes results/explore_ekf_sources.json."""
import json
from multiprocessing import Pool
import numpy as np
import swap as W
CFG = {
    'base': {},
    'no_settle': dict(SETTLE_S=0.0),
    'truth_contact': dict(SETTLE_S=0.0, SIGMA_F=0.0, F_ON=1.0, F_OFF=1.0),
    'r_roll_0': dict(R_ROLL=0.0),
    'r_roll_x2': dict(R_ROLL=2 * W.R_ROLL),
    'ideal_imu': dict(GYRO=dict(N=0.0, K=0.0, q=0.0, limit=1e9), ACC=dict(N=0.0, K=0.0, q=0.0, limit=1e9), B0_SD=(0.0, 0.0)),
    'ideal_contact_imu': dict(SETTLE_S=0.0, SIGMA_F=0.0, F_ON=1.0, F_OFF=1.0, GYRO=dict(N=0.0, K=0.0, q=0.0, limit=1e9),
                              ACC=dict(N=0.0, K=0.0, q=0.0, limit=1e9), B0_SD=(0.0, 0.0)),
}
CFG.update({f'settle_{int(x*1000)}ms': dict(SETTLE_S=x) for x in (0.004, 0.01, 0.02, 0.03, 0.04)})
def job(a):
    name, pol, seed = a
    for k, v in CFG[name].items():
        setattr(W, k, v)
    _, L = W.run_arm(W.RL / 'runs' / pol / 'final.npz', 'truth', seed, W.V16.EVAL_CMDS)
    return name, pol, seed, W.ekf_stats(L)
if __name__ == '__main__':
    import sys
    only = sys.argv[1:] or list(CFG)
    jobs = [(n, p, s) for n in only for p in ('C', 'A3') for s in (1, 2, 3)]
    with Pool(28) as pool:
        R = pool.map(job, jobs)
    out = {}
    prev = json.loads((W.HERE / 'results' / 'explore_ekf_sources.json').read_text()) if (W.HERE / 'results' / 'explore_ekf_sources.json').exists() else {}
    out.update({k: v for k, v in prev.items() if k.split('/')[0] not in only})
    for n in only:
        for p in ('C', 'A3'):
            st = [r[3] for r in R if r[0] == n and r[1] == p]
            out[f'{n}/{p}'] = dict(rmse=float(np.mean([s['rmse'] for s in st])), window_mean_xyz=np.mean([s['window_mean_xyz'] for s in st], 0).tolist(),
                                   nees3=float(np.mean([s['nees3_mean'] for s in st])))
            print(f"{n:18s} {p:3s} rmse {out[f'{n}/{p}']['rmse']:.4f} bias {np.round(out[f'{n}/{p}']['window_mean_xyz'], 4)} nees3 {out[f'{n}/{p}']['nees3']:.2f}")
    (W.HERE / 'results' / 'explore_ekf_sources.json').write_text(json.dumps(out, indent=1))
