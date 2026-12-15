"""Step 1b (PREREG): does the policy track its velocity belief? Re-runs truth and ekf arms with logs, regresses the shift in
true velocity on -(EKF bias) per policy x command x axis x seed (last 2 s). Writes results/mechanism.json."""
import json
from multiprocessing import Pool
import numpy as np
import swap as W
WIN = W.V16.EVAL_DUR - W.V16.EVAL_WIN
def job(a):
    p, arm, seed = a
    s, L = W.run_arm(W.RL / 'runs' / p / 'final.npz', arm, seed, W.V16.EVAL_CMDS)
    rows = []
    for l in L:
        w = l['t'] >= WIN
        rows.append(dict(vt=l['v_true'][w].mean(0).tolist(), e=(l['v_ekf'] - l['v_true'])[w].mean(0).tolist(), n=int(w.sum())))
    return p, arm, seed, rows, [r[1] for r in s['rows']]
def fit(x, y):
    A = np.c_[x, np.ones_like(x)]; (b, c), *_ = np.linalg.lstsq(A, y, rcond=None); r2 = 1 - ((y - A @ [b, c]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return dict(slope=float(b), intercept=float(c), r2=float(r2), n=int(len(x)))
if __name__ == '__main__':
    jobs = [(p, 'truth', 1) for p in W.POLICIES] + [(p, 'ekf', s) for p in W.POLICIES for s in W.SEEDS]
    with Pool(24) as pool:
        R = pool.map(job, jobs)
    T = {p: rows for p, arm, s, rows, _ in R if arm == 'truth'}; Tx = {p: ex for p, arm, s, _, ex in R if arm == 'truth'}
    out = {'per_policy': {}, 'per_command': {}}; X, Y = [], []
    for p in W.POLICIES:
        xs, ys = [], []; pc = []
        for ci, c in enumerate(W.V16.EVAL_CMDS):
            eb = []; dv = []; ex = []
            for pp, arm, s, rows, exr in R:
                if pp != p or arm != 'ekf':
                    continue
                r = rows[ci]; d = np.array(r['vt'][:2]) - np.array(T[p][ci]['vt'][:2]); e = np.array(r['e'])
                for ax in (0, 1):
                    xs.append(-e[ax]); ys.append(d[ax])
                eb.append(e); dv.append(d); ex.append(exr[ci])
            pc.append(dict(cmd=c, ekf_bias_xyz=np.mean(eb, 0).tolist(), shift_true_v_xy=np.mean(dv, 0).tolist(),
                           truth_signed_err_xy=(np.array(T[p][ci]['vt'][:2]) - np.array(c[:2])).tolist(),
                           exy_truth=Tx[p][ci], exy_ekf_mean=float(np.nanmean(ex))))
        out['per_policy'][p] = fit(np.array(xs), np.array(ys)); out['per_command'][p] = pc; X += xs; Y += ys
    out['pooled'] = fit(np.array(X), np.array(Y))
    ok = lambda f: 0.7 <= f['slope'] <= 1.3 and f['r2'] > 0.7
    out['confirmed'] = bool(ok(out['pooled']) and all(ok(out['per_policy'][p]) for p in ('C', 'D', 'Cd')))
    (W.HERE / 'results' / 'mechanism.json').write_text(json.dumps(out, indent=1))
    print('pooled', out['pooled']); [print(p, out['per_policy'][p]) for p in W.POLICIES]; print('confirmed', out['confirmed'])
    for p in W.POLICIES:
        print('--', p)
        for r in out['per_command'][p]:
            print(f"  cmd {str(r['cmd']):18s} bias {np.round(r['ekf_bias_xyz'],3)} shift {np.round(r['shift_true_v_xy'],3)} truth_err {np.round(r['truth_signed_err_xy'],3)} exy {r['exy_truth']:.4f}->{r['exy_ekf_mean']:.4f}")
