"""EXPLORATORY (after step 2's registered result): is the ekfm benefit specific to the data the error model was fitted on?
 A) held-out sensor seeds 6-10, default EKF. B) sensor seeds 1-5 with a differently tuned EKF (contact settling 0 ms,
 which removes most of the bias the model was fitted to). All 10 fine-tuned policies, P2 under live EKF. Truth arm from
 results/trained_eval.json. Writes results/explore_heldout.json."""
import json
from multiprocessing import Pool
import numpy as np
from scipy import stats
import swap as W
def job(a):
    name, cond, seed = a
    if cond == 'settle0':
        W.SETTLE_S = 0.0
    s, L = W.run_arm(W.HERE / 'runs' / name / 'final.npz', 'ekf', seed, W.V16.EVAL_CMDS)
    return name, cond, seed, s['exy_mean'], s['falls'], W.ekf_stats(L)['rmse']
if __name__ == '__main__':
    names = [f'ft_{a}_s{s}' for a in ('base', 'ekfm') for s in range(5)]
    jobs = [(n, 'heldout_seeds', sd) for n in names for sd in range(6, 11)] + [(n, 'settle0', sd) for n in names for sd in range(1, 6)]
    with Pool(30) as p:
        R = p.map(job, jobs)
    T = json.loads((W.HERE / 'results' / 'trained_eval.json').read_text())
    out = {}
    for cond in ('heldout_seeds', 'settle0'):
        arm = {a: np.array([np.mean([r[3] for r in R if r[0] == f'ft_{a}_s{s}' and r[1] == cond]) for s in range(5)]) for a in ('base', 'ekfm')}
        tr = {a: np.array([T[f'ft_{a}_s{s}']['truth']['exy_mean'] for s in range(5)]) for a in ('base', 'ekfm')}
        d = arm['ekfm'].mean() - arm['base'].mean(); se = np.sqrt(arm['ekfm'].var(ddof=1) / 5 + arm['base'].var(ddof=1) / 5)
        out[cond] = dict(base=arm['base'].tolist(), ekfm=arm['ekfm'].tolist(), diff=float(d), se=float(se),
                         p=float(stats.ttest_ind(arm['ekfm'], arm['base'], equal_var=False).pvalue),
                         gap_base=float((arm['base'] - tr['base']).mean()), gap_ekfm=float((arm['ekfm'] - tr['ekfm']).mean()),
                         falls=sum(r[4] for r in R if r[1] == cond), ekf_rmse=float(np.mean([r[5] for r in R if r[1] == cond])))
        print(cond, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[cond].items() if k not in ('base', 'ekfm')})
    (W.HERE / 'results' / 'explore_heldout.json').write_text(json.dumps(out, indent=1))
