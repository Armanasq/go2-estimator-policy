"""Answerability for step 3 (learned velocity estimator against the retuned EKF), run before anything is built.
Measures, on the four original policies, P2 with the live EKF at contact settling 0 ms (the strongest estimator baseline
found so far) over sensor seeds 1-10, and the headroom left to any estimator: gap = P2(settle 0) - P2(truth).
Writes results/answerability_step3.json."""
import json
from multiprocessing import Pool
import numpy as np
from scipy import stats
import swap as W

SEEDS = range(1, 11)


def job(a):
    name, seed = a
    W.SETTLE_S = 0.0
    s, L = W.run_arm(W.RL / 'runs' / name / 'final.npz', 'ekf', seed, W.V16.EVAL_CMDS)
    return name, seed, s['exy_mean'], s['falls'], W.ekf_stats(L)['rmse']


if __name__ == '__main__':
    with Pool(24) as p:
        R = p.map(job, [(n, s) for n in W.POLICIES for s in SEEDS])
    S = json.loads((W.HERE / 'results' / 'summary.json').read_text())
    n = len(SEEDS); k = stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.8, n - 1)      # paired design, same seeds in both arms
    out = {}
    for name in W.POLICIES:
        p2 = np.array([r[2] for r in R if r[0] == name]); gap = p2 - S[name]['truth']
        out[name] = dict(p2_settle0=p2.tolist(), truth=S[name]['truth'], ekf_default=S[name]['ekf']['mean'],
                         gap_mean=float(gap.mean()), gap_se=float(gap.std(ddof=1) / np.sqrt(n)), sd_seed=float(p2.std(ddof=1)),
                         mde_paired=float(k * p2.std(ddof=1) / np.sqrt(n)), falls=sum(r[3] for r in R if r[0] == name),
                         ekf_rmse=float(np.mean([r[4] for r in R if r[0] == name])))
        print(name, {a: round(b, 4) if isinstance(b, float) else b for a, b in out[name].items() if a != 'p2_settle0'})
    (W.HERE / 'results' / 'answerability_step3.json').write_text(json.dumps(out, indent=1))
