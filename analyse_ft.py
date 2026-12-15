"""Step 2 analysis (PREREG step 2 + Amendment 3). phase1: base arm only -> seed SD of P2 (truth, ekf) and the MDE it implies
(Welch, n=5 per arm, alpha .05 two-sided, power .8). phase2: decision rule (ekfm vs base) and cost rule.
usage: python analyse_ft.py phase1|phase2"""
import json, sys
import numpy as np
from scipy import stats
import pathlib
R = json.loads(pathlib.Path('results/trained_eval.json').read_text()); SEEDS = range(5); N = 5
def arm(a):
    t = np.array([R[f'ft_{a}_s{s}']['truth']['exy_mean'] for s in SEEDS])
    e = np.array([np.mean([R[f'ft_{a}_s{s}']['ekf'][k]['exy_mean'] for k in R[f'ft_{a}_s{s}']['ekf']]) for s in SEEDS])
    falls = sum(R[f'ft_{a}_s{s}']['truth']['falls'] + sum(v['falls'] for v in R[f'ft_{a}_s{s}']['ekf'].values()) for s in SEEDS)
    return t, e, falls
k = stats.t.ppf(0.975, 2 * N - 2) + stats.t.ppf(0.8, 2 * N - 2)
bt, be, bf = arm('base'); out = dict(base_truth=bt.tolist(), base_ekf=be.tolist(), base_falls=bf,
                                     base_gap_mean=float((be - bt).mean()))
for nm, x in (('truth', bt), ('ekf', be)):
    sd = x.std(ddof=1); out[f'sd_{nm}'] = float(sd); out[f'mde_{nm}'] = float(k * sd * np.sqrt(2 / N))
out['answerable'] = out['mde_ekf'] <= 0.011
if sys.argv[1] == 'phase2':
    et, ee, ef = arm('ekfm'); out.update(ekfm_truth=et.tolist(), ekfm_ekf=ee.tolist(), ekfm_falls=ef)
    d = ee.mean() - be.mean(); se = np.sqrt(ee.var(ddof=1) / N + be.var(ddof=1) / N)
    red = d / -(be - bt).mean()
    out['effect_ekf'] = dict(diff=float(d), se=float(se), reduction_frac_of_gap=float(red),
                             welch_p=float(stats.ttest_ind(ee, be, equal_var=False).pvalue),
                             reduces_gap=bool(d < -2 * se and red >= 0.5))
    dc = et.mean() - bt.mean(); sec = np.sqrt(et.var(ddof=1) / N + bt.var(ddof=1) / N)
    out['cost_truth'] = dict(diff=float(dc), se=float(sec), material=bool(dc > 0.0033 and dc > 2 * sec))
    out['ekfm_gap_mean'] = float((ee - et).mean())
pathlib.Path(f'results/ft_{sys.argv[1]}.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
