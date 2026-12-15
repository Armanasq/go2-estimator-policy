"""Step 3 (PREREG step 3): the EKF retuned to contact settling 0 ms, tested on held-out go2-rl policies B and C_s1.
python step3.py smoke   truth P2 must reproduce go2-rl's results.json to 1e-9 with 0 falls
python step3.py full    arms truth / ekf / ekf0 over sensor seeds 1-10, rule applied, results/step3.json"""
import json, sys
from multiprocessing import Pool
import numpy as np
import swap as W

POL = ['B', 'C_s1']
KNOWN = dict(B=0.044218798629040504, C_s1=0.012945958891723341)    # server A go2-rl results.json, 'fixed' exy_mean
SEEDS = range(1, 11)


def job(a):
    name, arm, seed = a
    W.SETTLE_S = 0.0 if arm == 'ekf0' else 0.06
    s, L = W.run_arm(W.RL / 'runs' / name / 'final.npz', 'truth' if arm == 'truth' else 'ekf', seed, W.V16.EVAL_CMDS)
    return name, arm, seed, s['exy_mean'], s['falls'], W.ekf_stats(L)['rmse']


def smoke():
    with Pool(2) as p:
        R = p.map(job, [(n, 'truth', 1) for n in POL])
    ok = True
    for n, _, _, p2, falls, _ in R:
        good = abs(p2 - KNOWN[n]) < 1e-9 and falls == 0; ok &= good
        print(f'{n}: truth P2 {p2:.12f}, go2-rl {KNOWN[n]:.12f}, falls {falls}: {"PASS" if good else "FAIL"}')
    print('SMOKE', 'PASS' if ok else 'FAIL')
    return ok


def full():
    with Pool(24) as p:
        R = p.map(job, [(n, 'truth', 1) for n in POL] + [(n, a, s) for n in POL for a in ('ekf', 'ekf0') for s in SEEDS])
    out = {}
    for n in POL:
        tr = next(r[3] for r in R if r[0] == n and r[1] == 'truth')
        e, e0 = (np.array([r[3] for r in R if r[0] == n and r[1] == a]) for a in ('ekf', 'ekf0'))
        d = e - e0; se = d.std(ddof=1) / np.sqrt(len(d)); g = e - tr; gse = g.std(ddof=1) / np.sqrt(len(g))
        informative = bool(g.mean() > 0.0033 and g.mean() > 2 * gse)
        out[n] = dict(truth=tr, ekf=e.tolist(), ekf0=e0.tolist(), gap=float(g.mean()), gap_se=float(gse),
                      gap0=float((e0 - tr).mean()), gap0_se=float((e0 - tr).std(ddof=1) / np.sqrt(len(e0))),
                      R=float(d.mean()), R_se=float(se), R_frac=float(d.mean() / g.mean()), informative=informative,
                      confirmed=bool(informative and d.mean() > 2 * se and d.mean() >= 0.5 * g.mean()),
                      falls=int(sum(r[4] for r in R if r[0] == n)),
                      ekf_rmse=float(np.mean([r[5] for r in R if r[0] == n and r[1] == 'ekf'])),
                      ekf0_rmse=float(np.mean([r[5] for r in R if r[0] == n and r[1] == 'ekf0'])))
        print(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[n].items() if k not in ('ekf', 'ekf0')})
    inf = [n for n in POL if out[n]['informative']]
    out['confirmed_overall'] = bool(inf) and all(out[n]['confirmed'] for n in inf)
    print('confirmed overall:', out['confirmed_overall'], 'informative:', inf)
    (W.HERE / 'results' / 'step3.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'smoke':
        sys.exit(0 if smoke() else 1)
    full()
