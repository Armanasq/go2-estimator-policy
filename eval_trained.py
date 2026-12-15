"""Step 2 deciding measurement (PREREG): P2 with truth velocity and with live EKF velocity (sensor seeds 1-5) for trained
policies in runs/<name>/final.npz (and the existing C as base seed 0). CPU. Writes results/trained_eval.json (merged)."""
import json, sys, pathlib
from multiprocessing import Pool
import swap as W
OUT = W.HERE / 'results' / 'trained_eval.json'
def npz(name):
    return W.RL / 'runs' / 'C' / 'final.npz' if name == 'C_s0' else W.HERE / 'runs' / name / 'final.npz'
def job(a):
    name, arm, seed = a; s, L = W.run_arm(npz(name), arm, seed, W.V16.EVAL_CMDS)
    return name, arm, seed, W.strip(s), (W.ekf_stats(L) if arm == 'ekf' else None)
if __name__ == '__main__':
    names = sys.argv[1:]; res = json.loads(OUT.read_text()) if OUT.exists() else {}
    jobs = [(n, 'truth', 1) for n in names] + [(n, 'ekf', s) for n in names for s in W.SEEDS]
    with Pool(min(30, len(jobs))) as p:
        for name, arm, seed, s, e in p.imap_unordered(job, jobs):
            r = res.setdefault(name, {'ekf': {}})
            if arm == 'truth':
                r['truth'] = s
            else:
                r['ekf'][str(seed)] = dict(s, ekf=e)
    OUT.write_text(json.dumps(res, indent=1))
    for n in names:
        import numpy as np
        e = [res[n]['ekf'][str(s)]['exy_mean'] for s in W.SEEDS]
        print(n, 'truth', round(res[n]['truth']['exy_mean'], 5), 'falls', res[n]['truth']['falls'], '| ekf', round(float(np.mean(e)), 5),
              'falls', sum(res[n]['ekf'][str(s)]['falls'] for s in W.SEEDS))
