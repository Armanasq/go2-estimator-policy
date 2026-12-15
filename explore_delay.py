"""EXPLORATORY (task 3 of the direction assessment, phenomenon only, no training): does a one-policy-step (20 ms) delay
of the sensed observation (velocity, gyro, gravity, joint positions and rates; the last action and the command stay
current) change P2 for the options left after step 3?
Known answer, by construction: with the delay, the policy's input at step 1 equals the undelayed input of step 0 in
[0:33] and the undelayed input of step 1 in [33:48] (both runs are identical until the first delayed input is used).
Written before running: the delay matters for an option if P2(delay) - P2(no delay) > 0.0033 m/s and > 2 SE (paired by
seed). Writes results/explore_delay.json."""
import json
from multiprocessing import Pool
import numpy as np
import swap as W

FT = W.HERE
OPTIONS = {'C truth': ('C', W.RL, 'truth', 0.06, [1]), 'D truth': ('D', W.RL, 'truth', 0.06, [1]),
           'Cd truth': ('Cd', W.RL, 'truth', 0.06, [1]), 'C_s1 truth': ('C_s1', W.RL, 'truth', 0.06, [1]),
           'C + EKF settling 0': ('C', W.RL, 'ekf', 0.0, list(range(1, 11))),
           'C_s1 + EKF settling 0': ('C_s1', W.RL, 'ekf', 0.0, list(range(1, 11)))}
OPTIONS.update({f'ft_ekfm_s{i} + default EKF': (f'ft_ekfm_s{i}', FT, 'ekf', 0.06, [1, 2, 3, 4, 5]) for i in range(5)})


def inputs(delay):
    """Policy inputs over the first 0.1 s of command (0.5, 0, 0), policy C, truth arm."""
    W.OBS_DELAY = delay
    m, d = W.S.build_model()
    ctrl = W.SwapController(W.RL / 'runs' / 'C' / 'final.npz', m, d, 'truth', 1)
    seen = []

    class Rec:                                         # records every input the policy is called with
        def __init__(self, pi): self.pi = pi
        def __getattr__(self, k): return getattr(self.pi, k)
        def __call__(self, ob): seen.append(np.array(ob)); return self.pi(ob)
    ctrl.pi = Rec(ctrl.pi)
    W.Lr.set_friction(m, W.Lr.FOOT_MU)
    W.Lr.rollout(m, d, ctrl, W.Lr.rate_limited([(0.1, (0.5, 0, 0))]), 0.1, on_step=ctrl.on_step)
    return seen


def job(a):
    name, root, arm, settle, seed, delay = a
    W.SETTLE_S, W.OBS_DELAY = settle, delay
    return a, W.run_arm(root / 'runs' / name / 'final.npz', arm, seed, W.V16.EVAL_CMDS)[0]


if __name__ == '__main__':
    x0, x1 = inputs(0), inputs(1)
    ka = bool(np.array_equal(x1[1][:33], x0[0][:33]) and np.array_equal(x1[1][33:], x0[1][33:]) and np.array_equal(x1[0], x0[0]))
    print('known answer (delayed input at step 1):', 'PASS' if ka else 'FAIL')
    assert ka
    jobs = [(n, r, a, st, sd, dl) for n, r, a, st, sds in OPTIONS.values() for sd in sds for dl in (0, 1)]
    with Pool(24) as p:
        R = p.map(job, jobs)
    out = dict(known_answer=ka)
    for lab, (n, r, a, st, sds) in OPTIONS.items():
        p2 = {dl: np.array([s['exy_mean'] for (jn, _, ja, jst, _, jdl), s in R if (jn, ja, jst, jdl) == (n, a, st, dl)]) for dl in (0, 1)}
        d = p2[1] - p2[0]; se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
        falls = sum(s['falls'] for (jn, _, ja, jst, _, _), s in R if (jn, ja, jst) == (n, a, st))
        out[lab] = dict(p2_no_delay=float(p2[0].mean()), p2_delay=float(p2[1].mean()), diff=float(d.mean()), se=se,
                        matters=bool(d.mean() > 0.0033 and d.mean() > 2 * se), falls=int(falls))
        print(f'{lab:28s} {p2[0].mean():.4f} -> {p2[1].mean():.4f}  diff {d.mean():+.4f} ± {se:.4f}  falls {falls}')
    (W.HERE / 'results' / 'explore_delay.json').write_text(json.dumps(out, indent=1))
