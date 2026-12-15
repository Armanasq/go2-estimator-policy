"""EXPLORATORY (after step 3): does contact settling 0 ms hurt the EKF on module 09's trot, where 60 ms was tuned?
Same setup as tests/known_answer_m09.py (module 09 over module 11's 20 s course, shadow QEKF), sensor seeds 1-5.
Known answer: settling 60 ms, seed 1 reproduces tests/known_answer_m09.json (rmse_aligned) to 1e-12.
Written before running: settling 0 ms counts as not hurting the trot if its mean aligned RMSE is at most the 60 ms
value + 2 SE of the paired difference. Writes results/explore_m09_settle.json."""
import importlib.util, json, sys
from multiprocessing import Pool
import numpy as np
import swap as W


def run(a):
    settle, seed = a
    W.SETTLE_S = settle
    sp = importlib.util.spec_from_file_location('v11', W.MOD / 'm11_estimation' / 'validate.py')
    V11 = importlib.util.module_from_spec(sp); sp.loader.exec_module(V11)
    m, d = W.S.build_model()
    ctrl = W.SwapController(W.RL / 'runs' / 'C' / 'final.npz', m, d, 'truth', seed)
    expert = W.Lr.Expert(m, 'm09'); E = []

    def pol(o):
        if d.time < 1e-9:
            ctrl.reset()
        last = ctrl.buf[-1] if ctrl.buf else None
        ctrl.ekf_update()
        if last is not None:
            E.append(ctrl.flt.v - ctrl.truth_imu(last['qpos'], last['qvel'])[2])
        return expert(m, d, np.asarray(o[34:37], float))
    ep = W.Lr.rollout(m, d, pol, W.Lr.rate_limited(V11.COURSE), sum(s for s, _ in V11.COURSE), on_step=ctrl.on_step)
    E = np.array(E)
    return settle, seed, float(np.sqrt((E ** 2).sum(1).mean())), E.mean(0).tolist(), bool(ep['fallen'])


if __name__ == '__main__':
    sys.path.insert(0, str(W.MOD / 'm11_estimation'))
    with Pool(10) as p:
        R = p.map(run, [(s, sd) for s in (0.06, 0.0) for sd in range(1, 6)])
    known = json.loads((W.HERE / 'tests' / 'known_answer_m09.json').read_text())['rmse_aligned']
    r60 = np.array([r[2] for r in R if r[0] == 0.06]); r0 = np.array([r[2] for r in R if r[0] == 0.0])
    d = r0 - r60; se = d.std(ddof=1) / np.sqrt(len(d))
    out = dict(known_answer=dict(expected=known, got=r60[0], pass_=bool(abs(r60[0] - known) < 1e-12)),
               rmse_60ms=r60.tolist(), rmse_0ms=r0.tolist(), diff=float(d.mean()), diff_se=float(se),
               not_hurt=bool(d.mean() <= 2 * se),
               bias_60ms=np.mean([r[3] for r in R if r[0] == 0.06], 0).tolist(), bias_0ms=np.mean([r[3] for r in R if r[0] == 0.0], 0).tolist(),
               falls=sum(r[4] for r in R))
    print(json.dumps(out, indent=1))
    (W.HERE / 'results' / 'explore_m09_settle.json').write_text(json.dumps(out, indent=1))
