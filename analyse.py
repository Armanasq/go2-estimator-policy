"""Applies PREREG.md's decision rules (fixed before the run) to results/full.json -> results/summary.json + printed table."""
import json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
r = json.loads((HERE / 'results' / 'full.json').read_text())
ARMS = ['white_train', 'white_matched', 'replay', 'ekf']; THR = 0.0033; out = {}
for p, tr in r['truth'].items():
    seeds = r['arms'][p]; o = dict(truth=tr['exy_mean'], truth_falls=tr['falls'], ekf_shadow_rmse=tr['ekf_shadow']['rmse'],
                                   ekf_shadow_window_mean_xyz=tr['ekf_shadow']['window_mean_xyz'])
    for a in ARMS:
        x = np.array([seeds[s][a]['exy_mean'] for s in seeds]); f = sum(seeds[s][a]['falls'] for s in seeds)
        o[a] = dict(mean=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(len(x))), falls=int(f), per_seed=x.tolist())
    ek = [seeds[s]['ekf']['ekf'] for s in seeds]
    o['ekf_closed_loop'] = dict(rmse=float(np.mean([e['rmse'] for e in ek])), nees3=float(np.mean([e['nees3_mean'] for e in ek])),
                                window_mean_xyz=np.mean([e['window_mean_xyz'] for e in ek], 0).tolist())
    def diff(a, b):   # paired by seed where both are seeded, since truth is deterministic
        xa = np.array(o[a]['per_seed']); xb = np.array(o[b]['per_seed']) if b != 'truth' else np.full_like(xa, o['truth'])
        dd = xa - xb; se = dd.std(ddof=1) / np.sqrt(len(dd)); return float(dd.mean()), float(se)
    g, gse = diff('ekf', 'truth'); s_, sse = diff('replay', 'white_matched'); fb, fse = diff('ekf', 'replay'); tw, twse = diff('white_train', 'truth')
    o['gap'] = dict(d=g, se=gse, material=bool((g > 2 * gse and g > THR) or (o['ekf']['falls'] > 0 and tr['falls'] == 0)))
    o['structure'] = dict(d=s_, se=sse, sig=bool(abs(s_) > 2 * sse)); o['feedback'] = dict(d=fb, se=fse, sig=bool(abs(fb) > 2 * sse if False else abs(fb) > 2 * fse))
    o['train_noise'] = dict(d=tw, se=twse)
    out[p] = o
n_mat = sum(out[p]['gap']['material'] for p in out)
out['_verdict'] = dict(policies_material=n_mat, material=n_mat >= 3, rule='gap > 2 SE and > 0.0033 m/s on >= 3 of 4 policies, or ekf falls where truth has none')
(HERE / 'results' / 'summary.json').write_text(json.dumps(out, indent=1))
print(f"{'pol':4s} {'truth':>7s} {'w_train':>8s} {'w_match':>8s} {'replay':>8s} {'ekf':>8s} | {'gap':>16s} {'struct':>16s} {'feedbk':>16s} | ekfRMSE nees3 vz_bias")
for p in r['truth']:
    o = out[p]; f = lambda a: f"{o[a]['mean']:.4f}" + ('*' if o[a]['falls'] else ' ')
    print(f"{p:4s} {o['truth']:7.4f} {f('white_train'):>8s} {f('white_matched'):>8s} {f('replay'):>8s} {f('ekf'):>8s} | "
          f"{o['gap']['d']:+.4f}±{o['gap']['se']:.4f}{'M' if o['gap']['material'] else ' '} {o['structure']['d']:+.4f}±{o['structure']['se']:.4f} "
          f"{o['feedback']['d']:+.4f}±{o['feedback']['se']:.4f} | {o['ekf_closed_loop']['rmse']:.4f} {o['ekf_closed_loop']['nees3']:.2f} {o['ekf_closed_loop']['window_mean_xyz'][2]:+.3f}")
print('falls:', {p: {a: out[p][a]['falls'] for a in ARMS} for p in r['truth']})
print('verdict', out['_verdict'])
