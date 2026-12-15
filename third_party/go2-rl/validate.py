"""Module 16b experiment: evaluate the trained PPO policies against the pre-registered criteria (PREREG.md) on CPU MuJoCo with
the repository's scene.xml, through module 16's own harness, and write results.json.

Training is not part of this script (it needs the GPU and about an hour per run: train.py, README "Experiment"). This
script reads the exported policies runs/<name>/final.npz and the GPU-side sim-to-sim traces runs/<name>/sim2sim_trace*.json
(smoke/smoke_sim2sim_trace.py), and measures everything else itself:
  known answer  module 09 on the 10 fixed commands, in this process, must equal module 16's results.json m09_eval (1e-9)
  P1, P2        falls and mean speed error on the 10 fixed commands (module 16 EVAL_CMDS, evaluate, summarise)
  P3            falls in the friction sweep (module 16 MUS x SW_CMDS)
  P4            P1 to P3 are measured here, in CPU MuJoCo, on policies trained only in MJX/Warp; plus the 0.5 s traces
  secondary     random command profiles, pushes, module 09 / DAgger / CEM numbers from module 16's results.json
usage: .venv-eval/bin/python validate.py [run ...]   (default: every run with a final.npz)"""
import json, os, pathlib, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as EV  # noqa: E402  (imports module 16's validate.py by path; defines only)
from paths import MODULES  # noqa: E402
V16, Lr, sim = EV.V16, EV.Lr, EV.sim

ACCEPT = dict(P1_falls_max=0, P2_exy_mean_max_mps=0.033, P3_sweep_falls_max=0, P4_pos_mm_max=2.0, P4_joint_rad_max=0.02)


def p4_traces(run_dir):
    out = {}
    for f in sorted(run_dir.glob('sim2sim_trace*.json')):
        r = json.loads(f.read_text()); out[f.stem] = r
    ok = bool(out) and all(r['pos_mm_0.5s'] <= ACCEPT['P4_pos_mm_max'] and r['joint_rad_0.5s'] <= ACCEPT['P4_joint_rad_max']
                           for r in out.values())
    return out, ok


def main():
    runs = sys.argv[1:] or sorted(p.parent.name for p in (HERE / 'runs').glob('*/final.npz') if p.parent.name != 'smoke_train')
    m, d = sim.load(); r16 = json.loads((MODULES / 'm16_learning' / 'results.json').read_text())
    res = dict(accept=ACCEPT, load_average_start=os.getloadavg(), runs={})
    t0 = time.time()
    m09 = V16.summarise(V16.evaluate(m, d, dict(type='expert'), V16.EVAL_CMDS))
    res['known_answer_m09'] = dict(measured=m09['exy_mean'], module16=r16['m09_eval']['exy_mean'],
                                   pass_=bool(abs(m09['exy_mean'] - r16['m09_eval']['exy_mean']) < 1e-9))
    res['baselines_module16'] = {k: {kk: r16[k][kk] for kk in ('falls', 'exy_mean', 'exy_max', 'ewz_max')}
                                 for k in ('m09_eval', 'dagger_eval', 'cem_eval', 'es_eval') if k in r16}
    res['baselines_module16']['sweep_falls'] = r16.get('sweep_falls')
    for name in runs:
        rd = HERE / 'runs' / name; npz = rd / 'final.npz'
        fx = V16.summarise(V16.evaluate(m, d, EV.spec_for(npz, d), V16.EVAL_CMDS))
        sw = {str(f): V16.summarise(V16.evaluate(m, d, EV.spec_for(npz, d), V16.SW_CMDS, mu=f, dur=V16.SW_DUR, win=V16.SW_WIN))
              for f in V16.MUS}
        sw_falls = int(sum(v['falls'] for v in sw.values()))
        prof = V16.profile_falls(m, d, EV.spec_for(npz, d))
        tr, p4_trace_ok = p4_traces(rd)
        row = dict(fixed=fx, sweep={k: {kk: v[kk] for kk in ('falls', 'exy_mean')} for k, v in sw.items()}, sweep_falls=sw_falls,
                   profiles=prof, sim2sim_traces=tr,
                   P1=bool(fx['falls'] <= ACCEPT['P1_falls_max']), P2=bool(fx['exy_mean'] <= ACCEPT['P2_exy_mean_max_mps']),
                   P3=bool(sw_falls <= ACCEPT['P3_sweep_falls_max']), P4_traces=p4_trace_ok)
        row['P4'] = bool(row['P4_traces'])          # P1 to P3 are themselves the CPU (sim-to-sim) measurement
        row['all_pass'] = bool(row['P1'] and row['P2'] and row['P3'] and row['P4'])
        res['runs'][name] = row
        print(name, {k: row[k] for k in ('P1', 'P2', 'P3', 'P4', 'all_pass')}, 'exy_mean', round(fx['exy_mean'], 4),
              'falls', fx['falls'], 'sweep_falls', sw_falls, 'profile falls', prof['falls'], flush=True)
    res['t_s'] = time.time() - t0; res['load_average_end'] = os.getloadavg()
    if sys.argv[1:] and (HERE / 'results.json').exists():     # a subset of runs: keep the other runs' earlier rows
        res['runs'] = json.loads((HERE / 'results.json').read_text())['runs'] | res['runs']
    (HERE / 'results.json').write_text(json.dumps(res, indent=1, default=float))
    print('known answer m09', res['known_answer_m09'])


if __name__ == '__main__':
    main()
