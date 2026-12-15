"""Evaluation of a trained PPO policy on CPU MuJoCo with the repository's scene.xml, through module 16's own harness: the same
start state (module 09's settled stand), the same rate-limited commands, the same fall test, the same tracking statistic
(mean heading-frame velocity over the last 2 s of a 4 s command, against the command), the same friction sweep.
The functions evaluate, summarise and profile_falls and the command lists are imported from module 16's validate.py, not
copied, so the numbers are comparable with module 09, DAgger and CEM in module 16's results.json.

Modes (results to runs/<name>/eval_<mode>.json):
  fixed    the 10 fixed commands (EVAL_CMDS), 4 s each                                (PREREG P1, P2)
  sweep    friction sweep: MUS x SW_CMDS, 3 s each                                     (PREREG P3)
  profiles the 10 random command profiles x 6 s                                        (PREREG P5, secondary)
  pushes   lateral pushes (velocity kicks) while walking at 0.5 m/s                    (step 5, no PREREG threshold)
  m09      module 09 on the same fixed commands in this process (known answer: 0.016446 m/s, module 16 --quick)
usage: .venv-eval/bin/python evaluate.py runs/<name>/<policy>.npz fixed [sweep profiles pushes m09]"""
import json, os, pathlib, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); from paths import MODULES  # noqa: E402
M16 = MODULES / 'm16_learning'
for p in (HERE, MODULES, M16, MODULES / 'm09_locomotion'):
    sys.path.insert(0, str(p))
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location('validate_m16', M16 / 'validate.py')   # by path: m09 also has a validate.py
V16 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(V16)           # defines only; runs nothing
import learning as Lr  # noqa: E402
import sim  # noqa: E402
import policy_np  # noqa: E402


def spec_for(npz, d, log=False):
    return dict(type='policy', net=policy_np.HarnessController(npz, d, log=log))


def push_test(m, d, npz, speeds=(0.5,), impulses=(0.0, 3.0, 6.0, 9.0, 12.0, 15.0), dirs=(1, -1), t_push=2.0, dur=5.0):
    """Lateral velocity kicks: at t_push the base's world y velocity changes by impulse / total mass (an impulse of
    `impulse` N s applied over one physics step), walking at `speeds` forward. Fall within dur counts."""
    mass = float(m.body_subtreemass[1]); out = []
    for v in speeds:
        for J in impulses:
            for s in dirs:
                sp = spec_for(npz, d); done = dict(k=False)

                def on_step(m_, d_, J=J, s=s):
                    if not done['k'] and d_.time >= t_push:
                        d_.qvel[1] += s * J / mass; done['k'] = True
                ep = Lr.rollout(m, d, sp['net'], Lr.rate_limited([(dur, (v, 0, 0))]), dur, on_step=on_step)
                out.append(dict(v=v, impulse_Ns=J * s, fallen=bool(ep['fallen']), t_end=float(ep['duration'])))
    return out


def main():
    npz = pathlib.Path(sys.argv[1]); modes = sys.argv[2:] or ['fixed']
    m, d = sim.load(); res = dict(policy=str(npz), load_average_start=os.getloadavg())
    t0 = time.time()
    if 'fixed' in modes:
        res['fixed'] = V16.summarise(V16.evaluate(m, d, spec_for(npz, d), V16.EVAL_CMDS))
        res['fixed']['cmds'] = V16.EVAL_CMDS
        print('fixed', {k: v for k, v in res['fixed'].items() if k != 'rows'}, flush=True)
    if 'm09' in modes:
        res['m09_fixed'] = V16.summarise(V16.evaluate(m, d, dict(type='expert'), V16.EVAL_CMDS))
        print('m09', {k: v for k, v in res['m09_fixed'].items() if k != 'rows'}, flush=True)
    if 'sweep' in modes:
        sw = {str(f): V16.summarise(V16.evaluate(m, d, spec_for(npz, d), V16.SW_CMDS, mu=f, dur=V16.SW_DUR, win=V16.SW_WIN))
              for f in V16.MUS}
        res['sweep'] = sw; res['sweep_falls'] = int(sum(v['falls'] for v in sw.values()))
        print('sweep falls per mu', [sw[str(f)]['falls'] for f in V16.MUS], flush=True)
    if 'profiles' in modes:
        res['profiles'] = V16.profile_falls(m, d, spec_for(npz, d)); print('profiles', res['profiles'], flush=True)
    if 'pushes' in modes:
        res['pushes'] = push_test(m, d, npz); print('pushes', res['pushes'], flush=True)
    if 'pushes_wide' in modes:   # beyond PREREG's 3 to 15 N s, to find where it fails (added after none of those failed)
        res['pushes_wide'] = push_test(m, d, npz, impulses=(15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0))
        print('pushes_wide', [(p['impulse_Ns'], p['fallen']) for p in res['pushes_wide']], flush=True)
    res['t_s'] = time.time() - t0; res['load_average_end'] = os.getloadavg()
    out = npz.parent / f'eval_{"_".join(modes)}.json'
    out.write_text(json.dumps(res, indent=1, default=float)); print('wrote', out)


if __name__ == '__main__':
    main()
