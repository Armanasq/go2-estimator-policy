"""The two Go2 models this module uses, built from the repository's pinned Menagerie files (modules/assets/unitree_go2).

  'repo'  : scene.xml unchanged. The evaluation simulator: 2 ms Euler step, elliptic friction cone, impratio 100,
            Newton solver with 100 iterations, foot condim 6, every collision geom active. Module 09 and 16 ran on this.
  'train' : the same bodies, masses, joints, actuators and foot geometry, with the simulation settings changed so that a
            GPU batch is cheap: only the four foot spheres collide (with the floor), foot condim 3, pyramidal cone,
            impratio 1, 4 ms step, Newton with 4 iterations and 8 line-search iterations. These are MuJoCo Playground's
            Go1 joystick settings (rss2025/.../go1/xmls/go1_mjx_feetonly.xml: timestep 0.004, iterations 1, ls_iterations 5,
            feet-only contacts); iterations 4 and ls 8 are provisional and are checked against 'repo' in step 1. The gap between the two
            models is what the sim-to-sim check measures.
Nothing here is learned; this file only edits simulator settings through MjSpec."""
import pathlib, sys
import mujoco
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); from paths import MODULES  # noqa: E402
sys.path.insert(0, str(MODULES))
from common import require_model  # noqa: E402

FEET = ('FL', 'FR', 'RL', 'RR')
TRAIN_OPT = dict(timestep=0.004, iterations=4, ls_iterations=8, impratio=1.0)


def spec(variant='repo', **over):
    s = mujoco.MjSpec.from_file(require_model(scene=True))
    if variant == 'repo':
        return s
    assert variant == 'train', variant
    opt = TRAIN_OPT | over
    s.option.timestep = opt['timestep']; s.option.iterations = opt['iterations']
    s.option.ls_iterations = opt['ls_iterations']; s.option.impratio = opt['impratio']
    s.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    for g in s.geoms:
        if g.name in FEET:
            g.condim = 3
        elif g.name != 'floor':
            g.contype = 0; g.conaffinity = 0
    return s


def model(variant='repo', **over):
    return spec(variant, **over).compile()


if __name__ == '__main__':
    for v in ('repo', 'train'):
        m = model(v)
        print(v, 'dt', m.opt.timestep, 'cone', m.opt.cone, 'iter', m.opt.iterations, 'ls', m.opt.ls_iterations,
              'impratio', m.opt.impratio, 'colliding geoms', int(((m.geom_contype | m.geom_conaffinity) > 0).sum()),
              'mass', round(float(m.body_mass.sum()), 6), 'nu', m.nu)
