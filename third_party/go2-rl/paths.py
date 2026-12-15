"""Where this project finds go2-nav-sim, the simulation it builds on (not copied here).

go2-nav-sim (github.com/Armanasq/go2-nav-sim) provides the Go2 model loader (modules/common.py, sim.py), the pinned MuJoCo
Menagerie Go2 model (modules/fetch_go2.sh), module 09's model-based controller and module 16's evaluation harness. Every
script here evaluates on exactly that code. scripts/setup.sh checks it out at the pinned commit below into
third_party/go2-nav-sim; set GO2_NAV_SIM to use another checkout."""
import os, pathlib, sys

REPO = pathlib.Path(__file__).resolve().parent
NAV_SIM_COMMIT = '83fcb8558122515fef814be97dc38eadeb45e69c'
NAV_SIM = pathlib.Path(os.environ.get('GO2_NAV_SIM', REPO / 'third_party' / 'go2-nav-sim')).resolve()
MODULES = NAV_SIM / 'modules'
RL_PYTHON = pathlib.Path(os.environ.get('GO2_RL_PYTHON', REPO / '.venv-rl' / 'bin' / 'python'))

if not (MODULES / 'm16_learning' / 'learning.py').exists():
    sys.exit(f'go2-nav-sim not found at {NAV_SIM}: run scripts/setup.sh (or set GO2_NAV_SIM to a checkout of commit '
             f'{NAV_SIM_COMMIT[:7]})')
