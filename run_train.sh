#!/bin/bash
# usage: run_train.sh GPU NAME STEPS SEED ARM(base|ekfm) [NUM_EVALS]. Runs in tmux run-go2ep-NAME, log runs/NAME.log
set -e
GPU=$1; NAME=$2; STEPS=$3; SEED=$4; ARM=$5; NE=${6:-21}
cd "$(dirname "$0")"
ENV=$(python3 -c "import json;e=json.loads(json.load(open('third_party/go2-rl/runs/C/config.json'))['args']['env']);
e.update({'linvel_err': {'model': 'results/error_model.json', 'g': [0, 2], 'a': [0, 1.5]}} if '$ARM'=='ekfm' else {});print(json.dumps(e))")
mkdir -p runs
tmux new-session -d -s run-go2ep-$NAME "export GO2_NAV_SIM=${GO2_NAV_SIM:-\$HOME/go2-estimator-policy/third_party/go2-nav-sim} CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false; .venv-rl/bin/python -W default train_ekf.py --name $NAME --num_timesteps $STEPS --seed $SEED --num_evals $NE --graph_cache_max 2 --env '$ENV' 2>&1 | tee runs/$NAME.log; echo EXIT \${PIPESTATUS[0]} >> runs/$NAME.log"
echo started $NAME on GPU $GPU
