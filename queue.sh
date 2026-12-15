#!/bin/bash
# usage: queue.sh GPU GCM "name:seed:arm name:seed:arm ..."   fine-tune from C (Amendment 3), 50M steps, then export.
cd "$(dirname "$0")"
GPU=$1; GCM=$2; JOBS=$3
export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false
export GO2_NAV_SIM=${GO2_NAV_SIM:-$HOME/go2-estimator-policy/third_party/go2-nav-sim}
for j in $JOBS; do
  IFS=: read NAME SEED ARM <<< "$j"
  ENV=$(python3 -c "import json;e=json.loads(json.load(open('third_party/go2-rl/runs/C/config.json'))['args']['env']);
e.update({'linvel_err': {'model': 'results/error_model.json', 'g': [0, 2], 'a': [0, 1.5]}} if '$ARM'=='ekfm' else {});print(json.dumps(e))")
  .venv-rl/bin/python -W default train_ekf.py --name $NAME --num_timesteps 50000000 --seed $SEED --num_evals 3 \
     --graph_cache_max $GCM --restore third_party/go2-rl/runs/C/final.pkl --env "$ENV" > runs/$NAME.log 2>&1
  echo EXIT $? >> runs/$NAME.log
  CUDA_VISIBLE_DEVICES="" .venv-rl/bin/python export.py $NAME >> runs/$NAME.log 2>&1 && echo EXPORTED >> runs/$NAME.log
done
echo QUEUE_DONE
