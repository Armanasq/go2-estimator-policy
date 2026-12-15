#!/bin/bash
# Fetch exported fine-tune policies from the GPU host ($GPU_HOST, an ssh alias), evaluate each once on laptop CPU (output to runs/<name>.eval.log, not printed).
cd "$(dirname "$0")"
ALL="ft_base_s0 ft_base_s1 ft_base_s2 ft_base_s3 ft_base_s4 ft_ekfm_s0 ft_ekfm_s1 ft_ekfm_s2 ft_ekfm_s3 ft_ekfm_s4"
while true; do
  left=0
  for n in $ALL; do
    [ -f runs/$n.eval.done ] && continue; left=1
    if [ ! -f runs/$n/final.npz ]; then
      ssh -o BatchMode=yes -o ClearAllForwardings=yes "${GPU_HOST:?set GPU_HOST}" "cd ~/go2-estimator-policy && grep -q EXPORTED runs/$n.log 2>/dev/null && tar cf - runs/$n/final.npz runs/$n/config.json runs/$n.log" 2>/dev/null | tar xf - 2>/dev/null
    fi
    if [ -f runs/$n/final.npz ] && grep -q EXPORTED runs/$n.log 2>/dev/null; then
      OMP_NUM_THREADS=1 nice -n 5 ../go2-nav-sim/.venv-modules/bin/python -W default eval_trained.py $n > runs/$n.eval.log 2>&1 && touch runs/$n.eval.done
    fi
  done
  [ $left = 0 ] && break; sleep 30
done
echo COLLECT_DONE
