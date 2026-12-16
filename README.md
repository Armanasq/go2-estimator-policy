# go2-estimator-policy

This repository asks whether a model-based state estimator (the QEKF of go2-nav-sim module 11) limits trained RL locomotion policies (go2-rl-locomotion, PPO on MJX) when it supplies the velocity that ground truth supplied in training, and whether training on a model of the estimator's error helps. Owner: Arman Asgharpoor. Started 2026-12-15. Both steps are written up in `REPORT.md`, and the plan they followed, with its amendments, is in `PREREG.md`.

Step 1 runs on CPU and trains nothing:

- `swap.py` runs the evaluation. `python swap.py smoke` is the smoke test and is re-run after every change, `python swap.py full 16` is the full run
- `analyse.py` applies the registered rules and writes `results/summary.json`
- `mechanism.py` is the step 1b test, `fit_error_model.py` fits the EKF error model used in step 2
- `explore_cross_replay.py`, `explore_ekf_sources.py`, `explore_heldout.py`, `explore_m09_settle.py` and `explore_delay.py` are exploratory (`swap.OBS_DELAY` adds a one-step observation delay) and were not registered
- `tests/` holds the diagnoses of the smoke-test failures and the known-answer test of the EKF wiring against module 11's published RMSE

Step 2 fine-tunes run C on GPU with and without the error model:

- `train_ekf.py` is go2-rl's `train.py` with the error model added to the velocity observation, `smoke_train.py` is its smoke test
- `queue.sh` runs a list of fine-tunes on one GPU and exports each policy with `export.py`
- `eval_trained.py` scores trained policies on CPU with truth and live EKF velocity, `collect_eval.sh` fetches and scores them as they finish, `analyse_ft.py` applies the registered rules in two phases

Step 3 tests the retuned EKF (contact settling 0 ms) on two held-out policies, on CPU:

- `answerability_step3.py` measures the headroom and MDE before the test, `step3.py smoke` and `step3.py full` run it and write `results/step3.json`

`third_party/go2-rl/` holds frozen copies of the policies, training and evaluation code from go2-rl-locomotion at f671d2c, with sha256 in `SOURCES.sha256`. The CPU scripts run with go2-nav-sim's `.venv-modules` (MuJoCo 3.3.0, which reproduces the server A MuJoCo 4.1.0 P2 to 3e-14) and with `GO2_NAV_SIM`, which defaults to `~/project/go2-nav-sim` and must be at 83fcb85. The GPU scripts need the pinned environment in `third_party/go2-rl/requirements-rl.txt`.

`PREREG.md` was written and hashed before each step ran. For publication, two host names were replaced by "server A" and "server B" and one local path was removed, nothing else. The sha256 of the version used during the work was 3428d23d9dce59ff54acaceca868ec3da84721f2ca90ca8d8e1d34ff06b1433d, and `PREREG.sha256` holds the hash of the published file.

A short project page with the method, the equations and figures is at https://armanasq.github.io/go2-estimator-policy/ (source in `docs/`). `docs/make_figures.py` redraws the figures from `results/*.json` with `.venv-modules`, and stops if its re-simulated velocity trace does not reproduce the stored P2 of that run.

`video/` holds the pipeline for the training-progression video on the project page: `export_ckpts.py` (with `.venv-rl`, CPU) exports every checkpoint of a run, `make_video.py` (with `.venv-modules`) scores each one on the 10 commands, replays the chosen ones under identical conditions and writes the MP4 and a JSON of the numbers, and `smoke.py` is its smoke test on run C's checkpoints from go2-rl (copied to `runs/C_full/`). The run shown is `runs/C_dense` (config and learning log included), trained with `run_train.sh 0 C_dense 60000000 0 base 31` (brax rounds the 60 M steps requested up to whole evaluation intervals, 98.3 M).

A separate study of off-policy learning (FastTD3 re-implemented in JAX) on the same Go2 task is in github.com/Armanasq/go2-offpolicy. Its curves are copied to `results/offpolicy_curves.json` for figure 6 of the project page, and its plateau analysis (steps 1 to 4) to `results/offpolicy_why.json` for figures 7 and 8. The off-policy video `docs/media/offpolicy_tracking.mp4` is rendered by go2-offpolicy's `video/make_video.py`. Each file names its source commit.
