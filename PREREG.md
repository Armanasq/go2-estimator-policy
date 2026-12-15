# Step 1: evaluation-only EKF velocity swap (no training)

Written before any code in this repo ran: 2026-12-15 (laptop clock).

## Question
Trained PPO policies get base linear velocity in their observation. If the module 11 QEKF supplies that velocity on CPU
MuJoCo instead, does tracking (P2) get worse? Is any loss due to the *structure* of the EKF's error (slow, correlated)
rather than its size, and does closing the loop add anything beyond that?

## Inputs (frozen; sha256 in `third_party/go2-rl/SOURCES.sha256`)
- Policies: go2-rl-locomotion runs C, D, A3 and Cd (`final.npz`), copied from server A. All are seed-0 runs.
- Evaluation: module 16's fixed commands (`EVAL_CMDS`, 10 commands, 4 s each; P2 = mean over commands of |e_xy| over the
  last 2 s), on go2-nav-sim at 83fcb85 (the commit go2-rl pins).
- EKF: go2-nav-sim m11 `QEKF` with the settings behind its reported result:
  - Noise(contact = 0.03, fk = 0.004), rolling radius 0.01416 m, no slip test.
  - Contact from noisy foot force (3 N) with 12/3 N hysteresis and 0.06 s settling.
  - 250 Hz IMU, averaged over the two physics steps; module 06 gyro and accelerometer models with the bias prior
    (5e-3 rad/s, 0.1 m/s^2); 14-bit encoders with backward-difference rates at 500 Hz.
  - Filter initialised at the true pose and velocity of the settled stand, with biases at zero and m11's P0.
- Only the 3 linear-velocity numbers of the observation change. The policy receives
  v_hat_body = R_hat^T v_hat_imu - w_hat x r_imu. Everything else stays noise-free, as in the go2-rl evaluation.

## Arms (each one a closed-loop run, same commands; seeds = sensor or noise seeds 1..5)
| Arm | Velocity given to the policy |
|---|---|
| truth | exact body velocity (the go2-rl evaluation) |
| white_train | truth + U(-0.1, 0.1) per axis, drawn fresh each 20 ms policy step (the training noise) |
| ekf | live QEKF estimate (closed loop) |
| replay | truth + the error time series of the `ekf` arm for the same policy, command and seed (structure, no feedback) |
| white_matched | truth + Gaussian, drawn fresh each policy step, per-axis SD = that `ekf` run's error RMS (size, no structure) |

## Smoke test (policy C; commands (0.5,0,0) and (0,0,0); seed 1; every arm; end-to-end table). Pass criteria
- **S1, known answer from an independent source:** the go2-rl results.json, produced on server A with MuJoCo 4.1.0. The truth
  arm on all 10 commands reproduces C's P2 = 0.011955 m/s within 0.0006 (5 %), with 0 falls. The laptop runs MuJoCo
  3.3.0, so on a FAIL: install mujoco 4.1.0 (a small wheel) in a venv here and repeat. No tolerance changes.
- **S2:** the model with sensors (`m06 build_model`) gives the same truth-arm P2 as `sim.load` to within 1e-9.
  Sensors must not change the dynamics.
- **S3, physics:** standing still (command 0), the mean true accelerometer reading rotated to world is (0, 0, +9.81)
  within 0.3 m/s^2, and the mean true gyro is within 0.01 rad/s of zero.
- **S4, against m11's published result:** on the truth arm with the EKF running in shadow, command (0.5,0,0): velocity
  error RMSE in [0.01, 0.06] m/s (m11 QEKF: 0.029 on module 09's course), and mean velocity NEES/3 in [0.2, 5].
- **S5, code path:** the replay arm with an all-zero error trace reproduces the truth arm exactly.

Any FAIL stops the work until a test finds its cause. Warnings are findings.

## Full run
Policies C, D, A3, Cd × 10 commands. Truth once (it is deterministic). Every other arm × seeds 1..5.

## Decision rules (fixed now)
- Per policy and arm, P2 is averaged over seeds. SE is the SD across seeds divided by √5.
- **Gap** = P2(ekf) − P2(truth). It counts as **material** if it exceeds both 2 SE and 0.0033 m/s (10 % of the
  registered P2 threshold of 0.033) on at least 3 of the 4 policies, or if the ekf arm has falls where truth has none.
- **Structure effect** = P2(replay) − P2(white_matched). **Feedback effect** = P2(ekf) − P2(replay). The same 2 SE rule
  applies to each, reported with sign.
- **Kill (review item 8):** if the gap is not material, the training arms of task 1 (an EKF inside PPO) are not built.
  The result is reported as "the EKF does not limit flat-ground tracking for these policies".
- Also reported: EKF velocity error (RMSE, mean along the command, NEES/3) in the closed-loop arm. These are the first
  EKF numbers on the PPO gait.

## Known limits
- One training seed per policy: these results speak about these 4 policies, not about PPO in general.
- Flat ground only, no friction sweep in this step.
- MuJoCo 3.3 vs 4.1, see S1.
- The EKF's velocity covariance is about 2× conservative (review). NEES is reported, not corrected.

## Amendment 1 (2026-12-15, after the smoke test, before the full run)
- **Replay arm, design error found in the smoke test:** replaying a run's own EKF error reproduced the `ekf` arm exactly
  (P2 0.00728 = 0.00728, same max). The simulation is deterministic, so the same error recreates the same observations
  and the same trajectory, and "feedback effect = ekf − replay" was 0 by construction.
  - Change: `replay` now adds the EKF error trace of the **next** sensor seed (s mod 5 + 1), same policy and command.
    The trace keeps the EKF's structure but is not coupled to this trajectory.
  - The old arm is kept as check **S6**: self-replay must equal `ekf` exactly (determinism and bookkeeping).
- **S3 FAIL, cause found by test** (`tests/diag_s3_gyro.py`): the gyro equals MuJoCo's body angular velocity to 2e-16,
  and the base really yaws −2.07° in 2 s at command 0 (−0.0181 rad/s from the pose, −0.0182 from the gyro). The
  criterion assumed the policy stands still. That assumption was wrong; the sensor is right. The threshold was not
  changed, and S3 stays recorded as FAIL with this cause.
- **Added known answer for the EKF wiring** (`tests/known_answer_m09.py`, criterion written before it ran): module 09's
  trot on m11's course gives an online QEKF velocity RMSE of 0.0226 m/s, against m11's published 0.0288 and the accepted
  range [0.020, 0.040]. PASS.
- **Warning finding:** on the PPO gait the EKF error is about 2× that, dominated by vertical bias: smoke cmd 0.5 truth
  arm RMSE 0.058, window mean vz −0.055. Reported as a result, not fixed.
- **S6 FAIL as written ("exactly"), cause found by test** (`tests/diag_s6_rounding.py`): self-replay P2 differs from the
  ekf arm by 5e-15. v_true + (v_ekf − v_true) differs from v_ekf by ≤ 7e-18 in 52 of 200 steps. The first differing
  policy input is off by 2e-19, growing to 6e-13 by the end of the episode. This is float rounding, not bookkeeping.
  Recorded as FAIL with cause; nothing was changed.

## Amendment 2 (after the full run; everything here is EXPLORATORY, not registered)
- **Amendment 1 was also degenerate (my error):** replay at seed s equals ekf at seed s+1 to 7 digits on all 4 policies.
  In a deterministic simulation the sensor seed acts only through the EKF error trace, so replaying seed s+1's trace
  recreates that run. The feedback effect (ekf − replay) is **not identified** by the registered design. Primary rule
  (gap) unaffected; "structure" = ekf vs white_matched (replay is a permutation of ekf).
- Exploratory decoupled control: replay **another policy's** EKF error trace, same command and seed (C←D, D←C,
  Cd←C, A3←C). `explore_cross_replay.py`.

## Step 1b: mechanism test (written 2026-12-15 before running `mechanism.py`)
- **Hypothesis "the policy tracks its belief":** the policy drives its *observed* velocity to the command.
  Under the ekf arm, the true speed error then shifts by −(EKF bias).
- **Test:** per policy × command × horizontal axis × seed, regress over the last 2 s:
  - y = (mean true body velocity, ekf arm) − (mean true body velocity, truth arm);
  - x = −(mean EKF error, ekf arm).
- **Confirmed** if slope is in [0.7, 1.3] and R² > 0.7 on pooled data, and on each of C, D, Cd separately.
- **Also reported:**
  - per-command EKF bias (x, y, z) and its relation to the command;
  - A3's signed truth-arm speed error. The deadband explanation predicts undershoot on the commands where the EKF
    helps it.

## Step 1b result (mechanism.py, results/mechanism.json)
- **Not confirmed as written.** The slope of the shift in true velocity against −(EKF bias):
  - pooled 0.667 (R² 0.92); C 0.705, D 0.679, Cd 0.703; A3 0.53.
  - The criterion required [0.7, 1.3] pooled and for each of C, D, Cd, so it fails.
- The relation is strongly linear. The policy passes on about 0.68 of the EKF's horizontal bias.
- **The EKF reads forward speed low,** more at higher speed: −0.027 at 0.5 m/s and −0.05 to −0.07 at 0.8 m/s.
  Vertical bias grows the same way.
- **A3 undershoots on forward commands** (−0.02 to −0.033) in the truth arm, which is where the EKF helps it.

## Step 2: training with an EKF error model (written 2026-12-15, before any training run)
- **Question:** does PPO trained with a fitted EKF-error model in its velocity observation lose less tracking when the
  live EKF supplies velocity at deployment?
- **Error model** (`fit_error_model.py` → `results/error_model.json`; fitted on ekf-arm logs of the 4 existing policies,
  sensor seeds 1-3):
  - e = g·(G·[vx, vy, |v_xy|] + c) + r, with r a per-axis AR(1) at 50 Hz (fitted phi, s).
  - Per episode: g ~ U(0, 2) and an AR scale ~ U(0, 1.5). r starts from its stationary distribution.
  - This is added on top of the existing ±0.1 uniform noise.
- **Arms** (run C's exact recipe: env overrides from runs/C/config.json, 200 M steps, PPO unchanged,
  graph_cache_max 2):
  - `base`: seeds 1, 2, 3, plus the existing C (seed 0, trained on server A).
  - `ekfm`: the same recipe plus the error model, seeds 0, 1, 2, 3.
  - GPUs: server B 2× RTX 4090, laptop RTX 4090. They differ from server A's 5070, and GPU training is not bitwise reproducible
    anyway (go2-rl D6).
- **Deciding measurement** (CPU, swap.py): P2 with live EKF velocity (ekf arm, sensor seeds 1-5) per trained policy.
  Also P2 with truth velocity.
- **Answerability:** the effect to detect is at most the step 1 gap (≈ 0.011 m/s). The seed SD of P2 is measured here
  from the `base` seeds.
  - With n = 4 per arm (Welch), the MDE is ≈ 2.4 SD.
  - Before any `ekfm` result is read, report the base seed SD and the MDE it implies. If MDE > 0.011, the question
    is declared unanswerable at n = 4 and more seeds are proposed; no claim either way is made.
- **Decision:** ekfm "reduces the EKF gap" if mean P2_ekf(ekfm) − mean P2_ekf(base) < −2 SE (Welch) and the
  reduction is ≥ 50 % of the base arm's mean gap (P2_ekf − P2_truth).
  - **Cost:** P2_truth(ekfm) − P2_truth(base). It is material if > 0.0033 m/s and > 2 SE.
- **Smoke test first** (before any 200 M run):
  - A 2 M-step run of each arm on each GPU must finish with finite losses.
  - With the error model on, the logged observation error must have mean and SD matching the model within 10 %
    over 10⁵ env steps.
  - With the error model off, the first observation must equal go2_env's bit for bit (same rng).
  - Exporting through policy_np and running a CPU swap smoke on the 2 M policy must work end to end.
- **Not covered:** a learned velocity estimator and no-velocity-plus-history runs. go2-rl Addendum 6 (N, NH) is being
  trained by the server A session now; its results will be read in place.
- **Smoke T1/T3/T2a first run (2026-12-15), causes found by `tests/diag_train_smoke.py`:**
  - **T1:** my test compared 20 steps, not the registered first observation. The original go2_env, run twice,
    differs by 4.3e-5 (GPU nondeterminism, go2-rl D6). The step programs (HLO) of go2_env and EkfJoystick-off are
    identical. T1 is now run as registered, plus T1b (HLO identity).
  - **T3, real bug:** the AR draw split info['rng'] and shifted go2_env's stream. Fixed with fold_in. The test now
    checks rng-stream equality and the first observation.
  - **T2a:** relative error 3.8e-5 from GPU TF32 rounding of G @ f. Replaced by an explicit multiply-and-sum.
    Threshold unchanged.

## Amendment 3 (2026-12-15, before any step-2 policy was evaluated): fine-tuning design
- **Measured cost:** a PPO training step takes 0.98 s for 163,840 env steps, so the true throughput is about 167k steps/s
  per GPU (brax's training/sps of 1.7M is not wall throughput). Two jobs on one GPU split it; it doesn't add up.
  From-scratch 200 M runs cost 20-35 min per GPU-run. Seven of them took about 2 h on 3 GPUs.
- **Change:** both arms continue from run C's final checkpoint (`--restore`, same normaliser, policy and value):
  - `ft_base`: 50 M steps, C's recipe, no error model.
  - `ft_ekfm`: 50 M steps, C's recipe plus the error model.
  - Seeds 0-4 in each arm, num_evals 3.
  - The from-scratch runs were stopped at 10-30 %, none evaluated; their logs are kept.
- **Question changes to:** does fine-tuning with the error model reduce the EKF gap relative to fine-tuning
  without it? Same deciding measurement, decision rule, cost rule and MDE reporting (now n = 5 per arm, Welch).
  From scratch is deferred.
- **graph_cache_max:** the first round runs 2 (go2-rl's value) on server B GPU0 and 8 on GPU1. If 8 is faster with no
  out-of-memory, it is used for the rest. It does not change the computation, only Warp's CUDA-graph cache.

## Step 3 (2026-12-15T17:55Z, before B or C_s1 is evaluated with any EKF): the retuned EKF on held-out policies
- **Why:** step 1's exploratory sweep found that contact settling 0 ms (module 11 default 60 ms) brings the EKF on PPO
  gaits back to about module 09's error. It was tuned on the evaluated policies, so it needs a test on policies not used
  for tuning or for fitting the error model.
- **Answerability, measured first (`answerability_step3.py`, `results/answerability_step3.json`):** on the tuning
  policies, the paired per-seed SD of P2(default) − P2(settle 0) is 0.0024-0.0027 (C, D, Cd, seeds 1-5). With 10 seeds
  the paired MDE (t, α 0.05, power 0.8) is about 3.15 × 0.0025 / √10 ≈ 0.0025 m/s. The effect on the tuning policies
  was 0.0047-0.0099. Answerable for an effect of that size.
- **Policies:** go2-rl `B` and `C_s1` (C's recipe, training seed 1), copied from server A with sha256 appended to
  `third_party/go2-rl/SOURCES.sha256`. Never used here before. A policy that does not take linear velocity with no
  history is dropped and reported.
- **Arms:** truth, ekf (settling 60 ms), ekf0 (settling 0 ms). Sensor seeds 1-10, same 10 commands, all else as step 1.
- **Smoke test:** truth P2 reproduces go2-rl's results.json (B 0.044218798629, C_s1 0.012945958892) to 1e-9, 0 falls.
  Plus the settle-0 path known answer already passed (ft_base_s0, seeds 1-5, equals explore_heldout.json).
- **Rule, per policy:** R = P2(ekf) − P2(ekf0), paired by seed. The retune is confirmed on a policy if R > 2 SE and
  R ≥ 50 % of that policy's default gap P2(ekf) − P2(truth). If the default gap is not material (≤ 0.0033 or ≤ 2 SE),
  the policy is reported as not informative for the rule. Confirmed overall if it holds on every informative policy.
- **Descriptive, not tested:** the remaining gap P2(ekf0) − P2(truth) set beside go2-rl's no-velocity runs N_s0
  (0.0174) and NH_s0 (0.0165), one training seed each, read from the server A session's validate logs.
- **Not done, and why:** a learned velocity estimator. Against the retuned EKF its headroom on C is at most 0.0033
  m/s (gap at settling 0: C 0.0033, D 0.0041, Cd 0.0071), about equal to its 10-seed MDE, and go2-rl's NH line already
  decodes velocity from history.
