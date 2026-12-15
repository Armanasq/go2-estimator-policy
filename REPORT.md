# Step 1 report: does the module 11 EKF limit the PPO Go2's tracking? (2026-12-15)

Laptop, CPU only, 0 GPU-h. Nothing was trained or downloaded. The policies and evaluation code were copied from server A (sha256 in `third_party/go2-rl/SOURCES.sha256`). The registered plan is `PREREG.md` (sha256 in `PREREG.sha256`) with two amendments. My own errors come first, then the smoke test, then the results.

## Self-reported errors
1. The registered replay arm was degenerate, twice.
   - Replaying a run's own EKF error recreates that run exactly, because the simulation is deterministic.
   - The fix in Amendment 1 (another sensor seed's trace) recreates the ekf run of that other seed. Measured: replay(s) equals ekf(s+1) to 7 digits on every policy.
   - The registered "feedback effect" is therefore not identified. I should have seen that the sensor seed acts only through the error trace.
   - The decoupled control that does work (another policy's trace) was chosen after seeing results, so it is exploratory.
2. S3's criterion assumed the policy stands still at command 0. It yaws at −0.018 rad/s. The gyro was correct (equal to MuJoCo's to 2e-16). S3 stays FAIL with that cause, found by `tests/diag_s3_gyro.py`.
3. S6's criterion ("exactly") ignored float rounding. v_true + (v_ekf − v_true) ≠ v_ekf at the 1e-18 level, and the gap grows to a 5e-15 difference in P2. It stays FAIL with that cause, found by `tests/diag_s6_rounding.py`.

## Smoke test (policy C, `python swap.py smoke`, plus two tests)

| Check | Criterion | Measured | Result |
|---|---|---|---|
| S1, known answer from server A (MuJoCo 4.1) | C P2 = 0.011955 ± 0.0006, 0 falls | 0.0119552258586 (diff 3e-14), 0 falls | PASS |
| S2, sensors leave dynamics unchanged | ≤ 1e-9 | 0 | PASS |
| S3, standing gyro and accelerometer | acc (0,0,9.81) ± 0.3, gyro ≤ 0.01 | acc OK, gyro z −0.018 = true yaw rate | FAIL, cause found |
| S4, shadow EKF on PPO gait | RMSE in [0.01, 0.06], NEES/3 in [0.2, 5] | 0.058, 0.93 | PASS (at the edge, see below) |
| S5, zero replay = truth | exact | exact | PASS |
| S6, self-replay = ekf | exact | 5e-15 off (rounding) | FAIL, cause found |
| Known answer: online EKF on module 09's trot over m11's course (`tests/known_answer_m09.py`, criterion written first) | m11 published 0.0288, accept [0.020, 0.040] | 0.0226 | PASS |

No warnings appeared in any run (`results_full.log`).

## Result (registered rule): the gap is material on 3 of 4 policies

P2 is the mean speed error over 10 fixed commands, in m/s. Each value is the mean of sensor/noise seeds 1-5. Gap = ekf − truth, ± SE (paired by seed).

| Policy | truth | white_train | white_matched | ekf | Gap | Material? |
|---|---|---|---|---|---|---|
| C | 0.0120 | 0.0117 | 0.0114 | 0.0248 | +0.0128 ± 0.0015 | yes |
| D | 0.0118 | 0.0121 | 0.0119 | 0.0229 | +0.0111 ± 0.0014 | yes |
| Cd | 0.0117 | 0.0114 | 0.0118 | 0.0224 | +0.0107 ± 0.0013 | yes |
| A3 | 0.0297 | 0.0311 | 0.0295 | 0.0263 | −0.0034 ± 0.0014 | no (the EKF helps) |

No arm fell. The verdict under the registered rule is material. Supplying velocity from the EKF roughly doubles the tracking error of the three good policies (≈ 0.012 to 0.022-0.025 m/s), which is worse than module 09 (0.0164) and DAgger (0.0167). The kill condition is not met, so the training arms of task 1 are justified.

The structure of the error matters more than its size. White noise at the same per-axis RMS as the EKF error (white_matched) changes P2 by ≤ 0.0006 m/s, and the training noise (white_train) changes it by ≤ 0.0014. The EKF error at the same RMS costs +0.011 to +0.013.

An exploratory, decoupled control (`explore_cross_replay.py`) replayed another policy's EKF error trace, with the same command and seed, onto truth:

| Target ← source | Cross replay | Target's own ekf arm | Difference |
|---|---|---|---|
| C ← D | 0.0216 | 0.0248 | −0.0031 ± 0.0005 |
| D ← C | 0.0268 | 0.0229 | +0.0039 ± 0.0007 |
| Cd ← C | 0.0264 | 0.0224 | +0.0040 ± 0.0004 |

All three stay 0.010-0.015 above white_matched. The direction of the difference follows the source, and C's trace is the larger one (RMSE 0.048 against 0.041 for D). An EKF-shaped error replayed open loop thus reproduces most of the degradation, so coupling the error to the policy's own trajectory is not needed to explain it. This control was not registered.

## EKF on the PPO gait (first measurement)

| Policy | Closed-loop velocity RMSE (m/s) | NEES/3 | Window mean error, body x / y / z (m/s) |
|---|---|---|---|
| C | 0.048 | 0.56 | −0.019 / −0.001 / −0.029 |
| D | 0.041 | 0.41 | −0.014 / −0.004 / −0.023 |
| Cd | 0.039 | 0.34 | −0.012 / −0.003 / −0.021 |
| A3 | 0.033 | 0.33 | −0.011 / −0.002 / −0.017 |

On module 09's trot the same online pipeline gives 0.023 m/s with a vertical bias of +0.01. On the PPO gaits the EKF is 1.4-2× worse and has a consistent negative bias in x and z. NEES/3 of 0.33-0.56 means the velocity covariance is 2-3× conservative, so any "+ covariance" arm would feed the policy a mis-scaled covariance.

## What this does not show
- Only 4 policies, one training seed each, all from one reward family. The gap holds for these policies, not for PPO in general
- The registered design does not identify the feedback effect, and the decoupled control is post hoc
- The mechanism is a hypothesis and is untested. The EKF reads forward speed low (x bias −0.011 to −0.019, averaged over commands of both signs), so accurate policies would overshoot. A3 undershoots because of its known deadband, so the same bias would partly compensate and explain why the EKF helps it. The x bias is averaged over commands with opposite directions, and a per-command breakdown is needed before claiming this
- It is not established why the EKF is worse on PPO gaits. Candidates are foot slip during stance, short stance phases against the 60 ms contact settling, and the rolling-radius fit, which was made on module 09's trot
- Flat ground, 10 fixed commands, no friction sweep, no pushes
- The EKF starts at the true state. A perturbed start would add an initial transient

## Next
1. A per-command and per-axis breakdown of the EKF bias, and a test of the overshoot mechanism. CPU, about an hour.
2. Fix or characterise the EKF on PPO gaits. Refit the rolling radius on the PPO gait, test slip and contact timing, then check whether the gap shrinks.
3. Then the training arms on server A GPU1, about 8-12 GPU-h. Training on a fitted EKF error model comes first, as the cheapest option, before writing a JAX EKF. A learned velocity estimator would be added as the strongest baseline. No-velocity runs are already registered in go2-rl Addendum 6, owned by the server A session.

---

# Step 1b: mechanism (pre-registered, `mechanism.py`, `results/mechanism.json`)

Not confirmed as written. The policy's true velocity shifts linearly with −(EKF bias), with R² 0.89-0.94. The slope is about 0.68 (pooled 0.667, C 0.705, D 0.679, Cd 0.703), but the criterion was [0.7, 1.3], pooled and for each policy, so it fails. The policies pass on about two thirds of the EKF's horizontal bias, not all of it.

Two further observations. The EKF's forward bias grows with speed, from −0.027 at 0.5 m/s to −0.05 to −0.07 at 0.8 m/s. A3 undershoots forward commands (−0.02 to −0.033 m/s) in the truth arm, and those are the commands where the EKF helps it (0.8 m/s: 0.034 to 0.012). This is descriptive support for the deadband explanation.

# Exploratory: why the EKF is worse on PPO gaits (`explore_ekf_sources.py`, shadow EKF, seeds 1-3)

| Configuration | EKF velocity RMSE, C | RMSE, A3 | Window bias z, C |
|---|---|---|---|
| m11 defaults (60 ms contact settling) | 0.045 | 0.032 | −0.027 |
| settling 0 ms | 0.029 | 0.023 | +0.007 |
| settling 4 / 10 / 20 / 30 / 40 ms | 0.031 / 0.043 / 0.052 / 0.048 / 0.042 | 0.025 / 0.031 / 0.036 / 0.034 / 0.031 | |
| exact contact (Fz > 1 N, no noise, no settling) | 0.058 | 0.032 | +0.011 |
| rolling radius 0 / 2× | 0.057 / 0.040 | 0.043 / 0.029 | |
| ideal IMU | 0.040 | 0.027 | −0.029 |

Contact timing has the largest effect. Module 11's 60 ms settling was tuned on module 09's trot. On the PPO gaits a short settling brings the EKF back to module 09's error level (0.029 against 0.023) and removes the vertical bias. The response to settling is not monotone, and 20 ms is the worst. Exact contact detection is worse than noisy detection without settling. One possible cause is that a 1 N threshold catches the soft-foot rebound, but this is untested. IMU noise matters little.

All of this is exploratory, and the settings were tuned on the evaluation policies themselves. An EKF retuned this way would need its own pre-registered test on held-out policies.

I found and fixed a bug of mine during this run. `Imu` quantised even when the step q = 0, which gave NaN in the ideal-IMU configs (warning: "invalid value encountered in multiply"). The registered runs used q > 0, and the smoke test gives identical numbers after the fix.

---

# Step 2: fine-tuning with a fitted EKF error model (PREREG step 2 + Amendment 3)

## Self-reported errors in step 2
1. I read brax's training/sps (1.7 M/s) as throughput. The real rate is about 167k env steps/s per GPU, and one PPO step of 163,840 env steps takes 0.98 s. Because of that I first ran 2 jobs per server B GPU, which gave no speed-up since they share the rate, and I planned 200 M-step runs from scratch. Those were stopped at 10-30 % and not evaluated. The design changed to fine-tuning (Amendment 3) before any step-2 result was read.
2. My hand-off watcher waited for `QUEUE_DONE` in a log file, but queue.sh prints it to the terminal. The laptop GPU sat idle for about 25 minutes before I noticed.
3. Three smoke-test faults were found before any training run (`tests/diag_train_smoke.py`). One was a bitwise criterion that GPU stepping cannot meet (go2-rl D6 had already documented this). One was a real bug, where the error-model noise shifted go2_env's random stream, now fixed. The last was GPU TF32 rounding in a 3×3 matmul, also fixed.

## Smoke test (`smoke_train.py`, server B and laptop GPUs): PASS

| Check | Result |
|---|---|
| T1: first observation with the model off = go2_env's | identical |
| T1b: step program (HLO) with the model off = go2_env's | identical |
| T2a: observation error = model, exactly | 6.5e-8 (server B), 1.7e-7 (laptop) |
| T2b: AR(1) stationary SD within 10 % | yes |
| T2b: lag-1 autocorrelation within 0.02 of phi | yes |
| T3: go2_env's random stream unchanged with the model on | yes |
| 2 M-step training runs, both arms | finite losses |
| Export and CPU swap evaluation, end to end | works |
| Restore check: fine-tune step-0 eval reward = C's final | 45.60 vs 45.597 |

## Phase 1 (base arm only, computed before any ekfm number was read)

| Base arm, 5 seeds | Truth | Live EKF |
|---|---|---|
| Seed SD of P2 | 0.0032 m/s | 0.0047 m/s |
| MDE (n = 5 per arm, Welch, α 0.05, power 0.8) | 0.0064 m/s | 0.0094 m/s |

The base gap is 0.0112. The MDE under the EKF is 84 % of the gap, so the question is answerable, but only a large reduction is detectable. An SD from 5 seeds has a 95 % interval of about 0.6-2.9×.

## Phase 2: registered result

| Fine-tuned 50 M steps from C | P2 truth (mean of 5 seeds) | P2 live EKF | Gap |
|---|---|---|---|
| base (no error model) | 0.0123 | 0.0235 | 0.0112 |
| ekfm (fitted error model) | 0.0136 | 0.0166 | 0.0030 |

Under the EKF the effect is −0.0069 ± 0.0023 m/s (Welch p = 0.026), a 62 % reduction of the gap. The registered rule passes (< −2 SE and ≥ 50 %). Under truth the cost is +0.0013 ± 0.0018, not material. No arm fell.

The effect is below the phase-1 MDE of 0.0094. It was detected anyway, but the power to see an effect this size was below 0.8, so the result is more fragile than its p-value suggests.

Per seed (truth / EKF):
- base: 0.0162/0.0284, 0.0146/0.0274, 0.0097/0.0170, 0.0122/0.0238, 0.0087/0.0211
- ekfm: 0.0116/0.0145, 0.0141/0.0154, 0.0169/0.0170, 0.0146/0.0205, 0.0109/0.0157

## Exploratory checks after the result (`explore_heldout.py`)

The error model was fitted on ekf-arm logs from the same 10 commands and sensor seeds 1-3 that the evaluation uses, so part of the benefit could be memorised bias.

| Condition | base P2 | ekfm P2 | ekfm − base | Gap, base / ekfm |
|---|---|---|---|---|
| New sensor seeds 6-10, same EKF | | | −0.0081 ± 0.0022 (p 0.012) | 0.012 / 0.0027 |
| EKF retuned (contact settling 0 ms), seeds 1-5 | | | −0.0021 ± 0.0021 (p 0.34) | 0.0048 / 0.0014 |

New sensor seeds keep the effect. With a better-tuned EKF the base gap is already small (0.0048) and the ekfm advantage shrinks to an undetectable size, without turning harmful. The training helps most when the estimator has the slow, speed-proportional bias the model describes, and improving the estimator removes most of the same problem.

## What this does not show
- One starting policy (C), one reward family, 10 fixed commands, flat ground. Fine-tuning was done, not training from scratch
- The error model was fitted on the policies it is evaluated with, including C, the starting point. A test on policies and commands not used for fitting has not been done
- The comparison is with fine-tuning without the error model. It is not compared with a learned velocity estimator, nor with a no-velocity policy with history. go2-rl's N and NH runs are training on server A
- Different GPUs were used. The server B 4090 ran seeds 0, 1, 3 (base) and 0, 1, 4 (ekfm), and the laptop 4090 ran the rest. GPU training is not bitwise reproducible
- The server B clock runs about 140 s ahead of the laptop

---

# Step 3: the retuned EKF on held-out policies (PREREG step 3)

## Choice of step and answerability
The step 2 report listed a learned velocity estimator as the missing baseline. Before building one I measured how much room it would have (`answerability_step3.py`). With contact settling at 0 ms the EKF already leaves only a small gap on the original policies:

| Policy | Gap, default EKF | Gap, settling 0 ms (seeds 1-10) |
|---|---|---|
| C | +0.0128 | +0.0033 ± 0.0007 |
| D | +0.0111 | +0.0041 ± 0.0006 |
| Cd | +0.0107 | +0.0071 ± 0.0010 |
| A3 | −0.0034 | −0.0040 ± 0.0008 |

On C a perfect estimator could gain at most 0.0033 m/s over the retuned EKF, about equal to the 10-seed MDE, and go2-rl's NH runs already decode velocity from a history of proprioception. I did not build the estimator. The retune itself had only been chosen on the evaluated policies, so step 3 tests it on two go2-rl policies never used here, B and C_s1 (C's recipe with training seed 1). The paired MDE from the tuning policies was about 0.0025 m/s for 10 seeds.

## Smoke test (`python step3.py smoke`): PASS
Truth-arm P2 reproduces go2-rl's published values to 1e-9 with 0 falls: B 0.044218798629, C_s1 0.012945958892. The settling-0 path reproduces `explore_heldout.json` for ft_base_s0 exactly. No warnings.

## Result (registered rule): confirmed on both policies

| Held-out policy | truth | Gap, default EKF | Gap, settling 0 | Reduction R ± SE | R / default gap |
|---|---|---|---|---|---|
| C_s1 | 0.0129 | +0.0109 ± 0.0007 | +0.0042 ± 0.0007 | 0.0066 ± 0.0005 | 61 % |
| B | 0.0442 | +0.0044 ± 0.0009 | −0.0012 ± 0.0014 | 0.0057 ± 0.0011 | 127 % |

Both default gaps are material, so both policies are informative, and on both R exceeds 2 SE and half the gap. No arm fell. The velocity RMSE of the EKF drops from 0.043 to 0.028 m/s on C_s1 and from 0.037 to 0.026 on B.

Unlike A3, the weak policy B is hurt by the default EKF, and with the retune it tracks slightly better than with true velocity, though that difference is within 1 SE.

## Where this leaves the deployable options
P2 in m/s. go2-rl's N_s0 and NH_s0 are one training seed each, from that repository's validation logs.

| Option | P2 |
|---|---|
| C with true velocity (not deployable) | 0.0120 |
| C with the EKF at settling 0 | 0.0153 |
| C_s1 with the EKF at settling 0 | 0.0171 |
| NH_s0, no velocity, 15-step history | 0.0165 |
| ft_ekfm (step 2) with the default EKF | 0.0166 |
| N_s0, no velocity | 0.0174 |
| C with the default EKF | 0.0248 |

Retuning one filter constant recovers about as much as the step 2 fine-tuning did, at no training cost, and either brings a velocity-observing policy to the level of a policy that never observes velocity. None of these options is clearly better than the others on this evidence: the differences among them (≤ 0.002 m/s) are smaller than the training-seed spread (C and C_s1 differ by 0.0009 under truth) and the no-velocity runs have one seed each.

## What this does not show
- Two held-out policies from one reward family. Settling 0 ms was not compared with other small values on held-out policies
- The comparison with N and NH uses single seeds from another session and is descriptive

## Exploratory: settling 0 ms on module 09's trot (`explore_m09_settle.py`)
The check written before running asked whether 0 ms hurts the EKF on the gait where 60 ms was tuned (module 09 over module 11's 20 s course, sensor seeds 1-5; seed 1 at 60 ms reproduces `tests/known_answer_m09.json` exactly). It does. Velocity RMSE rises from 0.0263 to 0.0355 m/s (+0.0089 ± 0.0008), and the mean horizontal error grows from (−0.003, −0.002) to (−0.011, −0.011) m/s. The best settling time depends on the gait, so step 3 shows that the EKF can be tuned to the PPO gaits, not that 0 ms is a better default for module 11. A deployed filter would need the setting matched to the policy's gait, or a contact model that does not rely on a fixed delay.

# Exploratory: a 20 ms observation delay (`explore_delay.py`, task 3 of the direction list, no training)
`swap.py` gained `OBS_DELAY`, which makes the sensed part of the observation (velocity, gyro, gravity, joint positions and rates) lag one policy step while the last action and the command stay current. With it at 0 the smoke test gives the registered numbers. A by-construction check passed: with the delay, the policy's input at step 1 equals the undelayed input of step 0 in the sensed entries and of step 1 in the rest. The threshold, written before running, was an increase above 0.0033 m/s and 2 SE.

| Option | P2, no delay | P2, 20 ms delay | Change |
|---|---|---|---|
| C, true velocity | 0.0120 | 0.0151 | +0.0031 |
| D, true velocity | 0.0118 | 0.0142 | +0.0024 |
| Cd, true velocity | 0.0117 | 0.0120 | +0.0002 |
| C_s1, true velocity | 0.0129 | 0.0163 | +0.0033 |
| C, EKF at settling 0 (10 seeds) | 0.0153 | 0.0199 | +0.0046 ± 0.0006 |
| C_s1, EKF at settling 0 (10 seeds) | 0.0172 | 0.0232 | +0.0060 ± 0.0005 |
| ft_ekfm s0-s4, default EKF (5 policies × 5 seeds) | 0.0166 | 0.0192 | +0.0026 ± 0.0012 |

One step of delay costs the policies trained without it 0.002-0.003 m/s with true velocity, about the size of the remaining EKF gap, and the cost grows to 0.005-0.006 when the retuned EKF supplies the velocity. Two of the five ekfm policies cross the threshold and one improves. Their pooled cost is the smallest of the EKF options, which fits training with a slowly varying observation error giving some tolerance to stale observations, but the spread across policies is large and this was not registered. Cd differs from C only in its reset schedule during training (one reset per evaluation instead of ten), yet it is barely affected. I have no explanation for that yet.

On the real robot the delay is not optional, so the ranking in step 3's table may change once delay is included.

I first wrote that training with a randomised delay (the assessment's task 3) was the next arm to register. The answerability check says otherwise. Such training can win back at most the delay's cost, 0.0046 m/s for C with the retuned EKF and 0.0031 with true velocity. The training-seed SD of fine-tuned policies is 0.0047 under the EKF and 0.0032 under truth (step 2, phase 1), so the paired MDE is 0.0094 and 0.0064 with 5 seeds per arm and still about 0.0062 and 0.0042 with 10. The effect could not be detected at a reasonable cost, so the arm is not run. The same arithmetic rules out a distillation student against NH_s0: its headroom is at most 0.0165 − 0.0120 = 0.0045 against an MDE of 0.0064 at 5 seeds.
