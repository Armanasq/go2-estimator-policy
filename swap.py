"""Evaluation-only EKF velocity swap (PREREG.md). Runs a trained go2-rl policy through module 16's fixed-command evaluation on
CPU MuJoCo while module 11's QEKF runs online on module 06's simulated sensors, and feeds the policy one of five velocities
(arms: truth, white_train, ekf, replay, white_matched). Nothing is trained.

usage: python swap.py smoke            # PREREG smoke test S2-S5 + end-to-end table (policy C)
       python swap.py full [procs]     # all policies x arms x seeds -> results/full.json"""
import json, os, pathlib, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
NAV = pathlib.Path(os.environ.get('GO2_NAV_SIM', pathlib.Path.home() / 'project' / 'go2-nav-sim'))
MOD = NAV / 'modules'
RL = HERE / 'third_party' / 'go2-rl'
for p in (RL, MOD, MOD / 'm16_learning', MOD / 'm09_locomotion', MOD / 'm06_sensors', MOD / 'm11_estimation'):
    sys.path.insert(0, str(p))
import importlib.util  # noqa: E402
import mujoco  # noqa: E402
import learning as Lr  # noqa: E402                     module 16
import sim  # noqa: E402
import sensors as S  # noqa: E402                       module 06
import estimation as E  # noqa: E402                    module 11
from common import quat_to_R  # noqa: E402
import policy_np  # noqa: E402                          go2-rl
_spec = importlib.util.spec_from_file_location('validate_m16', MOD / 'm16_learning' / 'validate.py')
V16 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(V16)

# module 11's reported configuration (its results.json 'settings' and validate.py constants)
GYRO = dict(N=1.0e-4, K=2.0e-5, q=np.deg2rad(2000) / 32768, limit=np.deg2rad(2000))
ACC = dict(N=1.0e-3, K=1.0e-4, q=16 * 9.81 / 32768, limit=16 * 9.81)
ENC_RES = 2 * np.pi / 2 ** 14
SIGMA_F, F_ON, F_OFF = 3.0, 12.0, 3.0
B0_SD = (5e-3, 0.1)
SETTLE_S = 0.06
NOISE = dict(contact=0.03, fk=0.004)
R_ROLL = json.loads((MOD / 'm11_estimation' / 'results.json').read_text())['rolling_radius_m']
POLICIES = ['C', 'D', 'A3', 'Cd']
SEEDS = [1, 2, 3, 4, 5]
ARMS = ['white_train', 'ekf', 'replay', 'white_matched']
OBS_DELAY = 0                           # policy steps (20 ms) by which the sensed observation [0:33] lags; 0 or 1
TRAIN_NOISE = 0.1                       # go2_env linvel noise: U(-0.1, 0.1) per axis at noise_level 1


class Imu:
    """Module 06's Inertial.corrupt, one sample at a time (same equations: b_k = b0 + sum K sqrt(dt) w, y = Q(sat(x + b + n)))."""

    def __init__(self, cfg, b0, dt, rng):
        self.c, self.b, self.dt, self.rng = cfg, b0.copy(), dt, rng

    def __call__(self, x):
        self.b = self.b + self.c['K'] * np.sqrt(self.dt) * self.rng.standard_normal(3)
        y = np.clip(x + self.b + self.c['N'] / np.sqrt(self.dt) * self.rng.standard_normal(3), -self.c['limit'], self.c['limit'])
        return S.quantise(y, self.c['q']) if self.c['q'] else y      # q = 0: no quantiser (module 06's corrupt)


class SwapController(policy_np.HarnessController):
    """go2-rl's harness adapter with the linear-velocity entries of the observation replaced per `arm`. The QEKF runs in every
    arm (shadow in all but 'ekf'), on sensors sampled in on_step from the state before each physics step, as module 11 does."""

    def __init__(self, npz, m, d, arm, seed, replay=None, white_sd=None):
        super().__init__(npz, d)
        assert self.pi.linvel and self.pi.H == 1, 'policy must take linear velocity, no history'
        self.m, self.arm, self.seed, self.replay, self.white_sd = m, arm, seed, replay, white_sd
        self.sl = S.sensor_slices(m); self.feet = sim.index(m).feet
        self.legs = E.Legs(m); self.r_imu = self.legs.r_imu
        self.episode = -1

    # ---- episode start -------------------------------------------------------------------------------------------------
    def reset(self):
        super().reset()
        self.episode += 1
        d = self.d
        self.rng = np.random.default_rng([self.seed, self.episode])          # sensors: same draws in every arm
        self.rng_pol = np.random.default_rng([self.seed, self.episode, 7])   # policy-input noise arms
        dt = S.IMU_RATE_DIV * self.m.opt.timestep                          # 250 Hz IMU
        self.gyro_s = Imu(GYRO, self.rng.normal(0, B0_SD[0], 3), dt, self.rng)
        self.acc_s = Imu(ACC, self.rng.normal(0, B0_SD[1], 3), dt, self.rng)
        self.prev = (d.qpos.copy(), d.qvel.copy())
        self.qm_prev = S.quantise(d.qpos[7:19], ENC_RES)
        self.buf = []
        self.hyst = None; self.run = np.zeros(4, int)
        R, p, v = self.truth_imu(d.qpos, d.qvel)
        self.flt = E.QEKF(self.legs, E.Noise(**NOISE), R, v, p, E.make_P0('qekf'), r_roll=R_ROLL)
        self.w_hat = d.qvel[3:6].copy()
        self.log = dict(t=[], v_true=[], v_given=[], v_ekf=[], P_v=[], e_imu=[])
        self.k_pol = 0

    def truth_imu(self, qpos, qvel):
        R = quat_to_R(qpos[3:7]); w = qvel[3:6]
        return R, qpos[:3] + R @ self.r_imu, qvel[:3] + R @ np.cross(w, self.r_imu)

    # ---- sensors, every physics step (rollout's on_step) ------------------------------------------------------------------
    def on_step(self, m, d):
        q, v = self.prev                       # sensordata and contacts belong to the state before this step
        F = sim.foot_forces(m, d)[:, 2]
        Fm = F + SIGMA_F * self.rng.standard_normal(4)
        if self.hyst is None:
            self.hyst = Fm > F_ON
        self.hyst = np.where(self.hyst, Fm > F_OFF, Fm > F_ON)
        self.run = np.where(self.hyst, self.run + 1, 0)
        qm = S.quantise(q[7:19], ENC_RES); dqm = (qm - self.qm_prev) / m.opt.timestep; self.qm_prev = qm
        self.buf.append(dict(gyro=d.sensordata[self.sl['gyro']].copy(), acc=d.sensordata[self.sl['acc']].copy(), q=qm, dq=dqm,
                             contact=self.run > int(round(SETTLE_S / m.opt.timestep)), qpos=q, qvel=v))
        self.prev = (d.qpos.copy(), d.qvel.copy())

    def ekf_update(self):
        """One 250 Hz IMU sample from the buffered physics samples (mean, module 11's default), kinematics of the latest one."""
        if not self.buf:
            return
        g = self.gyro_s(np.mean([b['gyro'] for b in self.buf], 0)); a = self.acc_s(np.mean([b['acc'] for b in self.buf], 0))
        last = self.buf[-1]
        self.flt.step(g, a, last['q'], last['dq'], last['contact'], S.IMU_RATE_DIV * self.m.opt.timestep)
        self.w_hat = g - self.flt.bg
        self.buf = []

    def v_ekf_body(self):
        return self.flt.R.T @ self.flt.v - np.cross(self.w_hat, self.r_imu)

    # ---- control tick (every 4 ms; the policy every 20 ms) ----------------------------------------------------------------
    def __call__(self, o):
        d = self.d
        if d.time < 1e-9:
            self.reset()
        self.ekf_update()
        if self.k % self.every == 0:
            cmd = np.asarray(o[34:37], float)
            ob = self.pi.obs(d, self.a, cmd)
            v_true = ob[:3].copy(); v_ekf = self.v_ekf_body()
            if self.arm == 'truth':
                vg = v_true
            elif self.arm == 'white_train':
                vg = v_true + self.rng_pol.uniform(-TRAIN_NOISE, TRAIN_NOISE, 3)
            elif self.arm == 'ekf':
                vg = v_ekf
            elif self.arm == 'replay':
                e = self.replay[self.episode]; vg = v_true + e[min(self.k_pol, len(e) - 1)]
            elif self.arm == 'white_matched':
                vg = v_true + self.white_sd[self.episode] * self.rng_pol.standard_normal(3)
            else:
                raise ValueError(self.arm)
            ob[:3] = vg
            if OBS_DELAY:                      # sensed part lags one policy step; last action and command are current
                assert OBS_DELAY == 1
                sensed = ob[:33].copy()
                if self.k_pol > 0:
                    ob[:33] = self.sensed_prev
                self.sensed_prev = sensed
            Rt, _, vt = self.truth_imu(d.qpos, d.qvel)
            Pv = self.flt.velocity_cov()
            self.log['t'].append(d.time); self.log['v_true'].append(v_true); self.log['v_given'].append(vg)
            self.log['v_ekf'].append(v_ekf); self.log['P_v'].append(Pv); self.log['e_imu'].append(self.flt.v - vt)
            self.k_pol += 1
            self.a = self.pi(ob)
            self.target = policy_np.Q_HOME + self.pi.scale * self.a
        self.k += 1
        return self.pi.kp * (self.target - d.qpos[7:19]) - self.pi.kd * d.qvel[6:18]


def run_arm(npz, arm, seed, cmds, replay=None, white_sd=None, model='sensors'):
    """Module 16's evaluate() loop with our controller: per command (fallen, |e_xy|, |e_wz|, return) + per-episode logs."""
    if model == 'sensors':
        m, d = S.build_model()
    else:
        m, d = sim.load()
    ctrl = SwapController(npz, m, d, arm, seed, replay, white_sd)
    Lr.set_friction(m, Lr.FOOT_MU); rows, logs = [], []
    for c in cmds:
        ep = Lr.rollout(m, d, ctrl, Lr.rate_limited([(V16.EVAL_DUR, c)]), V16.EVAL_DUR,
                        on_step=ctrl.on_step if model == 'sensors' else None)   # plain model: no sensors, no EKF input
        rows.append((bool(ep['fallen']), *Lr.tracking_error(ep, V16.EVAL_WIN), float(ep['rewards'].sum())))
        logs.append({k: np.array(v) for k, v in ctrl.log.items()})
    return V16.summarise(rows), logs


def ekf_stats(logs, win_s=V16.EVAL_WIN, dur=V16.EVAL_DUR):
    """EKF body-velocity error over every policy step and over the scoring window: RMSE per axis, mean (bias), NEES/3 (world)."""
    e = np.concatenate([l['v_ekf'] - l['v_true'] for l in logs])
    ew = np.concatenate([(l['v_ekf'] - l['v_true'])[l['t'] >= dur - win_s] for l in logs])
    nees = np.concatenate([[x @ np.linalg.solve(P, x) / 3 for x, P in zip(l['e_imu'], l['P_v'])] for l in logs])
    return dict(rmse_xyz=np.sqrt((e ** 2).mean(0)).tolist(), rmse=float(np.sqrt((e ** 2).sum(1).mean())),
                window_mean_xyz=ew.mean(0).tolist(), window_rmse=float(np.sqrt((ew ** 2).sum(1).mean())),
                nees3_mean=float(nees.mean()), nees3_median=float(np.median(nees)))


def ekf_job(args):
    name, seed, cmds = args
    s, L = run_arm(RL / 'runs' / name / 'final.npz', 'ekf', seed, cmds)
    return name, seed, dict(s, ekf=ekf_stats(L)), [l['v_given'] - l['v_true'] for l in L]


def other_arms_job(args):
    """Amendment 1: replay = the EKF error trace of another sensor seed (same policy and command). white_matched = this seed's
    EKF error RMS per axis."""
    name, seed, cmds, own, other = args
    npz = RL / 'runs' / name / 'final.npz'; out = {}
    white_sd = [np.sqrt((r ** 2).mean(0)) for r in own]
    for arm, kw in (('replay', dict(replay=other)), ('white_matched', dict(white_sd=white_sd)), ('white_train', {})):
        s, _ = run_arm(npz, arm, seed, cmds, **kw); out[arm] = s
    return name, seed, out


def policy_seed_job(args):
    """Smoke: all arms for one policy and seed; replay from seed `other_seed`."""
    name, seed, cmds, other_seed = args
    _, _, ek, own = ekf_job((name, seed, cmds)); _, _, _, oth = ekf_job((name, other_seed, cmds))
    _, _, out = other_arms_job((name, seed, cmds, own, oth))
    return name, seed, dict(ekf=ek, **out)


def strip(s):
    return {k: v for k, v in s.items() if k != 'rows'}


def smoke():
    res = {}; t0 = time.time(); C = RL / 'runs' / 'C' / 'final.npz'
    ref = json.loads((RL / 'results.json').read_text())['runs']['C']['fixed']['exy_mean']
    # S2: sensors do not change dynamics (full 10 commands, truth arm, both models)
    a, La = run_arm(C, 'truth', 1, V16.EVAL_CMDS, model='sensors')
    b, _ = run_arm(C, 'truth', 1, V16.EVAL_CMDS, model='plain')
    res['S1_truth_sensors_model'] = dict(P2=a['exy_mean'], ref=ref, falls=a['falls'], pass_=abs(a['exy_mean'] - ref) <= 6e-4 and a['falls'] == 0)
    res['S2'] = dict(P2_sensors=a['exy_mean'], P2_plain=b['exy_mean'], pass_=abs(a['exy_mean'] - b['exy_mean']) <= 1e-9)
    # S3: standing (command 0 is EVAL_CMDS[0]), true accelerometer in world and true gyro
    m, d = S.build_model(); ctrl = SwapController(C, m, d, 'truth', 1); sl = S.sensor_slices(m); acc_w, gy = [], []

    def grab(m_, d_):
        ctrl.on_step(m_, d_); R = quat_to_R(ctrl.buf[-1]['qpos'][3:7])
        acc_w.append(R @ d_.sensordata[sl['acc']]); gy.append(d_.sensordata[sl['gyro']].copy())
    Lr.rollout(m, d, ctrl, Lr.rate_limited([(2.0, (0, 0, 0))]), 2.0, on_step=grab)
    am, gm = np.mean(acc_w, 0), np.mean(gy, 0)
    res['S3'] = dict(acc_world_mean=am.tolist(), gyro_mean=gm.tolist(),
                     pass_=bool(np.abs(am - [0, 0, 9.81]).max() <= 0.3 and np.abs(gm).max() <= 0.01))
    # S4: shadow EKF on truth arm, command (0.5, 0, 0) = EVAL_CMDS[2]
    st = ekf_stats([La[2]])
    res['S4'] = dict(st, pass_=bool(0.01 <= st['rmse'] <= 0.06 and 0.2 <= st['nees3_mean'] <= 5))
    # S5: replay of an all-zero error reproduces truth
    cm = [(0.5, 0, 0), (0, 0, 0)]
    t_, _ = run_arm(C, 'truth', 1, cm)
    z, _ = run_arm(C, 'replay', 1, cm, replay=[np.zeros((1, 3))] * 2)
    res['S5'] = dict(truth=t_['exy_mean'], replay_zero=z['exy_mean'], pass_=t_['exy_mean'] == z['exy_mean'])
    # S6: self-replay of the ekf run's own error reproduces the ekf arm exactly (determinism, bookkeeping)
    _, _, ek, own = ekf_job(('C', 1, cm))
    sr, _ = run_arm(C, 'replay', 1, cm, replay=own)
    res['S6'] = dict(ekf=ek['exy_mean'], self_replay=sr['exy_mean'], pass_=ek['exy_mean'] == sr['exy_mean'])
    # end to end on the smoke amount: every arm, seed 1 (replay from seed 2), two commands
    _, _, arms = policy_seed_job(('C', 1, cm, 2))
    res['table'] = {'truth': strip(t_), **{k: strip(v) for k, v in arms.items()}}
    res['t_s'] = time.time() - t0
    (HERE / 'smoke').mkdir(exist_ok=True)
    (HERE / 'smoke' / 'smoke.json').write_text(json.dumps(res, indent=1, default=float))
    for k, v in res.items():
        print(k, json.dumps(v, default=float)[:400])


def full(procs):
    from multiprocessing import Pool
    t0 = time.time(); out = dict(truth={}, arms={}, amendment=1)
    with Pool(procs) as pool:
        tr = pool.starmap(run_arm, [(RL / 'runs' / p / 'final.npz', 'truth', 1, V16.EVAL_CMDS) for p in POLICIES])
        for p, (s, L) in zip(POLICIES, tr):
            out['truth'][p] = dict(s, ekf_shadow=ekf_stats(L))
        errs = {}
        for name, seed, s, e in pool.imap_unordered(ekf_job, [(p, sd, V16.EVAL_CMDS) for p in POLICIES for sd in SEEDS]):
            out['arms'].setdefault(name, {}).setdefault(seed, {})['ekf'] = s; errs[name, seed] = e
            print(name, seed, 'ekf', round(s['exy_mean'], 5), flush=True)
        jobs = [(p, sd, V16.EVAL_CMDS, errs[p, sd], errs[p, SEEDS[(SEEDS.index(sd) + 1) % len(SEEDS)]]) for p in POLICIES for sd in SEEDS]
        for name, seed, r in pool.imap_unordered(other_arms_job, jobs):
            out['arms'][name][seed].update(r); print(name, seed, {a: round(v['exy_mean'], 5) for a, v in r.items()}, flush=True)
    out['t_s'] = time.time() - t0
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / 'full.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    if sys.argv[1] == 'smoke':
        smoke()
    else:
        full(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
