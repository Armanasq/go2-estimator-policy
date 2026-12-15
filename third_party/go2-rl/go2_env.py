"""Go2 velocity-tracking MDP for PPO from scratch, on MJX (JAX). No expert, no imitation: the only training signal is the
reward below.

Sources, read in their code (step 2 of REPORT.md cites file and line):
  P  MuJoCo Playground, rss2025/mujoco_playground/_src/locomotion/go1/joystick.py (commit f941964): observation, action
     scale, reward terms and weights, command sampler, noise, the "clip total reward at 0 and multiply by dt" convention.
  R  N. Rudin et al., "Learning to walk in minutes using massively parallel deep RL", CoRL 2021; code legged_gym
     (commit 8fa29ac) envs/base/legged_robot.py: _reward_* definitions, tracking kernel exp(-e^2 / sigma) with sigma 0.25,
     reward scales multiplied by dt.
  U  unitree_rl_gym (commit 276801e) legged_gym/envs/go2/go2_config.py: Go2 PD gains 20 / 0.5, action scale 0.25.
Choices that differ from P are marked CHANGED with the reason.

Observation (policy, 48): base linear velocity (body) 3, gyro (body) 3, gravity direction (body) 3, q - q_home 12, dq 12,
  last action 12, command (vx, vy, wz) 3. Uniform noise as P. Critic gets the noise-free state plus privileged terms.
Action (12): joint position offsets; target q = q_home + 0.5 a (P: action_scale 0.5); torque = Kp (target - q) - Kd dq with
  Kp 35, Kd 0.5 (P), recomputed every 4 ms and held for two 2 ms physics steps (CHANGED from P, which runs PD inside the
  physics step: module 16's rollout holds each torque 4 ms, so training and evaluation see the same actuator), clipped to
  the actuator range (the MJCF's motors are torque motors). Physics: the repo's scene.xml unchanged (DECISIONS D3).
Termination: module 16's fall test (base below 0.15 m or tilt above 60 deg) - CHANGED from P (upvector z < 0) so that
  training and the module 16 evaluation count the same event as a fall.
"""
from typing import Any
import pathlib, sys
import jax, jax.numpy as jp
import numpy as np
from mujoco import mjx
from mujoco.mjx.warp import types as mjx_warp_types
from brax.envs.base import Env, State
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import go2_model  # noqa: E402

FEET = ('FL', 'FR', 'RL', 'RR')
FOOT_R = 0.022
CONTACT_Z = FOOT_R + 0.001          # foot radius + geom margin = MuJoCo creates a contact (smoke/smoke_step2_contact.py)

DEFAULTS = dict(
    variant='repo', impl='warp', ctrl_dt=0.02, pd_dt=0.004, kp=35.0, kd=0.5, action_scale=0.5, episode_length=1000,
    noise_level=1.0, noise=dict(joint_pos=0.03, joint_vel=1.5, gyro=0.2, gravity=0.05, linvel=0.1),   # P
    cmd_a=(1.5, 0.8, 1.2), cmd_b=(0.9, 0.25, 0.5), cmd_mean_s=5.0,                                   # P sample_command
    # run D (DECISIONS D15): with this probability a resampled command is a turn in place (0, 0, U(-a_wz, a_wz)); None = P's
    # sampler unchanged (slow turns in place are then 1.3 % of commands)
    cmd_p_turn_in_place=None,
    tracking_sigma=0.25, max_foot_height=0.1,                                                         # P (R: sigma 0.25)
    # run C (DECISIONS D14): a second, narrow tracking kernel, used only if scales has 'tracking_lin_vel_fine' and
    # 'tracking_ang_vel_fine'; without them the step is unchanged (smoke/smoke_step4_dr_d0hlo.py)
    tracking_sigma_fine=None,
    # observation options (DECISIONS D17). obs_linvel=False removes the base linear velocity (3 numbers) from the policy
    # observation, as on hardware without a velocity estimate; obs_history=H stacks the last H frames, newest first (zeros
    # before the episode's first step). The critic is unchanged. Defaults leave the step unchanged (HLO test).
    obs_linvel=True, obs_history=1,
    scales=dict(tracking_lin_vel=1.0, tracking_ang_vel=0.5, lin_vel_z=-0.5, ang_vel_xy=-0.05, orientation=-5.0,
                dof_pos_limits=-1.0, pose=0.5, termination=-1.0, stand_still=-1.0, torques=-0.0002, action_rate=-0.01,
                energy=-0.001, feet_clearance=-2.0, feet_height=-0.2, feet_slip=-0.1, feet_air_time=0.1),      # P
    soft_limit_factor=0.95,
    fall_z=0.15, fall_tilt_deg=60.0,                                                                 # module 16 fallen()
    reset_xy=0.5, reset_vel=0.5, reset_yaw=3.14,                                                     # P reset noise
    # domain randomisation (PREREG runs B1-B3); all off by default, and with all off the MDP equals the registered one
    # (smoke/smoke_step4_dr.py D0). dr_friction=(lo, hi): foot sliding friction per episode; dr_mass=(lo, hi): kg added to
    # the base per episode; dr_kick=(v_max, t_min, t_max): horizontal velocity kick of U(0, v_max) m/s in a random
    # direction every U(t_min, t_max) s.
    dr_friction=None, dr_mass=None, dr_kick=None,
    # Warp CUDA-graph mode for MJX (None = MJX default, WARP). A diagnosis of run A's out-of-memory (DECISIONS D7).
    graph_mode=None,
    num_envs=1, naconmax_per_env=32, njmax=200,   # Warp: naconmax is the contact budget of the WHOLE batch (bug found in step 2)
)


def quat_rotate_inv(q, v):
    """Rotate world vector v into the frame of unit quaternion q = (w, x, y, z): R(q)^T v."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = jp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ v


# ---- reward terms, each a pure function of arrays so that test_go2_env.py can check it on hand-computed states ----------

def r_tracking_lin_vel(cmd, v_body, sigma):       # P _reward_tracking_lin_vel; R _reward_tracking_lin_vel
    return jp.exp(-jp.sum(jp.square(cmd[:2] - v_body[:2])) / sigma)


def r_tracking_ang_vel(cmd, w_body, sigma):       # P uses the gyro (body z); R base_ang_vel[:, 2] (body)
    return jp.exp(-jp.square(cmd[2] - w_body[2]) / sigma)


def c_lin_vel_z(v_world):                         # P _cost_lin_vel_z (global), R (body)
    return jp.square(v_world[2])


def c_ang_vel_xy(w_world):                        # P _cost_ang_vel_xy (global angvel)
    return jp.sum(jp.square(w_world[:2]))


def c_orientation(up_world):                      # P: torso z axis in world, x and y components
    return jp.sum(jp.square(up_world[:2]))


def c_torques(tau):                               # P: ||tau||_2 + ||tau||_1 (R: sum tau^2)
    return jp.sqrt(jp.sum(jp.square(tau))) + jp.sum(jp.abs(tau))


def c_energy(dq, tau):                            # P: sum |dq| |tau|
    return jp.sum(jp.abs(dq) * jp.abs(tau))


def c_action_rate(a, a_last):                     # P and R: sum (a - a_last)^2
    return jp.sum(jp.square(a - a_last))


def r_pose(q, q0):                                # P: exp(-sum w (q - q0)^2), w = (1, 1, 0.1) per leg
    w = jp.array([1.0, 1.0, 0.1] * 4)
    return jp.exp(-jp.sum(jp.square(q - q0) * w))


def c_stand_still(cmd, q, q0):                    # P: sum |q - q0| when |cmd| < 0.01
    return jp.sum(jp.abs(q - q0)) * (jp.linalg.norm(cmd) < 0.01)


def c_dof_pos_limits(q, lo, hi):                  # P and R: distance outside the soft limits
    return jp.sum(-jp.clip(q - lo, None, 0.0) + jp.clip(q - hi, 0.0, None))


def c_feet_slip(cmd, foot_v_xy, contact):         # P: sum |v_foot,xy|^2 over feet in contact, when |cmd| > 0.01
    return jp.sum(jp.sum(jp.square(foot_v_xy), axis=-1) * contact) * (jp.linalg.norm(cmd) > 0.01)


def c_feet_clearance(foot_v_xy, foot_z, h_max):   # P: sum |z_foot - h_max| sqrt(|v_foot,xy|)
    return jp.sum(jp.abs(foot_z - h_max) * jp.sqrt(jp.linalg.norm(foot_v_xy, axis=-1)))


def c_feet_height(cmd, swing_peak, first_contact, h_max):   # P: sum (peak / h_max - 1)^2 at touchdown
    return jp.sum(jp.square(swing_peak / h_max - 1.0) * first_contact) * (jp.linalg.norm(cmd) > 0.01)


def r_feet_air_time(cmd, air_time, first_contact):           # P: sum (t_air - 0.1) at touchdown, when |cmd| > 0.01
    return jp.sum((air_time - 0.1) * first_contact) * (jp.linalg.norm(cmd) > 0.01)


def fallen(z, up_z, fall_z, tilt_deg):            # module 16 learning.fallen: z < 0.15 or tilt > 60 deg
    return (z < fall_z) | (up_z < jp.cos(jp.deg2rad(tilt_deg)))


def sample_command(rng, x_k, a, b):               # P sample_command, verbatim logic
    rng, y_rng, w_rng, z_rng = jax.random.split(rng, 4)
    y_k = jax.random.uniform(y_rng, shape=(3,), minval=-a, maxval=a)
    z_k = jax.random.bernoulli(z_rng, b, shape=(3,))
    w_k = jax.random.bernoulli(w_rng, 0.5, shape=(3,))
    return x_k - w_k * (x_k - y_k * z_k)


def sample_command_turn(rng, x_k, a, b, p_turn):   # D15: P's sampler, then with probability p_turn a turn in place
    new = sample_command(rng, x_k, a, b)
    kt, kw = jax.random.split(jax.random.fold_in(rng, 1))
    wz = jax.random.uniform(kw, (), minval=-a[2], maxval=a[2])
    return jp.where(jax.random.bernoulli(kt, p_turn), jp.array([0.0, 0.0, 1.0]) * wz, new)


class Go2Joystick(Env):
    def __init__(self, **cfg):
        self.cfg = c = {**DEFAULTS, **cfg}
        self.mj = go2_model.model(c['variant'])
        self.impl = c['impl']
        gm = None if c['graph_mode'] is None else getattr(mjx_warp_types.GraphMode, c['graph_mode'])
        self.mx = mjx.put_model(self.mj, impl=self.impl, graph_mode=gm)
        self.dt = c['ctrl_dt']; self.n_sub = round(self.dt / self.mj.opt.timestep)
        assert abs(self.n_sub * self.mj.opt.timestep - self.dt) < 1e-9
        # PD torque held for pd_dt (4 ms = 2 physics steps of the repo model), as module 16's rollout holds every torque
        self.n_hold = round(c['pd_dt'] / self.mj.opt.timestep); self.n_pd = self.n_sub // self.n_hold
        assert self.n_pd * self.n_hold == self.n_sub
        self.q_home = jp.array(self.mj.key_qpos[0][7:]); self.qpos0 = jp.array(self.mj.key_qpos[0])
        # soft joint limits: CHANGED from P (which scales the limits towards 0: lowers * 0.95) to R's form (shrink about the
        # middle of the range): P's form is not a shrink for a range that does not contain 0 (Go2 knee: -2.72 to -0.84)
        lo, hi = self.mj.jnt_range[1:].T
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        self.soft_lo = jp.array(mid - half * c['soft_limit_factor']); self.soft_hi = jp.array(mid + half * c['soft_limit_factor'])
        self.ctrl_lo, self.ctrl_hi = jp.array(self.mj.actuator_ctrlrange.T)
        self.feet = jp.array([self.mj.geom(f).id for f in FEET])
        self.foot_geom_np = np.array([self.mj.geom(f).id for f in FEET])
        self.cmd_a = jp.array(c['cmd_a']); self.cmd_b = jp.array(c['cmd_b'])
        self.scales = c['scales']
        self.base_body = self.mj.body('base').id
        self.mass_base = float(self.mj.body_mass[self.base_body])
        self.n_dr_priv = int(c['dr_friction'] is not None) + int(c['dr_mass'] is not None)   # critic sees mu, dm when randomised

    # brax Env interface
    @property
    def observation_size(self):
        return {'state': (48 if self.cfg['obs_linvel'] else 45) * self.cfg['obs_history'], 'privileged_state': 48 + 3 + 3 + 12 + 4 + 4 + 4 + 2 + self.n_dr_priv}

    @property
    def action_size(self):
        return 12

    @property
    def backend(self):
        return 'mjx'

    def _make_data(self, qpos, qvel):
        kw = dict(impl=self.impl)
        if self.impl == 'warp':
            kw |= dict(naconmax=self.cfg['naconmax_per_env'] * self.cfg['num_envs'], njmax=self.cfg['njmax'])
        d = mjx.make_data(self.mj, **kw)
        return d.replace(qpos=qpos, qvel=qvel, ctrl=jp.zeros(self.mj.nu))

    def reset(self, rng) -> State:
        c = self.cfg
        rng, k1, k2, k3, k4, k5 = jax.random.split(rng, 6)
        qpos = self.qpos0
        qpos = qpos.at[0:2].add(jax.random.uniform(k1, (2,), minval=-c['reset_xy'], maxval=c['reset_xy']))
        yaw = jax.random.uniform(k2, (), minval=-c['reset_yaw'], maxval=c['reset_yaw'])
        qpos = qpos.at[3:7].set(jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)]))
        qvel = jp.zeros(self.mj.nv).at[0:6].set(jax.random.uniform(k3, (6,), minval=-c['reset_vel'], maxval=c['reset_vel']))
        d = mjx.forward(self.mx, self._make_data(qpos, qvel))
        cmd = jax.random.uniform(k4, (3,), minval=-self.cmd_a, maxval=self.cmd_a)
        if c['dr_friction'] or c['dr_mass'] or c['dr_kick']:   # no extra split with DR off: A's random stream unchanged
            rng, kd1, kd2, kd3 = jax.random.split(rng, 4)
        mu = (jax.random.uniform(kd1, (), minval=c['dr_friction'][0], maxval=c['dr_friction'][1]) if c['dr_friction']
              else jp.asarray(0.8))
        dm = (jax.random.uniform(kd2, (), minval=c['dr_mass'][0], maxval=c['dr_mass'][1]) if c['dr_mass']
              else jp.asarray(0.0))
        t_kick = (jp.round(jax.random.uniform(kd3, (), minval=c['dr_kick'][1], maxval=c['dr_kick'][2]) / self.dt)
                  .astype(jp.int32) if c['dr_kick'] else jp.asarray(0, jp.int32))
        info = dict(rng=rng, command=cmd, steps_until_next_cmd=jp.round(jax.random.exponential(k5) * c['cmd_mean_s'] / self.dt)
                    .astype(jp.int32), last_act=jp.zeros(12), feet_air_time=jp.zeros(4), last_contact=jp.zeros(4, bool),
                    swing_peak=jp.zeros(4), foot_pos=d.geom_xpos[self.feet], step=jp.zeros((), jp.int32),
                    kick=jp.zeros(3))
        # DR state exists only when that DR is on, so with DR off the state pytree and the compiled program are the
        # registered ones (smoke/smoke_step4_dr_d0hlo.py)
        if c['dr_friction']:
            info['mu'] = mu
        if c['dr_mass']:
            info['dm'] = dm
        if c['dr_kick']:
            info['steps_until_kick'] = t_kick
        if c['obs_history'] > 1:
            info['obs_hist'] = jp.zeros((c['obs_history'], 48 if c['obs_linvel'] else 45))
        metrics = {f'reward/{k}': jp.zeros(()) for k in self.scales} | dict(vel_err_xy=jp.zeros(()), yaw_err=jp.zeros(()))
        obs = self._obs(d, info, jp.zeros(4, bool), jp.zeros((4, 2)))
        return State(d, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def _pd(self, d, target):
        tau = self.cfg['kp'] * (target - d.qpos[7:]) - self.cfg['kd'] * d.qvel[6:]
        return jp.clip(tau, self.ctrl_lo, self.ctrl_hi)

    def step(self, state: State, action) -> State:
        c = self.cfg; info = dict(state.info)
        target = self.q_home + action * c['action_scale']
        mx = self.mx
        if c['dr_friction']:
            mx = mx.replace(geom_friction=mx.geom_friction.at[self.feet, 0].set(info['mu']))
        if c['dr_mass']:
            mx = mx.replace(body_mass=mx.body_mass.at[self.base_body].add(info['dm']))
        d0 = state.pipeline_state
        if c['dr_kick']:
            info['rng'], kk1, kk2, kk3 = jax.random.split(info['rng'], 4)
            kick_now = info['steps_until_kick'] <= 0
            ang = jax.random.uniform(kk1, (), minval=0.0, maxval=2 * jp.pi)
            mag = jax.random.uniform(kk2, (), minval=0.0, maxval=c['dr_kick'][0])
            dv = jp.where(kick_now, mag, 0.0) * jp.array([jp.cos(ang), jp.sin(ang), 0.0])
            d0 = d0.replace(qvel=d0.qvel.at[0:3].add(dv))
            info['kick'] = jp.where(kick_now, dv, info['kick'])
            info['steps_until_kick'] = jp.where(
                kick_now, jp.round(jax.random.uniform(kk3, (), minval=c['dr_kick'][1], maxval=c['dr_kick'][2]) / self.dt)
                .astype(jp.int32), info['steps_until_kick'] - 1)

        def tick(d, _):
            tau = self._pd(d, target)
            d = d.replace(ctrl=tau)
            d = jax.lax.fori_loop(0, self.n_hold, lambda i, d_: mjx.step(mx, d_), d)
            return d, tau
        d, taus = jax.lax.scan(tick, d0, None, length=self.n_pd)
        tau = taus[-1]
        # feet
        fp = d.geom_xpos[self.feet]
        foot_v_xy = (fp[:, :2] - info['foot_pos'][:, :2]) / self.dt
        contact = fp[:, 2] < CONTACT_Z
        contact_filt = contact | info['last_contact']
        first_contact = (info['feet_air_time'] > 0.0) * contact_filt
        info['feet_air_time'] = info['feet_air_time'] + self.dt
        info['swing_peak'] = jp.maximum(info['swing_peak'], fp[:, 2] - FOOT_R)
        # base
        quat = d.qpos[3:7]
        v_body = quat_rotate_inv(quat, d.qvel[:3]); w_body = d.qvel[3:6]           # MuJoCo: free-joint angvel is body frame
        R = self._rot(quat); up = R[:, 2]; w_world = R @ w_body
        done = fallen(d.qpos[2], up[2], c['fall_z'], c['fall_tilt_deg']) | ~jp.all(jp.isfinite(d.qpos))
        cmd = info['command']; q = d.qpos[7:]; dq = d.qvel[6:]
        terms = dict(
            tracking_lin_vel=r_tracking_lin_vel(cmd, v_body, c['tracking_sigma']),
            tracking_ang_vel=r_tracking_ang_vel(cmd, w_body, c['tracking_sigma']),
            lin_vel_z=c_lin_vel_z(d.qvel[:3]), ang_vel_xy=c_ang_vel_xy(w_world), orientation=c_orientation(up),
            stand_still=c_stand_still(cmd, q, self.q_home), termination=done.astype(jp.float32), pose=r_pose(q, self.q_home),
            torques=c_torques(tau), action_rate=c_action_rate(action, info['last_act']), energy=c_energy(dq, tau),
            feet_slip=c_feet_slip(cmd, foot_v_xy, contact), feet_clearance=c_feet_clearance(foot_v_xy, fp[:, 2] - FOOT_R,
                                                                                            c['max_foot_height']),
            feet_height=c_feet_height(cmd, info['swing_peak'], first_contact, c['max_foot_height']),
            feet_air_time=r_feet_air_time(cmd, info['feet_air_time'], first_contact),
            dof_pos_limits=c_dof_pos_limits(q, self.soft_lo, self.soft_hi))
        if 'tracking_lin_vel_fine' in self.scales:   # D14: same kernels, sigma_fine; precision near the command
            terms['tracking_lin_vel_fine'] = r_tracking_lin_vel(cmd, v_body, c['tracking_sigma_fine'])
            terms['tracking_ang_vel_fine'] = r_tracking_ang_vel(cmd, w_body, c['tracking_sigma_fine'])
        terms = {k: v * self.scales[k] for k, v in terms.items()}
        reward = jp.clip(sum(terms.values()) * self.dt, 0.0, 1e4)                  # P: clip at 0, times dt
        # bookkeeping (P)
        info['last_act'] = action
        info['steps_until_next_cmd'] = info['steps_until_next_cmd'] - 1
        rng, k1, k2 = jax.random.split(info['rng'], 3); info['rng'] = rng
        resample = info['steps_until_next_cmd'] <= 0
        if c['cmd_p_turn_in_place']:   # D15 (otherwise the registered sampler, unchanged)
            new_cmd = sample_command_turn(k1, cmd, self.cmd_a, self.cmd_b, c['cmd_p_turn_in_place'])
        else:
            new_cmd = sample_command(k1, cmd, self.cmd_a, self.cmd_b)
        info['command'] = jp.where(resample, new_cmd, cmd)
        info['steps_until_next_cmd'] = jp.where(done | resample,
                                                jp.round(jax.random.exponential(k2) * c['cmd_mean_s'] / self.dt).astype(jp.int32),
                                                info['steps_until_next_cmd'])
        info['feet_air_time'] = info['feet_air_time'] * ~contact
        info['last_contact'] = contact
        info['swing_peak'] = info['swing_peak'] * ~contact
        info['foot_pos'] = fp; info['step'] = info['step'] + 1
        metrics = dict(state.metrics)     # update, do not replace: brax's EpisodeWrapper adds its own keys (smoke run 1 bug)
        metrics.update({f'reward/{k}': v for k, v in terms.items()})
        metrics['vel_err_xy'] = jp.linalg.norm(cmd[:2] - v_body[:2]); metrics['yaw_err'] = jp.abs(cmd[2] - w_body[2])
        obs = self._obs(d, info, contact, foot_v_xy)
        return state.replace(pipeline_state=d, obs=obs, reward=reward, done=done.astype(jp.float32), metrics=metrics,
                             info=info)

    @staticmethod
    def _rot(q):
        w, x, y, z = q[0], q[1], q[2], q[3]
        return jp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

    def _obs(self, d, info, contact, foot_v_xy):
        c = self.cfg; n = c['noise']; lvl = c['noise_level']
        quat = d.qpos[3:7]
        lin = quat_rotate_inv(quat, d.qvel[:3]); gyro = d.qvel[3:6]; grav = quat_rotate_inv(quat, jp.array([0., 0., -1.]))
        q = d.qpos[7:] - self.q_home; dq = d.qvel[6:]
        rng, *ks = jax.random.split(info['rng'], 6); info['rng'] = rng
        u = lambda k, x, s: x + (2 * jax.random.uniform(k, x.shape) - 1) * lvl * s  # noqa: E731
        state = jp.hstack(([u(ks[0], lin, n['linvel'])] if c['obs_linvel'] else []) +
                          [u(ks[1], gyro, n['gyro']), u(ks[2], grav, n['gravity']),
                           u(ks[3], q, n['joint_pos']), u(ks[4], dq, n['joint_vel']), info['last_act'], info['command']])
        if c['obs_history'] > 1:
            info['obs_hist'] = jp.vstack([state[None], info['obs_hist'][:-1]]); state = info['obs_hist'].ravel()
        priv = jp.hstack([lin, gyro, grav, q, dq, info['last_act'], info['command'], d.qvel[:3], d.qpos[:3] * jp.array([0, 0, 1.]),
                          d.ctrl, contact.astype(jp.float32), info['feet_air_time'], d.geom_xpos[self.feet][:, 2],
                          info['kick'][:2]])
        extra = ([info['mu'][None]] if c['dr_friction'] else []) + ([info['dm'][None]] if c['dr_mass'] else [])
        if extra:
            priv = jp.hstack([priv] + extra)
        return {'state': state, 'privileged_state': priv}
