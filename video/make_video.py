"""Training-progression video from real checkpoints of one PPO run, replayed in MuJoCo.

usage: .venv-modules/bin/python video/make_video.py runs/<run> OUT.mp4 [--steps=S1,S2,...] [--n=N]
Needs runs/<run>/ckpt_*.npz (video/export_ckpts.py) and runs/<run>/progress.jsonl (brax evaluations).

Every checkpoint gets the same settled initial stand, the same command profile, the same tracking camera and real-time
playback, through go2-rl's policy_np.HarnessController on go2-nav-sim's model (the CPU harness that reproduces the
training server's P2). Falls are not cut: the simulation keeps running after a fall. P2 is the standard 10-command
evaluation of each checkpoint (swap.run_arm, true velocity). Writes OUT.mp4 and OUT.json (per-checkpoint numbers)."""
import json, pathlib, subprocess, sys
import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import swap as W  # noqa: E402
import policy_np  # noqa: E402   (put on the path by swap)

FPS, WIDTH, HEIGHT, SIM_H = 30, 1280, 720, 540
CLIP_S, TITLE_S, FADE_S = 4.0, 3.0, 0.25
PROFILE = [(0.5, (0.0, 0.0, 0.0)), (2.5, (0.5, 0.0, 0.0)), (1.0, (0.0, 0.0, 0.8))]     # stand, walk 0.5 m/s, turn
STEPS_PER_ITER = 8192 // 32 * 20 * 32                                                 # batch 256 x unroll 20 x 32 minibatches
TITLE = 'Evolution of a Locomotion Policy During Reinforcement Learning'
SERIF = font_manager.findfont('DejaVu Serif'); SANS = font_manager.findfont('DejaVu Sans')
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.constrained_layout.use': False})


def font(size, serif=False):
    return ImageFont.truetype(SERIF if serif else SANS, size)


def p2(npz):
    s, _ = W.run_arm(npz, 'truth', 1, W.V16.EVAL_CMDS, model='plain')
    return s['exy_mean'], s['falls']


def drive(npz, rec=None, dur=CLIP_S):
    """Module 16's rollout loop (settled stand, 4 ms torque hold, rate-limited commands) without the early stop at a fall.
    Returns frames (if rec), per-frame [t, cmd_vx, cmd_wz, v_body_x, v_body_y, w_z, fallen] and the final qpos."""
    m, d = W.sim.load()
    W.Lr.set_friction(m, W.Lr.FOOT_MU)
    ctrl = policy_np.HarnessController(npz, d)
    W.Lr.reset(m, d)
    cmd_fn = W.Lr.rate_limited(PROFILE)
    lo, hi = m.actuator_ctrlrange.T; act = W.sim.index(m).act
    dec = round(W.Lr.CTRL_DT / m.opt.timestep)
    frames, info, fell_t, n = [], [], None, 0
    for _ in range(round(dur / W.Lr.CTRL_DT)):
        cmd = np.asarray(cmd_fn(d.time), float)
        o = np.zeros(42); o[34:37] = cmd
        d.ctrl[act] = np.clip(ctrl(o), lo[act], hi[act])
        for _ in range(dec):
            mujoco.mj_step(m, d)
        if fell_t is None and W.Lr.fallen(d):
            fell_t = d.time
        while rec is not None and n / FPS <= d.time + 1e-9 and n < round(dur * FPS):
            R = W.quat_to_R(d.qpos[3:7]); vb = R.T @ d.qvel[:3]
            frames.append(rec.render(d).copy())
            info.append([d.time, cmd[0], cmd[2], vb[0], vb[1], d.qvel[5], fell_t is not None])
            n += 1
    return frames, info, fell_t, d.qpos.copy()


def curves(rows, k):
    """Bottom panel: evaluation return and P2 against environment steps, current checkpoint marked."""
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH / 100, (HEIGHT - SIM_H) / 100), dpi=100)
    x = np.array([r['env_steps'] for r in rows]) / 1e6
    ret = [r['eval_return'] for r in rows]; e = [r['p2'] if r['p2'] == r['p2'] else np.nan for r in rows]
    for a, y, lab in ((ax[0], ret, 'evaluation return'), (ax[1], e, 'P2, speed error (m/s)')):
        a.plot(x, y, color='#888888', lw=1, marker='o', ms=2.5)
        a.plot(x[:k + 1], y[:k + 1], color='#1f4e8c', lw=1.6, marker='o', ms=3)
        a.plot(x[k], y[k], 'o', color='#b2182b', ms=7)
        a.set_ylabel(lab); a.set_xlabel('environment steps (millions)')
    ax[1].set_yscale('log')
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.27, top=0.95, wspace=0.18)
    fig.canvas.draw(); img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); plt.close(fig)
    return img


def annotate(sim, row, k, n, inf):
    im = Image.fromarray(sim); dr = ImageDraw.Draw(im); f, fb = font(22), font(26)
    p2s = 'all 10 commands fell' if row['p2'] != row['p2'] else f"P2 {row['p2']:.3f} m/s" + \
        (f" ({row['p2_falls']}/10 commands fell)" if row['p2_falls'] else '')
    lines = [(f"checkpoint {k + 1} of {n}   iteration {row['iteration']:,}   {row['env_steps'] / 1e6:.1f} M env steps", fb),
             (f"evaluation return {row['eval_return']:.1f}   {p2s}", f)]
    y = 14
    for s, ft in lines:
        dr.text((18, y), s, font=ft, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0)); y += ft.size + 8
    t, cvx, cwz, vx, vy, wz, fallen = inf
    cmd = f'command  vx {cvx:.2f} m/s' if abs(cwz) < 1e-6 else f'command  yaw rate {cwz:.2f} rad/s'
    meas = f'measured  vx {vx:.2f} m/s' if abs(cwz) < 1e-6 else f'measured  yaw rate {wz:.2f} rad/s'
    for i, s in enumerate((cmd, meas, f't = {t:.1f} s')):
        w = dr.textlength(s, font=f)
        dr.text((WIDTH - w - 18, 14 + i * 30), s, font=f, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
    if fallen:
        dr.text((18, SIM_H - 50), 'fallen', font=fb, fill=(255, 90, 90), stroke_width=3, stroke_fill=(0, 0, 0))
    return np.asarray(im)


def title_card(run_label):
    im = Image.new('RGB', (WIDTH, HEIGHT), (250, 250, 248)); dr = ImageDraw.Draw(im)
    for s, ft, y, c in ((TITLE, font(34, True), 272, (20, 20, 20)),
                        (run_label, font(22, True), 350, (70, 70, 70)),
                        ('same initial stand, commands and camera for every checkpoint · real time · falls kept', font(20, True), 392, (110, 110, 110))):
        dr.text(((WIDTH - dr.textlength(s, font=ft)) / 2, y), s, font=ft, fill=c)
    return np.asarray(im)


def main():
    run, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    sel = next((a.split('=')[1] for a in sys.argv if a.startswith('--steps=')), None)
    n_even = next((int(a.split('=')[1]) for a in sys.argv if a.startswith('--n=')), None)
    prog = {r['step']: r for r in map(json.loads, (run / 'progress.jsonl').read_text().splitlines()) if 'eval/episode_reward' in r}
    ck = sorted(run.glob('ckpt_*.npz'))
    rows = []
    for f in ck:
        step = int(f.stem.split('_')[1]); e, falls = p2(f)
        rows.append(dict(ckpt=f.name, env_steps=step, iteration=step // STEPS_PER_ITER,
                         eval_return=float(prog[step]['eval/episode_reward']), p2=e, p2_falls=falls))
        print(f.name, rows[-1], flush=True)
    show = [i for i, r in enumerate(rows) if sel is None or str(r['env_steps']) in sel.split(',')]
    if n_even:                     # evenly spaced in training steps (index), fixed before any clip is rendered
        show = sorted(set(int(round(x)) for x in np.linspace(0, len(rows) - 1, n_even)))
    cfg = json.loads((run / 'config.json').read_text())['args']
    label = f"Unitree Go2 · PPO in MuJoCo MJX, {cfg['num_envs']} parallel environments · run {cfg['name']}, seed {cfg['seed']}"
    m, _ = W.sim.load(); rec = W.sim.Recorder(m, width=WIDTH, height=SIM_H, distance=1.6, azimuth=150.0, elevation=-15.0)
    assert rec.ok
    proc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WIDTH}x{HEIGHT}',
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p',
                             '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    n_frames = 0

    def put(img):
        nonlocal n_frames
        proc.stdin.write(np.ascontiguousarray(img, np.uint8).tobytes()); n_frames += 1
    tc = title_card(label)
    for j in range(round(TITLE_S * FPS)):
        put(tc * min(1.0, (round(TITLE_S * FPS) - j) / (FADE_S * FPS)))
    nf = round(FADE_S * FPS)
    for k, i in enumerate(show):
        frames, info, fell_t, _ = drive(ck[i], rec)
        rows[i]['clip_fall_t'] = fell_t
        panel = curves(rows, i)
        for j, (fr, inf) in enumerate(zip(frames, info)):
            img = np.vstack([annotate(fr, rows[i], k, len(show), inf), panel]).astype(float)
            g = min(1.0, (j + 1) / nf, (len(frames) - j) / nf)          # short fade through black between checkpoints
            put(img * g)
        print('clip', rows[i]['ckpt'], 'fell at', fell_t, flush=True)
    proc.stdin.close(); assert proc.wait() == 0
    rec.renderer.close()          # before interpreter exit, or EGL frees the context after its display is gone
    meta = dict(run=str(run.name), fps=FPS, frames=n_frames, seconds=n_frames / FPS, profile=PROFILE, shown=[rows[i]['ckpt'] for i in show],
                checkpoints=rows)
    out.with_suffix('.json').write_text(json.dumps(meta, indent=1, default=float))
    print(json.dumps({k: v for k, v in meta.items() if k != 'checkpoints'}))


if __name__ == '__main__':
    main()
