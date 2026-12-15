"""Smoke test of the video pipeline on run C's real checkpoints (criteria written before running):
1. P2 of C's last checkpoint through make_video.p2 = 0.011955225858588 (server A's published value) to 1e-9, 0 falls
2. make_video.drive, the loop without the early stop, ends in the same state as module 16's own rollout (same policy,
   command profile and initial stand): final qpos equal to 1e-12
3. A two-checkpoint video (step 0 and the last) is 1280x720 at 30 fps with 3 + 2 x 4 = 11 s = 330 frames (ffprobe)
usage: .venv-modules/bin/python video/smoke.py   (needs runs/C_full/ckpt_*.npz from video/export_ckpts.py)"""
import json, pathlib, subprocess, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_video as V  # noqa: E402

run = V.ROOT / 'runs' / 'C_full'; last = run / 'ckpt_00206438400.npz'
ok = True
e, falls = V.p2(last)
c1 = abs(e - 0.011955225858588) < 1e-9 and falls == 0; ok &= c1
print(f'1 P2 {e:.12f} falls {falls}: {"PASS" if c1 else "FAIL"}')

_, _, _, q_mine = V.drive(last)
m, d = V.W.sim.load(); V.W.Lr.set_friction(m, V.W.Lr.FOOT_MU)
ep = V.W.Lr.rollout(m, d, V.policy_np.HarnessController(last, d), V.W.Lr.rate_limited(V.PROFILE), V.CLIP_S)
dq = float(np.abs(q_mine - d.qpos).max())
c2 = dq < 1e-12 and not ep['fallen']; ok &= c2
print(f'2 final qpos difference {dq:.2e}: {"PASS" if c2 else "FAIL"}')

out = V.ROOT / 'smoke' / 'video_smoke.mp4'; out.parent.mkdir(exist_ok=True)
subprocess.run([sys.executable, '-W', 'error', str(V.ROOT / 'video' / 'make_video.py'), str(run), str(out),
                '--steps=0,206438400'], check=True)
pr = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
                                'stream=width,height,r_frame_rate,nb_read_frames', '-of', 'json', str(out)],
                               capture_output=True, text=True, check=True).stdout)['streams'][0]
c3 = (pr['width'], pr['height'], pr['r_frame_rate'], int(pr['nb_read_frames'])) == (1280, 720, '30/1', 330); ok &= c3
print(f'3 {pr}: {"PASS" if c3 else "FAIL"}')
print('SMOKE', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
