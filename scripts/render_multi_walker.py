#!/usr/bin/env python3
"""Several G1 walkers drawn in ONE MuJoCo scene (shared floor and camera), from saved trajectory.npz.
Each walker keeps its own independent physics rollout (no inter-walker contact); lanes are offsets in y.
  MUJOCO_GL=egl python scripts/render_multi_walker.py --npz trajectory.npz --out out.mp4
"""
import argparse, subprocess, sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foresight.adaptive.actuator_env import AdaptiveJoystick
from foresight.envs.g1_impact import default_config

ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--lane", type=float, default=1.1)
a = ap.parse_args()
z = np.load(a.npz, allow_pickle=True)
prop = str(z["proposed"]); dt = float(z["dt"])
arms = [("none", "no correction"), (prop, "world-model correction")]
walkers = []  # (label, arm, episode)
for ep in range(z["none_qpos"].shape[1]):
    for arm, lab in arms:
        walkers.append((f"{lab}  (ep {ep})", arm, ep))
cfg = default_config(); env = AdaptiveJoystick(config=cfg, config_overrides={"impl": "jax"}, telemetry=True)
model = env.mj_model
n = len(walkers); T = z["none_qpos"].shape[0]
datas = [mujoco.MjData(model) for _ in range(n)]
W, H = 960, 540
r = mujoco.Renderer(model, H, W)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
opt = mujoco.MjvOption(); pert = mujoco.MjvPerturb()
catmask = mujoco.mjtCatBit.mjCAT_DYNAMIC
try: fnt = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf", 18)
except OSError: fnt = ImageFont.load_default()
out = Path(a.out); fr = out.parent / "_mw"; fr.mkdir(parents=True, exist_ok=True)
lanes = (np.arange(n) - (n - 1) / 2) * a.lane
x0 = [z[f"{arm}_qpos"][0, ep, 0] for _, arm, ep in walkers]
for t in range(T):
    for i, (lab, arm, ep) in enumerate(walkers):
        q = z[f"{arm}_qpos"][t, ep].copy(); q[0] = q[0] - x0[i]; q[1] = lanes[i]
        datas[i].qpos[:] = q; datas[i].qvel[:] = 0; mujoco.mj_forward(model, datas[i])
    xs = np.mean([d.qpos[0] for d in datas])
    cam.lookat[:] = [xs, 0, 0.7]; cam.distance = 2.6 + 0.55 * n; cam.azimuth = 150; cam.elevation = -22
    r.update_scene(datas[0], camera=cam)
    for d in datas[1:]:
        mujoco.mjv_addGeoms(model, d, opt, pert, catmask, r.scene)
    img = Image.fromarray(r.render()); dr = ImageDraw.Draw(img)
    dr.text((14, 10), f"{n} G1 walkers, one scene   t = {t*dt:4.1f} s   gain 0.55 on leg servos after onset", fill=(20, 28, 40), font=fnt)
    for i, (lab, arm, ep) in enumerate(walkers):
        al = z[f"{arm}_alive"][t, ep]
        dr.text((14, 40 + 22 * i), f"{lab}" + ("   FELL" if not al else ""), fill=(176, 74, 74) if not al else (30, 90, 50), font=fnt)
    img.save(fr / f"f_{t:04d}.png")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "25", "-i", str(fr / "f_%04d.png"), "-c:v", "libx264",
                "-pix_fmt", "yuv420p", str(out)], check=True)
for f in fr.glob("*.png"): f.unlink()
fr.rmdir(); print("wrote", out)
