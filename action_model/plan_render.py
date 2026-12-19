"""Render one plan (plan_exec.py) as a GIF and a frame strip: a raised camera follows the trunk, the planned
path is drawn on the floor (thin blue), the trunk's own trail behind it (orange), the goal as a disc.
usage: VRT_TRAVEL_FRAME=1 VRT_JOINT_WORDS=1 VRT_HEAD_FIRST=1 python plan_render.py NET.npz TASK SEED MODE OUT_PREFIX"""
import json
import math
import os
import sys

os.environ["PLAN_FRAMES"] = "10"                 # one frame per 0.04 s

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import plan_exec as P
from eval_policy import body
from legs_core import mj_model

W, H = 448, 288
STEP = 2                                         # GIF keeps every 2nd frame (0.08 s each, played in real time)


def planned_points(task, p0, h0):
    """Corners of the planned path in world coordinates."""
    pts, p, h = [np.zeros(2)], np.zeros(2), 0.0
    for name, until in P.TASKS[task]:
        if "turn_deg" in until:
            h += math.radians(until["turn_deg"]) * (1 if name == "turn_left" else -1)
        else:
            sgn = -1.0 if P.SKILLS[name][1] < 0 else 1.0
            p = p + sgn * until["dist_m"] * np.asarray([math.cos(h), math.sin(h)])
            pts.append(p.copy())
    c, s = math.cos(h0), math.sin(h0)
    return [np.asarray([p0[0] + c * q[0] - s * q[1], p0[1] + s * q[0] + c * q[1]]) for q in pts]


def add_line(scn, a, b, rgba, width):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                        np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray([a[0], a[1], 0.004]),
                         np.asarray([b[0], b[1], 0.004]))
    scn.ngeom += 1


def add_disc(scn, p, rgba, r):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.asarray([r, 0.002, 0.0]),
                        np.asarray([p[0], p[1], 0.003]), np.eye(3).flatten(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def main():
    net, task, seed, mode, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
    r = P.run((net, task, seed, mode))
    qs, segs_of = r["frames"], r["frame_seg"]
    plan = planned_points(task, r["start"][:2], r["start"][2])
    m = mj_model(body(seed)[0])
    for i in range(m.ngeom):                     # draw the floor far wider (physics untouched), as render_legs does
        if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
            grow = 60.0 / max(1e-6, float(m.geom_size[i][0]))
            m.geom_size[i][:2] *= grow
            if m.geom_matid[i] >= 0 and not m.mat_texuniform[m.geom_matid[i]]:
                m.mat_texrepeat[m.geom_matid[i]] *= grow
    lit_world = [j for j in range(m.nlight) if m.light_bodyid[j] == 0]
    light0 = m.light_pos.copy()
    d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, H, W)
    words = [f"{n} " + (f"{u['dist_m']:g} m" if "dist_m" in u else f"{u['turn_deg']:g} deg") for n, u in P.TASKS[task]]
    imgs, trail = [], []
    for k, (q, sg) in enumerate(zip(qs, segs_of)):
        for j in lit_world:
            m.light_pos[j][:2] = light0[j][:2] + np.asarray(q[:2])
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        trail.append(np.asarray(q[:2]))
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [q[0], q[1], 0.05]
        cam.distance, cam.azimuth, cam.elevation = 2.6, 225.0, -38.0
        ren.update_scene(d, cam)
        scn = ren.scene
        for a, b in zip(plan[:-1], plan[1:]):
            add_line(scn, a, b, (0.25, 0.55, 1.0, 0.9), 0.012)
        add_disc(scn, plan[-1], (0.25, 0.55, 1.0, 0.6), 0.25)
        for a, b in zip(trail[:-1:3], trail[3::3]):
            add_line(scn, a, b, (1.0, 0.55, 0.1, 0.95), 0.008)
        im = Image.fromarray(ren.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 22], fill=(0, 0, 0))
        dr.text((6, 5), f"plan: " + ", then ".join(words), fill=(255, 255, 255))
        cur = words[sg] if sg < len(words) else "done"
        dr.rectangle([0, H - 22, W, H], fill=(0, 0, 0))
        dr.text((6, H - 17), f"now: {cur}    t = {k * 0.04:4.1f} s    body {seed}", fill=(255, 220, 80))
        imgs.append(im)
    ren.close()
    gif = [im.quantize(colors=96, method=Image.Quantize.MEDIANCUT) for im in imgs[::STEP]]
    gif += [gif[-1]] * 12                        # hold the last frame a second
    gif[0].save(out + ".gif", save_all=True, append_images=gif[1:], duration=40 * STEP, loop=0, optimize=True)
    n = len(imgs)
    picks = list(np.linspace(0, n - 1, 6).astype(int))
    strip = Image.new("RGB", (W * 3, H * 2))
    for i, k in enumerate(picks):
        strip.paste(imgs[k], ((i % 3) * W, (i // 3) * H))
    strip.save(out + ".png")
    with open(out + ".json", "w") as fh:
        json.dump({k: v for k, v in r.items() if k not in ("frames", "frame_seg", "path", "cmds")}, fh)
    print(out, {k: r[k] for k in ("ok", "fell", "end", "planned", "pos_err_m", "head_err_deg", "seconds")}, n, "frames")


if __name__ == "__main__":
    main()
