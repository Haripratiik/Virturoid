"""A labelled test set for detectors, from the robot's own head camera. Robot poses are sampled in the
free floor of each room (half aimed at an object), doors at random openings; boxes come from MuJoCo's segmentation
render (the visible pixels of each object).  usage: python det_images.py OUTDIR SEED N_PER_ROOM"""
import json
import math
import os
import sys

import mujoco
import numpy as np
from PIL import Image

import ego
import eval_policy as E
import plan_exec as P

LABEL = {"door": "door", "orange_box": "box", "blue_box": "box", "grey_box": "box",
         "row_a": "shelf", "row_b": "shelf", "row_c": "shelf"}
FREE = {"door_room": [((0.5, 5.5), (0.5, 3.5)), ((-1.5, 7.5), (4.5, 5.5))],
        "warehouse": [((0.6, 9.4), (0.6, 1.3)), ((0.6, 9.4), (2.7, 3.3)), ((0.6, 9.4), (4.7, 5.3)),
                      ((0.6, 9.4), (6.7, 7.4)), ((0.6, 1.5), (0.6, 7.4)), ((8.2, 9.4), (0.6, 7.4))]}
CENTRES = {"door": (4.05, 4.0), "orange_box": (5.0, 5.0), "blue_box": (4.0, 3.0), "grey_box": (8.8, 6.8),
           "row_a": (4.75, 2.0), "row_b": (4.75, 4.0), "row_c": (4.75, 6.0)}


def world_pose(task, rx, ry, ryaw, q0):
    sx, sy, syaw = ego.TASKS[task]["start"]
    a = math.radians(-syaw)
    dx, dy = rx - sx, ry - sy
    px, py = math.cos(a) * dx - math.sin(a) * dy, math.sin(a) * dx + math.cos(a) * dy
    h0 = P.yaw_of(q0)
    wx = q0[0] + math.cos(h0) * px - math.sin(h0) * py
    wy = q0[1] + math.sin(h0) * px + math.cos(h0) * py
    return wx, wy, h0 + math.radians(ryaw - syaw)


def main(out, seed, n):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for task, room in (("door_left", "door_room"), ("find_box", "warehouse")):
        ego.setup(task)
        v = ego.Viewer(6100)
        m, d = v.m, v.d
        q0 = np.asarray(E.body(6100)[3], float)
        gid = {}
        for g in range(m.ngeom):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.startswith("scene_") and nm[6:] in LABEL:
                gid[g] = nm[6:]
        hinge = [m.jnt_qposadr[j] for j in range(m.njnt) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith("scene_hinge")]
        objs = [k for k in CENTRES if k in gid.values()]
        k = 0
        while k < n:
            (x0, x1), (y0, y1) = FREE[room][rng.integers(len(FREE[room]))]
            rx, ry = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if rng.random() < 0.5:
                cx, cy = CENTRES[objs[rng.integers(len(objs))]]
                ryaw = math.degrees(math.atan2(cy - ry, cx - rx)) + rng.uniform(-30, 30)
            else:
                ryaw = rng.uniform(-180, 180)
            wx, wy, wyaw = world_pose(task, rx, ry, ryaw, q0)
            q = np.zeros(m.nq)
            q[:len(q0)] = q0
            q[0], q[1] = wx, wy
            q[3:7] = [math.cos(wyaw / 2), 0, 0, math.sin(wyaw / 2)]
            door_deg = 0.0
            for adr in hinge:
                door_deg = float(rng.choice([0.0, rng.uniform(10, 100)]))
                q[adr] = math.radians(door_deg)
            v.pose(q)
            rgb = v.picture()
            v.ren.enable_segmentation_rendering()
            v.ren.update_scene(d, camera=v.cam)
            seg = np.asarray(v.ren.render())
            v.ren.disable_segmentation_rendering()
            boxes = []
            for g, nm in gid.items():
                sel = (seg[..., 0] == g) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                npx = int(sel.sum())
                if npx < 60:
                    continue
                ys, xs = np.nonzero(sel)
                boxes.append({"name": nm, "label": LABEL[nm], "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1,
                              int(ys.max()) + 1], "pixels": npx})
            fn = f"{room}_{k:03d}.png"
            rgb.save(os.path.join(out, fn))
            rows.append({"file": fn, "room": room, "pose_room": [round(rx, 2), round(ry, 2), round(ryaw, 1)],
                         "door_deg": round(door_deg, 1), "gt": boxes})
            k += 1
        v.ren.close()                    # a second renderer in one process draws black while the first is open
    json.dump(rows, open(os.path.join(out, "labels.json"), "w"), indent=0)
    from collections import Counter
    c = Counter(b["label"] for r in rows for b in r["gt"] if b["pixels"] >= 400)
    print(f"{len(rows)} images; objects with >= 400 visible pixels: {dict(c)}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
