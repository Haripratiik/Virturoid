"""A labelled detector test set from the live world's rooms (rt_scene: real proportions and detail).
Poses as det_images.py (free floor, half aimed at an object, doors at random openings); an object's box is the
union of the visible pixels of all its pieces (a door with its panels and handle, a shelf with its goods).
usage: python det_images_rt.py OUTDIR SEED N_PER_ROOM [BODY]"""
import json
import math
import os
import sys

import mujoco
import numpy as np
from PIL import Image

import det_images as DI
import rt_world as W

OBJ = {"door": "door", "orange_box": "box", "blue_box": "box", "grey_box": "box", "green_box": "box",
       "row_a": "shelf", "row_b": "shelf", "row_c": "shelf"}


def owner(name):
    """Which object a geom belongs to: 'scene_door', 'deco_door_panel..', 'deco_row_a_g12' -> door, row_a."""
    for pre in ("scene_", "deco_"):
        if name.startswith(pre):
            rest = name[len(pre):]
            for o in sorted(OBJ, key=len, reverse=True):
                if rest == o or rest.startswith(o + "_"):
                    return o
    return None


def main(out, seed, n, body=6100):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for task, room in (("door_left", "door_room"), ("find_box", "warehouse")):
        w = W.World(body, task)
        m, d = w.m, w.d
        geom_obj = {g: owner(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "") for g in range(m.ngeom)}
        objs = [k for k in DI.CENTRES if k in set(geom_obj.values())]
        k = 0
        while k < n:
            (x0, x1), (y0, y1) = DI.FREE[room][rng.integers(len(DI.FREE[room]))]
            rx, ry = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if rng.random() < 0.5:
                cx, cy = DI.CENTRES[objs[rng.integers(len(objs))]]
                ryaw = math.degrees(math.atan2(cy - ry, cx - rx)) + rng.uniform(-30, 30)
            else:
                ryaw = rng.uniform(-180, 180)
            wx, wy, wyaw = DI.world_pose("door_left" if room == "door_room" else "find_box", rx, ry, ryaw, w.q0)
            d.qpos[:] = 0.0
            d.qpos[:len(w.q0)] = w.q0
            d.qpos[0], d.qpos[1] = wx, wy
            d.qpos[3:7] = [math.cos(wyaw / 2), 0, 0, math.sin(wyaw / 2)]
            door_deg = 0.0
            for adr in w.door_adr.values():
                door_deg = float(rng.choice([0.0, rng.uniform(10, 100)]))
                d.qpos[adr] = math.radians(door_deg)
            mujoco.mj_forward(m, d)
            c = w.camera(depth=False, seg=True)
            seg = c["seg"]
            boxes = []
            for o in objs:
                gs = [g for g, ob in geom_obj.items() if ob == o]
                sel = np.isin(seg[..., 0], gs) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                npx = int(sel.sum())
                if npx < 60:
                    continue
                ys, xs = np.nonzero(sel)
                boxes.append({"name": o, "label": OBJ[o], "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1,
                              int(ys.max()) + 1], "pixels": npx})
            fn = f"{room}_{k:03d}.png"
            Image.fromarray(c["rgb"]).save(os.path.join(out, fn))
            rows.append({"file": fn, "room": room, "pose_room": [round(rx, 2), round(ry, 2), round(ryaw, 1)],
                         "door_deg": round(door_deg, 1), "gt": boxes})
            k += 1
        w.ren.close()
    json.dump(rows, open(os.path.join(out, "labels.json"), "w"), indent=0)
    from collections import Counter
    c = Counter(b["label"] for r in rows for b in r["gt"] if b["pixels"] >= 400)
    print(f"{len(rows)} images; objects with >= 400 visible pixels: {dict(c)}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 6100)
