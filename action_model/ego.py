"""The robot's own view. The eyes (an agent) never see a map: each look gives the head camera's picture,
distances by direction taken from that camera's depth, and odometry that drifts. Each intermediate goal, in skill
words relative to where the robot is now, runs on the locked network through the plan runner (closed2, handover
keyed by the base skill) from the robot's current state, and ends early if the robot bumps into something. The
simulation waits while the eyes think (the clock is paused); think time is recorded.

  python ego.py new TASK SEED EPDIR            start an episode: the goal and the first look
  python ego.py do EPDIR "walk 1.5; turn_left 30"
  python ego.py look EPDIR                     the last look again
  python ego.py done EPDIR                     the eyes say the goal is reached
  python ego.py judge EPDIR                    (mine, never the eyes': the truth)
  python ego.py gif EPDIR OUT_PREFIX           third-person GIF with the head camera inset
"""
import json
import math
import os
import sys
import time

for _k, _v in (("VRT_TRAVEL_FRAME", "1"), ("VRT_JOINT_WORDS", "1"), ("VRT_HEAD_FIRST", "1"), ("EMB_TAG", "_v2"),
               ("ACT_Q", "1"), ("ACT_Q_GRID", "1"), ("PLAN_HANDOVER_BASE", "1")):
    os.environ.setdefault(_k, _v)

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import eval_policy as E
import plan_exec as P
from legs_core import mj_model

NET = os.environ.get("EGO_NET") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "nets", "z.npz")
W_IMG, H_IMG, FOVY = 512, 384, 62.0          # head camera: about 77 deg across
PITCH = math.radians(12.0)                   # it looks slightly down
FAN = [30, 20, 10, 0, -10, -20, -30]         # reported directions (deg, + = left), each the nearest thing within +-5
FAN_MAX = 6.0                                # m; farther is reported as "6+"
OBST_Z = (0.06, 1.6)                         # m: a point this high off the floor is an obstacle
MAX_STEPS_PER_DO = 4
WH, WT = 0.45, 0.04                          # walls: half height (0.9 m tall, above every head camera), half thickness


# ---------------------------------------------------------------- scenes (room frame; placed around the start)
def wall(name, x0, y0, x1, y1, rgba="0.80 0.78 0.74 1"):
    cx, cy, L = (x0 + x1) / 2, (y0 + y1) / 2, math.hypot(x1 - x0, y1 - y0)
    return {"name": name, "size": [L / 2 + WT, WT, WH], "pos": [cx, cy, WH],
            "yaw_deg": math.degrees(math.atan2(y1 - y0, x1 - x0)), "rgba": rgba}


def crate(name, cx, cy, half, rgba):
    return {"name": name, "size": [half, half, half], "pos": [cx, cy, half], "yaw_deg": 0.0, "rgba": rgba}


def shelf(name, x0, x1, cy, depth=0.5, h=0.9):
    return {"name": name, "size": [(x1 - x0) / 2, depth / 2, h / 2], "pos": [(x0 + x1) / 2, cy, h / 2],
            "yaw_deg": 0.0, "rgba": "0.34 0.38 0.45 1"}


ROOMS = {
    # a 6 m x 4 m room; a door (on a closer spring, opens outward) in its north wall between x = 3.6 and 4.5; outside
    # it a 2 m hallway runs east-west along the room's north side
    "door_room": {"boxes": [wall("south", 0, 0, 6, 0), wall("west", 0, 0, 0, 4), wall("east", 6, 0, 6, 4),
                            wall("north_a", 0, 4, 3.6, 4), wall("north_b", 4.5, 4, 6, 4),
                            wall("hall_sw", -2, 4, 0, 4), wall("hall_se", 6, 4, 8, 4),
                            wall("hall_n", -2, 6, 8, 6), wall("hall_w", -2, 4, -2, 6), wall("hall_e", 8, 4, 8, 6)],
                  "doors": [{"name": "door", "hinge": [3.64, 4.0], "width": 0.82, "yaw_deg": 0.0, "open_deg": 110.0,
                             "mass": 1.0, "damping": 0.1, "closer": 0.5, "half_h": 0.42}]},
    # a 10 m x 8 m warehouse: three shelf rows (0.9 m tall) along x from 2 to 7.5 at y = 2, 4 and 6; crates on the floor
    "warehouse": {"boxes": [wall("w_s", 0, 0, 10, 0), wall("w_w", 0, 0, 0, 8), wall("w_e", 10, 0, 10, 8),
                            wall("w_n", 0, 8, 10, 8),
                            shelf("row_a", 2.0, 7.5, 2.0), shelf("row_b", 2.0, 7.5, 4.0), shelf("row_c", 2.0, 7.5, 6.0),
                            crate("orange_box", 5.0, 5.0, 0.15, "0.95 0.48 0.08 1"),
                            crate("blue_box", 4.0, 3.0, 0.15, "0.20 0.38 0.85 1"),
                            crate("grey_box", 8.8, 6.8, 0.15, "0.55 0.55 0.55 1")],
                  "doors": []},
}

TASKS = {
    "door_left": {"room": "door_room", "start": (1.2, 1.2, 180.0), "push": {"door"},
                  "words": "Walk to the door, open it, and walk left outside the room.", "max_s": 150.0, "max_do": 30},
    "find_box": {"room": "warehouse", "start": (1.0, 1.0, 0.0), "push": set(),
                 "words": "Find the orange box and stop next to it.", "max_s": 240.0, "max_do": 40},
}


def placed(task):
    """The room in the robot's start frame (the body always spawns at the origin facing +x)."""
    T = TASKS[task]
    sx, sy, syaw = T["start"]
    c, s = math.cos(math.radians(-syaw)), math.sin(math.radians(-syaw))

    def pt(x, y):
        dx, dy = x - sx, y - sy
        return c * dx - s * dy, s * dx + c * dy
    room = ROOMS[T["room"]]
    boxes, doors = [], []
    for b in room["boxes"]:
        x, y = pt(b["pos"][0], b["pos"][1])
        boxes.append({**b, "pos": [x, y, b["pos"][2]], "yaw_deg": b["yaw_deg"] - syaw})
    for d in room["doors"]:
        x, y = pt(*d["hinge"])
        doors.append({**d, "hinge": [x, y], "yaw_deg": d["yaw_deg"] - syaw})
    return {"boxes": boxes, "doors": doors}


def to_room(task, x, y, h):
    """A start-frame pose back in the room frame."""
    sx, sy, syaw = TASKS[task]["start"]
    a = math.radians(syaw)
    return sx + math.cos(a) * x - math.sin(a) * y, sy + math.sin(a) * x + math.cos(a) * y, h + a


def setup(task):
    E.SCENE = placed(task)
    P.HANDOVER, P.HANDOVER_BASE, P.BUMP_STOP = True, True, True
    P.PUSHABLE = set(TASKS[task]["push"])


# ---------------------------------------------------------------- the head camera
def cam_xml(seed):
    xml, p, _, q0, _ = E.body(seed)
    hx, hz = float(p["hx"]), float(p["hz"])
    cam = (f'<camera name="ego" pos="{hx + 0.005:.4f} 0 {2 * hz + 0.012:.4f}" '
           f'xyaxes="0 -1 0 {math.sin(PITCH):.5f} 0 {math.cos(PITCH):.5f}" fovy="{FOVY}"/>')
    tag = '<freejoint name="torso_free"/>'
    assert xml.count(tag) == 1
    return xml.replace(tag, tag + "\n      " + cam), q0


class Viewer:
    def __init__(self, seed, w=W_IMG, h=H_IMG):
        xml, q0 = cam_xml(seed)
        self.m = mj_model(E._scene_xml(xml, q0))
        m = self.m
        for i in range(m.ngeom):                 # the floor drawn far wider (physics untouched), as scene_render does
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
                grow = 60.0 / max(1e-6, float(m.geom_size[i][0]))
                m.geom_size[i][:2] *= grow
                if m.geom_matid[i] >= 0 and not m.mat_texuniform[m.geom_matid[i]]:
                    m.mat_texrepeat[m.geom_matid[i]] *= grow
        self.lit = [j for j in range(m.nlight) if m.light_bodyid[j] == 0]
        self.light0 = m.light_pos.copy()
        m.vis.map.znear = 0.02 / max(1e-6, float(m.stat.extent))   # near clip 2 cm (it was ~0.4 m: close things vanished)
        self.d = mujoco.MjData(m)
        self.ren = mujoco.Renderer(m, h, w)
        self.cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "ego")
        self.w, self.h = w, h

    def pose(self, qpos):
        self.d.qpos[:] = np.asarray(qpos, float)
        for j in self.lit:                       # the lights follow the robot, so far rooms are lit like near ones
            self.m.light_pos[j][:2] = self.light0[j][:2] + self.d.qpos[:2]
        mujoco.mj_forward(self.m, self.d)

    def picture(self):
        self.ren.update_scene(self.d, camera=self.cam)
        return Image.fromarray(self.ren.render())

    def fan(self, own_r):
        """Nearest obstacle by direction from the head camera's depth (a range fan any depth camera gives)."""
        self.ren.enable_depth_rendering()
        self.ren.update_scene(self.d, camera=self.cam)
        dep = np.asarray(self.ren.render(), float)
        self.ren.disable_depth_rendering()
        f = 0.5 * self.h / math.tan(math.radians(FOVY) / 2)
        u, v = np.meshgrid(np.arange(self.w) + 0.5, np.arange(self.h) + 0.5)
        pc = np.stack([(u - self.w / 2) / f * dep, -(v - self.h / 2) / f * dep, -dep], -1)
        R = self.d.cam_xmat[self.cam].reshape(3, 3)
        pw = pc @ R.T + self.d.cam_xpos[self.cam]
        q = self.d.qpos
        yaw = P.yaw_of(q)
        rel = pw[..., :2] - q[:2]
        ah = math.cos(-yaw) * rel[..., 0] - math.sin(-yaw) * rel[..., 1]
        lf = math.sin(-yaw) * rel[..., 0] + math.cos(-yaw) * rel[..., 1]
        dist = np.hypot(ah, lf)
        ang = np.degrees(np.arctan2(lf, ah))
        ok = (pw[..., 2] > OBST_Z[0]) & (pw[..., 2] < OBST_Z[1]) & (dist > own_r) & (dist < FAN_MAX) & (ah > 0)
        out = []
        for a in FAN:
            sel = ok & (np.abs(ang - a) <= 5.0)
            out.append(float(dist[sel].min()) if sel.any() else None)
        return out


def body_size(seed):
    """Length and width of the standing body, legs included, and the head camera's height."""
    xml, q0 = cam_xml(seed)
    m = mj_model(xml)
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    yaw = P.yaw_of(d.qpos)
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0:
            continue
        rel = d.geom_xpos[g][:2] - d.qpos[:2]
        a = math.cos(-yaw) * rel[0] - math.sin(-yaw) * rel[1]
        b = math.sin(-yaw) * rel[0] + math.cos(-yaw) * rel[1]
        r = float(m.geom_rbound[g]) * 0.6
        pts += [(a - r, b - r), (a + r, b + r)]
    pts = np.asarray(pts)
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "ego")
    return (float(pts[:, 0].max() - pts[:, 0].min()), float(pts[:, 1].max() - pts[:, 1].min()),
            float(d.cam_xpos[cam][2]))


# ---------------------------------------------------------------- intermediate goals in skill words
WORDS = {"walk": "dist", "run": "dist", "back_up": "dist", "turn_left": "deg", "turn_right": "deg",
         "walk_to": "xy", "run_to": "xy", "stand": "sec", "walk_arc_left": "arc", "walk_arc_right": "arc"}


def parse(text):
    plan = []
    for part in [p.strip() for p in text.replace("\n", ";").split(";") if p.strip()]:
        tok = part.replace(",", " ").split()
        name, args = tok[0].lower(), tok[1:]
        if name not in WORDS:
            raise ValueError(f"unknown skill '{name}'. Known: {', '.join(WORDS)}")
        try:
            nums = [float(a) for a in args]
        except ValueError:
            raise ValueError(f"'{part}': arguments must be numbers")
        kind = WORDS[name]
        need = {"dist": 1, "deg": 1, "sec": 1, "xy": 2, "arc": 2}[kind]
        if len(nums) != need:
            raise ValueError(f"'{part}': {name} takes {need} number(s)")
        if kind == "dist":
            if not 0 < nums[0] <= 6:
                raise ValueError(f"'{part}': distance must be in (0, 6] m")
            plan.append((name, {"dist_m": nums[0]}))
        elif kind == "deg":
            if not 0 < nums[0] <= 360:
                raise ValueError(f"'{part}': angle must be in (0, 360] deg")
            plan.append((name, {"turn_deg": nums[0]}))
        elif kind == "sec":
            if not 0 < nums[0] <= 5:
                raise ValueError(f"'{part}': seconds must be in (0, 5]")
            plan.append((name, {"seconds": nums[0]}))
        elif kind == "xy":
            if math.hypot(*nums) > 6 or math.hypot(*nums) < 0.05:
                raise ValueError(f"'{part}': the point must be 0.05 to 6 m away")
            plan.append((name, {"x": nums[0], "y": nums[1]}))
        else:
            if not (0 < nums[0] <= 360 and 0.3 <= nums[1] <= 5):
                raise ValueError(f"'{part}': arc needs an angle in (0, 360] and a radius in [0.3, 5] m")
            plan.append((name, {"turn_deg": nums[0], "radius_m": nums[1]}))
    if not plan:
        raise ValueError("no steps given")
    if len(plan) > MAX_STEPS_PER_DO:
        raise ValueError(f"at most {MAX_STEPS_PER_DO} steps per intermediate goal; look again after them")
    return plan


# ---------------------------------------------------------------- episode files
def paths(ep):
    return os.path.join(ep, "episode.json"), os.path.join(ep, "hidden", "truth.json")


def save(ep, pub, hid):
    a, b = paths(ep)
    json.dump(pub, open(a, "w"), indent=1)
    json.dump(hid, open(b, "w"))


def load(ep):
    a, b = paths(ep)
    return json.load(open(a)), json.load(open(b))


def fmt_fan(fan):
    names = {30: "30 left", 20: "20 left", 10: "10 left", 0: "ahead", -10: "10 right", -20: "20 right",
             -30: "30 right"}
    return " | ".join(f"{names[a]}: {'6+' if v is None else f'{v:.1f}'}" for a, v in zip(FAN, fan))


def look(ep, pub, hid, note):
    v = Viewer(pub["seed"])
    v.pose(hid["state"]["qpos"])
    n = len(pub["steps"])
    png = os.path.join(ep, f"look_{n:03d}.png")
    v.picture().save(png)
    fan = v.fan(own_r=0.5 * pub["body_m"][0] + 0.02)
    x, y, h = pub["odo"]
    txt = (f"{note}\n"
           f"odometry (an estimate that drifts a few percent): {x:+.2f} m forward and {y:+.2f} m left of where you "
           f"started, facing {math.degrees(h):+.0f} deg from your starting heading (+ = turned left)\n"
           f"free distance by direction, from the depth camera (nearest thing at least 6 cm tall, metres, measured from "
           f"the centre of your body; the camera is {pub['body_m'][0] / 2:.2f} m ahead of it): "
           f"{fmt_fan(fan)}\n"
           f"camera picture: {os.path.abspath(png)}")
    pub["last_look"] = txt
    pub["last_look_wall"] = time.time()
    return txt


def cmd_new(task, seed, ep):
    os.makedirs(os.path.join(ep, "hidden"), exist_ok=True)
    assert not os.path.exists(paths(ep)[0]), "episode exists"
    setup(task)
    _, _, _, q0, _ = E.body(seed)
    nd = len(E.SCENE["doors"])
    L, Wd, ch = body_size(seed)
    pub = {"task": task, "seed": seed, "goal": TASKS[task]["words"], "body_m": [round(L, 2), round(Wd, 2)],
           "camera_h_m": round(ch, 2), "odo": [0.0, 0.0, 0.0], "robot_s": 0.0, "steps": [], "done": False}
    hid = {"state": {"qpos": list(map(float, q0)) + [0.0] * nd, "qvel": [0.0] * (6 + 12 + nd),
                     "a_prev": [0.0] * 12, "phase": 0.0},
           "true": [0.0, 0.0, 0.0], "touch_by_s": {}, "door_deg": 0.0, "fell": False, "frames": []}
    txt = look(ep, pub, hid, f"GOAL: {pub['goal']}\nYou are a four-legged robot {L:.2f} m long and {Wd:.2f} m wide "
                             f"(legs included); your camera is {ch:.2f} m above the floor and looks straight ahead, "
                             f"slightly down, about 77 deg across. Nothing has happened yet.")
    save(ep, pub, hid)
    print(txt)


def cmd_do(ep, text):
    pub, hid = load(ep)
    if pub["done"]:
        print("This episode is over.")
        return
    if hid["fell"]:
        print("You have fallen over; the episode is over.")
        return
    try:
        plan = parse(text)
    except ValueError as e:
        print(f"NOT RUN: {e}")
        return
    task, seed = pub["task"], pub["seed"]
    think_s = time.time() - pub.get("last_look_wall", time.time())
    setup(task)
    P.TASKS["_ego"] = plan
    os.environ["PLAN_FRAMES"] = "10"
    st = hid["state"]
    q_before = np.asarray(st["qpos"], float)
    r = P.run((NET, "_ego", seed, "closed2", st))
    st2 = r["final_state"]
    q_after = np.asarray(st2["qpos"], float)
    # the truth (start frame), and the odometry: the same motion read with a few percent of error
    h_b, h_a = P.yaw_of(q_before), P.yaw_of(q_after)
    dxw, dyw = q_after[0] - q_before[0], q_after[1] - q_before[1]
    fwd = math.cos(-h_b) * dxw - math.sin(-h_b) * dyw
    lft = math.sin(-h_b) * dxw + math.cos(-h_b) * dyw
    dh = P.wrap(h_a - h_b)
    rng = np.random.default_rng(seed * 1000 + len(pub["steps"]))
    k_s, e_l = 1.0 + rng.normal(0, 0.03), rng.normal(0, 0.01)
    e_h = rng.normal(0, 0.02 + 0.03 * abs(dh))
    dist = math.hypot(fwd, lft)
    fo, lo = k_s * fwd, k_s * lft + e_l * dist
    x, y, h = pub["odo"]
    pub["odo"] = [x + math.cos(h) * fo - math.sin(h) * lo, y + math.sin(h) * fo + math.cos(h) * lo,
                  P.wrap(h + dh + e_h)]
    q0 = np.asarray(E.body(seed)[3], float)
    h0 = P.yaw_of(q0)
    tx, ty = q_after[0] - q0[0], q_after[1] - q0[1]
    hid["true"] = [math.cos(-h0) * tx - math.sin(-h0) * ty, math.sin(-h0) * tx + math.cos(-h0) * ty,
                   P.wrap(h_a - h0)]
    for k_, v_ in r.get("scene_touch_by_s", {}).items():
        hid["touch_by_s"][k_] = round(hid["touch_by_s"].get(k_, 0.0) + v_, 3)
    for v_ in r.get("scene_door_deg", {}).values():
        hid["door_deg"] = max(hid["door_deg"], float(v_))
    hid["fell"] = bool(r["fell"])
    hid["state"] = st2
    n = len(pub["steps"])
    fr = os.path.join(ep, "hidden", f"frames_{n:03d}.npy")
    np.save(fr, np.asarray(r["frames"], np.float32))
    hid["frames"].append(fr)
    pub["robot_s"] = round(pub["robot_s"] + r["seconds"], 2)
    touch = sum(r.get("scene_touch_by_s", {}).values())
    segs = ", ".join(f"{s['skill']} ({'stopped: bumped into something' if s['why'] == 'bump' else s['why']})"
                     for s in r["segs"])
    pub["steps"].append({"words": text, "segs": [[s["skill"], s["why"], s["seconds"]] for s in r["segs"]],
                         "robot_s": r["seconds"], "think_s": round(think_s, 1), "touch_s": round(touch, 2)})
    status = "YOU FELL OVER; the episode is over." if r["fell"] else "upright"
    note = (f"step {n + 1} ran: {segs}; it took {r['seconds']:.1f} s; touched something for {touch:.2f} s; "
            f"{status}. Total robot time {pub['robot_s']:.0f} s of {TASKS[task]['max_s']:.0f}; "
            f"intermediate goals used {n + 1} of {TASKS[task]['max_do']}.")
    over = r["fell"] or pub["robot_s"] >= TASKS[task]["max_s"] or n + 1 >= TASKS[task]["max_do"]
    if over and not r["fell"]:
        note += " The limit is reached; the episode is over."
        pub["done"] = True
    txt = look(ep, pub, hid, note)
    save(ep, pub, hid)
    print(txt)


def cmd_look(ep):
    pub, hid = load(ep)
    print(pub.get("last_look", ""))


def cmd_done(ep):
    pub, hid = load(ep)
    pub["done"], pub["declared_done"] = True, True
    save(ep, pub, hid)
    print("Noted: you say the goal is reached. The episode is over.")


def judge(ep):
    pub, hid = load(ep)
    task = pub["task"]
    x, y, h = to_room(task, *hid["true"])
    walls = {k: v for k, v in hid["touch_by_s"].items() if k not in TASKS[task]["push"]}
    if task == "door_left":
        place = 4.4 <= y <= 5.8 and -1.8 <= x <= 2.8
        why_place = f"ends at ({x:.2f}, {y:.2f}) in the room frame; needs the hallway (4.4 <= y <= 5.8) left of the door (x <= 2.8)"
    else:
        bx, by = 5.0, 5.0
        dist = math.hypot(x - bx, y - by)
        walls = {k: v for k, v in walls.items() if k != "orange_box"}
        place = dist <= 0.75
        why_place = f"ends {dist:.2f} m from the orange box's centre (needs <= 0.75)"
    touch_ok = all(v <= 0.3 for v in walls.values())
    ok = bool(pub.get("declared_done")) and place and touch_ok and not hid["fell"] \
        and pub["robot_s"] <= TASKS[task]["max_s"]
    return {"task": task, "seed": pub["seed"], "ok": ok, "declared_done": bool(pub.get("declared_done")),
            "place_ok": place, "why_place": why_place, "touch_ok": touch_ok, "touch_by_s": hid["touch_by_s"],
            "fell": hid["fell"], "robot_s": pub["robot_s"], "n_do": len(pub["steps"]),
            "think_s": round(sum(s["think_s"] for s in pub["steps"]), 1), "door_deg": round(hid["door_deg"], 1),
            "end_room": [round(x, 2), round(y, 2), round(math.degrees(h), 1)]}


def cmd_gif(ep, out):
    pub, hid = load(ep)
    task = pub["task"]
    setup(task)
    v_ego = Viewer(pub["seed"], 192, 144)
    v3 = Viewer(pub["seed"], 480, 320)
    every = int(os.environ.get("EGO_GIF_EVERY", "4"))       # keep every k-th saved frame (0.04 s each); 80 ms shown
    imgs, trail = [], []
    for k, fr in enumerate(hid["frames"]):
        qs = np.load(fr)
        words = pub["steps"][k]["words"]
        # the pause while the eyes look: hold the first frame with the look shown large
        look_png = os.path.join(ep, f"look_{k:03d}.png")
        if qs.shape[0] and os.path.exists(look_png):
            big = Image.open(look_png).resize((480, 360))
            im = Image.new("RGB", (480, 360 + 40), (0, 0, 0))
            im.paste(big, (0, 40))
            dr = ImageDraw.Draw(im)
            dr.text((6, 4), f"goal: {pub['goal']}"[:80], fill=(255, 255, 255))
            dr.text((6, 20), f"the robot's camera; the eyes decide: {words}"[:80], fill=(255, 210, 120))
            imgs += [im] * 5
        for j, q in enumerate(qs):
            if j % every:
                continue
            v3.pose(q)
            trail.append(np.asarray(q[:2]))
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [q[0], q[1], 0.05]
            cam.distance, cam.azimuth, cam.elevation = 4.2, 215.0, -58.0
            v3.ren.update_scene(v3.d, cam)
            from plan_render import add_line
            for a, b in zip(trail[:-1:2], trail[2::2]):
                add_line(v3.ren.scene, a, b, (1.0, 0.55, 0.1, 0.95), 0.008)
            im = Image.fromarray(v3.ren.render())
            v_ego.pose(q)
            inset = v_ego.picture()
            frame = Image.new("RGB", (480, 400), (0, 0, 0))
            frame.paste(im, (0, 40))
            frame.paste(inset, (480 - 196, 40 + 320 - 148))
            dr = ImageDraw.Draw(frame)
            dr.rectangle([480 - 198, 40 + 320 - 150, 479, 40 + 319], outline=(255, 255, 255))
            dr.text((6, 4), f"goal: {pub['goal']}"[:80], fill=(255, 255, 255))
            dr.text((6, 20), f"step {k + 1}: {words}"[:80], fill=(170, 200, 255))
            t_done = sum(s["robot_s"] for s in pub["steps"][:k]) + j * 0.04
            dr.text((6, 380), f"robot time {t_done:5.1f} s   inset: the robot's own camera   ({every / 2:g}x speed)", fill=(255, 210, 120))
            imgs.append(frame)
    imgs[0].save(out + ".gif", save_all=True, append_images=imgs[1:], duration=80, loop=0)
    print(f"wrote {out}.gif ({len(imgs)} frames)")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "new":
        cmd_new(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif c == "do":
        cmd_do(sys.argv[2], sys.argv[3])
    elif c == "look":
        cmd_look(sys.argv[2])
    elif c == "done":
        cmd_done(sys.argv[2])
    elif c == "judge":
        print(json.dumps(judge(sys.argv[2])))
    elif c == "gif":
        cmd_gif(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
