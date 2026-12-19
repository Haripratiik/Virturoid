"""GIF of a live run with the robot's WORLD MEMORY beside the world, replayed from its saved joint states.
  left:   the world from above and behind (the truth), the robot's own camera as an inset;
  right:  the robot's memory at that moment, in its own map frame (origin where it started), drawn over the same
          area: the lidar map rebuilt with the robot's own mapping code (rt_fusion.Fusion.on_lidar) from the lidar
          sweep at each recorded state and the pose the robot BELIEVED it had (truth.jsonl 'est'), so the map is
          built where the robot thought it was; the steps and trenches it measured (when it measured them); the
          objects it remembers, at the place its last page gave; where it believes it is (cyan) and where it truly
          was (white outline);
  top:    the task, the sub-goals, and what the robot is doing now in plain words;
  box:    whenever it imagines (making a skill, or checking a jump before it jumps) the imagined tries and the
          decision, from the run's own log;
  bottom: the timeline (red: waiting for the LLM, purple: imagining, blue: moving) and the live clock.
Speed changes and is always shown: 20x while it stands, 3x while it moves, 1/4 speed through every jump.
The lidar noise in the replay is drawn afresh, so the rebuilt map can differ from the robot's by a few cells.
usage: python rt_gif3.py EPDIR OUT.gif [title]      (env GIF_MAX_FRAMES=N renders only the first N, for a test)"""
import json
import math
import os
import re
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rt_fusion as F  # noqa: E402
import rt_judge as J  # noqa: E402
import rt_scene as S  # noqa: E402
import rt_world as W  # noqa: E402

W3, H3 = 480, 360
TOP, BOT = 92, 58
WIDTH = 2 * W3
BG, PANEL = (20, 22, 26), (30, 33, 38)
INK, DIM = (234, 234, 230), (150, 154, 160)
THINK, IMAG, ACT = (238, 112, 96), (178, 120, 240), (110, 160, 250)
TRAIL, BELIEF = (250, 214, 110), (90, 220, 235)
PASS_C, FAIL_C, GOAL = (96, 200, 126), (236, 92, 82), (120, 220, 150)
CROSS_C, FELL_C, SHORT_C = (96, 200, 126), (236, 92, 82), (150, 150, 150)
COL = {"orange": (240, 140, 40), "blue": (80, 120, 235), "grey": (160, 160, 160), "gray": (160, 160, 160),
       "brown": (160, 118, 76), "green": (90, 170, 100), "black": (90, 90, 96), "white": (225, 225, 225),
       "red": (220, 70, 60), "yellow": (230, 210, 70)}
UNKNOWN, FREE, OCC = (16, 17, 20), (70, 76, 86), (236, 234, 226)
SLOW_DT, SLOW_MS = 0.04, 160              # 1/4 speed (one saved state every 0.04 s)
STAND_DT, MOVE_DT, MS = 2.0, 0.3, 100     # 20x, 3x


def font(size, bold=False):
    names = (["segoeuib.ttf"] if bold else ["segoeui.ttf"])
    paths = [os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", n) for n in names]
    paths += ["/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf",
              "/usr/share/fonts/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf"]
    try:                                              # matplotlib ships DejaVu
        import matplotlib
        paths.append(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf",
                                  "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"))
    except ImportError:
        pass
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


F_S, F_M, F_B, F_BIG = font(12), font(14), font(15, True), font(30, True)


def place_label(placed, x, y, w, h=13, top=22, bottom=None):
    """A spot near (x, y) for a label w px wide where no earlier label of this frame sits: tries below and above in
    line steps, then keeps the first spot if none is free. Appends the chosen box to placed."""
    bottom = bottom if bottom is not None else H3 - 40
    for dy in (0, 13, -13, 26, -26, 39, -39):
        yy = y + dy
        if yy < top or yy + h > bottom:
            continue
        box = (x, yy, x + w, yy + h)
        if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
            placed.append(box)
            return x, yy
    placed.append((x, y, x + w, y + h))
    return x, y


def fit(text, f, maxw):
    if f.getlength(text) <= maxw:
        return text
    while text and f.getlength(text + "...") > maxw:
        text = text[:-1]
    return text + "..."


def wrap(text, f, maxw):
    lines, cur = [], ""
    for word in text.split():
        nxt = (cur + " " + word).strip()
        if f.getlength(nxt) <= maxw:
            cur = nxt
        else:
            lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


def yaw_of_q(q):
    w_, x_, y_, z_ = (float(v) for v in q)
    return math.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.asarray([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                       aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def activity(status):
    if status == "idle":
        return "think"
    if status.startswith("learning") or "(imagining the crossing from here)" in status:
        return "imagine"
    return "move"


def parse_pages(ep):
    """Each object's place (map frame) on every page the robot wrote: {id: [(t, x, y), ...]}."""
    out = {}
    p = os.path.join(ep, "pages.jsonl")
    if not os.path.exists(p):
        return out
    for line in open(p, encoding="utf-8"):
        j = json.loads(line)
        txt = j.get("answer") or j.get("page") or ""   # the page the robot wrote (text is the command)
        t = float(j.get("t", 0.0))
        for m in re.finditer(r"^\s+#(\d+) [^:\n]+:[^\n]*?map ([+-]?\d+\.\d+), ([+-]?\d+\.\d+)", txt, re.M):
            out.setdefault(int(m.group(1)), []).append((t, float(m.group(2)), float(m.group(3))))
    return out


def main(ep, out, title=""):
    ev = [json.loads(l) for l in open(os.path.join(ep, "events.jsonl"))]
    start = [e for e in ev if e["kind"] == "start"][0]
    task, body = start["task"], int(start["body"])
    T = W.TASKS[task]
    room = T["room"]
    w = W.World(body, task)
    fr = np.load(os.path.join(ep, "frames.npy"))
    rows = [json.loads(l) for l in open(os.path.join(ep, "truth.jsonl"))]
    r_t = np.asarray([r["t"] for r in rows])
    objs = json.load(open(os.path.join(ep, "objects.json")))
    verdict = J.judge(ep)
    t_end = float(fr[-1, 0])
    who = "the developer" if os.path.basename(os.path.normpath(ep)).startswith(("dev_", "kt_")) else "Haiku"
    if os.path.exists(os.path.join(ep, "planner.txt")) or os.path.basename(os.path.normpath(ep)).startswith("kd"):
        who = "the fixed script"                     # a fixed plan: no LLM
    sx, sy, syaw = T["start"]
    a0 = math.radians(syaw)

    def m2r(x, y):
        return sx + math.cos(a0) * x - math.sin(a0) * y, sy + math.sin(a0) * x + math.cos(a0) * y

    def r2m(x, y):
        dx, dy = x - sx, y - sy
        return math.cos(a0) * dx + math.sin(a0) * dy, -math.sin(a0) * dx + math.cos(a0) * dy

    # ------------------------------------------------------------ the true path, activities, events
    path = np.zeros((len(fr), 3))
    for k in range(len(fr)):
        w.d.qpos[:] = fr[k, 1:]
        path[k] = w.true_pose()
    acts = [activity(r["status"]) for r in rows]
    goals = [(e["t"], e["text"]) for e in ev if e["kind"] == "goals"]
    born, dead, ground_born = {}, {}, {}
    for e in ev:
        if e["kind"] == "memory_new_ground":
            ground_born.setdefault(int(e["id"]), e["t"])
        elif e["kind"] == "memory_new_object":
            born.setdefault(int(e["id"]), e["t"])
        elif e["kind"] in ("memory_gone", "memory_merged"):
            dead.setdefault(int(e["id"]), e["t"])
    for tg, text in goals:
        for nm in re.findall(r"mark (\w+)", text):
            born.setdefault(nm, tg)
    for o in objs:
        o["key"] = int(o["name"].split()[0][1:]) if o["name"].startswith("#") else o["name"]
    page_xy = parse_pages(ep)
    gpath = os.path.join(ep, "ground.json")
    ground = json.load(open(gpath)) if os.path.exists(gpath) else []
    spath = os.path.join(ep, "skills.json")
    skills = json.load(open(spath)) if os.path.exists(spath) else {}
    made = [sp for sp in skills.values() if sp.get("parent")]
    banked = [sp["name"] for sp in skills.values() if sp.get("parent") is None and sp.get("body") is not None]
    fell_t = None
    if verdict.get("fell"):
        fell_t = t_end
        for e in ev:
            if e["kind"] == "over" and "fallen" in e.get("text", ""):
                fell_t = e["t"]

    # learning and checking spans, from the log
    learns = []
    for e in ev:
        if e["kind"] == "learn_start":
            learns.append({"t0": e["t"], "t1": None, "done": None})
        elif e["kind"] == "learn_done" and learns and learns[-1]["done"] is None:
            learns[-1].update(t1=e["t"], done=e)
    checks = []
    for i, e in enumerate(ev):
        if e["kind"] == "check_start":
            checks.append({"t0": e["t"], "start": e, "done": None, "decision": None, "t_dec": None})
        elif e["kind"] == "check_done" and checks and checks[-1]["done"] is None:
            checks[-1]["done"] = e
            for e2 in ev[i + 1:i + 6]:
                if e2["kind"] in ("crossing", "issue") and e2["t"] - e["t"] < 1.0:
                    checks[-1]["decision"], checks[-1]["t_dec"] = e2["text"], e2["t"]
                    break
    # the jumps: from the skill's start (the crossing event) to well after its burst, shown at 1/4 speed
    slow = []
    for i, e in enumerate(ev):
        if e["kind"] == "burst":
            after = re.search(r"([0-9.]+) s after the skill's start", e["text"])
            cr = [c for c in ev[:i] if c["kind"] == "crossing"]
            name = re.search(r"burst of (\w+)", e["text"]).group(1)
            t_b = (cr[-1]["t"] + float(after.group(1))) if (cr and after) else e["t"]
            tb_len = float(skills.get(name, {}).get("T_b", 1.0))
            slow.append((t_b - 0.8, min(t_end, t_b + tb_len + 1.4)))
    if fell_t is not None and not any(a <= fell_t <= b + 0.5 for a, b in slow):
        slow.append((max(0.0, fell_t - 2.0), t_end))

    def act_at(t):
        i = max(0, int(np.searchsorted(r_t, t, side="right")) - 1)
        return acts[i], rows[i]["status"], i

    # ------------------------------------------------------------ the frame plan (time, duration)
    plan = []
    t = 0.0
    while t < t_end - 1e-6:
        sl = next(((a, b) for a, b in slow if a <= t < b), None)
        if sl:
            dt, dur = SLOW_DT, SLOW_MS
        else:
            dt, dur = (STAND_DT, MS) if act_at(t)[0] in ("think", "imagine") else (MOVE_DT, MS)
            nxt_slow = min([a for a, b in slow if a > t] + [1e9])
            dt = min(dt, max(SLOW_DT, nxt_slow - t))
        plan.append((t, dur, dt))
        t += dt
    hold = 40
    plan += [(t_end, MS, 0.0)] * hold
    nmax = int(os.environ.get("GIF_MAX_FRAMES", "0"))
    t_from = float(os.environ.get("GIF_T0", "0"))         # tests: start here (the map is still built from 0)
    if t_from:
        plan = [p for p in plan if p[0] >= t_from]
    if nmax:
        plan = plan[:nmax]

    # ------------------------------------------------------------ the area drawn (the room), pixels <-> metres
    R = S.rooms()[room]
    polys = []
    for pc in R["pieces"]:
        kind = pc.get("kind", "phys")
        if kind not in ("phys", "hidden", "floor") or pc["pos"][2] - pc["size"][2] > 0.5:
            continue
        c, s_ = math.cos(math.radians(pc.get("yaw_deg", 0.0))), math.sin(math.radians(pc.get("yaw_deg", 0.0)))
        hx, hy = pc["size"][0], pc["size"][1]
        polys.append([(pc["pos"][0] + c * u - s_ * v, pc["pos"][1] + s_ * u + c * v)
                      for u, v in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))])
    xs = [p[0] for pts in polys for p in pts]
    ys = [p[1] for pts in polys for p in pts]
    x0, x1, y0, y1 = max(min(xs), -1.0) - 0.25, min(max(xs), 12.0) + 0.25, max(min(ys), -1.0) - 0.25, min(max(ys), 8.0) + 0.25
    sc = min((W3 - 16) / (x1 - x0), (H3 - 56) / (y1 - y0))
    ox, oy = (W3 - sc * (x1 - x0)) / 2, (H3 - sc * (y1 - y0)) / 2

    def px(x, y):                                     # room metres -> panel pixels
        return ox + sc * (x - x0), H3 - (oy + sc * (y - y0))

    uu, vv = np.meshgrid(np.arange(W3) + 0.5, np.arange(H3) + 0.5)
    xr = x0 + (uu - ox) / sc
    yr = y0 + (H3 - vv - oy) / sc
    xm = math.cos(a0) * (xr - sx) + math.sin(a0) * (yr - sy)
    ym = -math.sin(a0) * (xr - sx) + math.cos(a0) * (yr - sy)
    gi = np.floor((xm + F.HALF) / F.RES).astype(np.int64)
    gj = np.floor((ym + F.HALF) / F.RES).astype(np.int64)
    n_g = int(round(2 * F.HALF / F.RES))
    g_ok = (gi >= 0) & (gi < n_g) & (gj >= 0) & (gj < n_g)
    gi, gj = np.clip(gi, 0, n_g - 1), np.clip(gj, 0, n_g - 1)

    # ------------------------------------------------------------ the robot's mapping, replayed
    fz = F.Fusion(body, w.lidar_pose_in_trunk(), w.camera_pose_in_trunk(), w.z_st)
    wl = W.World(body, task)                          # a second world for the lidar (the first draws)
    state = {"ri": 0}

    def map_until(t):
        if os.environ.get("GIF_NOMAP"):                    # tests of the drawing only
            return
        while state["ri"] < len(rows) and rows[state["ri"]]["t"] <= t + 1e-9:
            r = rows[state["ri"]]
            state["ri"] += 1
            if r.get("est") is None:
                continue
            k = min(len(fr) - 1, int(np.searchsorted(fr[:, 0], r["t"] - 0.02)))
            wl.d.qpos[:] = fr[k, 1:]
            mujoco.mj_forward(wl.m, wl.d)
            pts_l, ok = wl.lidar()
            qt = wl.d.qpos[3:7].copy()
            d = float(r["est"][2]) - yaw_of_q(qt)          # the believed heading (map frame) for the true tilt
            fz.q = quat_mul([math.cos(d / 2), 0.0, 0.0, math.sin(d / 2)], qt)
            fz.p = np.asarray(r["est"][:2], float)
            fz.on_lidar(r["t"], pts_l, ok)

    # ------------------------------------------------------------ renderers and the timeline
    ren = mujoco.Renderer(w.m, H3, W3)
    ego = mujoco.Renderer(w.m, 120, 160)
    static = [g for g in range(w.m.ngeom)
              if w.m.geom_bodyid[g] == 0 and w.m.geom_type[g] != int(mujoco.mjtGeom.mjGEOM_PLANE)
              and not (mujoco.mj_id2name(w.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("floor_")]
    g_rgba = w.m.geom_rgba[static].copy()

    def see_through(on):
        w.m.geom_rgba[static, 3] = np.minimum(g_rgba[:, 3], 0.22) if on else g_rgba[:, 3]

    tl_x0, tl_x1, tl_y = 12, WIDTH - 12, 8

    def tx(t):
        return tl_x0 + (tl_x1 - tl_x0) * t / max(t_end, 1e-6)
    tl = Image.new("RGB", (WIDTH, BOT), BG)
    dt_ = ImageDraw.Draw(tl)
    k = 0
    while k < len(rows):
        j = k
        while j + 1 < len(rows) and acts[j + 1] == acts[k]:
            j += 1
        ta, tb = min(rows[k]["t"], t_end), min(rows[j + 1]["t"] if j + 1 < len(rows) else t_end, t_end)
        dt_.rectangle([tx(ta), tl_y, tx(max(ta, tb)), tl_y + 12],
                      fill={"think": THINK, "imagine": IMAG, "move": ACT}[acts[k]])
        k = j + 1
    for tg, _ in goals:
        dt_.line([tx(tg), tl_y - 4, tx(tg), tl_y + 15], fill=INK, width=1)
    for a, b in slow:
        dt_.polygon([(tx(a), tl_y + 15), (tx(a) - 4, tl_y + 21), (tx(a) + 4, tl_y + 21)], fill=(255, 255, 255))
    t_think = np.zeros(len(rows))
    t_imag = np.zeros(len(rows))
    dts = np.diff(np.append(r_t, t_end))
    t_think = np.cumsum(np.where(np.asarray(acts) == "think", dts, 0.0))
    t_imag = np.cumsum(np.where(np.asarray(acts) == "imagine", dts, 0.0))

    head = title or f"{task.replace('_', ' ')}, body {body}"
    why = verdict["why"]
    if not verdict["declared_done"]:
        why = "never declared done; " + why
    verdict_txt = ("PASS: " if verdict["ok"] else "FAIL: ") + why
    if verdict.get("fell"):
        verdict_txt = "FAIL: fell over; " + why

    # ------------------------------------------------------------ frames
    frames, durs = [], []
    for n, (t, dur, dt) in enumerate(plan):
        over = n >= len(plan) - hold and not nmax
        map_until(t)
        k = min(len(fr) - 1, int(np.searchsorted(fr[:, 0], t)))
        q = fr[k, 1:]
        w.d.qpos[:] = q
        mujoco.mj_forward(w.m, w.d)
        act, status, ri = act_at(t)
        fallen = fell_t is not None and t >= fell_t - 0.05
        # ---- the world (left)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [q[0], q[1], 0.2]
        cam.distance, cam.azimuth, cam.elevation = 3.4, 225.0, -48.0
        see_through(True)
        ren.update_scene(w.d, cam)
        im3 = Image.fromarray(ren.render())
        see_through(False)
        ego.update_scene(w.d, camera=w.cam)
        im3.paste(Image.fromarray(ego.render()), (W3 - 164, 22))
        d3 = ImageDraw.Draw(im3, "RGBA")
        d3.rectangle([W3 - 165, 21, W3 - 3, 143], outline=INK)
        d3.text((W3 - 162, 5), "the robot's own camera", fill=INK, font=F_S)
        d3.text((8, 5), "the world (true), seen from above", fill=DIM, font=F_S)
        speed = dt / (dur / 1000.0) if dt else 0.0
        if not over:
            lab = ("1/4 speed (slow motion)" if abs(speed - 0.25) < 1e-6 else
                   f"{speed:.0f}x faster (standing still)" if speed >= 10 else f"{speed:.0f}x faster")
            col = (255, 230, 120) if speed < 1 else INK
            d3.rectangle([4, 22, 14 + F_M.getlength(lab), 42], fill=(12, 12, 14, 210))
            d3.text((9, 23), lab, fill=col, font=F_M)
        # skills the robot has at this moment
        have = [sp for sp in made if sp.get("made_t", 1e9) <= t]
        sk = "skills: walk, run, bound, pronk, pace, walkgait (built in)"
        if banked:                                   # gifbank
            sk += "; banked before: " + ", ".join(banked)
        if have:
            sk += "; made here: " + ", ".join(f"{sp['name']} (from {sp['parent']} at {sp['made_t']:.0f} s)"
                                              for sp in have)
        for i, line in enumerate(wrap(sk, F_S, W3 - 180)[:3]):     # giflines
            d3.text((8, 46 + 14 * i), line, fill=(150, 200, 255), font=F_S)
        # ---- the imagination box (bottom of the left panel), from the log
        box = []
        lr = next((L for L in learns if L["t0"] <= t < (L["t1"] if L["t1"] is not None else t_end + 1)), None)
        lr_after = next((L for L in learns if L["t1"] is not None and L["t1"] <= t < L["t1"] + 6.0), None)
        ck = next((C for C in checks if C["t0"] <= t < (C["t_dec"] or C["t0"]) + 6.0), None)
        if ck is not None and lr is not None and ck["t0"] < lr["t0"]:
            ck = None
        if lr is not None:
            spn = lr["done"]["spec"] if lr["done"] else None
            m_ = re.match(r"learning (\w+) from (\w+)", status)
            nm, par = (m_.group(1), m_.group(2)) if m_ else ((spn or {}).get("name", "?"), (spn or {}).get("parent", "?"))
            box.append((f"IMAGINING (the robot stands still): making skill {nm} from {par}, {t - lr['t0']:.0f} s so far",
                        IMAG))
            if lr["done"]:
                dn = lr["done"]
                R_ = int(dn["rounds"])
                rr = min(R_, 1 + int((t - lr["t0"]) / max(1e-6, lr["t1"] - lr["t0"]) * R_))
                race0 = {k_: v[0] for k_, v in dn.get("race", {}).items() if v}
                box.append(("first it races the parent against the skills it has: " +
                            ", ".join(f"{k_} {100 * v:.0f}%" for k_, v in race0.items()), INK))
                box.append((f"then it changes the winner a little, round after round (round {rr} of {R_}; "
                            "it stops at 80% of imagined crossings, after 6 rounds if nothing comes near, or at 12)",
                            INK))
                bests = [float(it.get("best", 0.0)) for it in dn.get("trace", []) if it.get("iter", 0) >= 1][:rr]
                box.append(("bars", bests))
            else:
                box.append(("the run ended while it was still imagining this skill", INK))
        elif lr_after is not None:
            dn = lr_after["done"]
            stop = {"nothing near": "it gave up: nothing came near 80% in 6 rounds",
                    "rounds": "it used all 12 rounds", "target": "it reached the target",
                    "early": "it was good enough at once"}.get(dn.get("stopped"), dn.get("stopped") or "")
            box.append((f"made {dn['spec']['name']}: it crossed in {dn['ok']} of {dn['n']} fresh imagined tries ({stop})",
                        IMAG))
        if ck is not None:
            cs = ck["start"]
            ft = cs.get("feature", {})
            what = (f"a step {abs(float(ft['rise'])) * 100:.0f} cm {'up' if float(ft['rise']) >= 0 else 'down'}"
                    if ft.get("kind") == "step" else f"a trench {float(ft.get('width', 0)) * 100:.0f} cm wide")
            n_try = len(ck["done"]["why"]) if ck["done"] is not None else 12
            more = " (12, then 24 more: the first 12 were in between)" if n_try > 12 else ""
            box.append((f"IMAGINING before it jumps: {n_try} crossings of {what} with {cs['spec']['name']}{more}, "
                        "from where it believes it stands (it stands still meanwhile)", IMAG))
            box.append(("ndots", n_try))
            whys = ck["done"]["why"] if ck["done"] is not None and t >= ck["done"]["t"] else []
            box.append(("dots", whys))
            if ck["decision"] and t >= ck["t_dec"]:
                dec = re.sub(r"^imagined: [^:]+: imagination: ", "", ck["decision"])
                box.append((("JUMP: " if ck["decision"].startswith("crossing") else "NO JUMP: ") + dec, INK))
        if box and not over:
            lines = []
            n_dots = next((it[1] for it in box if it[0] == "ndots"), 12)
            box = [it for it in box if it[0] != "ndots"]
            for item in box:
                if item[0] in ("bars", "dots"):
                    lines.append(item)
                else:
                    for ln in wrap(item[0], F_S, W3 - 24)[:3]:
                        lines.append((ln, item[1]))
            hgt = sum(26 if it[0] in ("bars", "dots") else 14 for it in lines) + 10
            yb0 = H3 - hgt - 4
            d3.rectangle([4, yb0, W3 - 4, H3 - 4], fill=(12, 10, 18, 222), outline=IMAG)
            yy = yb0 + 5
            for it in lines:
                if it[0] == "bars":
                    xb = 12
                    d3.line([10, yy + 22 - 0.8 * 20, 10 + 12 * 14, yy + 22 - 0.8 * 20], fill=(255, 255, 255, 120))
                    for b in it[1]:
                        hh = max(1, int(20 * b))
                        d3.rectangle([xb, yy + 22 - hh, xb + 9, yy + 22], fill=IMAG)
                        xb += 14
                    d3.text((10 + 12 * 14 + 8, yy + 6), "best imagined crossing rate each round (line: 80%)",
                            fill=DIM, font=F_S)
                    yy += 26
                elif it[0] == "dots":
                    xb = 12
                    nd = max(12, n_dots)
                    big = nd <= 12
                    per_row = 12 if big else 18
                    for i_ in range(nd):
                        wv = it[1][i_] if i_ < len(it[1]) else None
                        c_ = {"crossed": CROSS_C, "fell": FELL_C}.get(wv, SHORT_C if wv else (60, 60, 66))
                        if big:
                            d3.ellipse([xb, yy + 4, xb + 14, yy + 18], fill=c_ if wv else None, outline=c_, width=2)
                            xb += 19
                        else:
                            r_, c2 = divmod(i_, per_row)
                            x0_, y0_ = 12 + 12 * c2, yy + 1 + 12 * r_
                            d3.ellipse([x0_, y0_, x0_ + 9, y0_ + 9], fill=c_ if wv else None, outline=c_, width=1)
                            xb = 12 + 12 * per_row
                    if it[1]:
                        nc = sum(v == "crossed" for v in it[1])
                        nf = sum(v == "fell" for v in it[1])
                        d3.text((xb + 6, yy + 4), f"{nc} crossed, {nf} fell, {len(it[1]) - nc - nf} short "
                                "(green, red, grey)", fill=INK, font=F_S)
                    else:
                        d3.text((xb + 6, yy + 4), "imagining...", fill=DIM, font=F_S)
                    yy += 26
                else:
                    d3.text((10, yy), it[0], fill=it[1], font=F_S)
                    yy += 14
        if over:
            d3.rectangle([8, 22, 124, 66], fill=(12, 12, 14))
            d3.text((18, 24), "PASS" if verdict["ok"] else "FAIL", fill=PASS_C if verdict["ok"] else FAIL_C, font=F_BIG)
        # ---- the robot's memory (right)
        Lg = fz.grid.L[gi, gj]
        img = np.empty((H3, W3, 3), np.uint8)
        img[:] = UNKNOWN
        img[(Lg < -0.7) & g_ok] = FREE
        img[(Lg > 0.7) & g_ok] = OCC
        mp = Image.fromarray(img)
        dm = ImageDraw.Draw(mp, "RGBA")
        placed = []                                   # label boxes drawn on the map this frame
        for gd in ground:                             # what it measured, from when it measured it
            if ground_born.get(int(gd["id"]), 1e9) > t:
                continue
            gx, gy = m2r(*gd["xy"])
            gyaw = gd["yaw"] + a0
            c_, s_ = math.cos(gyaw), math.sin(gyaw)
            hl, hw = gd["size"][0] / 2, gd["size"][1] / 2
            corners = [px(gx + c_ * u - s_ * v, gy + s_ * u + c_ * v)
                       for u, v in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw))]
            dm.polygon(corners, outline=(120, 200, 255, 255), fill=(120, 200, 255, 40), width=2)
            cc = px(gx + c_ * hl, gy + s_ * hl)
            if gd.get("label") == "step":
                rise = gd["z"][1] - gd["z"][0]
                glab = f"#{gd['id']} step, measured {abs(rise) * 100:.0f} cm"
            else:
                glab = f"#{gd['id']} trench, measured {gd['size'][1] * 100:.0f} cm wide"
            tw = F_S.getlength(glab)
            lx = cc[0] + 4 if cc[0] + 4 + tw <= W3 - 4 else cc[0] - 4 - tw
            lx, ly = place_label(placed, lx, max(22, cc[1] - 16), tw)
            dm.text((lx, ly), glab, fill=(140, 210, 255), font=F_S)
        target = re.search(r"#(\d+)", status) if act == "move" else None
        target = int(target.group(1)) if target else None
        est = rows[ri].get("est")
        for o in objs:
            key = o["key"]
            if not (born.get(key, 1e9) <= t < dead.get(key, 1e9)):
                continue
            xy_m = o["xy"]
            seen = [p for p in page_xy.get(key, []) if p[0] <= t]
            if seen:
                xy_m = (seen[-1][1], seen[-1][2])
            cx, cy = m2r(*xy_m)
            if o.get("virtual"):
                c = px(cx, cy)
                dm.line([c[0] - 4, c[1] - 4, c[0] + 4, c[1] + 4], fill=INK, width=2)
                dm.line([c[0] - 4, c[1] + 4, c[0] + 4, c[1] - 4], fill=INK, width=2)
                wl_ = f"waypoint {o['name']}"
                lx, ly = place_label(placed, c[0] + 5, c[1] - 14, F_S.getlength(wl_))
                dm.text((lx, ly), wl_, fill=INK, font=F_S)
                continue
            yaw = o["yaw"] + a0
            c_, s_ = math.cos(yaw), math.sin(yaw)
            hx_, hy_ = max(0.05, o["size"][0] / 2), max(0.05, o["size"][1] / 2)
            corners = [px(cx + c_ * u - s_ * v, cy + s_ * u + c_ * v)
                       for u, v in ((-hx_, -hy_), (hx_, -hy_), (hx_, hy_), (-hx_, hy_))]
            col = COL.get(str(o.get("colour")), (200, 200, 200))
            on = key == target
            dm.polygon(corners, outline=(255, 255, 255) if on else (*col, 255), fill=(*col, 70), width=3 if on else 2)
            lab = f"#{key} {o.get('colour') or ''} {o['label']}".replace("  ", " ")
            cc = px(cx, cy)
            tw = F_S.getlength(lab)
            lx = cc[0] + 9 if cc[0] + 9 + tw <= W3 - 4 else cc[0] - 9 - tw
            lx, ly = place_label(placed, lx, cc[1] + 3, tw)
            dm.text((lx, ly), lab, fill=(255, 255, 255) if on else col, font=F_S)
            if on and est is not None:
                bx_, by_ = m2r(est[0], est[1])
                dm.line([px(bx_, by_), cc], fill=(255, 255, 255, 140), width=1)
        x, y, yaw = path[k]

        def tri(xc, yc, hd, L_=0.26, B_=0.17):
            return [px(xc + L_ * math.cos(hd), yc + L_ * math.sin(hd)),
                    px(xc - L_ * math.cos(hd) + B_ * math.cos(hd + math.pi / 2),
                       yc - L_ * math.sin(hd) + B_ * math.sin(hd + math.pi / 2)),
                    px(xc - L_ * math.cos(hd) - B_ * math.cos(hd + math.pi / 2),
                       yc - L_ * math.sin(hd) - B_ * math.sin(hd + math.pi / 2))]
        err_txt = ""
        if est is not None:                           # believed pose filled, the true one outlined on top
            bx_, by_ = m2r(est[0], est[1])
            dm.polygon(tri(bx_, by_, est[2] + a0), fill=(*BELIEF, 235))
            tr = rows[ri].get("true")
            if tr is not None:
                err_txt = f"it thinks it is {100 * math.hypot(bx_ - tr[0], by_ - tr[1]):.0f} cm from where it is"
        dm.polygon(tri(x, y, yaw, 0.33, 0.22), outline=(255, 255, 255), width=2)
        dm.rectangle([0, 0, W3, 19], fill=(12, 12, 14, 200))
        dm.text((8, 3), fit("the robot's memory, its own map" + (": " + err_txt if err_txt else ""),
                            F_S, W3 - 12), fill=INK, font=F_S)
        dm.rectangle([0, H3 - 34, W3, H3], fill=(12, 12, 14, 200))
        dm.text((8, H3 - 32), fit("grey: floor its lidar saw; white: walls; black: not seen yet; blue: what it measured",
                                  F_S, W3 - 12), fill=DIM, font=F_S)
        dm.text((8, H3 - 17), fit("outlines: objects it remembers; cyan: where it thinks it is; white outline: where "
                                  "it is", F_S, W3 - 12), fill=DIM, font=F_S)
        # ---- compose
        img_f = Image.new("RGB", (WIDTH, TOP + H3 + BOT), BG)
        img_f.paste(im3, (0, TOP))
        img_f.paste(mp, (W3, TOP))
        img_f.paste(tl, (0, TOP + H3))
        dd = ImageDraw.Draw(img_f)
        dd.text((10, 4), fit(f"{head}:  \"{T['words']}\"", F_B, WIDTH - 20), fill=INK, font=F_B)
        gk = [g for g in goals if g[0] <= t]
        if over:
            for i, line in enumerate(wrap(verdict_txt, F_M, WIDTH - 20)[:3]):
                dd.text((10, 26 + 20 * i), line, fill=PASS_C if verdict["ok"] else FAIL_C, font=F_M)
        else:
            if gk:
                dd.text((10, 27), fit(f"{who}'s sub-goals (reply {len(gk)}, at {gk[-1][0]:.0f} s): {gk[-1][1]}", F_M,
                                      WIDTH - 20), fill=(190, 205, 235), font=F_M)
            else:
                dd.text((10, 27), f"{who}'s sub-goals: none yet", fill=DIM, font=F_M)
            if fallen:
                line, col = "FELL OVER: the run is over", FAIL_C
            elif act == "think":
                i0 = ri
                while i0 > 0 and acts[i0 - 1] == "think":
                    i0 -= 1
                line, col = (f"standing still, waiting for {who}'s next sub-goals ({who} has been thinking "
                             f"{t - rows[i0]['t']:.0f} s)"), THINK
            elif status.startswith("learning"):
                m_ = re.match(r"learning (\w+) from (\w+) in imagination \((\d+) s so far\)", status)
                line = (f"standing still, IMAGINING: making a new skill {m_.group(1)} from {m_.group(2)} "
                        f"({m_.group(3)} s so far)") if m_ else f"standing still, IMAGINING: {status}"
                col = IMAG
            elif act == "imagine":
                line, col = ("standing still, IMAGINING the crossing from here, to decide whether to jump: "
                             + re.sub(r"^doing: | \(imagining the crossing from here\)$", "", status)), IMAG
            elif status.startswith("crossing"):
                line, col = f"JUMPING: {status}", (255, 230, 120)
            else:
                line, col = f"moving: {re.sub(r'^doing: ', '', status)}", ACT
            dd.text((10, 49), fit(line, F_M, WIDTH - 20), fill=col, font=F_M)
            dd.text((10, 70), fit("the left view is the truth; the right one is only what the robot holds in "
                                  "memory", F_S, WIDTH - 20), fill=DIM, font=F_S)
        yb = TOP + H3
        dd.line([tx(t), yb + tl_y - 6, tx(t), yb + tl_y + 17], fill=(255, 255, 255), width=3)
        th = float(t_think[ri]) if len(rows) else 0.0
        im_ = float(t_imag[ri]) if len(rows) else 0.0
        dd.text((12, yb + 28), fit(f"live clock {t:5.1f} s of {t_end:.0f} s   red: waits for {who} ({th:.0f} s so far)   "
                                   f"purple: imagines ({im_:.0f} s)   blue: moves   ticks: {who}'s replies   "
                                   "triangles: jumps (slow motion)", F_S, WIDTH - 24), fill=DIM, font=F_S)
        frames.append(img_f.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
        durs.append(dur)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durs, loop=0)
    print(f"wrote {out}: {len(frames)} frames, {t_end:.0f} s of robot time, {sum(durs) / 1000:.0f} s long, "
          f"{os.path.getsize(out) / 1e6:.1f} MB, verdict {'PASS' if verdict['ok'] else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
