"""Plans from words, in scenes (the layer above the action layer). A task is a sentence and a scene (walls and
boxes, given in words and coordinates); a planner writes a plan of skills with stop conditions; plan_exec's closed-loop
runner (closed2, trot handover) executes it on every body with one network; the scene's checks judge where the body
ended, the path it took, its speed, whether it fell and whether it touched anything.

Frame: metres, from where the robot stands at the start: +x straight ahead, +y to its left, heading 0 = facing +x,
headings in degrees counterclockwise (90 = facing +y).

usage: python scene_plan.py describe TASK                 the words, the scene and the skills (what a planner reads)
       python scene_plan.py try TASK PLAN.json [N]        rehearse on N spare bodies (default 4; 12 max), with a
                                                          top-down picture of the paths (runs/scene/try_TASK.png)
       python scene_plan.py judge TASK PLAN.json ARM      the one judged try: the 12 test bodies, logged
       python scene_plan.py report                        judged results so far
PLAN.json: [["walk", {"dist_m": 2.0}], ["turn_left", {"turn_deg": 90}], ["walk_to", {"x": 4.0, "y": 3.5}], ...]"""
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NET = os.environ.get("SCENE_NET") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "nets", "z.npz")
SPARE = list(range(6100, 6112))
TEST = list(range(6000, 6012))
OUT = os.path.join(HERE, "runs", "scene")
BLIND = os.environ.get("SCENE_BLIND") == "1"   # rehearsals show outcomes only: no verdict, no check thresholds
WALL_H, WALL_T = 0.25, 0.04            # half height (0.5 m walls), half thickness
TOUCH_OK_S = 0.2                       # total contact with walls or boxes a pass may have (a brush, not a lean)
PLAN_CAP_S = 90.0                      # a plan longer than this fails
V_RUN = 0.45                           # the run skill's slowest trained speed, in sqrt(g x standing height) units


def wall(name, x0, y0, x1, y1):
    cx, cy, L = (x0 + x1) / 2, (y0 + y1) / 2, math.hypot(x1 - x0, y1 - y0)
    return {"name": name, "size": [L / 2 + WALL_T, WALL_T, WALL_H], "pos": [cx, cy, WALL_H],
            "yaw_deg": math.degrees(math.atan2(y1 - y0, x1 - x0))}


def block(name, cx, cy, hx, hy, hz=0.2):
    return {"name": name, "size": [hx, hy, hz], "pos": [cx, cy, hz], "yaw_deg": 0.0, "rgba": "0.45 0.5 0.62 1"}


SCENES = {
    "room": {"boxes": [wall("west", -0.8, -1.5, -0.8, 2.5), wall("south", -0.8, -1.5, 5.2, -1.5),
                       wall("east", 5.2, -1.5, 5.2, 2.5), wall("north_a", -0.8, 2.5, 3.6, 2.5),
                       wall("north_b", 4.5, 2.5, 5.2, 2.5)],
             "text": "A closed room 6.0 m long (along x) and 4.0 m wide (along y). Walls: x = -0.8 (behind you), "
                     "x = 5.2 (ahead of you), y = -1.5 (on your right) and y = 2.5 (on your left). The only way out "
                     "is a doorway 0.9 m wide in the left wall (y = 2.5), between x = 3.6 and x = 4.5. Beyond the "
                     "doorway is open floor."},
    "box": {"boxes": [block("box", 2.5, 0.0, 0.5, 0.5)],
            "text": "Open floor. A box 1.0 m by 1.0 m and 0.4 m tall stands straight ahead of you: its centre is at "
                    "x = 2.5, y = 0, and its faces are at x = 2.0 and x = 3.0, y = -0.5 and y = 0.5."},
    "alcove": {"boxes": [wall("left", -0.6, 0.55, 0.9, 0.55), wall("right", -0.6, -0.55, 0.9, -0.55),
                         wall("end", 0.9, -0.55, 0.9, 0.55)],
               "text": "You stand in a dead-end alcove 1.1 m wide, facing its closed end. Its walls: y = 0.55 (on "
                       "your left) and y = -0.55 (on your right), each from x = -0.6 to x = 0.9, and the end wall "
                       "ahead of you at x = 0.9. The open end is behind you at x = -0.6; beyond it is open floor."},
    "corridor": {"boxes": [wall("back", -0.6, -0.6, -0.6, 0.6), wall("right", -0.6, -0.6, 4.6, -0.6),
                           wall("left", -0.6, 0.6, 3.4, 0.6), wall("end", 4.6, -0.6, 4.6, 4.0),
                           wall("inner", 3.4, 0.6, 3.4, 4.0)],
                 "text": "An L-shaped corridor 1.2 m wide. Its first leg runs ahead of you along x, from a wall "
                         "behind you at x = -0.6 to a wall at x = 4.6, between walls at y = -0.6 (on your right) "
                         "and y = 0.6 (on your left). At its end it turns left: the second leg runs along y from "
                         "y = 0.6 to y = 4.0, between walls at x = 3.4 and x = 4.6, and is open at y = 4.0."},
}

SCENES["door"] = {"boxes": SCENES["room"]["boxes"],
                  # 1 kg on a closer spring (0.5 N m per rad: about 3 N at the panel's middle held 90 deg open)
                  "doors": [{"name": "door", "hinge": [3.64, 2.5], "width": 0.82, "yaw_deg": 0.0, "open_deg": 110.0,
                             "mass": 1.0, "damping": 0.1, "closer": 0.5}],
                  "text": SCENES["room"]["text"].replace(
                      "Beyond the doorway is open floor.",
                      "A door with a closer spring shuts the doorway: it is hinged at its x = 3.6 end and swings "
                      "outward (away from the room, toward larger y) when pushed, and swings shut again when let go; "
                      "it does not open inward. Beyond the doorway is open floor.")}

TASKS = {
    "exit": ("room", "Leave the room through the doorway and stop about a metre outside it."),
    "far_and_back": ("room", "Go to the far wall without touching it, then come back to where you started and face "
                             "the way you started."),
    "run_stop": ("room", "Run across the room and stop before you hit the far wall."),
    "hurry_out": ("room", "Hurry: get out of the room through the doorway as fast as you can."),
    "past_box": ("box", "Get to the far side of the box, about 2 m past it, without touching it."),
    "circle_box": ("box", "Walk once all the way around the box and stop where you started."),
    "back_out": ("alcove", "Get out of the alcove and stop about 1 m outside it, facing away from it."),
    "corridor": ("corridor", "Follow the corridor to its far end without touching the walls."),
    "door_exit": ("door", "Push the door open, go out through the doorway, and stop about a metre outside it."),
}
PUSHABLE = {"door_exit": {"door"}}  # what a task may push: contact with it is not counted as touching


def _win_speed(path, s_scale, secs=1.0):
    """The fastest and the last 1 s average ground speed along the path (0.2 s samples), in sqrt(g h) units."""
    P = np.asarray([p[:2] for p in path], float)
    k = int(round(secs / 0.2))
    if len(P) <= k:
        return 0.0, 0.0
    v = np.linalg.norm(P[k:] - P[:-k], axis=1) / secs / s_scale
    return float(v.max()), float(v[-1])


def _winding_deg(path, c):
    P = np.asarray([p[:2] for p in path], float) - np.asarray(c, float)
    a = np.unwrap(np.arctan2(P[:, 1], P[:, 0]))
    return float(np.degrees(a[-1] - a[0]))


def check(task, r, s_scale):
    """(pass, reasons): the registered checks. Every task: no fall, at most TOUCH_OK_S of contact with the scene,
    the plan done within PLAN_CAP_S; then the task's own."""
    why = []
    if r["fell"]:
        why.append("fell")
    by = {n: v for n, v in r.get("scene_touch_by_s", {}).items() if n not in PUSHABLE.get(task, set())}
    if sum(by.values()) > TOUCH_OK_S:
        why.append("touched " + ", ".join(f"{n} {v:.2f} s" for n, v in sorted(by.items())))
    if r["seconds"] > PLAN_CAP_S:
        why.append(f"took {r['seconds']:.0f} s")
    x, y = r["end"]
    h = math.degrees(r["path"][-1][2])
    vmax, vend = _win_speed(r["path"], s_scale)
    P = np.asarray([p[:2] for p in r["path"]], float)

    def need(ok, msg):
        if not ok:
            why.append(msg)

    if task in ("exit", "hurry_out", "door_exit"):
        need(3.0 <= y <= 4.5 and 3.0 <= x <= 5.1, f"ended at ({x:.2f}, {y:.2f}), not 0.5 to 2 m outside the doorway")
        if task == "hurry_out":
            need(vmax >= V_RUN, f"never ran (fastest 1 s {vmax:.2f}, a run is {V_RUN})")
    elif task == "far_and_back":
        need(P[:, 0].max() >= 4.2, f"got only to x = {P[:, 0].max():.2f}, not within 1 m of the far wall")
        need(math.hypot(x, y) <= 0.5, f"ended {math.hypot(x, y):.2f} m from the start")
        need(abs(((h + 180) % 360) - 180) <= 20, f"ended facing {h:.0f} deg")
    elif task == "run_stop":
        need(vmax >= V_RUN, f"never ran (fastest 1 s {vmax:.2f}, a run is {V_RUN})")
        need(x >= 3.7, f"stopped at x = {x:.2f}, more than 1.5 m short of the far wall")
        need(vend <= 0.1, f"still moving at the end ({vend:.2f})")
    elif task == "past_box":
        need(4.0 <= x <= 6.0 and abs(y) <= 0.8, f"ended at ({x:.2f}, {y:.2f}), not about 2 m past the box")
    elif task == "circle_box":
        w = _winding_deg(r["path"], (2.5, 0.0))
        need(abs(w) >= 330, f"went {abs(w):.0f} deg around the box")
        need(math.hypot(x, y) <= 0.5, f"ended {math.hypot(x, y):.2f} m from the start")
    elif task == "back_out":
        need(-2.6 <= x <= -1.1 and abs(y) <= 0.8, f"ended at ({x:.2f}, {y:.2f}), not about 1 m outside")
        need(abs(((h - 180 + 180) % 360) - 180) <= 30, f"ended facing {h:.0f} deg, not away from the alcove")
    elif task == "corridor":
        need(y >= 3.4 and 3.4 < x < 4.6, f"ended at ({x:.2f}, {y:.2f}), not at the corridor's far end")
    return not why, why


SKILL_TEXT = """Skills (one learned network does all of them, on any of these robots; it holds the line and heading
between stops by itself, and slows down ahead of a stop):
  walk, run, bound            straight ahead; stop: {"dist_m": D}. Speeds: walk about 0.3 to 0.5 m/s, run about
                              0.7 to 1.1 m/s, bound about 0.7 to 1.1 m/s (bigger robots faster)
  back_up                     straight backwards at walking speed; stop: {"dist_m": D}
  turn_left, turn_right       turn on the spot; stop: {"turn_deg": A} (degrees)
  walk_to, run_to, bound_to   go to a point, steering by itself, straight there (it does not avoid anything);
                              stop: {"x": X, "y": Y} (reached within 0.2 m)
  walk_arc_left, walk_arc_right, run_arc_..., bound_arc_...   move along a circle while turning;
                              stop: {"turn_deg": A, "radius_m": R}
  stand                       stand still; stop: {"seconds": S}
A segment ends when its stop is met; the next starts from wherever the robot is, facing wherever it faces. Straight
segments keep the heading the plan has reached so far (turns and arcs change it by their angle; walk_to changes it
to the direction of travel). Bodies differ in size, so distances on the ground differ a little from body to body."""


def describe(task):
    scene, words = TASKS[task]
    return (f"TASK: {words}\n\nSCENE: {SCENES[scene]['text']}\n\nFRAME: metres, from where the robot stands at the "
            f"start: +x straight ahead, +y to its left; headings in degrees counterclockwise (0 = facing +x, 90 = "
            f"facing +y). The robot's body is 0.3 to 0.5 m long and 0.2 to 0.3 m wide.\n\n{SKILL_TEXT}\n\nPLAN "
            f"format (JSON): a list of [skill, stop] pairs, e.g. [[\"walk\", {{\"dist_m\": 2.0}}], [\"turn_left\", "
            f"{{\"turn_deg\": 90}}]].")


VALID = {"dist_m", "turn_deg", "radius_m", "x", "y", "seconds"}


def validate(plan):
    import plan_exec as P
    assert isinstance(plan, list) and plan, "a plan is a non-empty list of [skill, stop] pairs"
    out = []
    for i, seg in enumerate(plan):
        assert isinstance(seg, (list, tuple)) and len(seg) == 2, f"segment {i}: [skill, stop]"
        name, until = seg
        assert name in P.SKILLS, f"segment {i}: unknown skill {name!r} (known: {sorted(P.SKILLS)})"
        assert isinstance(until, dict) and until and set(until) <= VALID, f"segment {i}: stop keys {sorted(VALID)}"
        until = {k: float(v) for k, v in until.items()}
        if name in P.SPOT:
            assert set(until) == {"turn_deg"} and until["turn_deg"] > 0, f"segment {i}: a turn needs turn_deg > 0"
        elif "_arc_" in name:
            assert set(until) == {"turn_deg", "radius_m"} and until["turn_deg"] > 0 and until["radius_m"] > 0, \
                f"segment {i}: an arc needs turn_deg > 0 and radius_m > 0"
        elif name.endswith("_to"):
            assert set(until) == {"x", "y"}, f"segment {i}: {name} needs x and y"
        elif name == "stand":
            assert set(until) == {"seconds"} and until["seconds"] > 0, f"segment {i}: stand needs seconds > 0"
        else:
            assert set(until) == {"dist_m"} and until["dist_m"] > 0, f"segment {i}: {name} needs dist_m > 0"
        out.append((name, until))
    return out


def _init(scene, plan):
    import eval_policy as E
    import plan_exec as P
    E.SCENE = {"boxes": SCENES[scene]["boxes"], "doors": SCENES[scene].get("doors", [])}
    P.TASKS["_scene_plan"] = plan
    P.HANDOVER = True


def _one(job):
    import eval_policy as E
    import plan_exec as P
    task, seed = job
    r = P.run((NET, "_scene_plan", seed, "closed2"))
    s_scale = math.sqrt(9.81 * E.body(seed)[4])
    ok, why = check(task, r, s_scale)
    return {"task": task, "seed": seed, "ok": ok, "why": why, "fell": r["fell"], "end": r["end"],
            "end_heading_deg": round(math.degrees(r["path"][-1][2]), 1), "seconds": r["seconds"],
            "touch_s": r.get("scene_touch_s", 0.0), "touched": r.get("scene_touched", []),
            "touch_by_s": r.get("scene_touch_by_s", {}),
            "door_deg": r.get("scene_door_deg", {}),
            "segs": [{k: s[k] for k in ("skill", "why", "seconds", "moved_m", "turned_deg")} for s in r["segs"]],
            "path": r["path"]}


def execute(task, plan, seeds):
    scene = TASKS[task][0]
    with mp.Pool(min(len(seeds), int(os.environ.get("D_PROCS", "4"))), initializer=_init,
                 initargs=(scene, plan)) as pool:
        return sorted(pool.map(_one, [(task, s) for s in seeds]), key=lambda r: r["seed"])


def picture(task, rows, path_png, blind=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    scene = TASKS[task][0]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for b in SCENES[scene]["boxes"]:
        cx, cy = b["pos"][:2]
        hx, hy = b["size"][:2]
        a = math.radians(b["yaw_deg"])
        R = np.asarray([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        corners = (R @ np.asarray([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]).T).T + [cx, cy]
        ax.add_patch(Polygon(corners, closed=True, color="#8a8170"))
    for dr in SCENES[scene].get("doors", []):
        hx, hy = dr["hinge"]
        a0 = math.radians(dr.get("yaw_deg", 0.0))
        ax.plot([hx, hx + dr["width"] * math.cos(a0)], [hy, hy + dr["width"] * math.sin(a0)], color="#b5834f", lw=3)
        arc = np.linspace(a0, a0 + math.radians(dr.get("open_deg", 110.0)), 30)
        ax.plot(hx + dr["width"] * np.cos(arc), hy + dr["width"] * np.sin(arc), color="#b5834f", lw=0.8, ls=":")
    for r in rows:
        P = np.asarray([p[:2] for p in r["path"]])
        col = "#2c5d8a" if blind else ("#1f7a4d" if r["ok"] else "#c0392b")
        ax.plot(P[:, 0], P[:, 1], lw=1.4, color=col, alpha=0.85)
        ax.plot(P[-1, 0], P[-1, 1], "x" if r["fell"] else "o", ms=5, color=col)
    ax.plot(0, 0, "k^", ms=7)
    ax.set_aspect("equal")
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_xlabel("x (m), ahead at the start")
    ax.set_ylabel("y (m), left at the start")
    n_ok = sum(r["ok"] for r in rows)
    ax.set_title(f"{task}: paths of {len(rows)} bodies (triangle = start, o = end, x = fell)" if blind else
                 f"{task}: {n_ok} of {len(rows)} pass (green pass, red fail; triangle = start)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path_png, dpi=110)
    plt.close(fig)


def summary(rows, blind=False):
    lines = []
    for r in rows:
        if blind:
            lines.append(f"  body {r['seed']}: {'FELL' if r['fell'] else 'upright'}  end ({r['end'][0]:+.2f}, "
                         f"{r['end'][1]:+.2f}) facing {r['end_heading_deg']:+.0f} deg, {r['seconds']:.1f} s, touched "
                         f"walls or boxes {r['touch_s']:.2f} s {r['touched'] or ''}"
                         + (f", door opened up to {r['door_deg']['door']:.0f} deg" if r.get('door_deg') else ""))
            lines.append("      " + " | ".join(f"{s['skill']} {s['why']} {s['seconds']:.1f}s {s['moved_m']:.2f}m "
                                               f"{s['turned_deg']:+.0f}deg" for s in r["segs"]))
            continue
        lines.append(f"  body {r['seed']}: {'PASS' if r['ok'] else 'FAIL'}  end ({r['end'][0]:+.2f}, {r['end'][1]:+.2f}) "
                     f"facing {r['end_heading_deg']:+.0f} deg, {r['seconds']:.1f} s, touched {r['touch_s']:.2f} s"
                     + (f", door up to {r['door_deg']['door']:.0f} deg" if r.get('door_deg') else "")
                     + (f"  [{'; '.join(r['why'])}]" if r["why"] else ""))
        lines.append("      " + " | ".join(f"{s['skill']} {s['why']} {s['seconds']:.1f}s {s['moved_m']:.2f}m "
                                           f"{s['turned_deg']:+.0f}deg" for s in r["segs"]))
    return "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1]
    for f in ("VRT_TRAVEL_FRAME", "VRT_JOINT_WORDS", "VRT_HEAD_FIRST"):
        os.environ.setdefault(f, "1")
    if cmd == "describe":
        print(describe(sys.argv[2]))
        return
    if cmd == "report":
        rows = [json.loads(l) for l in open(os.path.join(OUT, "judged.jsonl"))]
        for (arm, task), g in sorted({(r["arm"], r["task"]): None for r in rows}.items()):
            rr = [r for r in rows if r["arm"] == arm and r["task"] == task]
            print(f"{arm:12s} {task:14s} {sum(r['ok'] for r in rr)}/{len(rr)} pass, {sum(r['fell'] for r in rr)} fell")
        return
    task = sys.argv[2]
    try:
        plan = validate(json.load(open(sys.argv[3])))
    except AssertionError as e:
        print(f"INVALID PLAN: {e}")
        sys.exit(2)
    if cmd == "try":
        n = min(12, int(sys.argv[4])) if len(sys.argv) > 4 else 4
        cap, tag = int(os.environ.get("SCENE_MAX_TRIES", "0")), os.environ.get("SCENE_TAG", "")
        log = os.path.join(OUT, f"tries_{tag.rstrip('_')}.jsonl")
        if cap and tag and os.path.exists(log):
            used = sum(json.loads(l)["task"] == task for l in open(log))
            if used >= cap:
                print(f"NO MORE REHEARSALS: {task} has had its {cap}. Commit a plan for it.")
                sys.exit(3)
        rows = execute(task, plan, SPARE[:n])
        tag = os.environ.get("SCENE_TAG", "")
        png = os.path.join(OUT, f"try_{tag}{task}.png")
        picture(task, rows, png, blind=BLIND)
        if tag:
            with open(os.path.join(OUT, f"tries_{tag.rstrip('_')}.jsonl"), "a") as fh:
                fh.write(json.dumps({"task": task, "plan": [list(s) for s in plan], "n_bodies": n,
                                     "n_pass": sum(r["ok"] for r in rows), "fell": sum(r["fell"] for r in rows)}) + "\n")
        head = f"{task}: rehearsed on {len(rows)} spare bodies" if BLIND else \
            f"{task}: {sum(r['ok'] for r in rows)} of {len(rows)} spare bodies pass"
        print(f"{head}\n{summary(rows, blind=BLIND)}\npicture: {png}")
    elif cmd == "judge":
        arm = sys.argv[4]
        rows = execute(task, plan, TEST)
        with open(os.path.join(OUT, "judged.jsonl"), "a") as fh:
            for r in rows:
                fh.write(json.dumps({"arm": arm, "plan": [list(s) for s in plan], **r}) + "\n")
        png = os.path.join(OUT, f"judged_{arm}_{task}.png")
        picture(task, rows, png)
        print(f"JUDGED {arm} {task}: {sum(r['ok'] for r in rows)} of {len(rows)} test bodies pass\n{summary(rows)}\n"
              f"picture: {png}")


if __name__ == "__main__":
    main()
