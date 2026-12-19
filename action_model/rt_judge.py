"""Judge a live-runtime episode with the same rules as the Claude-with-pictures baseline (ego.judge): declared done,
ends in the right place (door_left: in the hallway left of the door; find_box: within 0.75 m of the orange box's
centre; the yard: its crates), no wall or shelf touched for more than 0.3 s, never fell, within the task's time. The time here is the live
clock: the robot's time includes every second the LLM spent thinking.
usage: python rt_judge.py EPDIR [EPDIR ...]"""
import json
import math
import os
import sys

import rt_world as W

CRATES = {"warehouse": {"orange_box": (5.0, 5.0), "blue_box": (4.0, 3.0), "grey_box": (8.8, 6.8)},
          "yard": {"blue_box": (2.0, 4.8), "green_box": (5.2, 1.3), "orange_box": (8.6, 3.0)},
          "ledge": {"blue_box": (2.0, 4.8), "green_box": (6.2, 1.3), "orange_box": (8.6, 3.0)},
          "terrace": {"blue_box": (2.0, 4.8), "green_box": (6.0, 4.6), "blue_box_up": (8.6, 4.5)}}
NEAR = 0.75
# the ladder: places to visit in order (the last is where the robot must end), and the objects it may touch
ROUTES = {"find_box": ["orange_box"], "find_blue": ["blue_box"], "two_boxes": ["blue_box", "orange_box"],
          "box_and_back": ["orange_box", "start"], "three_stops": ["grey_box", "orange_box", "start"],
          "yard_green": ["green_box"], "yard_green_back": ["green_box", "start"], "yard_orange": ["orange_box"],
          "yard_recall": ["orange_box", "blue_box"], "ledge_box": ["orange_box"],
          "ledge_back": ["green_box", "start"], "ledge_recall": ["orange_box", "blue_box"],
          "terrace_blue": ["blue_box_up", "blue_box"], "terrace_tour": ["green_box", "blue_box_up", "start"],
          "ledge_tour": ["green_box", "blue_box", "orange_box", "start"],
          "yard_tour": ["green_box", "orange_box", "green_box", "start"]}


def _route(ep, task, s):
    """Visits in order from the truth log; the last stop is judged where the robot ends."""
    sx, sy, _ = W.TASKS[task]["start"]
    pts = {**CRATES[W.TASKS[task]["room"]], "start": (sx, sy)}
    stops = ROUTES[task]
    rows = [json.loads(l) for l in open(os.path.join(ep, "truth.jsonl"))]
    k, t_k = 0, []
    for r in rows:
        if k < len(stops) - 1:
            px, py = pts[stops[k]]
            if math.hypot(r["true"][0] - px, r["true"][1] - py) <= NEAR:
                t_k.append(round(r["t"], 1))
                k += 1
    x, y, _ = s["end_room"]
    px, py = pts[stops[-1]]
    d = math.hypot(x - px, y - py)
    place = k == len(stops) - 1 and d <= NEAR
    names = [n.replace("_box", " box") for n in stops]
    why = (f"visited {', '.join(names[:k]) or 'nothing'} in order (at {t_k} s) of {', '.join(names[:-1]) or 'none'}; "
           if len(stops) > 1 else "") + (f"ends {d:.2f} m from the start point (needs <= {NEAR})" if stops[-1] == "start"
                                         else f"ends {d:.2f} m from the {names[-1]}'s centre (needs <= {NEAR})")
    return place, why, {n for n in stops if n != "start"}


def judge(ep):
    s = json.load(open(os.path.join(ep, "summary.json")))
    task = s["task"]
    x, y, _ = s["end_room"]
    walls = {k: v for k, v in s["touch_by_s"].items() if k not in W.TASKS[task]["push"]}
    if task == "door_left":
        place = 4.4 <= y <= 5.8 and -1.8 <= x <= 2.8
        why = f"ends at ({x:.2f}, {y:.2f}); needs the hallway (4.4 <= y <= 5.8) left of the door (x <= 2.8)"
    elif task == "door_walk":
        # in front of the closed door, inside the room: within 1.0 m of the doorway's middle, door never opened
        d = math.hypot(x - 4.05, y - 4.0)
        opened = max(s.get("door_max_deg", {}).values() or [0.0])
        place = d <= 1.0 and y < 3.95 and opened < 10.0
        why = f"ends {d:.2f} m from the doorway's middle at y {y:.2f} (needs <= 1.0 m, inside), door opened " \
              f"{opened:.0f} deg (needs < 10)"
    else:
        place, why, may_touch = _route(ep, task, s)
        walls = {k: v for k, v in walls.items() if k not in may_touch}
    touch_ok = all(v <= 0.3 for v in walls.values())
    in_time = s["robot_s"] <= W.TASKS[task]["max_s"]
    ok = bool(s["declared_done"]) and place and touch_ok and not s["fell"] and in_time
    return {"ep": os.path.basename(os.path.normpath(ep)), "task": task, "body": s["body"], "ok": ok,
            "declared_done": s["declared_done"], "place_ok": place, "why": why, "touch_ok": touch_ok,
            "walls_s": walls, "fell": s["fell"], "live_s": s["robot_s"], "in_time": in_time,
            "llm_calls": s["llm_calls"], "think_s": s["think_s"], "det": s["det"]}


if __name__ == "__main__":
    for ep in sys.argv[1:]:
        print(json.dumps(judge(ep)))
