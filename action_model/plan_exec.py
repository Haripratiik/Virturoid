"""The sentence level. A plan is a list of segments, each a skill with a stop condition ("walk until 5 m",
"turn left until 90 degrees"). One network does every segment. Between 0.2 s chunks the runner reads the trunk's
position and heading (odometry; ground truth in simulation) and either holds the segment's heading or steers the
turn, through the network's yaw-rate input. Open loop is the same plan with each segment timed from its command's
nominal speed (v x sqrt(g x standing height)) or turn rate, and no feedback.
usage: VRT_TRAVEL_FRAME=1 VRT_JOINT_WORDS=1 VRT_HEAD_FIRST=1 python plan_exec.py NET.npz OUT.jsonl [TASK ...]
       python plan_exec.py --report OUT.jsonl               (D_PROCS workers; tasks default to all)"""
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np

import commands as D

CHUNK = 50                       # physics steps (0.2 s) between odometry reads
DT = 0.004
SKILLS = {                       # name: (gait, v, knobs); turns are on the spot
    "walk": ("trot", 0.3, D.TROT),
    "run": ("trot", 0.675, D.RUN),
    "bound": ("bound", 0.65, D.BOUND),
    "back_up": ("trot", -0.3, D.TROT),
    "turn_left": ("trot", 0.0, D.TROT),
    "turn_right": ("trot", 0.0, D.TROT),
}
# arcs: a skill that moves while turning ("<skill>_arc_left/right", until turn_deg and radius_m): a composition
for _sk in ("walk", "run", "bound"):
    for _sd in ("left", "right"):
        SKILLS[f"{_sk}_arc_{_sd}"] = SKILLS[_sk]
SPOT = ("turn_left", "turn_right")
# go to a point: "<skill>_to" until x, y (metres, in the plan's start frame); stops within GOAL_R of it
for _sk in ("walk", "run", "bound"):
    SKILLS[f"{_sk}_to"] = SKILLS[_sk]
GOAL_R = 0.2
SKILLS["stand"] = ("trot", 0.0, D.TROT)  # hold still (speed 0, yaw 0) until seconds have passed
TASKS = {
    "room": [("walk", {"dist_m": 5.0}), ("turn_left", {"turn_deg": 90.0}), ("walk", {"dist_m": 2.0})],
    "u_turn": [("walk", {"dist_m": 3.0}), ("turn_right", {"turn_deg": 90.0}), ("walk", {"dist_m": 2.0}),
               ("turn_right", {"turn_deg": 90.0}), ("walk", {"dist_m": 3.0})],
    "dash": [("run", {"dist_m": 4.0}), ("turn_left", {"turn_deg": 90.0}), ("bound", {"dist_m": 3.0})],
    "arc": [("walk", {"dist_m": 2.0}), ("walk_arc_left", {"turn_deg": 90.0, "radius_m": 1.0}), ("walk", {"dist_m": 2.0})],
    "s_curve": [("walk", {"dist_m": 1.0}), ("walk_arc_left", {"turn_deg": 90.0, "radius_m": 1.0}),
                ("walk_arc_right", {"turn_deg": 90.0, "radius_m": 1.0}), ("walk", {"dist_m": 1.0})],
    "patrol": [("walk_to", {"x": 3.0, "y": 2.0}), ("walk_to", {"x": 0.0, "y": 3.0}), ("walk_to", {"x": 0.0, "y": 0.0})],
    "behind": [("turn_left", {"turn_deg": 180.0}), ("walk_to", {"x": -3.0, "y": -1.0})],
    "run_stop": [("run", {"dist_m": 4.0}), ("stand", {"seconds": 2.0})],
    "walk_stop": [("walk", {"dist_m": 4.0}), ("stand", {"seconds": 2.0})],
    "bound_stop": [("bound", {"dist_m": 3.0}), ("stand", {"seconds": 2.0})],
    "run_walk": [("run", {"dist_m": 4.0}), ("walk", {"dist_m": 2.0}), ("stand", {"seconds": 2.0})],
}
V_MIN = {"run": 0.45, "bound": 0.4}     # the slowest speed each skill was trained at (its box; besides standing)
HANDOVER = os.environ.get("PLAN_HANDOVER") == "1"   # below V_MIN the trot carries the body (no effect on 6 dev bodies)
BUMP_STOP = False                        # ego steps: a touch of a scene object not in PUSHABLE ends the plan ("bump")
PUSHABLE = set()
BUMP_GRACE_S = 0.4                       # a touch in a step's first 0.4 s does not stop it (to back away)
HANDOVER_BASE = os.environ.get("PLAN_HANDOVER_BASE") == "1"   # look V_MIN up by the base skill, so run_to,
                                                            # run_arc_* and bound_* hand over too
T_LAG = float(os.environ.get("PLAN_T_LAG", "0.4"))  # closed2: the body follows a speed drop about 0.4 s late
OPEN_YAW = 0.8                   # rad/s, the turn command the open-loop plan uses (D1's turn on the spot)
POS_OK, HEAD_OK = 0.5, 15.0     # success: within 0.5 m of the planned end and 15 degrees of its heading
YAW_CLIP = float(os.environ.get("PLAN_YAW_CLIP", "0.5"))   # closed2: the heading-hold yaw-rate limit (rad/s)
A_UP, A_DN, V_CRAWL = 0.6, float(os.environ.get("PLAN_A_DN", "1.0")), 0.12     # closed2 speed profile: command units per second up / down, slowest speed
A_YAW = 2.0                              # closed2: yaw-rate command change per second (rad/s^2)
V_SETTLE, T_SETTLE = 0.15, 1.5           # closed2: a turn on the spot starts below this speed (command units) or after
CRAB_A = 0.3                             # closed2: smoothing of the measured crab (motion direction minus heading)


def yaw_of(q):
    w, x, y, z = q[3:7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def side_of(name):
    return -1.0 if name.endswith("right") else 1.0


def arc_center(p, h, sgn, r):
    return np.asarray(p, float) + sgn * r * np.asarray([-math.sin(h), math.cos(h)])


def planned_end(task):
    p, h = np.zeros(2), 0.0
    for name, until in TASKS[task]:
        if "seconds" in until:
            continue                         # standing still moves nothing
        if "x" in until:
            tgt = np.asarray([until["x"], until["y"]], float)
            h = math.atan2(*(tgt - p)[::-1])
            p = tgt
        elif "radius_m" in until:
            sgn, r = side_of(name), until["radius_m"]
            c = arc_center(p, h, sgn, r)
            h += sgn * math.radians(until["turn_deg"])
            p = c - sgn * r * np.asarray([-math.sin(h), math.cos(h)])
        elif "turn_deg" in until:
            h += math.radians(until["turn_deg"]) * (1 if name == "turn_left" else -1)
        else:
            sgn = -1.0 if SKILLS[name][1] < 0 else 1.0
            p = p + sgn * until["dist_m"] * np.asarray([math.cos(h), math.sin(h)])
    return p, h


def run(job):
    from eval_policy import body, make_cmd, rollout
    net, task, seed, mode = job[:4]
    init = job[4] if len(job) > 4 else None     # ego steps: continue from a previous run's final_state
    pol = D.pol(net)
    _, _, _, q0, z_st = body(seed)
    s_scale = math.sqrt(9.81 * z_st)
    q = np.asarray(q0 if init is None else init["qpos"], float)
    p0, h0 = q[:2].copy(), yaw_of(q)
    state, t, path, segs, fell = init, 0.0, [[0.0, 0.0, 0.0]], [], False
    cmds = []                                # per chunk: segment, gait sent, speed sent, yaw sent, speed measured
    frames, frame_seg = [], []               # PLAN_FRAMES=k: every k-th physics step's qpos, and its segment
    H = 0.0                                  # the plan's own heading so far: turns aim at it, walks hold it
    v_now = 0.0                              # closed2: the speed command actually sent (rate-limited)
    y_now = 0.0                              # closed2: the yaw-rate command actually sent (rate-limited)
    q_prev = None                            # closed2: trunk position one chunk ago (measured speed and course)
    plan = TASKS[task]
    import eval_policy as _EP
    touch_steps, touched = 0, set()          # a scene's walls and boxes (eval_policy.SCENE), summed over the chunks
    door_deg = {}                            # and each door's widest opening
    touch_by = {}                            # contact steps per scene object

    def local(qq):
        c, s = math.cos(-h0), math.sin(-h0)
        d = qq[:2] - p0
        return np.asarray([c * d[0] - s * d[1], s * d[0] + c * d[1]]), wrap(yaw_of(qq) - h0)

    for k, (name, until) in enumerate(plan):
        gait, v, kn = SKILLS[name]
        # closed2: the next segment's speed (0 after the last, and for a turn on the spot): brake ahead of it
        nxt = plan[k + 1] if k + 1 < len(plan) else None
        v_next = 0.0 if nxt is None or nxt[0] in SPOT + ("stand",) else abs(SKILLS[nxt[0]][1])
        goto = "x" in until
        stand = "seconds" in until
        if goto and nxt is not None and "x" in nxt[1]:
            # the next point is a corner: carry speed through it in proportion to how straight the path goes on
            here = np.asarray([until["x"], until["y"]], float)
            a1 = math.atan2(*(here - local(q)[0])[::-1])
            a2 = math.atan2(nxt[1]["y"] - here[1], nxt[1]["x"] - here[0])
            v_next = v_next * max(0.0, math.cos(wrap(a2 - a1)))
        arc = "radius_m" in until
        turning = "turn_deg" in until and not arc
        sign = side_of(name)
        ps, hs = local(q)
        if arc:
            r_arc, th_arc = until["radius_m"], math.radians(until["turn_deg"])
            centre = arc_center(ps, H, sign, r_arc)
            phi0 = math.atan2(*(ps - centre)[::-1])
            phi_prev, swept = phi0, 0.0
            H_in = H
            H = wrap(H + sign * th_arc)
            v_mps = abs(v) * s_scale
            t_open = th_arc * r_arc / v_mps
            t_cap = 3.0 * t_open + 5.0
        if turning:
            H = wrap(H + sign * math.radians(until["turn_deg"]))
        if turning:
            t_open = math.radians(until["turn_deg"]) / OPEN_YAW
            t_cap = 20.0
        elif arc:
            pass
        elif stand:
            t_open, t_cap = until["seconds"], until["seconds"] + CHUNK * DT   # the in-loop check ends it ("timed")
        elif goto:
            tgt = np.asarray([until["x"], until["y"]], float)
            dist0 = float(np.linalg.norm(tgt - ps))
            t_open = dist0 / (abs(v) * s_scale)
            t_cap = 3.0 * t_open + 8.0
        else:
            t_open = until["dist_m"] / (abs(v) * s_scale)
            t_cap = 3.0 * t_open + 5.0
        t0, why = t, "cap"
        crab = 0.0                           # closed2: each skill crabs its own way, so the estimate starts fresh
        while t - t0 < t_cap:
            pc, hc = local(q)
            v_meas, course = 0.0, None
            if q_prev is not None:
                dp = pc - local(q_prev)[0]
                v_meas = float(np.linalg.norm(dp)) / (CHUNK * DT * s_scale)
                if v_meas > 0.05:
                    course = math.atan2(dp[1], dp[0]) if v >= 0 else math.atan2(-dp[1], -dp[0])
            v_cmd = v
            if stand:
                # speed and yaw ramp to zero (runner 2's ramps in closed2) and the body holds still until time is up
                yaw = 0.0
                if mode == "closed2":
                    y_step = A_YAW * CHUNK * DT
                    y_now = y_now + float(np.clip(0.0 - y_now, -y_step, y_step))
                    yaw = y_now
                    step = A_DN * CHUNK * DT
                    v_now = v_now + float(np.clip(0.0 - v_now, -step, step))
                    v_cmd = v_now
                if t - t0 >= until["seconds"] - 1e-9:
                    why = "timed"
                    break
            elif goto:
                # closed loop only (a point has no timed version): steer at the bearing to the point, crab removed,
                # slow to a crawl while the bearing is far off, brake from the distance left (runner 2's profile)
                to = tgt - pc
                dist = float(np.linalg.norm(to))
                if dist <= GOAL_R:
                    why = "reached"
                    break
                bearing = math.atan2(to[1], to[0])
                if course is not None and v_meas > 0.4 * max(abs(v_now), 0.1):
                    crab = (1 - CRAB_A) * crab + CRAB_A * wrap(course - hc)
                err = wrap(bearing - crab - hc)
                H = bearing
                yaw = float(np.clip(1.5 * err, -1.0, 1.0))
                rest = max(dist - GOAL_R - v_meas * s_scale * T_LAG, 0.0)
                v_brk = math.sqrt(v_next ** 2 + 2.0 * A_DN * rest / s_scale)
                v_want = min(abs(v), v_brk) * max(0.0, math.cos(err))
                v_cmd = max(v_want, min(abs(v), V_CRAWL))
                y_step = A_YAW * CHUNK * DT
                y_now = y_now + float(np.clip(yaw - y_now, -y_step, y_step))
                yaw = y_now
                step = (A_UP if abs(v_cmd) > abs(v_now) else A_DN) * CHUNK * DT
                v_now = v_now + float(np.clip(v_cmd - v_now, -step, step))
                v_cmd = v_now
            elif arc and mode in ("closed", "closed2"):
                rv = pc - centre
                phi = math.atan2(rv[1], rv[0])
                swept += sign * wrap(phi - phi_prev)
                phi_prev = phi
                if swept >= th_arc - math.radians(2.0):
                    why = "reached"
                    break
                # follow the circle: aim along its tangent, inward by the radial error (1 m look), crab removed
                tan = phi + sign * math.pi / 2
                e = float(np.linalg.norm(rv)) - r_arc
                h_des = tan + sign * math.atan(e / 1.0)
                if mode == "closed2" and course is not None and v_meas > 0.4 * max(abs(v_now), 0.1):
                    crab = (1 - CRAB_A) * crab + CRAB_A * wrap(course - hc)
                if mode == "closed2":
                    h_des = h_des - crab
                yaw = float(np.clip(sign * v_mps / r_arc + 1.0 * wrap(h_des - hc), -1.0, 1.0))
                if mode == "closed2":
                    y_step = A_YAW * CHUNK * DT
                    y_now = y_now + float(np.clip(yaw - y_now, -y_step, y_step))
                    yaw = y_now
                    step = (A_UP if abs(v_cmd) > abs(v_now) else A_DN) * CHUNK * DT
                    v_now = v_now + float(np.clip(v_cmd - v_now, -step, step))
                    v_cmd = v_now
            elif arc:
                if t - t0 >= t_open - 1e-9:
                    why = "timed"
                    break
                yaw = sign * v_mps / r_arc
            elif mode in ("closed", "closed2"):
                if turning:
                    # the turn still to go, measured in the turn's own direction (0 to 360 degrees): a 180-degree
                    # turn starts at 180, not at the -180 a wrapped difference gives; above 330 is an overshoot
                    rem = (sign * (H - hc)) % (2 * math.pi)
                    if rem < math.radians(4.0) or rem > 2 * math.pi - math.radians(30.0):
                        why = "reached"
                        break
                    yaw = sign * min(1.0, max(0.35, 1.5 * rem))
                    if mode == "closed2" and v_meas > V_SETTLE and t - t0 < T_SETTLE:
                        yaw = 0.0                # still moving from the last segment: stop first, then turn
                else:
                    dirn = np.asarray([math.cos(H), math.sin(H)]) * (-1.0 if v < 0 else 1.0)
                    if float(np.dot(pc - ps, dirn)) >= until["dist_m"]:
                        why = "reached"
                        break
                    # hold the plan's heading and steer back onto the line from where the segment began (1 m look)
                    side = float(dirn[0] * (pc - ps)[1] - dirn[1] * (pc - ps)[0])
                    look = 1.0 if mode == "closed" else max(1.0, 1.2 * abs(v_now) * s_scale)
                    h_des = H - math.atan(side / look) * (1.0 if v >= 0 else -1.0)
                    if mode == "closed2":
                        # the body moves at an angle to where it faces (the run crabs about 13 degrees): aim the
                        # heading off by the measured angle so the motion, not the nose, follows the line
                        if course is not None and v_meas > 0.4 * max(abs(v_now), 0.1):
                            crab = (1 - CRAB_A) * crab + CRAB_A * wrap(course - hc)
                        h_des = h_des - crab
                    ylim = 0.5 if mode == "closed" else YAW_CLIP
                    yaw = float(np.clip(1.0 * wrap(h_des - hc), -ylim, ylim))
                    if mode == "closed2":
                        # brake so the speed reaches the next segment's at the end (decel A_DN per second, in
                        # command units; distance = sqrt(g h) (v^2 - v_next^2) / 2 A_DN), never below a crawl
                        # the remaining distance less what the body covers before it starts to slow (its lag)
                        rest = max(until["dist_m"] - float(np.dot(pc - ps, dirn)) - v_meas * s_scale * T_LAG, 0.0)
                        v_brk = math.sqrt(v_next ** 2 + 2.0 * A_DN * rest / s_scale)
                        v_cmd = math.copysign(max(min(abs(v), v_brk), min(abs(v), V_CRAWL)), v)
                if mode == "closed2":
                    y_step = A_YAW * CHUNK * DT
                    y_now = y_now + float(np.clip((yaw if yaw is not None else 0.0) - y_now, -y_step, y_step))
                    yaw = y_now
                    # the sent speed moves toward the wanted one at most 0.6 per second up, 1.0 per second down
                    step = (A_UP if abs(v_cmd) > abs(v_now) else A_DN) * CHUNK * DT
                    v_now = v_now + float(np.clip(v_cmd - v_now, -step, step))
                    v_cmd = v_now
            else:
                if t - t0 >= t_open - 1e-9:
                    why = "timed"
                    break
                yaw = sign * OPEN_YAW if turning else None
            g_c, kn_c = gait, kn
            v_key = name.split("_")[0] if HANDOVER_BASE else name
            if mode == "closed2" and HANDOVER and abs(v_cmd) < V_MIN.get(v_key, 0.0):
                # below the speeds this skill was trained at (speeding up or braking): the trot carries the body
                g_c, kn_c = "trot", D.TROT
            cmd = make_cmd(g_c, v_cmd, kn_c["f"], kn_c["duty"], kn_c["swing"], yaw=yaw)
            fe = int(os.environ.get("PLAN_FRAMES", "0")) or CHUNK
            r = rollout(pol, seed, cmd, steps=CHUNK, frame_every=fe, init_state=state)
            if fe < CHUNK:
                frames.extend(r["qpos_frames"])
                frame_seg.extend([len(segs)] * len(r["qpos_frames"]))
            q_prev = q
            state = r["final_state"]
            touch_steps += int(r.get("scene_touch_steps", 0))
            touched.update(r.get("scene_touched", []))
            for k_, v_ in r.get("scene_touch_by", {}).items():
                touch_by[k_] = touch_by.get(k_, 0) + v_
            for k_, v_ in r.get("scene_door_deg", {}).items():
                door_deg[k_] = max(door_deg.get(k_, 0.0), v_)
            q = np.asarray(state["qpos"], float)
            t += CHUNK * DT
            pc, hc = local(q)
            path.append([round(float(pc[0]), 3), round(float(pc[1]), 3), round(float(hc), 3)])
            cmds.append([name, g_c, round(float(v_cmd), 3), None if yaw is None else round(float(yaw), 3),
                         round(float(v_meas), 3)])
            up = 1.0 - 2.0 * (q[4] ** 2 + q[5] ** 2)
            if up < 0.4 or q[2] < 0.45 * z_st:
                fell = True
                break
            if BUMP_STOP and t >= BUMP_GRACE_S and any(k_ not in PUSHABLE for k_ in r.get("scene_touch_by", {})):
                why = "bump"
                break
        pe, he = local(q)
        segs.append({"skill": name, "until": until, "why": "fell" if fell else why, "seconds": round(t - t0, 2),
                     "moved_m": round(float(np.linalg.norm(pe - ps)), 3),
                     "turned_deg": round(math.degrees(wrap(he - hs)), 1)})
        if fell or why == "bump":
            break
    pe, he = local(q)
    pt, ht = planned_end(task)
    err_p = float(np.linalg.norm(pe - pt))
    err_h = abs(math.degrees(wrap(he - ht)))
    if "x" in plan[-1][1]:
        err_h = 0.0                          # a plan that ends by going to a point asks for no final heading
    ok = (not fell) and err_p <= POS_OK and err_h <= HEAD_OK
    return {"task": task, "seed": seed, "mode": mode, "net": net, "ok": ok, "fell": fell,
            "end": [round(float(pe[0]), 3), round(float(pe[1]), 3)], "planned": [float(pt[0]), float(pt[1])],
            "pos_err_m": round(err_p, 3), "head_err_deg": round(err_h, 1), "seconds": round(t, 2), "segs": segs,
            "path": path, "cmds": cmds, **({"final_state": state} if init is not None else {}), **({"frames": frames, "frame_seg": frame_seg, "start": [float(p0[0]),
            float(p0[1]), float(h0)]} if frames else {}),
            **({"scene_touch_s": round(touch_steps * DT, 3), "scene_touched": sorted(touched), "scene_door_deg": door_deg,
                "scene_touch_by_s": {k_: round(v_ * DT, 3) for k_, v_ in touch_by.items()}}
               if _EP.SCENE else {})}


def main():
    net, out = sys.argv[1], sys.argv[2]
    tasks = sys.argv[3:] or list(TASKS)
    done = set()
    if os.path.exists(out):
        done = {(r["task"], r["seed"], r["mode"]) for r in (json.loads(l) for l in open(out))}
    modes = os.environ.get("PLAN_MODES", "closed,open").split(",")
    seeds = [int(x) for x in os.environ["PLAN_SEEDS"].split(",")] if os.environ.get("PLAN_SEEDS") else D.SEEDS
    jobs = [(net, tk, s, m) for tk in tasks for m in modes for s in seeds if (tk, s, m) not in done]
    print(f"{len(jobs)} plans to run", flush=True)
    with mp.Pool(int(os.environ.get("D_PROCS", "1")), initializer=D._init) as pool, open(out, "a") as fh:
        for i, row in enumerate(pool.imap_unordered(run, jobs, chunksize=1)):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if (i + 1) % 12 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    report(out)


def report(out):
    rows = [json.loads(l) for l in open(out)]
    for tk in TASKS:
        for m in ("closed", "closed2", "open"):
            rs = [r for r in rows if r["task"] == tk and r["mode"] == m]
            if not rs:
                continue
            pe = [r["pos_err_m"] for r in rs if not r["fell"]]
            he = [r["head_err_deg"] for r in rs if not r["fell"]]
            print(f"{tk:<7} {m:<6} ok {sum(r['ok'] for r in rs):>2}/{len(rs)}  fell {sum(r['fell'] for r in rs):>2}  "
                  f"median end error {np.median(pe) if pe else float('nan'):.2f} m, heading "
                  f"{np.median(he) if he else float('nan'):.0f} deg, time {np.median([r['seconds'] for r in rs]):.1f} s")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        report(sys.argv[2])
    else:
        main()
