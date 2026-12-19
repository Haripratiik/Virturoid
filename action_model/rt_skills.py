"""Skills as points in the action layer's command space, and making a new one live by imagination.

The locked action network reads a 13-number command: speed v, step rate f, duty, swing height, four footfall
offsets (the gait), four leg-mask numbers and a yaw rate. Every banked skill is such a vector (or a short schedule
of them); the network runs any point between and around the ones it was trained on. A skill for crossing a feature
is a schedule: walk up with an approach command until the nose is d_trig from the feature's near edge, switch to a
burst command for T_b seconds, then walk on.

Making a new skill (learn): start from a banked skill the LLM names by its words (the nearest skill), then search
the change to its vector by the cross-entropy method, every candidate tried in IMAGINATION: a MuJoCo copy of the
robot's own body on the feature as the robot measured it (its believed width, depth and edge), under small
perturbations of where the run-up starts and of the measured width. The new skill = parent + the change found; it is
banked with its words, its parent, the change, and how often it crossed in imagination; every real use adds a
verdict. Nothing here sees the true world: the caller passes the believed feature."""
import json
import math
import multiprocessing as mp
import os

import numpy as np

import commands as D

NET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nets", "z.npz")
GAITS = {"trot": (0.0, 0.5, 0.5, 0.0), "pace": (0.0, 0.5, 0.0, 0.5), "bound": (0.0, 0.0, 0.5, 0.5),
         "walk": (0.25, 0.75, 0.0, 0.5), "pronk": (0.0, 0.0, 0.0, 0.0)}
# the base bank: name -> (gait, v, knobs, words)
BASE = {
    "walk": ("trot", 0.30, dict(D.TROT), "a steady trot, two diagonal feet at a time, always one pair on the ground"),
    "run": ("trot", 0.675, dict(D.RUN), "a fast trot with a short moment in the air between steps"),
    "bound": ("bound", 0.65, dict(D.BOUND), "front legs together then hind legs together, a leap each stride"),
    "pronk": ("pronk", 0.50, dict(D.JUMP), "all four feet push off and land together: hops forward"),
    "pace": ("pace", 0.30, dict(D.TROT), "both left legs together then both right legs: a side-to-side gait"),
    "walkgait": ("walk", 0.20, dict(D.WALK), "a slow walk, one foot at a time, three always down"),
}
# the search space: (key, low, high); a candidate is the parent's numbers plus a change within these bounds
SPACE = [("v_b", 0.2, 1.0), ("f_b", 1.6, 3.8), ("duty_b", 0.3, 0.7), ("swing_b", 0.10, 0.28), ("d_trig", 0.0, 0.6),
         ("T_b", 0.2, 1.4), ("v_a", 0.15, 0.5)]
X0 = 0.9                       # imagination: the feature's near edge, m ahead of the settled start (centre at 0)
SETTLE_S = 1.0                 # imagination settles this long in stand mode before the run-up
T_MAX = 7.0


def base_spec(name):
    g, v, kn, words = BASE[name]
    return {"name": name, "parent": None, "words": words, "gait_b": g, "v_b": v, "f_b": kn["f"],
            "duty_b": kn["duty"], "swing_b": kn["swing"], "d_trig": 0.25, "T_b": 0.8, "v_a": 0.30}


def cmd_of(gait, v, f, duty, swing):
    return np.asarray([v, f, duty, swing, *GAITS[gait], 1.0, 1.0, 1.0, 1.0, 0.0], np.float64)


# ---------------------------------------------------------------- imagination
_POL = None


def _pol():
    global _POL
    if _POL is None:
        _POL = D.pol(NET)
    return _POL


def feature_scene(feature):
    """Boxes (name, half sizes, centre) in the imagination's start frame, whether the floor plane is lowered, and
    the far edge (x) that a crossing must pass."""
    if feature["kind"] == "trench":
        w, dep = float(feature["width"]), float(feature.get("depth", 0.4))
        boxes = [("near", (1.5, 1.2, 0.05), (X0 - 1.5, 0.0, -0.05)),
                 ("far", (1.5, 1.2, 0.05), (X0 + w + 1.5, 0.0, -0.05))]
        return boxes, dep, X0 + w
    if feature["kind"] == "step":                       # rise + up (a raised floor from X0), - down (a slab to X0)
        r = float(feature["rise"])
        if r >= 0:
            return [("step", (1.5, 1.2, r / 2), (X0 + 1.5, 0.0, r / 2))], None, X0
        return [("near", (1.5, 1.2, -r / 2), (X0 - 1.5, 0.0, r / 2))], -r, X0
    raise ValueError(f"no imagination for {feature['kind']}")


def _model(seed, feature):
    import mujoco
    import eval_policy as E
    from legs_core import mj_model
    xml, p, c, q0, z_st = E.body(seed)
    boxes, pit, far = feature_scene(feature)
    if pit is not None:
        assert xml.count('<geom name="floor" type="plane"') == 1
        xml = xml.replace('<geom name="floor" type="plane"', f'<geom name="floor" type="plane" pos="0 0 {-pit}"')
    x0, y0 = float(q0[0]), float(q0[1])
    w, qx, qy, qz = (float(v) for v in q0[3:7])
    h0 = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    ch, sh = math.cos(h0), math.sin(h0)
    geoms = []
    for nm, (sx, sy, sz), (bx, by, bz) in boxes:
        wx, wy = x0 + ch * bx - sh * by, y0 + sh * bx + ch * by
        geoms.append(f'<geom name="ground_{nm}" type="box" size="{sx} {sy} {sz}" pos="{wx:.5f} {wy:.5f} {bz:.5f}" '
                     f'quat="{math.cos(h0 / 2):.6f} 0 0 {math.sin(h0 / 2):.6f}" rgba="0.55 0.55 0.52 1"/>')
    xml = xml.replace("</worldbody>", "\n".join(geoms) + "\n</worldbody>")
    m = mj_model(xml)
    for g in range(m.ngeom):
        if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("ground_"):
            m.geom_contype[g], m.geom_conaffinity[g] = 1, 2          # the floor's bits
    return m, (x0, y0, h0), p, c, q0, z_st, far


STEADY = 1.0                   # a crossing counts once the robot has walked this long on the run-up command again
K_HEAD = 1.5                   # after the burst the run-on turns toward the way across (the planner's turning gain)
YAW_RUN = 0.8                  # rad/s, the planner's turning limit
H_LAND = math.radians(30.0)    # a crossing counts only facing within this of the way across (a spin is no crossing)


def steer(c, err):
    """The run-up command turning toward the way across, err rad to go (+ left)."""
    c = np.array(c, np.float64)
    c[-1] = float(np.clip(K_HEAD * err, -YAW_RUN, YAW_RUN))
    return c


def _yaw(q):
    """Heading of a free joint's quaternion (w, x, y, z)."""
    w_, x_, y_, z_ = (float(v) for v in q)
    return math.atan2(2.0 * (w_ * z_ + x_ * y_), 1.0 - 2.0 * (y_ * y_ + z_ * z_))


def imagine(seed, spec, feature, start_dx=0.0, start_dy=0.0, start_dh=0.0):
    """One imagined crossing: True when the trunk's centre gets 0.6 m past the far edge AND the burst is over and the
    robot has walked STEADY s on the run-up command after it, upright all along, within T_MAX, its lowest point never
    more than 0.1 m under the start floor (no leg left in a trench). start_dx: the run-up starts that much nearer (+)
    or further (-); start_dy, start_dh: off the line, turned (rad)."""
    import mujoco
    import eval_policy as E
    from legs_core import DECIM, DT_CTRL, G, leg_phases, observe, pd_torque
    m, (x0, y0, h0), p, c, q0, z_st, far = _model(seed, feature)
    d = mujoco.MjData(m)
    d.qpos[:] = 0.0
    d.qpos[:len(q0)] = q0
    ch, sh = math.cos(h0), math.sin(h0)
    d.qpos[0] += ch * start_dx - sh * start_dy
    d.qpos[1] += sh * start_dx + ch * start_dy
    if start_dh:                                                  # turn the settled stance about the vertical
        qz = np.asarray([math.cos(start_dh / 2), 0.0, 0.0, math.sin(start_dh / 2)])
        w1, x1, y1, z1 = qz
        w2, x2, y2, z2 = (float(v) for v in d.qpos[3:7])
        d.qpos[3:7] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                       w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
    mujoco.mj_forward(m, d)
    pol = _pol()
    NQ, NV = 7 + m.nu, 6 + m.nu
    s_scale = math.sqrt(G * z_st)
    hx = float(p["hx"])
    import skill_motion as SM                     # jointcheck: the burst exactly as the runtime runs it
    c_a = cmd_of("trot", spec["v_a"], D.TROT["f"], D.TROT["duty"], D.TROT["swing"])
    c_b = SM.burst_cmd(spec)                      # the skill's own offsets and leg mask (= cmd_of without them)
    phase, a_prev, t_sw = 0.0, np.zeros(12), None
    zmin, fell = 1e9, False
    for k in range(int(T_MAX / DT_CTRL)):
        fx = (d.qpos[0] - x0) * ch + (d.qpos[1] - y0) * sh
        tt = k * DT_CTRL
        if t_sw is None and fx + hx >= X0 - spec["d_trig"]:
            t_sw = tt
        cmd = c_b if (t_sw is not None and tt - t_sw < spec["T_b"]) else c_a
        if t_sw is not None and tt - t_sw >= spec["T_b"]:
            e_h = h0 - _yaw(d.qpos[3:7])
            cmd = steer(c_a, math.atan2(math.sin(e_h), math.cos(e_h)))
        cmd_t = E.fit_cmd(pol, cmd)
        R = d.xmat[1].reshape(1, 3, 3)
        phi = leg_phases(np, np.asarray([phase]), cmd_t[None])
        obs = observe(np, R, d.qpos[None, :NQ], d.qvel[None, :NV], a_prev[None], phi, cmd_t[None], c["desc"][None],
                      np.asarray([s_scale]))
        a = E.act(pol, obs[0])
        if t_sw is not None and tt - t_sw < spec["T_b"]:            # jointcheck: the skill's own joint motion
            a = SM.with_resid(a, SM.resid_at(spec, tt - t_sw))
        a_prev = a
        phase = (phase + float(cmd_t[1]) * DT_CTRL) % 1.0
        for _ in range(DECIM):
            d.ctrl[:] = pd_torque(np, a, d.qpos[7:NQ], d.qvel[6:NV], c["kp"], c["kd"], c["tau"])
            mujoco.mj_step(m, d)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            return {"ok": False, "fell": True, "why": "diverged"}
        up = 1.0 - 2.0 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        zmin = min(zmin, float(d.qpos[2]) - float(q0[2]))
        if up < 0.4 or d.qpos[2] < 0.45 * z_st - max(0.0, -float(feature.get("rise", 0.0))):
            return {"ok": False, "fell": True, "why": "fell", "x": round(float(fx), 2)}
        e_h = h0 - _yaw(d.qpos[3:7])
        if fx > far + 0.6 and t_sw is not None and tt - t_sw >= spec["T_b"] + STEADY and \
                abs(math.atan2(math.sin(e_h), math.cos(e_h))) <= H_LAND:
            dip = -0.1 + min(0.0, float(feature.get("rise", 0.0)))
            return {"ok": zmin > dip, "fell": False, "why": "crossed" if zmin > dip else "dipped", "t": round(tt, 2)}
    fx = (d.qpos[0] - x0) * ch + (d.qpos[1] - y0) * sh
    return {"ok": False, "fell": False, "why": "short", "x": round(float(fx), 2)}


def feature_room(feature):
    """The believed feature as a room for rt_world: the robot starts at the room's origin facing +x, the near edge X0
    ahead; floor slabs (walked on, not touched) either side of the trench, the floor plane at its bottom."""
    import rt_scene as S
    if feature["kind"] == "step":                       # rise + up: a raised floor from X0; - down: a slab to X0
        r = float(feature["rise"])
        name = f"imag_step_{r:+.4f}"
        if name not in S.EXTRA:
            if r >= 0:
                S.EXTRA[name] = {"doors": [], "pieces": [
                    S.box("up", [1.5, 1.5, r / 2], [X0 + 1.5, 0.0, r / 2], rgba="0.6 0.59 0.56 1", kind="floor")]}
            else:
                S.EXTRA[name] = {"doors": [], "pit": -r, "low": -r, "pieces": [
                    S.box("near", [(X0 + 2.0) / 2, 1.5, -r / 2], [(X0 - 2.0) / 2, 0.0, r / 2],
                          rgba="0.6 0.59 0.56 1", kind="floor")]}
        return name
    if feature["kind"] != "trench":
        raise ValueError(f"no imagination room for {feature['kind']}")
    w, dep = float(feature["width"]), float(feature.get("depth", 0.4))
    name = f"imag_{w:.4f}_{dep:.3f}"
    if name not in S.EXTRA:
        far0 = X0 + w
        S.EXTRA[name] = {"doors": [], "pit": dep, "pieces": [
            S.box("near", [(X0 + 2.0) / 2, 1.5, dep / 2], [(X0 - 2.0) / 2, 0.0, -dep / 2], rgba="0.6 0.59 0.56 1",
                  kind="floor"),
            S.box("far", [1.5, 1.5, dep / 2], [far0 + 1.5, 0.0, -dep / 2], rgba="0.6 0.59 0.56 1", kind="floor")]}
    return name


def run_up_phase(pol):
    """The gait clock's phase when an imagined run-up starts: the settle's steps from 0 at the walk command's step
    rate, added exactly as rt_world.World.step adds them. The robot starts every skill on this phase, so a skill
    runs from the clock its imagined tries ran from."""
    import eval_policy as E
    import rt_world as W
    from legs_core import DT_CTRL
    f = float(E.fit_cmd(pol, W.command("walk", 0.0, 0.0))[1])
    ph = 0.0
    for _ in range(int(SETTLE_S / 0.02)):
        ph = (ph + f * DT_CTRL) % 1.0
    return ph


def imagine_est(seed, spec, feature, start_dx=0.0, start_dy=0.0, start_dh=0.0, noise=0, settle=SETTLE_S,
                bel=None, phase0=None):
    """imagine() on the robot's own sensing: the live world (rt_world: its IMU, encoders, foot forces and their noise)
    built on the believed feature, and the robot's own estimator (rt_fusion, without the lidar) giving the action
    network its state, as on the robot. It settles in stand mode first (as the executor does before a run-up), the
    run-up starts on the skill phase (run_up_phase), and the trigger reads the estimated pose. start_* is where the
    robot truly stands; bel (dx, dy, dh) is where it believes it stands, which the trigger and the heading hold go
    by (None: exactly where it stands). Same verdict rule as imagine()."""
    import rt_fusion as F
    import rt_world as W
    import eval_policy as E
    room = feature_room(feature)
    w = W.World(seed, f"dev:{room}:{start_dx:.4f}:{start_dy:.4f}:{math.degrees(start_dh):.3f}", net=NET,
                noise_seed=noise, est_obs=True)
    f = F.Fusion(seed, w.lidar_pose_in_trunk(), w.camera_pose_in_trunk(), w.z_st)
    hx = float(E.body(seed)[1]["hx"])
    far = X0 + float(feature.get("width", 0.0))
    dip = -0.1 + min(0.0, float(feature.get("rise", 0.0)))       # a step down lowers the trunk by its rise
    st = {"gyro": np.zeros(3)}

    def sense():
        imu = w.imu()
        f.on_imu(imu)
        if imu:
            st["gyro"] = imu[-1][1]
        q_, qd_ = w.encoders()
        f.on_legs(w.t, q_, qd_, w.foot_contacts(), st["gyro"])
    stand = 0.0
    for _ in range(int(settle / 0.02)):
        q, qd = w.encoders()
        stand = min(1.0, stand + 0.05)
        w.step(W.command("walk", 0.0, 0.0), est=f.est_for_policy(q, qd, st["gyro"]), stand=stand)
        sense()
    w.phase = run_up_phase(w.pol) if phase0 is None else float(phase0) % 1.0   # the skill phase, as on the robot
    z0 = float(w.d.qpos[2])
    import skill_motion as SM                     # jointcheck: the burst exactly as the runtime runs it
    c_a = cmd_of("trot", spec["v_a"], D.TROT["f"], D.TROT["duty"], D.TROT["swing"])
    c_b = SM.burst_cmd(spec)                      # the skill's own offsets and leg mask (= cmd_of without them)
    bdx, _, bdh = bel if bel is not None else (start_dx, start_dy, start_dh)
    ch, sh = math.cos(bdh), math.sin(bdh)
    t0, t_sw, zmin = w.t, None, 0.0
    tk = {}                                                # the take-off: clock phase, true nose before the edge
    while w.t - t0 < T_MAX:
        px, py, _ = f.pose()
        fx = bdx + px * ch - py * sh - X0                           # believed: the trunk centre past the near edge
        tt = w.t - t0
        if t_sw is None and fx + hx >= -spec["d_trig"]:
            t_sw = tt
            tk = {"ph": round(float(w.phase), 3), "nose": round(float(X0 - w.true_pose()[0] - hx), 4)}
        burst = t_sw is not None and tt - t_sw < spec["T_b"]
        q, qd = w.encoders()
        c = c_b if burst else c_a
        if t_sw is not None and not burst:                  # the run-on holds the way across, as on the robot
            hf = f.pose()[2]
            c = steer(c_a, math.atan2(math.sin(-bdh - hf), math.cos(-bdh - hf)))
        w.step(c, est=f.est_for_policy(q, qd, st["gyro"]), stand=0.0,
               resid=SM.resid_at(spec, tt - t_sw) if burst else None)   # jointcheck: its own joint motion
        sense()
        if w.d.warning[mujoco_warn()].number > 0:
            return {"ok": False, "fell": True, "why": "diverged"}
        if w.fell:
            return dict(tk, ok=False, fell=True, why="fell", x=round(float(w.true_pose()[0] - X0), 2))
        zmin = min(zmin, float(w.d.qpos[2]) - z0)
        xt, _, ht = (float(v) for v in w.true_pose())
        if xt > far + 0.6 and t_sw is not None and tt - t_sw >= spec["T_b"] + STEADY and \
                abs(math.atan2(math.sin(ht), math.cos(ht))) <= H_LAND:
            return dict(tk, ok=zmin > dip, fell=False, why="crossed" if zmin > dip else "dipped",
                        t=round(tt, 2))
    return dict(tk, ok=False, fell=False, why="short", x=round(float(w.true_pose()[0] - X0), 2))


def mujoco_warn():
    import mujoco
    return mujoco.mjtWarning.mjWARN_BADQACC


IMAGINE = os.environ.get("RT_IMAGINE", "est")       # "est": on the robot's own sensing; "true": the simulator's state


def _job(args):
    """One imagined try. pert: the true start (dx, dy, dh), then optionally the believed start (bx, by, bh)."""
    seed, spec, feature, pert = args
    try:
        if IMAGINE == "true":
            return imagine(seed, spec, feature, *pert[:3])
        noise = abs(hash((round(pert[0], 4), round(pert[1], 4), round(pert[2], 4)))) % 100000
        return imagine_est(seed, spec, feature, *pert[:3], noise=noise,
                           bel=tuple(pert[3:6]) if len(pert) >= 6 else None,
                           phase0=pert[6] if len(pert) >= 7 else None)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "fell": False, "why": f"error {e!r}"}


OWN_FRAC = 0.5      # owntest: from here, the skill's own word-written test must score at least this share of its value
_OWN = {}           # when banked (its validation tries); compiled tests, by source


def _job_own(args):
    """owntest: one check try through the recorded imagination (tools/imagine_est_rec: the same try as _job, the
    same outcome), also scored by the skill's own test, written from words before its search (spec['own_test']:
    score(m) on tools/imagine_rec.motion), as its search scored it: 0..1, and 0 when it did not cross."""
    seed, spec, feature, pert = args
    try:
        import sys
        tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import imagine_est_rec as IER
        import imagine_rec as RR
        import wordlearn as WL
        src = spec["own_test"]
        if src not in _OWN:
            _OWN[src] = WL.load_score(src)
        noise = abs(hash((round(pert[0], 4), round(pert[1], 4), round(pert[2], 4)))) % 100000
        rec = IER.imagine_est_rec(seed, spec, float(feature["width"]), *pert[:3], noise=noise,
                                  bel=tuple(pert[3:6]) if len(pert) >= 6 else None,
                                  phase0=pert[6] if len(pert) >= 7 else None)
        v = rec["verdict"]
        out = {"ok": bool(v["ok"]), "fell": bool(v["fell"]), "why": v.get("why")}
        mo = RR.motion(rec)
        mo["burst_end"] = round(float(spec["T_b"]), 3)
        try:
            sc = float(_OWN[src](mo))
            sc = 0.0 if not math.isfinite(sc) else min(1.0, max(0.0, sc))
        except Exception:  # noqa: BLE001
            sc = 0.0
        out["own"] = sc if out["ok"] else 0.0
        return out
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "fell": False, "why": f"error {e!r}", "own": 0.0}


def perts(rng, n, widen=0.02):
    """n tries: a run-up start like the executor's staging leaves (along, across, turned), which the robot believes;
    how far off that belief truly is (up to 3 cm along and across and 1.5 deg, as check()); a believed-width error.
    Each is (true dx, dy, dh, width error, believed dx, dy, dh)."""
    out = []
    for _ in range(n):
        bx, by = float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.05, 0.05))
        bh, dw = float(np.radians(rng.uniform(-4, 4))), float(rng.uniform(-widen, widen))
        ex, ey = float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03))
        eh = float(np.radians(rng.uniform(-1.5, 1.5)))
        out.append((bx + ex, by + ey, bh + eh, dw, bx, by, bh))
    return out


def score(pool, seed, specs, feature, P, own=False):
    """Imagined success rate of each spec over the same perturbations P (common random numbers). own (owntest):
    run the tries through _job_own, so each also carries its spec's own-test score."""
    jobs, idx = [], []
    for i, sp in enumerate(specs):
        for p in P:                                     # (true dx, dy, dh, width error[, believed dx, dy, dh])
            dx, dy, dh, dw = p[:4]
            ft = dict(feature)
            if feature["kind"] == "trench":
                ft["width"] = max(0.02, float(feature["width"]) + dw)
            elif feature["kind"] == "step":                     # a step's rise is measured to a few mm
                ft["rise"] = float(feature["rise"]) + 0.5 * dw
            jobs.append((seed, sp, ft, (dx, dy, dh) + tuple(p[4:8])))
            idx.append(i)
    fn = _job_own if own and feature["kind"] == "trench" else _job
    res = pool.map(fn, jobs) if pool is not None else [fn(j) for j in jobs]
    out = np.zeros(len(specs))
    for i, r in zip(idx, res):
        out[i] += float(r["ok"]) / len(P)
    return out, res


CS_FALLS = 1                                         # falls allowed in an early stop's 32 tries (checkstop)


def learn(seed, parent, feature, pool=None, iters=6, pop=24, n_pert=6, rng_seed=0, log=None, target=0.8,
          max_iters=12, n_val=16, give_up=5, bank=None, n_rivals=5, prefer=0.05, val="best"):
    """Cross-entropy search for a skill that crosses the believed feature: a known skill (the parent) plus a change
    to its numbers, scored by how often it crosses in imagination, each round on fresh run-up errors common to the
    round's candidates.
    Which known skill to start from is raced first: round 1 spreads the population over the named parent and up to
    n_rivals other skills in the bank (equal shares; skills made earlier come before built-in ones), round 2 over
    the two whose tries crossed most often, and from round 3 the search goes on from the better of those two (the
    named parent wins ties within `prefer`). The race keeps the starting spread; one search narrows it.
    After every round the round's best is tried again on n_val fresh tries (a random stream of their own); if it
    crosses in at least target of them it gets n_val more, and the search stops once it crossed in at least target
    of all 2*n_val (two stages, so one lucky 16 does not end it).
    After `iters` rounds the search's mean and the best candidates are re-scored together on 12 fresh tries; the
    one chosen is then validated on n_val tries it was not chosen on (the choosing tries flatter the winner). Below
    `target` the search goes on, 3 rounds at a time, up to max_iters, unless no candidate yet crossed in more than
    give_up of n_val fresh tries: then nothing near the bank's skills crosses, and the search says so.
    Returns (the candidate with the best validated rate, that rate, trace); the trace's last entry holds the
    validation counts, the skill it was made from, the race, and why the search stopped."""
    rng = np.random.default_rng(rng_seed)
    vrng = np.random.default_rng(rng_seed + 99991)
    keys = [k for k, _, _ in SPACE]
    lo = np.asarray([a for _, a, _ in SPACE])
    hi = np.asarray([b for _, _, b in SPACE])
    sd0 = 0.25 * (hi - lo)
    others = [sp for sp in (bank or []) if sp.get("name") != parent.get("name")]
    others = [sp for sp in others if sp.get("parent")][::-1] + [sp for sp in others if not sp.get("parent")]
    groups = [{"p": p, "mu": np.asarray([p[k] for k in keys], float), "sd": sd0.copy(), "hist": []}
              for p in [parent] + others[:n_rivals]]
    s0, _ = score(pool, seed, [parent], feature, perts(rng, n_pert))
    trace = [{"iter": 0, "parent_rate": round(float(s0[0]), 3), "racers": [g["p"]["name"] for g in groups]}]
    cands = []                                         # (score, spec): every round's best and each search's mean
    validated = []                                     # (validated rate, crossings, spec, tries)
    seen = 0                                           # the most crossings in n_val fresh tries of any candidate
    need = int(math.ceil(target * n_val - 1e-9))
    active = list(range(len(groups)))
    it, stop_at, stopped = 0, iters, None
    while stopped is None:
        while it < stop_at and stopped is None:
            it += 1
            share = max(2, pop // len(active))
            Xs, specs, owner = [], [], []
            for j, gi in enumerate(active):
                g = groups[gi]
                n_g = share + (max(0, pop - share * len(active)) if j == 0 else 0)
                Xg = np.clip(g["mu"] + g["sd"] * rng.standard_normal((n_g, len(keys))), lo, hi)
                Xg[0] = np.clip(g["mu"], lo, hi)
                for x in Xg:
                    Xs.append(x)
                    owner.append(gi)
                    specs.append(dict(g["p"], **{k: float(x[i]) for i, k in enumerate(keys)}))
            X, owner = np.asarray(Xs), np.asarray(owner)
            s, _ = score(pool, seed, specs, feature, perts(rng, n_pert))
            for gi in active:
                idx = np.where(owner == gi)[0]
                g = groups[gi]
                g["hist"].append(float(s[idx].mean()))
                el = X[idx[np.argsort(-s[idx])][:max(2, len(idx) // 4)]]
                g["mu"] = el.mean(axis=0)
                if len(active) == 1:
                    g["sd"] = np.maximum(el.std(axis=0), 0.04 * (hi - lo))
                cands.append((float(s[idx[0]]), specs[idx[0]]))   # this search's mean as it was this round
            gm_ = np.asarray([groups[gi]["hist"][-1] for gi in owner])
            order = np.lexsort((owner != 0, -gm_, -s))   # best score; ties: the better racer, then the named parent
            cands.append((float(s[order[0]]), specs[order[0]]))
            ent = {"iter": it, "best": round(float(s[order[0]]), 3), "mean": round(float(s.mean()), 3)}
            if len(active) > 1:
                ent["race"] = {groups[gi]["p"]["name"]: round(groups[gi]["hist"][-1], 3) for gi in active}
                rank = sorted(active, key=lambda gi: -(groups[gi]["hist"][-1] + (prefer if gi == 0 else 0.0)))
                active = sorted(rank[:2 if len(active) > 2 else 1])
            b = specs[order[0]]
            if val == "mean":                         # the search's own estimate: its leading group's new mean
                gm = groups[max(active, key=lambda gi: groups[gi]["hist"][-1])]
                b = dict(gm["p"], **{k: float(v) for k, v in zip(keys, np.clip(gm["mu"], lo, hi))})
            r1, res1 = score(pool, seed, [b], feature, perts(vrng, n_val))
            ok1 = int(round(float(r1[0]) * n_val))
            f1 = sum(1 for r_ in res1 if r_.get("fell"))
            seen = max(seen, ok1)
            ent["fresh"] = [ok1, n_val]
            if ok1 >= need:
                r2, res2 = score(pool, seed, [b], feature, perts(vrng, n_val))
                ok2 = int(round(float(r2[0]) * n_val))
                f2 = sum(1 for r_ in res2 if r_.get("fell"))
                seen = max(seen, ok2)
                ent["fresh2"] = [ok2, n_val]
                acc = ok1 + ok2 >= target * 2 * n_val - 1e-9 and f1 + f2 <= CS_FALLS
                validated.append(((ok1 + ok2) / (2 * n_val), ok1 + ok2, b, 2 * n_val, f1 + f2, acc))
                ent["falls"] = f1 + f2
                if acc:
                    stopped = "early"
            trace.append(ent)
            if log:
                log(f"iteration {it}: best {s[order[0]]:.2f}, mean {s.mean():.2f}; its best again {ok1} of {n_val}"
                    + (f" and {ent['fresh2'][0]} of {n_val}" if "fresh2" in ent else "")
                    + (f"; race {ent['race']}" if "race" in ent else ""))
        if stopped:
            break
        g = groups[active[0]]
        final = [dict(g["p"], **{k: float(v) for k, v in zip(keys, np.clip(g["mu"], lo, hi))})]
        final += [c[1] for c in sorted(cands, key=lambda c: -c[0])[:5]]
        s_f, _ = score(pool, seed, final, feature, perts(rng, 12))
        k = int(np.argmax(s_f))
        s_v, res_v = score(pool, seed, [final[k]], feature, perts(rng, n_val))
        ok = int(round(float(s_v[0]) * n_val))
        fv = sum(1 for r_ in res_v if r_.get("fell"))
        seen = max(seen, ok)
        validated.append((float(s_v[0]), ok, final[k], n_val, fv, float(s_v[0]) >= target and fv == 0))
        trace.append({"iter": it, "chosen_on_12": round(float(s_f[k]), 3), "validated": [ok, n_val]})
        if log:
            log(f"after {it} rounds: chosen at {s_f[k]:.2f} on 12 tries, validated {ok} of {n_val}")
        if float(s_v[0]) >= target and fv == 0:
            stopped = "target"
        elif it >= max_iters:
            stopped = "rounds"
        elif seen <= give_up:
            stopped = "nothing near"
        else:
            stop_at = min(max_iters, it + 3)
    rate, ok, best, n, _f, _acc = max(validated, key=lambda v: (v[5], v[0] - v[4] / v[3], v[3]))
    trace.append({"final": True, "val_ok": ok, "val_n": n, "rounds": it, "stopped": stopped, "seen": [seen, n_val],
                  "parent": best.get("name"), "race": {g["p"]["name"]: [round(h, 3) for h in g["hist"]]
                                                       for g in groups}})
    return best, rate, trace


def learn_words(res):
    """What the page adds about a search beyond its rate: the race for the starting skill and why it stopped."""
    out = ""
    race = res.get("race") or {}
    if len(race) > 1:
        rk = sorted(race.items(), key=lambda kv: (-len(kv[1]), -kv[1][-1]))
        out += ("; the race for a skill to start from (each one's share of imagined tries that crossed, in the last "
                "round it raced): " + ", ".join(f"{k_} {100 * v[-1]:.0f}%" for k_, v in rk))
        if res.get("parent") and res.get("parent") != rk[0][0]:
            out += f"; the best single change came from {res['parent']}"
    st = res.get("stopped")
    if st == "nothing near":
        sn = res.get("seen") or [0, 16]
        out += (f"; it stopped after {res.get('rounds')} rounds: nothing near those skills crossed in more than "
                f"{sn[0]} of {sn[1]} fresh imagined tries")
    elif st == "rounds":
        out += f"; after {res.get('rounds')} rounds it is still below the 13 of 16 the search aims for"
    return out


def change_words(parent, spec):
    """The new skill as the parent plus a change, in the command's own terms."""
    names = {"v_b": "speed", "f_b": "step rate", "duty_b": "duty", "swing_b": "swing", "d_trig": "start before the edge",
             "T_b": "burst length", "v_a": "run-up speed"}
    parts = []
    for k, nm in names.items():
        dv = float(spec[k]) - float(parent[k])
        if abs(dv) >= 0.01:
            parts.append(f"{nm} {dv:+.2f}")
    return ", ".join(parts) or "no change"


def _worker_init(low):
    """Search workers: not slowed by Windows (EcoQoS), and below the real-time loop's priority when the robot runs."""
    try:
        import rt_perception
        rt_perception.no_throttle()
    except Exception:  # noqa: BLE001
        pass
    if low and os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)          # BELOW_NORMAL_PRIORITY_CLASS
    elif low:                                                          # Linux: the same
        try:
            os.nice(10)
        except OSError:
            pass


def warm(_=None):
    """Load the network and MuJoCo in a worker before the first search needs them."""
    import mujoco  # noqa: F401
    import eval_policy  # noqa: F401
    import rt_fusion  # noqa: F401
    import rt_world  # noqa: F401
    _pol()
    return os.getpid()


def make_pool(n=None, low=False):
    return mp.get_context("spawn").Pool(n or max(1, min(6, (os.cpu_count() or 2) - 2)), initializer=_worker_init,
                                        initargs=(low,))


CHECK_N, CHECK_MORE = 12, 24          # imagined tries before a real jump; 24 more when the first 12 are in between
CHECK_JUMP, CHECK_REFUSE, CHECK_RATE = 11, 7, 0.8
CHECK_FALLS = 1.0 / 36.0              # imagined falls a jump allows: at most 1 in 36 tries (patch fallcheck)
CHECK_RULE = ("it jumps at 11 or 12 of the first 12 imagined tries if none of them fell, refuses at 7 or fewer or "
              "when 2 or more fell, and otherwise imagines 24 more and jumps only if at least 80% of all its "
              "imagined tries of this skill on this trench or step from this side crossed and at most 1 in 36 fell "
              "(earlier checks from this side count, also those of a skill with the same numbers under another name)")


def check_decision(k, n, prior=(0, 0), f=0):
    """'jump', 'refuse' or 'more' (imagine CHECK_MORE more) after k of n imagined crossings from where the robot
    stands, prior = (k0, n0) from earlier checks of the same skill on the same trench from the same side (patch
    sidepool: round 4's second fall pooled the other side's 12 of 12 into the bar). Of the first 12: 11 or 12
    jump (with no earlier checks), 7 or fewer refuse, otherwise 24 more; after those it jumps only if at least
    80% of every imagined try of this skill on this trench crossed. Exact binomial for one check: a skill that
    truly crosses 60% of the time jumps 2% of the time (44% under the old two thirds of 12), 70%: 16%, 80%: 60%,
    90%: 98%. Yard round 3's three falls came from skills imagined at 56-78%, approved at 8-10 of 12.
    f imagined falls among the n, prior = (k0, n0[, f0]) (patch fallcheck): a fall is not a try that came up short.
    Of the first 12 a jump needs no fall, and 2 falls refuse; after 36 a jump needs at most 1 fall in 36 of all the
    pooled tries. On every real jump on record (53, 14 fell) it would have jumped 26 and none fell."""
    k0, n0 = prior[0], prior[1]
    f0 = prior[2] if len(prior) > 2 else 0
    if n == CHECK_N:
        if k <= CHECK_REFUSE or f >= 2:
            return "refuse"
        return "jump" if (k >= CHECK_JUMP and f == 0 and n0 == 0) else "more"
    if n >= CHECK_N + CHECK_MORE:
        ok = k + k0 >= math.ceil(CHECK_RATE * (n + n0) - 1e-9) and f + f0 <= CHECK_FALLS * (n + n0) + 1e-9
        return "jump" if ok else "refuse"
    return "refuse"


def check(pool, seed, spec, feature, dx, dh, n=12, rng_seed=0):
    """How often the skill crosses from where the robot believes it stands (dx nearer than planned, turned dh) when
    it truly stands up to 3 cm off along and across and 1.5 deg turned, on a trench up to 1 cm wider or narrower
    than believed (measured at 28 live checks: along sd 1.2 cm, at most 2.7; heading at most 1 deg; width 2-8 mm
    narrow). The trigger goes by the belief, so an error moves where the burst fires."""
    rng = np.random.default_rng(rng_seed)
    P = [(dx + float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03)),
          dh + float(np.radians(rng.uniform(-1.5, 1.5))), float(rng.uniform(-0.01, 0.01)), dx, 0.0, dh)
         for _ in range(n)]
    s, res = score(pool, seed, [spec], feature, P)
    return float(s[0]), [r["why"] for r in res]


def check_own(pool, seed, spec, feature, dx, dh, n=12, rng_seed=0):
    """owntest: check()'s tries (the same draws), each also scored by the skill's own word-written test.
    Returns (crossing rate, outcomes, own-test scores)."""
    rng = np.random.default_rng(rng_seed)
    P = [(dx + float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03)),
          dh + float(np.radians(rng.uniform(-1.5, 1.5))), float(rng.uniform(-0.01, 0.01)), dx, 0.0, dh)
         for _ in range(n)]
    s, res = score(pool, seed, [spec], feature, P, own=True)
    return float(s[0]), [r["why"] for r in res], [float(r.get("own", 0.0)) for r in res]


def feature_words(feature):
    """The feature a skill is made for, as the robot believed it."""
    if feature["kind"] == "step":
        r = float(feature["rise"])
        return f"step believed {abs(r):.2f} m {'up' if r >= 0 else 'down'}"
    return f"trench believed {float(feature['width']):.2f} m wide"


def bank_line(spec):
    """One line of the skill bank for the page."""
    if spec.get("parent") is None:                      # bankline: a skill banked before the episode is not built in
        return f"{spec['name']}: {spec['words']} ({'banked before this episode' if spec.get('body') is not None else 'built in'})"
    real = spec.get("real", [])
    ok = sum(1 for r in real if r["ok"])
    im = spec.get("imagined", [0, 0])
    return (f"{spec['name']}: {spec['words']} (made at {spec.get('made_t', 0):.0f} s from {spec['parent']}: "
            f"{spec.get('change', '')}; for #{spec.get('for')} {feature_words(spec['feature'])}: "
            f"crossed in {im[0]} of {im[1]} imagined tries; real crossings {ok} of {len(real)})")
