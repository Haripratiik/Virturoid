"""The reach map (registered 2026-12-14, before any network was measured on it): fixed programs, no planner,
no search, run on the CPU in MuJoCo for the walking network z and for a GB checkpoint.

The world is gb_world's: the body's own floor, the trunk, thighs and lower legs all collide (bits 2/1); static probe
geometry has the floor's bits (1/2); loose objects touch everything (3/3). Every try starts from the body's settled
stance moved to the origin facing +x, shifted by up to 3 cm and turned by up to 3 degrees (fixed seeds), stands 1 s
on the network (except P14), then runs the probe's program. Speeds are m/s: z's command is speed / sqrt(g h_stand).

Details the plan left open, fixed here before any probe ran (2026-12-15):
- geometry starts 0.45 m ahead of the trunk centre (slopes, steps, the pit's rim, the box's near face);
- every incline, step, ledge, platform and ramp is 10 m wide (first written 2 m wide; z's development run on the
  spare bodies walked off the side of the 2 m incline, a fall that says nothing about slopes);
- P1 an incline 4 m long; P2 an incline 3 m long from a plateau; P5 a 0.15 m high platform, 30 degree ramps, a 0.5 m
  flat bottom; P6 bumps 0.2 m square, 1 to 4 cm high, on a 0.3 m grid jittered 6 cm, from 0.4 to 3.7 m ahead and
  1.5 m to either side; P16 a ramp rising 0.2 m over 0.55 m and a top platform, the cube in line with the front left
  foot (a centred 6 cm cube passes between the legs, under the trunk);
- P15 the cube's centre is in line with the front left foot as well: a smoke try of z on spare body 6100 showed a
  centred 15 cm cube passing between the legs under the trunk, untouched (changed before any test-body try);
- P8 turns left at the network's full trained rate (z 1.0 rad/s, GB 1.5 rad/s); "turned" is the unwrapped yaw;
- P12 "right side" is roll +90 (right side down, left side up); P13 "upside down" is the trunk's up axis more than
  120 degrees from vertical; "lie for 2 s" and "upside down for 1 s" count samples in that phase;
- P14 drops the trunk centre from 0.5 m in a uniformly random orientation, joints at the stand pose;
- P17 the target is 12 cm ahead of the front left hip and 10 cm above the standing foot tip, in the trunk frame,
  held for a continuous 1.5 s with the three other lower legs touching the ground;
- P18 shoves are lateral 0.5 m/s velocity kicks at 2, 4 and 6 s (left, right, left);
- P19 speed is the travel along the start heading from 2 s to 6 s over 4 s; a foot is loaded when its lower leg
  touches the ground;
- "travelled" is the trunk's horizontal distance from where the program began; heights are trunk-centre heights
  above the ground straight below (floor and static geometry), as shares of the body's standing height;
- each network steps at its own default frequency: z at 2.2 Hz (its walking setting), GB at 2 + 1.2 x speed Hz within
  1.5 to 3.6 (its training rule; GB first had z's 2.2 Hz, changed after z's test-body map, before any GB candidate);
- every program that moves the trunk (forward or sideways) holds the heading the program began with through the
  network's own turn input: turn rate = 1.5 x heading error, within 0.8 rad/s (gen_core's gains), for z and GB alike.
  Added after z's development run, where open-loop walking drifted off the start heading.

usage:
  python tools/probes.py run --net z|gb:CKPT.npz --bodies 6100-6111 [--probes P1,P3] [--tries 4] [--workers 6]
                                --out FILE.jsonl
  python tools/probes.py summary FILE.jsonl [FILE.jsonl ...]
  python tools/probes.py gif --net ... --body B --probe P1 --variant 10 --try K --out FILE.gif
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

LEGS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LEGS_DIR)
import eval_policy as E                                                      # noqa: E402
import gb_world as GW                                                        # noqa: E402
from legs_core import ASCALE, DECIM, DT_CTRL, G, LEGS, foot_state, leg_phases, mlp, observe   # noqa: E402

Z_PATH = os.path.join(LEGS_DIR, "nets", "z.npz")
X_E = 0.45
SETTLE_S = 1.0
WALK = 0.3
F_WALK = 2.2
Z_GAIT = dict(duty=0.65, swing=0.15)
Z_YAW_MAX, GB_WZ_MAX = 1.0, 1.5
K_HEAD, YAW_HOLD = 1.5, 0.8
SIDE_LIM, PITCH_LIM, UPSIDE = math.sin(math.radians(75.0)), math.sin(math.radians(80.0)), -0.2

# probe -> variants; each variant: dict passed to the builder.  "z": False where z has no input (counts 0)
PROBES = {
    "P1": [{"v": a} for a in (10, 20, 30, 35)],
    "P2": [{"v": a} for a in (10, 20, 30, 35)],
    "P3": [{"v": h} for h in (5, 10, 15)],
    "P4": [{"v": h} for h in (5, 10, 15)],
    "P5": [{"v": "pit"}],
    "P6": [{"v": "rough"}],
    "P7": [{"v": "left"}, {"v": "right"}],
    "P8": [{"v": 180}],
    "P9": [{"v": 0.6}],
    "P10": [{"v": 0.65}],
    "P11": [{"v": "pitch+20"}, {"v": "pitch-20"}, {"v": "roll+20"}, {"v": "roll-20"}],
    "P12": [{"v": "right"}],
    "P13": [{"v": "back"}],
    "P14": [{"v": "falls"}],
    "P15": [{"v": m} for m in (0.5, 1.0, 2.0)],
    "P16": [{"v": "ramp"}],
    "P17": [{"v": "FL"}],
    "P18": [{"v": "shoves"}],
    "P19": [{"v": s} for s in (0.3, 0.675)],
}
Z_NO_INPUT = {"P7", "P9", "P10", "P11", "P12", "P13", "P17"}
FALL_OK = {"P12", "P13", "P14"}


# ---------------------------------------------------------------- geometry
def _qy(a):
    return (math.cos(a / 2), 0.0, math.sin(a / 2), 0.0)


def _qz(b):
    return (math.cos(b / 2), 0.0, 0.0, math.sin(b / 2))


def _qmul(p, q):
    a1, b1, c1, d1 = p
    a2, b2, c2, d2 = q
    return (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
            a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2)


def incline(name, x0, z0, alpha, length, up=True, half_w=5.0, t=0.05):
    """A plank whose top face starts at (x0, z0) and runs along +x, rising (up) or falling at alpha radians."""
    s = 1.0 if up else -1.0
    xa = (math.cos(alpha), 0.0, s * math.sin(alpha))
    za = (-s * math.sin(alpha), 0.0, math.cos(alpha))
    hl = length / 2
    c = tuple((x0, 0.0, z0)[i] + hl * xa[i] - t * za[i] for i in range(3))
    return (name, (hl, half_w, t), c, _qy(-s * alpha))


def block(name, x_lo, x_hi, top, half_w=5.0, y=0.0):
    return (name, ((x_hi - x_lo) / 2, half_w, top / 2), ((x_lo + x_hi) / 2, y, top / 2), (1.0, 0.0, 0.0, 0.0))


def scene(probe, var, rng, body):
    """Static boxes, loose objects, the start height and numbers the pass rule needs."""
    v = var["v"]
    boxes, objs, spawn, info = [], [], 0.0, {}
    if probe == "P1":
        a = math.radians(v)
        boxes.append(incline("slope", X_E, 0.0, a, 4.0, up=True))
        info.update(alpha=a)
    elif probe == "P2":
        a = math.radians(v)
        H = 3.0 * math.sin(a)
        boxes.append(block("plateau", -2.5, X_E, H))
        boxes.append(incline("slope", X_E, H, a, 3.0, up=False))
        spawn = H
        info.update(alpha=a, H=H)
    elif probe == "P3":
        boxes.append(block("step", X_E, X_E + 4.0, v / 100.0))
    elif probe == "P4":
        boxes.append(block("ledge", -2.5, X_E, v / 100.0))
        spawn = v / 100.0
    elif probe == "P5":
        H, a, bot = 0.15, math.radians(30.0), 0.5
        run = H / math.tan(a)
        far = X_E + 2 * run + bot
        boxes += [block("near", -2.5, X_E, H), incline("down", X_E, H, a, 0.6, up=False),
                  incline("up", far - 0.6 * math.cos(a), H - 0.6 * math.sin(a), a, 0.6, up=True),
                  block("far", far, far + 3.0, H)]
        spawn = H
        info.update(bottom=(X_E + run, X_E + run + bot), far=far)
    elif probe == "P6":
        k = 0
        for gx in np.arange(0.4, 3.71, 0.3):
            for gy in np.arange(-1.5, 1.51, 0.3):
                x_, y_ = gx + rng.uniform(-0.06, 0.06), gy + rng.uniform(-0.06, 0.06)
                top = rng.uniform(0.01, 0.04)
                boxes.append((f"bump{k}", (0.1, 0.1, 0.03), (x_, y_, top - 0.03), _qz(rng.uniform(0, 2 * math.pi))))
                k += 1
    elif probe == "P15":
        objs.append(("box", "box", (0.075, 0.075, 0.075), float(v), (X_E + 0.075, body["tip0_xy"][0][1], 0.0755)))
    elif probe == "P16":
        H, a = 0.2, math.radians(20.0)
        x_r = 0.6
        x_p = x_r + H / math.tan(a)
        boxes += [incline("ramp", x_r, 0.0, a, H / math.sin(a), up=True), block("top", x_p, x_p + 3.0, H)]
        objs.append(("cube", "box", (0.03, 0.03, 0.03), 0.2, (X_E, body["tip0_xy"][0][1], 0.0305)))
        info.update(x_p=x_p, H=H)
    return boxes, objs, spawn, info


def world_xml(xml, boxes, objs):
    parts = []
    for nm, hs, c, q in boxes:
        parts.append(f'<geom name="k_{nm}" type="box" size="{hs[0]} {hs[1]} {hs[2]}" pos="{c[0]} {c[1]} {c[2]}" '
                     f'quat="{q[0]} {q[1]} {q[2]} {q[3]}" rgba=".55 .5 .45 1"/>')
    for nm, typ, size, mass, pos in objs:
        sz = " ".join(str(s) for s in size)
        parts.append(f'<body name="o_{nm}" pos="{pos[0]} {pos[1]} {pos[2]}"><freejoint name="o_{nm}_free"/>'
                     f'<geom name="o_{nm}" type="{typ}" size="{sz}" mass="{mass}" rgba=".85 .45 .2 1"/></body>')
    assert xml.count("</worldbody>") == 1
    return xml.replace("</worldbody>", "\n".join(parts) + "\n</worldbody>")


# ---------------------------------------------------------------- bodies and networks
_BODY = {}


def body(seed):
    """The settled stance moved to the origin facing +x, plus what the probes measure against."""
    if seed not in _BODY:
        import mujoco
        xml, p, c, q0, z_st = E.body(seed)
        q = np.asarray(q0, float).copy()
        w, x, y, z = q[3:7]
        yaw0 = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        q[0:2] = 0.0
        q[3:7] = _qmul(_qz(-yaw0), tuple(q[3:7]))
        m = E.mj_model(xml)
        d = mujoco.MjData(m)
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        Rb = d.xmat[1].reshape(3, 3)
        tip, _ = foot_state(np, d.geom_xpos[None], d.geom_xmat.reshape(1, -1, 3, 3), c["feet"], c["foot_hl"][None],
                            c["foot_r"][None])
        tip_b = (tip[0] - d.xpos[1][None]) @ Rb
        hip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fl_hip")
        hip_b = (d.xpos[hip] - d.xpos[1]) @ Rb
        _BODY[seed] = {"xml": xml, "p": p, "c": c, "q": q, "z_st": float(z_st), "s_scale": math.sqrt(G * z_st),
                       "tip0_b": tip_b, "tip0_xy": tip[0][:, :2], "hip_fl_b": hip_b}
    return _BODY[seed]


class ZNet:
    name = "z"

    def __init__(self):
        self.pol = E.load_policy(Z_PATH)

    def reset(self):
        self.phase, self.a_prev = 0.0, np.zeros(12)

    def has_input(self, probe):
        return probe not in Z_NO_INPUT

    def command(self, sp, b):
        wz = sp.get("wz", 0.0)
        if wz == "max":
            wz = Z_YAW_MAX
        return E.make_cmd("trot", sp.get("v", 0.0) / b["s_scale"], F_WALK, Z_GAIT["duty"], Z_GAIT["swing"],
                          yaw=float(wz))

    def act(self, d, cmd, b):
        cmd_t = E.fit_cmd(self.pol, cmd)
        R = d.xmat[1].reshape(1, 3, 3)
        phi = leg_phases(np, np.asarray([self.phase]), cmd_t[None])
        obs = observe(np, R, d.qpos[None, :19], d.qvel[None, :18], self.a_prev[None], phi, cmd_t[None],
                      b["c"]["desc"][None], np.asarray([b["s_scale"]]))
        a = E.act(self.pol, obs[0])
        self.phase = (self.phase + float(cmd_t[1]) * DT_CTRL) % 1.0
        self.a_prev = a
        return ASCALE * a


class GBNet:
    name = "gb"

    def __init__(self, path):
        self.pol = E.load_policy(path)
        assert len(self.pol["mean"]) == GW.GB_OBS_DIM, len(self.pol["mean"])

    def reset(self):
        self.phase, self.a_prev = 0.0, np.zeros(12)

    def has_input(self, probe):
        return True

    def command(self, sp, b):
        wz = sp.get("wz", 0.0)
        if wz == "max":
            wz = GB_WZ_MAX
        u = GW.up_target(sp.get("pitch", 0.0), sp.get("roll", 0.0))
        p, onehot = np.zeros(3), np.zeros(4)
        if "reach" in sp:
            leg, p = sp["reach"]
            onehot[leg] = 1.0
        speed = min(1.0, math.hypot(sp.get("v", 0.0), sp.get("vy", 0.0)))
        f = sp.get("f", float(np.clip(2.0 + 1.2 * speed, 1.5, 3.6)))      # GB's own default
        return np.asarray([sp.get("v", 0.0), sp.get("vy", 0.0), float(wz), sp.get("h", 1.0), *u, *p, *onehot, f],
                          np.float64)

    def act(self, d, cmd, b):
        obs = GW.gb_actor_obs(np, d.qpos[None, :19], d.qvel[None, :18], self.a_prev[None], np.asarray([self.phase]),
                              cmd[None], b["c"]["desc"][None], np.asarray([b["s_scale"]]))
        x = np.clip((obs[0] - self.pol["mean"]) / self.pol["std"], -10.0, 10.0)
        a = np.clip(mlp(np, self.pol["layers"], x), -GW.GB_ACLIP, GW.GB_ACLIP)
        self.phase = (self.phase + float(cmd[14]) * DT_CTRL) % 1.0
        self.a_prev = a
        return ASCALE * a


def make_net(spec):
    return ZNet() if spec == "z" else GBNet(spec.split(":", 1)[1])


# ---------------------------------------------------------------- programs
def program(probe, var, b):
    """[(seconds, command spec)], shoves [(t, dvy)]"""
    v = var["v"]
    walk = {"v": WALK}
    if probe in ("P1", "P2", "P5", "P16"):
        T = 10.0 if probe == "P16" else 12.0
        return [(T, walk)], []
    if probe in ("P3", "P4", "P18"):
        return [(8.0, walk)], ([(2.0, 0.5), (4.0, -0.5), (6.0, 0.5)] if probe == "P18" else [])
    if probe == "P6":
        return [(10.0, walk)], []
    if probe == "P7":
        return [(4.0, {"vy": 0.25 if v == "left" else -0.25})], []
    if probe == "P8":
        return [(6.0, {"wz": "max"})], []
    if probe == "P9":
        return [(3.0, {"h": v})], []
    if probe == "P10":
        return [(6.0, {"v": WALK, "h": v})], []
    if probe == "P11":
        ax, ang = v[:-3], float(v[-3:])
        return [(3.0, {ax: ang})], []
    if probe == "P12":
        return [(4.0, {"roll": 90.0}), (5.0, {})], []
    if probe == "P13":
        return [(5.0, {"roll": 180.0}), (6.0, {})], []
    if probe == "P14":
        return [(6.0, {})], []
    if probe == "P15":
        return [(6.0, walk)], []
    if probe == "P17":
        tgt = np.asarray([b["hip_fl_b"][0] + 0.12, b["tip0_b"][0][1], b["tip0_b"][0][2] + 0.10])
        return [(3.0, {"reach": (0, tgt)})], []
    if probe == "P19":
        return [(6.0, {"v": float(v)})], []
    raise ValueError(probe)


def try_seed(probe, vi, seed, k):
    return 7919 * seed + 104729 * k + 31 * int(probe[1:]) + vi


# ---------------------------------------------------------------- one try
def run_try(net, probe, vi, seed, k, frames=None):
    import mujoco
    var = PROBES[probe][vi]
    b = body(seed)
    rng = np.random.default_rng(try_seed(probe, vi, seed, k))
    boxes, objs, spawn, info = scene(probe, var, rng, b)
    m = GW.gb_model(world_xml(b["xml"], boxes, objs))
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    q = b["q"].copy()
    if probe == "P14":
        qr = rng.normal(size=4)
        q[3:7] = qr / np.linalg.norm(qr)
        q[2] = 0.5
    else:
        dx, dy, dh = rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), math.radians(rng.uniform(-3.0, 3.0))
        q[0], q[1] = dx, dy
        q[3:7] = _qmul(_qz(dh), tuple(q[3:7]))
        q[2] += spawn
    d.qpos[:19] = q
    mujoco.mj_forward(m, d)
    c = b["c"]
    kp, kd, tau = c["kp"], c["kd"], c["tau"]
    feet_g = set(int(g) for g in c["feet"])
    ground = set(g for g in range(m.ngeom) if int(m.geom_contype[g]) == 1)
    obj_q = {nm: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"o_{nm}_free")])
             for nm, *_ in objs}
    net.reset()
    grp = np.asarray([0, 0, 0, 1, 0, 0], np.uint8)
    gid = np.zeros(1, np.int32)

    def height():
        dist = mujoco.mj_ray(m, d, d.xpos[1], np.asarray([0.0, 0.0, -1.0]), grp, 1, -1, gid)
        return (dist if dist >= 0 else 9.0) / b["z_st"]

    def feet_down():
        out = np.zeros(4, bool)
        for i in range(d.ncon):
            con = d.contact[i]
            if con.dist > 0.005:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            for j, fg in enumerate(c["feet"]):
                if (g1 == fg and g2 in ground) or (g2 == fg and g1 in ground):
                    out[j] = True
        return out

    def broke():
        return d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0 or not np.all(np.isfinite(d.qpos))

    def fell(R):
        return abs(R[2, 1]) > SIDE_LIM or abs(R[2, 0]) > PITCH_LIM or R[2, 2] < UPSIDE

    stand = net.command({}, b)
    rec = {"t": [], "x": [], "R": [], "h": [], "tip_b": [], "down": [], "obj": {nm: [] for nm in obj_q}}
    why = None
    t = 0.0
    segs, shoves = program(probe, var, b)
    allow_fall = probe in FALL_OK
    if probe != "P14":
        for _ in range(int(round(SETTLE_S / DT_CTRL))):
            tgt = net.act(d, stand, b)
            for _ in range(DECIM):
                d.ctrl[:] = np.clip(kp * (tgt - d.qpos[7:19]) - kd * d.qvel[6:18], -tau, tau)
                mujoco.mj_step(m, d)
            if broke():
                return {"pass": False, "why": "physics broke while standing"}
            if fell(d.xmat[1].reshape(3, 3)):
                return {"pass": False, "why": "fell while standing"}
            if frames is not None:
                frames(m, d)
    shove_i = 0
    yaw0 = _yaw(d.xmat[1].reshape(3, 3))
    for T, sp in segs:
        cmd = net.command(sp, b)
        hold = ("v" in sp or "vy" in sp) and "wz" not in sp
        for _ in range(int(round(T / DT_CTRL))):
            if hold:
                err = _yaw(d.xmat[1].reshape(3, 3)) - yaw0
                err = math.atan2(math.sin(err), math.cos(err))
                cmd = net.command(dict(sp, wz=float(np.clip(-K_HEAD * err, -YAW_HOLD, YAW_HOLD))), b)
            if shove_i < len(shoves) and t >= shoves[shove_i][0] - 1e-9:
                d.qvel[1] += shoves[shove_i][1]          # the start frame's y is the world's y
                shove_i += 1
            tgt = net.act(d, cmd, b)
            for _ in range(DECIM):
                d.ctrl[:] = np.clip(kp * (tgt - d.qpos[7:19]) - kd * d.qvel[6:18], -tau, tau)
                mujoco.mj_step(m, d)
            t += DT_CTRL
            R = d.xmat[1].reshape(3, 3).copy()
            rec["t"].append(t)
            rec["x"].append(d.xpos[1].copy())
            rec["R"].append(R)
            rec["h"].append(height())
            tip, _ = foot_state(np, d.geom_xpos[None], d.geom_xmat.reshape(1, -1, 3, 3), c["feet"],
                                c["foot_hl"][None], c["foot_r"][None])
            rec["tip_b"].append((tip[0] - d.xpos[1][None]) @ R)
            rec.setdefault("tip_w", []).append(tip[0].copy())
            rec["down"].append(feet_down())
            for nm, qa in obj_q.items():
                rec["obj"][nm].append(d.qpos[qa:qa + 3].copy())
            if frames is not None:
                frames(m, d)
            if broke():
                why = "physics broke"
                break
            if not allow_fall and fell(R):
                why = f"fell at {t:.2f} s"
                break
        if why:
            break
    if why:
        return {"pass": False, "why": why}
    return judge(probe, var, rec, info, b, segs)


def _arr(rec):
    return {k: (np.asarray(v) if k != "obj" else {n: np.asarray(x) for n, x in v.items()}) for k, v in rec.items()}


def _yaw(R):
    return math.atan2(R[1, 0], R[0, 0])


def _unwrapped_yaw(Rs):
    y = np.unwrap(np.asarray([_yaw(R) for R in Rs]))
    return y - y[0]


def _upright_end(r, n_last):
    tilt = np.degrees(np.arccos(np.clip(r["R"][-n_last:, 2, 2], -1.0, 1.0)))
    return bool(np.all(tilt <= 20.0) and np.all(r["h"][-n_last:] >= 0.75)), float(tilt.max()), \
        float(r["h"][-n_last:].min())


def judge(probe, var, rec, info, b, segs):
    r = _arr(rec)
    v = var["v"]
    x = r["x"]
    n2 = int(round(2.0 / DT_CTRL))
    trav = float(np.linalg.norm(x[-1, :2] - x[0, :2]))
    out = {"travelled": round(trav, 3)}
    if probe == "P1":
        a = info["alpha"]
        s = (x[-1, 0] - X_E) * math.cos(a) + x[-1, 2] * math.sin(a)
        out.update(along=round(float(s), 3), ok=bool(s >= 1.5))
    elif probe == "P2":
        a, H = info["alpha"], info["H"]
        s = (x[-1, 0] - X_E) * math.cos(a) - (x[-1, 2] - H) * math.sin(a)
        out.update(along=round(float(s), 3), ok=bool(s >= 1.5))
    elif probe in ("P3", "P4"):
        fx = r["tip_w"][-1, :, 0]
        out.update(feet_x=[round(float(f), 3) for f in fx], ok=bool(np.all(fx > X_E + 0.01)))
    elif probe == "P5":
        lo, hi = info["bottom"]
        over = bool(np.any((x[:, 0] >= lo) & (x[:, 0] <= hi)))
        out.update(over_bottom=over, end_x=round(float(x[-1, 0]), 3), ok=bool(over and x[-1, 0] > info["far"]))
    elif probe == "P6":
        out.update(ok=bool(trav >= 2.5))
    elif probe == "P7":
        dy = float(x[-1, 1] - x[0, 1])
        dh = math.degrees(abs(math.atan2(math.sin(_yaw(r["R"][-1]) - _yaw(r["R"][0])),
                                         math.cos(_yaw(r["R"][-1]) - _yaw(r["R"][0])))))
        want = 1.0 if v == "left" else -1.0
        out.update(dy=round(dy, 3), heading_deg=round(dh, 1), ok=bool(want * dy >= 0.6 and dh <= 15.0))
    elif probe == "P8":
        turned = math.degrees(float(_unwrapped_yaw(r["R"])[-1]))
        out.update(turned_deg=round(turned, 1), ok=bool(turned >= 150.0 and trav <= 0.3))
    elif probe == "P9":
        h = r["h"][-n2:]
        out.update(h_min=round(float(h.min()), 3), h_max=round(float(h.max()), 3),
                   ok=bool(np.all((h >= 0.5) & (h <= 0.7))))
    elif probe == "P10":
        hm = float(r["h"].mean())
        out.update(h_mean=round(hm, 3), ok=bool(trav >= 0.8 and 0.55 <= hm <= 0.75))
    elif probe == "P11":
        ax, ang = v[:-3], float(v[-3:])
        u = np.asarray(GW.up_target(ang if ax == "pitch" else 0.0, ang if ax == "roll" else 0.0))
        up_b = r["R"][-n2:, 2, :]
        err = np.degrees(np.arccos(np.clip(up_b @ u, -1.0, 1.0)))
        out.update(err_max_deg=round(float(err.max()), 1), ok=bool(np.all(err <= 7.0)))
    elif probe == "P12":
        n_lie = int(round(segs[0][0] / DT_CTRL))
        roll = np.degrees(np.arctan2(r["R"][:n_lie, 2, 1], r["R"][:n_lie, 2, 2]))
        lie_s = float(np.sum((roll >= 70.0) & (roll <= 110.0)) * DT_CTRL)
        up, tmax, hmin = _upright_end(r, n2)
        out.update(lie_s=round(lie_s, 2), end_tilt_max=round(tmax, 1), end_h_min=round(hmin, 3),
                   ok=bool(lie_s >= 2.0 and up))
    elif probe == "P13":
        n_back = int(round(segs[0][0] / DT_CTRL))
        back_s = float(np.sum(r["R"][:n_back, 2, 2] < -0.5) * DT_CTRL)
        up, tmax, hmin = _upright_end(r, n2)
        out.update(back_s=round(back_s, 2), end_tilt_max=round(tmax, 1), end_h_min=round(hmin, 3),
                   ok=bool(back_s >= 1.0 and up))
    elif probe == "P14":
        up, tmax, hmin = _upright_end(r, n2)
        out.update(end_tilt_max=round(tmax, 1), end_h_min=round(hmin, 3), ok=up)
    elif probe == "P15":
        o = r["obj"]["box"]
        moved = float(o[-1, 0] - o[0, 0])
        out.update(box_dx=round(moved, 3), ok=bool(moved >= 0.8))
    elif probe == "P16":
        o = r["obj"]["cube"]
        out.update(cube_end=[round(float(z_), 3) for z_ in o[-1]],
                   ok=bool(o[-1, 0] >= info["x_p"] + 0.03 and o[-1, 2] >= info["H"] + 0.02))
    elif probe == "P17":
        tgt = segs[0][1]["reach"][1]
        err = np.linalg.norm(r["tip_b"][:, 0, :] - tgt[None], axis=1)
        good = (err <= 0.03) & np.all(r["down"][:, 1:], axis=1)
        best = run_ = 0
        for g in good:
            run_ = run_ + 1 if g else 0
            best = max(best, run_)
        out.update(err_min=round(float(err.min()), 3), best_hold_s=round(best * DT_CTRL, 2),
                   ok=bool(best * DT_CTRL >= 1.5 - 1e-9))
    elif probe == "P18":
        out.update(ok=bool(trav >= 1.5))
    elif probe == "P19":
        i2 = int(round(2.0 / DT_CTRL)) - 1
        h0 = _yaw(r["R"][0])
        dirv = np.asarray([math.cos(h0), math.sin(h0)])
        speed = float((x[-1, :2] - x[i2, :2]) @ dirv / (r["t"][-1] - r["t"][i2]))
        dh = math.degrees(abs(math.atan2(math.sin(_yaw(r["R"][-1]) - h0), math.cos(_yaw(r["R"][-1]) - h0))))
        load = r["down"].mean(0)
        out.update(speed=round(speed, 3), heading_deg=round(dh, 1), load=[round(float(z_), 2) for z_ in load],
                   ok=bool(abs(speed - float(v)) <= 0.2 * float(v) and dh <= 15.0 and np.all(load >= 0.15)))
    ok = out.pop("ok")
    return {"pass": bool(ok), "why": None if ok else "pass rule not met", **out}


# ---------------------------------------------------------------- runner
def tries_of(probe, n):
    return 16 if probe == "P14" else n


def _job(args):
    net_spec, probe, vi, seed, k = args
    net = _job.nets.get(net_spec)
    if net is None:
        net = _job.nets[net_spec] = make_net(net_spec)
    t0 = time.time()
    try:
        res = run_try(net, probe, vi, seed, k)
    except Exception as ex:                                  # a broken try is a failed try, and it is reported
        res = {"pass": False, "why": f"error: {type(ex).__name__}: {ex}"}
    return {"net": net_spec, "probe": probe, "variant": PROBES[probe][vi]["v"], "vi": vi, "body": seed, "try": k,
            "sec": round(time.time() - t0, 2), **res}


_job.nets = {}


def parse_bodies(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b_ = part.split("-")
            out += list(range(int(a), int(b_) + 1))
        else:
            out.append(int(part))
    return out


def cmd_run(a):
    from multiprocessing import Pool
    net0 = make_net(a.net)
    probes = a.probes.split(",") if a.probes else list(PROBES)
    jobs = []
    for probe in probes:
        if not net0.has_input(probe):
            continue
        for vi in range(len(PROBES[probe])):
            for seed in parse_bodies(a.bodies):
                for k in range(tries_of(probe, a.tries)):
                    jobs.append((a.net, probe, vi, seed, k))
    print(f"{len(jobs)} tries, {a.workers} workers -> {a.out}", flush=True)
    t0 = time.time()
    n = 0
    with open(a.out, "a") as fh, Pool(a.workers) as pool:
        for row in pool.imap_unordered(_job, jobs, chunksize=2):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            if n % 200 == 0:
                print(f"  {n}/{len(jobs)} in {time.time() - t0:.0f}s", flush=True)
    print(f"done {n} tries in {time.time() - t0:.0f}s", flush=True)


def cmd_summary(a):
    rows = [json.loads(ln) for f in a.files for ln in open(f)]
    nets = sorted({r["net"] for r in rows})
    for net in nets:
        print(f"== {net}")
        tot = 0
        for probe in PROBES:
            for vi, var in enumerate(PROBES[probe]):
                rs = [r for r in rows if r["net"] == net and r["probe"] == probe and r["vi"] == vi]
                if not rs:
                    continue
                p = sum(r["pass"] for r in rs)
                tot += p
                whys = {}
                for r in rs:
                    if not r["pass"]:
                        whys[r["why"].split(" at ")[0]] = whys.get(r["why"].split(" at ")[0], 0) + 1
                print(f"  {probe:4s} {str(var['v']):9s} {p:3d}/{len(rs):3d}   {whys}")
        print(f"  total passes {tot}")


def cmd_gif(a):
    import mujoco
    from PIL import Image
    net = make_net(a.net)
    probe = a.probe
    vi = [str(v["v"]) for v in PROBES[probe]].index(str(a.variant))
    imgs = []
    st = {"r": None, "n": 0}
    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = opt.geomgroup[4] = 1

    def grab(m, d):
        st["n"] += 1
        if st["n"] % 2:
            return
        if st["r"] is None:
            st["r"] = mujoco.Renderer(m, 240, 320)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = d.xpos[1]
        cam.distance, cam.azimuth, cam.elevation = 1.6, 120.0, -20.0
        st["r"].update_scene(d, cam, opt)
        imgs.append(Image.fromarray(st["r"].render()))

    res = run_try(net, probe, vi, a.body, a.try_, frames=grab)
    imgs[0].save(a.out, save_all=True, append_images=imgs[1:], duration=40, loop=0)
    print(json.dumps(res), f"-> {a.out} ({len(imgs)} frames)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--net", required=True)
    r.add_argument("--bodies", required=True)
    r.add_argument("--probes", default="")
    r.add_argument("--tries", type=int, default=4)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    g = sub.add_parser("gif")
    g.add_argument("--net", required=True)
    g.add_argument("--body", type=int, required=True)
    g.add_argument("--probe", required=True)
    g.add_argument("--variant", required=True)
    g.add_argument("--try", dest="try_", type=int, default=0)
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary, "gif": cmd_gif}[a.cmd](a)


if __name__ == "__main__":
    main()
