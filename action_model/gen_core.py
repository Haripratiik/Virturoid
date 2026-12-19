"""Any room, any skill program, one recorded try. Nothing in this file knows any one action.

ROOM and RECORD: heldout/spec.md. A PROGRAM is a list of segments run one after another from standing still:
  {"kind": "gait", "T": s, "gait": "trot"|"walk"|"pace"|"bound"|"pronk", "v": m/s, "f": Hz, "duty": 0..1,
   "swing": s, "turn": {...} (optional), "stop_within": m (optional), "lower": {"front": [a, h, k], "hind": [a, h, k]}}
      the locked network walks with this command. turn: {"toward": [x, y]} a point in the start frame,
      {"toward_object": name, "offset": [dx, dy]} an object's current centre plus an offset (start-frame axes),
      {"heading": deg} (start frame), or {"yaw_rate": deg/s}; default: keep the heading the segment began with.
      stop_within: end the segment early once the trunk centre is this close to the toward-point. lower: joint
      offsets (radians, in body words below) added to the network's joint targets for the whole segment.
  {"kind": "pose", "T": s, "ramp": s, "front": [a, h, k], "hind": [a, h, k]}  or  "legs": {"FL": [a, h, k], ...}
      no network: every joint moves in a straight line from where it is to its target over ramp seconds, then holds.
  {"kind": "stand", "T": s}  the network standing still (a gait with v = 0).
  {"kind": "repeat", "n": count, "segments": [...]}  the listed gait, pose or stand segments run n times in a row
      (1 to 40); a free number inside is one number shared by every repetition.
Body words per leg: a = abd_out (+ swings the foot away from the body's midline), h = hip_fwd (+ swings the foot
forward), k = knee_fold (+ folds the knee, bringing the foot toward the hip). 0, 0, 0 is about the standing pose.
The signs are measured on each body's own model (semantic_signs), so the same words mean the same on any body.
After the last segment: a pose is held, anything else stands still with the network, for END_S seconds.
A try FALLS (and ends) when the trunk rolls past 75 degrees onto its side, pitches past 80 degrees onto its nose or its
tail, turns upside down, or the physics breaks down.
Any number may be written {"lo": a, "hi": b} (optionally "init"): a FREE number for the search (gen_search).

VERSION 4 is on only when the environment variable VRT_GEN_V4 is 1; otherwise every try runs
exactly as before. Version 4 changes three things:
  - a gait segment's "v" is m/s, as written above. Before, it went straight into the network's dimensionless speed
    input (speed / sqrt(g x standing height)), so programs walked about 1.3 to 1.6 times faster than written;
  - the thighs touch the ground and objects too, as in the general body network's training;
  - a new segment kind, run by the general body network GB (checkpoint VRT_GB_CKPT):
  {"kind": "body", "T": s, "v": m/s, "vy": m/s (+ left), "height": share of standing height, "pitch": deg (+ nose
   up), "roll": deg (+ left side up), "foot": {"leg": "FL", "point": [x, y, z]}, "f": Hz, "turn": {...},
   "stop_within": m}
      GB moves the trunk at these speeds, with the trunk at this height and tilt. "foot" moves one foot to a
      point in the trunk's frame (x forward, y left, z up, metres), measured from where that foot stands. "turn" and
      "stop_within" work as for a gait segment. After a last body segment, GB holds that posture standing still for
      END_S seconds.

VERSION 5 (in development) is on only when VRT_GEN_V5 is 1 as well. VRT_GB_CKPT is then a GB-O
checkpoint: the body network with a fifth command, moving one free object. Each of its steps also sees one object
(its position and velocity in the trunk's frame and its size): the driven object in a drive segment, otherwise the
nearest free object within 4 m. The object's state is read from the simulator. A new segment kind:
  {"kind": "drive", "T": s, "object": name, "to": [x, y] or "v": [vx, vy], "speed": m/s, "stop_within": m}
      GB-O moves that free object: toward the point "to" (start frame) at "speed" (0.05 to 0.5 m/s, default 0.3),
      slowing inside 0.2 m, or at the fixed velocity "v" (start frame, at most 0.5 m/s; [0, 0] keeps it still or
      stops it). stop_within ends the segment once the object's centre is that close to "to". After a last drive
      segment, GB-O stands still for END_S seconds."""
import copy
import json
import math
import os

import numpy as np

import commands as D
import eval_policy as E
import gb_world as GW
import rt_skills as K
from legs_core import ACLIP, ASCALE, DECIM, DT_CTRL, G, foot_state, leg_phases, mj_model, mlp, observe

LEGS = ("FL", "FR", "HL", "HR")
SETTLE_S = 1.0                      # standing still on the network before the command
END_S = 4.0                         # after the program
MAX_S = 30.0                        # a program's own time is capped here
SIDE_LIM = math.sin(math.radians(75.0))
PITCH_LIM = math.sin(math.radians(80.0))   # v2: standing on the nose or the tail is a fall too
MAX_REPEAT = 40
UPSIDE = -0.2
GAIT_KNOBS = {"trot": D.TROT, "walk": D.TROT, "pace": D.TROT, "bound": D.BOUND, "pronk": D.BOUND}
DEFAULT_ROLLING = 0.003
_CACHE = {}
V4 = os.environ.get("VRT_GEN_V4") == "1"
V5 = V4 and os.environ.get("VRT_GEN_V5") == "1"          # GB-O and the drive segment
DRIVE_SPEED = (0.05, 0.5)                                # m/s; GB-O's trained object speeds are 0.15 to 0.5, and 0
DRIVE_SLOW_R = 0.2                                       # m: a "to" drive slows inside this distance
SEE_R = 4.0                                              # m: GB-O sees the nearest free object within this distance
_GBO = {}
if V5:
    _GBO["GB_OBS_DIM"] = GW.GB_OBS_DIM
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gbo_world.py"), encoding="utf-8") as _fh:
        exec(compile(_fh.read(), "gbo_world.py", "exec"), _GBO)
NOFALL = V4 and os.environ.get("VRT_GEN_NOFALL") == "1"   # set D: no automatic fall stop
GB_WZ_MAX = 1.5                     # rad/s, GB's trained turn range
# GB's trained ranges; a body segment outside them is refused
BODY_RANGE = {"v": (-0.5, 1.0), "vy": (-0.5, 0.5), "height": (0.3, 1.05), "pitch": (-70.0, 70.0),
              "roll": (-180.0, 180.0), "f": (1.5, 3.6)}
_GB = {}


def _gb_pol():
    if "pol" not in _GB:
        path = os.environ.get("VRT_GB_CKPT")
        if not path:
            raise ValueError("a body segment needs the general body network: set VRT_GB_CKPT")
        _GB["pol"] = E.load_policy(path)
        want = _GBO["GBO_OBS_DIM"] if V5 else GW.GB_OBS_DIM
        assert len(_GB["pol"]["mean"]) == want, (len(_GB["pol"]["mean"]), want)
    return _GB["pol"]


# ------------------------------------------------------------------------------------------------ world
def _quat_yaw(deg):
    h = math.radians(deg) / 2.0
    return f"{math.cos(h):.6f} 0 0 {math.sin(h):.6f}"


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def _quat_obj(o, yaw):
    """v3: an object's orientation: turned by yaw about z, then tilted by "pitch" (its +x end up, positive) and
    "roll" (its +y side up, positive), degrees, as the record reads angles. Without pitch and roll: the v2 string."""
    p, r = float(o.get("pitch", 0.0)), float(o.get("roll", 0.0))
    if p == 0.0 and r == 0.0:
        return _quat_yaw(yaw)
    h, hp, hr = (math.radians(v) / 2.0 for v in (yaw, p, r))
    q = _qmul(_qmul((math.cos(h), 0.0, 0.0, math.sin(h)), (math.cos(hp), 0.0, -math.sin(hp), 0.0)),
              (math.cos(hr), math.sin(hr), 0.0, 0.0))
    return " ".join(f"{v:.6f}" for v in q)


def _shape(o):
    t = o["shape"]
    s = [float(v) for v in o["size"]]
    if t == "box":
        return "box", f"{s[0]} {s[1]} {s[2]}"
    if t == "sphere":
        return "sphere", f"{s[0]}"
    if t in ("cylinder", "capsule"):
        return t, f"{s[0]} {s[1]}"
    raise ValueError(f"object {o['name']}: unknown shape {t}")


def _rgba(o):
    c = o.get("rgba") or [0.62, 0.5, 0.35, 1.0]
    return " ".join(f"{float(v):.3f}" for v in c)


def _w(p, frame):
    """A start-frame point in the world."""
    x0, y0, h0 = frame
    c, s = math.cos(h0), math.sin(h0)
    return (x0 + c * p[0] - s * p[1], y0 + s * p[0] + c * p[1], p[2])


def _wv(v, frame):
    c, s = math.cos(frame[2]), math.sin(frame[2])
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def _object_xml(o, frame):
    name = o["name"]
    typ, size = _shape(o)
    pos = _w([float(v) for v in o["pos"]], frame)
    yaw = float(o.get("yaw", 0.0)) + math.degrees(frame[2])
    fr = float(o.get("friction", 0.8))
    free = not o.get("fixed", True) and not o.get("joint") and not o.get("visual")
    roll = float(o.get("rolling", DEFAULT_ROLLING if typ == "sphere" else 0.0))
    cond = ' condim="6"' if free and roll > 0 else ""
    fric = f'friction="{fr} 0.005 {roll}"' if cond else f'friction="{fr} 0.005 0.0001"'
    mass = f' mass="{float(o["mass"])}"' if ("mass" in o and (free or o.get("joint"))) else ""
    geom = (f'type="{typ}" size="{size}" rgba="{_rgba(o)}" {fric}{cond}{mass}')
    P = f"{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}"
    if o.get("visual") or (o.get("fixed", True) and not o.get("joint")):
        return f'<geom name="o_{name}" pos="{P}" quat="{_quat_obj(o, yaw)}" {geom}/>'
    if free:
        if not mass:
            raise ValueError(f"free object {name} needs a mass")
        return (f'<body name="o_{name}" pos="{P}" quat="{_quat_obj(o, yaw)}"><freejoint name="o_{name}_free"/>'
                f'<geom name="o_{name}" {geom}/></body>')
    j = o["joint"]
    if not mass:
        raise ValueError(f"jointed object {name} needs a mass")
    ax = _wv([float(v) for v in j["axis"]], frame)
    n = math.sqrt(sum(v * v for v in ax)) or 1.0
    ax = tuple(v / n for v in ax)
    if j["type"] == "hinge":
        anc = _w([float(v) for v in j["anchor"]], frame)
        lo, hi = (math.radians(float(v)) for v in j["range"])
    elif j["type"] == "slide":
        anc = pos
        lo, hi = (float(v) for v in j["range"])
    else:
        raise ValueError(f"object {name}: unknown joint type {j['type']}")
    off = (pos[0] - anc[0], pos[1] - anc[1], pos[2] - anc[2])
    return (f'<body name="o_{name}" pos="{anc[0]:.5f} {anc[1]:.5f} {anc[2]:.5f}">'
            f'<joint name="o_{name}_j" type="{j["type"]}" axis="{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}" '
            f'limited="true" range="{lo:.6f} {hi:.6f}" stiffness="{float(j.get("stiffness", 0.0))}" '
            f'springref="0" damping="{float(j.get("damping", 0.0))}"/>'
            f'<geom name="o_{name}" pos="{off[0]:.5f} {off[1]:.5f} {off[2]:.5f}" quat="{_quat_obj(o, yaw)}" {geom}/>'
            f'</body>')


def _yaw_of(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class World:
    """One body in one room, compiled once."""

    def __init__(self, seed, room):
        import mujoco
        self.mj = mujoco
        xml, p, c, q0, z_st = E.body(seed)
        self.seed, self.p, self.c, self.q0, self.z_st = seed, p, c, np.asarray(q0, float), float(z_st)
        self.frame = (float(q0[0]), float(q0[1]), _yaw_of(q0[3:7]))
        self.room = copy.deepcopy(room)
        objs = room.get("objects", [])
        names = [o["name"] for o in objs]
        assert len(set(names)) == len(names), "object names must be unique"
        for nm in names:
            assert nm not in ("floor", "trunk") + LEGS, f"reserved object name {nm}"
        assert xml.count("</worldbody>") == 1
        xml = xml.replace("</worldbody>", "\n".join(_object_xml(o, self.frame) for o in objs) + "\n</worldbody>")
        m = mj_model(xml)
        if V4:                                     # v4: the thighs touch the ground and objects (gb_world's bits)
            for g in range(m.ngeom):
                bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
                if bn.endswith("_hip"):
                    m.geom_contype[g], m.geom_conaffinity[g], m.geom_condim[g] = 2, 1, 3
        self.m = m
        self.obj = {o["name"]: o for o in objs}
        self.label = {}                            # geom -> "trunk" / "FL".. / object name / "floor"
        for g in range(m.ngeom):
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
            if gname.startswith("o_"):
                o = self.obj[gname[2:]]
                if o.get("visual"):
                    m.geom_contype[g], m.geom_conaffinity[g] = 0, 0
                elif not o.get("fixed", True) and not o.get("joint"):
                    m.geom_contype[g], m.geom_conaffinity[g] = 3, 3         # free: floor, robot, each other
                else:
                    m.geom_contype[g], m.geom_conaffinity[g] = 1, 2         # the floor's bits
                self.label[g] = gname[2:]
            elif gname == "floor":
                self.label[g] = "floor"
            elif bname == "torso":
                self.label[g] = "trunk"
            elif bname.endswith("_knee"):
                self.label[g] = bname[:2].upper()
        self.robot_root = int(m.body_rootid[m.jnt_bodyid[0]])
        self.torso_g = [g for g in range(m.ngeom) if self.label.get(g) == "trunk"][0]
        self.foot_g = {L: [g for g in range(m.ngeom) if self.label.get(g) == L][0] for L in LEGS}
        self.nq_r, self.nv_r = 7 + m.nu, 6 + m.nu
        self.jlo = np.asarray([m.jnt_range[j, 0] for j in range(1, 1 + m.nu)])
        self.jhi = np.asarray([m.jnt_range[j, 1] for j in range(1, 1 + m.nu)])
        self.ojoint = {}                           # name -> (qpos address, type)
        self.obody = {}
        for nm, o in self.obj.items():
            if o.get("visual"):
                continue
            self.obody[nm] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"o_{nm}") if \
                (o.get("joint") or not o.get("fixed", True)) else None
            if o.get("joint"):
                j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"o_{nm}_j")
                self.ojoint[nm] = (int(m.jnt_qposadr[j]), o["joint"]["type"])
        self.ogeom = {nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"o_{nm}") for nm in self.obj}
        self.ofree = {}                            # v3: free objects (qpos, dof address), held until the command
        for nm, o in self.obj.items():
            if not o.get("visual") and not o.get("fixed", True) and not o.get("joint"):
                j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"o_{nm}_free")
                self.ofree[nm] = (int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]))
        self.signs = semantic_signs(self)
        if V4:                                     # where each foot stands, in the trunk's frame (GB's foot input)
            dd = mujoco.MjData(m)
            dd.qpos[:len(self.q0)] = self.q0
            mujoco.mj_forward(m, dd)
            tp, _ = foot_state(np, dd.geom_xpos[None], dd.geom_xmat.reshape(1, -1, 3, 3), self.c["feet"],
                               np.asarray(self.c["foot_hl"])[None], np.asarray(self.c["foot_r"])[None])
            self.tip0_b = (tp[0] - dd.xpos[1][None]) @ dd.xmat[1].reshape(3, 3)

    # start-frame pose of a world point / rotation
    def to_start(self, xyz):
        x0, y0, h0 = self.frame
        c, s = math.cos(h0), math.sin(h0)
        dx, dy = xyz[0] - x0, xyz[1] - y0
        return c * dx + s * dy, -s * dx + c * dy, float(xyz[2])

    def angles(self, R):
        """roll (left side up +), pitch (nose up +), yaw (left +, start heading 0) in degrees from a 3x3 matrix."""
        f, s = R[:, 0], R[:, 1]
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(f[2])))))
        roll = math.degrees(math.asin(max(-1.0, min(1.0, float(s[2])))))
        yaw = math.degrees(math.atan2(float(f[1]), float(f[0])) - self.frame[2])
        yaw = (yaw + 180.0) % 360.0 - 180.0
        return roll, pitch, yaw


def semantic_signs(w):
    """+1/-1 per leg and joint so that + means abd_out / hip_fwd / knee_fold on THIS body, measured by moving each
    joint 0.3 rad from the settled stance with the trunk held level."""
    mj, m = w.mj, w.m
    d = mj.MjData(m)
    d.qpos[:len(w.q0)] = w.q0
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mj.mj_kinematics(m, d)
    signs = np.ones((4, 3))
    for i, L in enumerate(LEGS):
        g = w.foot_g[L]
        hip_j = 1 + 3 * i + 1
        side = 1.0 if L[1] == "L" else -1.0

        def foot():
            R = d.geom_xmat[g].reshape(3, 3)
            ends = [d.geom_xpos[g] + sgn * R[:, 2] * m.geom_size[g][1] for sgn in (1.0, -1.0)]
            return min(ends, key=lambda e: e[2]).copy()
        base = foot()
        hip0 = d.xanchor[hip_j].copy()
        for j in range(3):
            a = 7 + 3 * i + j
            keep = d.qpos[a]
            d.qpos[a] = keep + 0.3
            mj.mj_kinematics(m, d)
            f1 = foot()
            if j == 0:
                signs[i, j] = 1.0 if (f1[1] - base[1]) * side > 0 else -1.0
            elif j == 1:
                signs[i, j] = 1.0 if f1[0] - base[0] > 0 else -1.0
            else:
                signs[i, j] = 1.0 if np.linalg.norm(f1 - d.xanchor[hip_j]) < np.linalg.norm(base - hip0) else -1.0
            d.qpos[a] = keep
            mj.mj_kinematics(m, d)
    return signs


def world(seed, room):
    key = (seed, json.dumps(room, sort_keys=True))
    if key not in _CACHE:
        if len(_CACHE) > 16:
            _CACHE.clear()
        _CACHE[key] = World(seed, room)
    return _CACHE[key]


# ------------------------------------------------------------------------------------------------ programs
def free_params(prog):
    """[(path, lo, hi, init)] for every {"lo", "hi"} number, in a fixed order."""
    out = []

    def walk(x, path):
        if isinstance(x, dict):
            if "lo" in x and "hi" in x and set(x) <= {"lo", "hi", "init"}:
                lo, hi = float(x["lo"]), float(x["hi"])
                if hi < lo:
                    lo, hi = hi, lo
                init = float(x.get("init", (lo + hi) / 2.0))
                out.append((path, lo, hi, min(hi, max(lo, init))))
                return
            for k in sorted(x):
                walk(x[k], path + (k,))
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, path + (i,))
    walk(prog, ())
    return out


def concrete(prog, xs=None):
    """The program with every free number replaced (xs in free_params order; None = each one's init)."""
    fp = free_params(prog)
    out = copy.deepcopy(prog)
    for k, (path, lo, hi, init) in enumerate(fp):
        v = init if xs is None else float(min(hi, max(lo, xs[k])))
        node = out
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = v
    return out


def _check_seg(sg, where):
    """One gait, pose or stand segment (concrete); returns its T."""
    if not isinstance(sg, dict):
        raise ValueError(f"{where}: a segment is a JSON object")
    k = sg.get("kind")
    kinds = ("gait", "pose", "stand") + (("body",) if V4 else ()) + (("drive",) if V5 else ())
    if k not in kinds:
        raise ValueError(f"{where}: kind must be " + (", ".join(kinds[:-1]) + " or " + kinds[-1]) +
                         (" (a repeat cannot hold a repeat)" if k == "repeat" else ""))
    T = float(sg.get("T", 0))
    if not 0.05 <= T <= 20.0:
        raise ValueError(f"{where}: T must be 0.05 to 20 s")
    if k == "gait" and sg.get("gait", "trot") not in K.GAITS:
        raise ValueError(f"{where}: gait must be one of {sorted(K.GAITS)}")
    if k == "pose" and not (("front" in sg and "hind" in sg) or "legs" in sg):
        raise ValueError(f"{where}: a pose needs front and hind, or legs")
    if k == "body":
        for key, (lo, hi) in BODY_RANGE.items():
            if key in sg and not lo <= float(sg[key]) <= hi:
                raise ValueError(f"{where}: {key} must be {lo:g} to {hi:g}")
        ft = sg.get("foot")
        if ft is not None:
            if not isinstance(ft, dict) or ft.get("leg") not in LEGS or len(ft.get("point") or []) != 3:
                raise ValueError(f'{where}: foot is {{"leg": "FL"|"FR"|"HL"|"HR", "point": [x, y, z]}}')
            if max(abs(float(v)) for v in ft["point"]) > 0.3:
                raise ValueError(f"{where}: a foot point is within 0.3 m of where that foot stands")
    if k == "drive":
        if not isinstance(sg.get("object"), str):
            raise ValueError(f'{where}: a drive names its object: "object": "name"')
        if ("to" in sg) == ("v" in sg):
            raise ValueError(f"{where}: a drive has either to [x, y] or v [vx, vy], not both")
        if "to" in sg and (not isinstance(sg["to"], list) or len(sg["to"]) != 2):
            raise ValueError(f"{where}: to is [x, y]")
        if "v" in sg:
            if not isinstance(sg["v"], list) or len(sg["v"]) != 2:
                raise ValueError(f"{where}: v is [vx, vy]")
            if math.hypot(float(sg["v"][0]), float(sg["v"][1])) > DRIVE_SPEED[1]:
                raise ValueError(f"{where}: a drive's v is at most {DRIVE_SPEED[1]:g} m/s")
        if not DRIVE_SPEED[0] <= float(sg.get("speed", 0.3)) <= DRIVE_SPEED[1]:
            raise ValueError(f"{where}: speed must be {DRIVE_SPEED[0]:g} to {DRIVE_SPEED[1]:g} m/s")
        if "stop_within" in sg and float(sg["stop_within"]) < 0:
            raise ValueError(f"{where}: stop_within is a distance (m)")
    return T


def check_program(prog):
    """Raises ValueError with a plain reason if the program cannot run."""
    if not isinstance(prog, dict) or not isinstance(prog.get("segments"), list) or not prog["segments"]:
        raise ValueError("a program is {\"segments\": [...]} with at least one segment")
    tot = 0.0
    for i, sg in enumerate(concrete(prog)["segments"]):
        if isinstance(sg, dict) and sg.get("kind") == "repeat":
            n = int(round(float(sg.get("n", 0))))
            if not 1 <= n <= MAX_REPEAT:
                raise ValueError(f"segment {i}: a repeat's n must be 1 to {MAX_REPEAT}")
            inner = sg.get("segments")
            if not isinstance(inner, list) or not inner:
                raise ValueError(f"segment {i}: a repeat needs a non-empty list of segments")
            tot += n * sum(_check_seg(s2, f"segment {i}, inner segment {j}") for j, s2 in enumerate(inner))
        else:
            tot += _check_seg(sg, f"segment {i}")
    if tot > MAX_S:
        raise ValueError(f"the program lasts {tot:.1f} s; at most {MAX_S:.0f} s")


def expand(prog):
    """A concrete program with every repeat written out as its copies."""
    segs = []
    for sg in prog["segments"]:
        if sg.get("kind") == "repeat":
            for _ in range(int(round(float(sg["n"])))):
                segs.extend(copy.deepcopy(sg["segments"]))
        else:
            segs.append(sg)
    out = dict(prog)
    out["segments"] = segs
    return out


def _sem_targets(w, sg):
    """Raw joint targets (12, radians) for a pose or an offset written in body words."""
    sem = np.zeros((4, 3))
    if "legs" in sg:
        for i, L in enumerate(LEGS):
            sem[i] = [float(v) for v in sg["legs"].get(L, [0.0, 0.0, 0.0])]
    else:
        for i, L in enumerate(LEGS):
            sem[i] = [float(v) for v in (sg["front"] if L[0] == "F" else sg["hind"])]
    return (sem * w.signs).reshape(12)


# ------------------------------------------------------------------------------------------------ one try
def run(seed, room, prog, start=(0.0, 0.0, 0.0), keep_q=False, xs=None):
    """One try of a program (free numbers set by xs, or their inits) from a start offset (dx, dy m in the start
    frame, dh degrees). Returns the RECORD of heldout/spec.md (plus "q": qpos per frame when keep_q)."""
    w = world(seed, room)
    mj, m = w.mj, w.m
    prog = concrete(prog, xs)
    check_program(prog)
    prog = expand(prog)
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    q0 = w.q0
    d.qpos[:len(q0)] = q0
    x0, y0, h0 = w.frame
    dx, dy, dh = float(start[0]), float(start[1]), math.radians(float(start[2]))
    c0, s0 = math.cos(h0), math.sin(h0)
    d.qpos[0] += c0 * dx - s0 * dy
    d.qpos[1] += s0 * dx + c0 * dy
    if dh:
        w1, z1 = math.cos(dh / 2), math.sin(dh / 2)
        w2, x2, y2, z2 = (float(v) for v in d.qpos[3:7])
        d.qpos[3:7] = [w1 * w2 - z1 * z2, w1 * x2 - z1 * y2, w1 * y2 + z1 * x2, w1 * z2 + z1 * w2]
    mj.mj_forward(m, d)
    pol = K._pol()
    c = w.c
    NQ, NV = w.nq_r, w.nv_r
    s_scale = math.sqrt(G * w.z_st)
    kp, kd, tau = c["kp"], c["kd"], c["tau"]
    st = {"phase": 0.0, "a_prev": np.zeros(12)}
    gbst = {"phase": 0.0, "a_prev": np.zeros(12)}      # v4: GB's own clock and last action

    osize = {nm: max(float(v) for v in w.obj[nm]["size"]) for nm in w.ofree}     # v5: GB-O's size input

    def obj_inputs(drive):
        """v5: GB-O's 9 object inputs: the driven object, else the nearest free one within SEE_R (none: zeros)."""
        nm_o = drive
        if nm_o is None:
            near = sorted((math.hypot(d.qpos[qa_] - d.qpos[0], d.qpos[qa_ + 1] - d.qpos[1]), nm_)
                          for nm_, (qa_, _) in w.ofree.items())
            nm_o = near[0][1] if near and near[0][0] < SEE_R else None
        if nm_o is None:
            return np.zeros((1, _GBO["GBO_EXTRA"]))
        qa_, da_ = w.ofree[nm_o]
        R_ = GW.quat_mat(np, d.qpos[None, 3:7])
        return _GBO["gbo_object_obs"](np, R_, d.qpos[None, 0:3], d.qpos[None, qa_:qa_ + 3], d.qvel[None, da_:da_ + 3],
                                      np.asarray([osize[nm_o]]), np.asarray([1.0]),
                                      np.asarray([1.0 if drive is not None else 0.0]))

    def gb_target(cmd, drive=None):
        pol_gb = _gb_pol()
        obs = GW.gb_actor_obs(np, d.qpos[None, :NQ], d.qvel[None, :NV], gbst["a_prev"][None],
                              np.asarray([gbst["phase"]]), cmd[None], np.asarray(c["desc"])[None],
                              np.asarray([s_scale]))
        if V5:
            obs = np.concatenate([obs, obj_inputs(drive)], 1)
        x = np.clip((obs[0] - pol_gb["mean"]) / pol_gb["std"], -10.0, 10.0)
        a = np.clip(mlp(np, pol_gb["layers"], x), -GW.GB_ACLIP, GW.GB_ACLIP)
        gbst["phase"] = (gbst["phase"] + float(cmd[14]) * DT_CTRL) % 1.0
        return ASCALE * a

    def body_cmd(sg, wz):
        v, vy = float(sg.get("v", 0.0)), float(sg.get("vy", 0.0))
        u = GW.up_target(float(sg.get("pitch", 0.0)), float(sg.get("roll", 0.0)))
        p_, onehot = np.zeros(3), np.zeros(4)
        if sg.get("foot"):
            li = LEGS.index(sg["foot"]["leg"])
            p_ = w.tip0_b[li] + np.asarray([float(x_) for x_ in sg["foot"]["point"]])
            onehot[li] = 1.0
        f = float(sg["f"]) if "f" in sg else float(np.clip(2.0 + 1.2 * min(1.0, math.hypot(v, vy)), 1.5, 3.6))
        return np.asarray([v, vy, wz, float(sg.get("height", 1.0)), *u, *p_, *onehot, f], np.float64)

    def net_target(cmd):
        cmd_t = E.fit_cmd(pol, cmd)
        R = d.xmat[1].reshape(1, 3, 3)
        phi = leg_phases(np, np.asarray([st["phase"]]), cmd_t[None])
        obs = observe(np, R, d.qpos[None, :NQ], d.qvel[None, :NV], st["a_prev"][None], phi, cmd_t[None],
                      c["desc"][None], np.asarray([s_scale]))
        a = E.act(pol, obs[0])
        st["phase"] = (st["phase"] + float(cmd_t[1]) * DT_CTRL) % 1.0
        return ASCALE * a

    def stand_cmd():
        return K.cmd_of("trot", 0.0, D.TROT["f"], D.TROT["duty"], D.TROT["swing"])

    rec = {"dt": DT_CTRL, "t": [], "trunk": {k: [] for k in ("x", "y", "z", "roll", "pitch", "yaw", "top", "bottom")},
           "contacts": [], "feet": {L: {"x": [], "y": [], "z": []} for L in LEGS},
           "objects": {nm: ({"x": [], "y": [], "z": [], "roll": [], "pitch": [], "yaw": [], "q": []}
                            if nm in w.ojoint else {"x": [], "y": [], "z": [], "roll": [], "pitch": [], "yaw": []})
                       for nm, o in w.obj.items() if not o.get("visual")},
           "fell": False, "why": None, "room": w.room}
    Q = []

    def step(target, pairs, after=None):
        target = np.clip(target, w.jlo, w.jhi)
        st["a_prev"] = np.clip(target / ASCALE, -ACLIP, ACLIP)
        gbst["a_prev"] = np.clip(target / ASCALE, -GW.GB_ACLIP, GW.GB_ACLIP)
        for _ in range(DECIM):
            q, qd = d.qpos[7:NQ], d.qvel[6:NV]
            d.ctrl[:] = np.clip(kp * (target - q) - kd * qd, -tau, tau)
            mj.mj_step(m, d)
            if after is not None:
                after()
            if pairs is not None:
                for i in range(d.ncon):
                    con = d.contact[i]
                    if con.dist > 0.002:
                        continue
                    a, b = w.label.get(int(con.geom1)), w.label.get(int(con.geom2))
                    if a is None or b is None:
                        continue
                    if b in ("trunk",) + LEGS or (a in ("floor",) and b not in ("floor",)):
                        a, b = b, a
                    pairs.add((a, b))

    def broke():
        return d.warning[mj.mjtWarning.mjWARN_BADQACC].number > 0

    # v2: the room's timed pushes on the trunk (spec.md "pushes"), forces given in the start frame
    pushes = [(float(p_["t"]), float(p_["t"]) + float(p_["duration"]), np.asarray(_wv([float(v) for v in p_["force"]],
                                                                                       w.frame), np.float64))
              for p_ in (w.room.get("pushes") or [])]

    def push_at(tt):
        if pushes:
            f = np.zeros(3)
            for a0, a1, fw in pushes:
                if a0 <= tt < a1:
                    f += fw
            d.xfrc_applied[1, :3] = f

    # v3: free objects are held where the room puts them until the command (t = 0), then move freely
    held = [(qa, da, d.qpos[qa:qa + 7].copy()) for qa, da in w.ofree.values()]

    def hold():
        for qa, da, q_ in held:
            d.qpos[qa:qa + 7] = q_
            d.qvel[da:da + 6] = 0.0

    # settle standing still on the network
    for _ in range(int(SETTLE_S / DT_CTRL)):
        step(net_target(stand_cmd()), None, hold if held else None)
    if held:
        mj.mj_forward(m, d)
    rec["stand_z"] = float(d.geom_xpos[w.torso_g][2])

    def record(t, pairs):
        R = d.geom_xmat[w.torso_g].reshape(3, 3)
        cx, cy, cz = w.to_start(d.geom_xpos[w.torso_g])
        roll, pitch, yaw = w.angles(R)
        ext = float(np.abs(R[2, :]) @ m.geom_size[w.torso_g])
        tr = rec["trunk"]
        for k, v in (("x", cx), ("y", cy), ("z", cz), ("roll", roll), ("pitch", pitch), ("yaw", yaw),
                     ("top", cz + ext), ("bottom", cz - ext)):
            tr[k].append(round(v, 4) if k in ("x", "y", "z", "top", "bottom") else round(v, 2))
        for L in LEGS:
            g = w.foot_g[L]
            Rg = d.geom_xmat[g].reshape(3, 3)
            ends = [d.geom_xpos[g] + sgn * Rg[:, 2] * m.geom_size[g][1] for sgn in (1.0, -1.0)]
            e = min(ends, key=lambda v: v[2])
            fx, fy, _ = w.to_start(e)
            rec["feet"][L]["x"].append(round(fx, 4))
            rec["feet"][L]["y"].append(round(fy, 4))
            rec["feet"][L]["z"].append(round(float(e[2]) - float(m.geom_size[g][0]), 4))
        for nm, ob in rec["objects"].items():
            g = w.ogeom[nm]
            ox, oy, oz = w.to_start(d.geom_xpos[g])
            r_, p_, y_ = w.angles(d.geom_xmat[g].reshape(3, 3))
            for k, v in (("x", ox), ("y", oy), ("z", oz)):
                ob[k].append(round(v, 4))
            for k, v in (("roll", r_), ("pitch", p_), ("yaw", y_)):
                ob[k].append(round(v, 2))
            if nm in w.ojoint:
                adr, typ = w.ojoint[nm]
                val = math.degrees(float(d.qpos[adr])) if typ == "hinge" else float(d.qpos[adr])
                ob["q"].append(round(val, 4 if typ == "slide" else 2))
        rec["t"].append(round(t, 3))
        rec["contacts"].append(sorted([list(p_) for p_ in pairs]))
        if keep_q:
            Q.append(d.qpos.copy())
        Rt = d.xmat[1].reshape(3, 3)
        if broke():
            return "the physics broke down"
        if abs(float(Rt[2, 1])) > SIDE_LIM:
            return "rolled onto its side"
        if abs(float(Rt[2, 0])) > PITCH_LIM:
            return "stood on its tail" if float(Rt[2, 0]) > 0 else "stood on its nose"
        if float(Rt[2, 2]) < UPSIDE:
            return "turned upside down"
        return None

    if NOFALL:                                   # set D: the first tip is recorded, the try goes on
        rec["tipped"] = None
        record_stop = record

        def record(t, pairs):
            why = record_stop(t, pairs)
            if why and why != "the physics broke down":
                if rec["tipped"] is None:
                    rec["tipped"] = {"t": round(t, 3), "why": why}
                return None
            return why

    t = 0.0
    segs = prog["segments"]
    fell = None
    last_body = None
    for sg in segs:
        kind = sg["kind"]
        T = float(sg["T"])
        k_n = max(1, int(round(T / DT_CTRL)))
        if kind == "pose":
            tgt = np.clip(_sem_targets(w, sg), w.jlo, w.jhi)
            q_from = d.qpos[7:NQ].copy()
            ramp = max(DT_CTRL, min(T, float(sg.get("ramp", min(0.5, T / 2.0)))))
            for k in range(k_n):
                u = min(1.0, (k + 1) * DT_CTRL / ramp)
                pairs = set()
                push_at(t)
                step(q_from + u * (tgt - q_from), pairs)
                t += DT_CTRL
                fell = record(t, pairs)
                if fell:
                    break
            last_pose, last_body = tgt, None
        elif kind == "drive":                           # v5: GB-O moves a free object
            nm_d = sg["object"]
            if nm_d not in w.ofree:
                raise ValueError(f"a drive's object must be a free object of the room; {nm_d} is not")
            qa_d = w.ofree[nm_d][0]
            sp_d = float(sg.get("speed", 0.3))
            goal_d = np.asarray(_w([float(sg["to"][0]), float(sg["to"][1]), 0.0], w.frame)[:2]) if "to" in sg else None
            v_fix = None if goal_d is not None else np.asarray(
                _wv([float(sg["v"][0]), float(sg["v"][1]), 0.0], w.frame)[:2])
            f_d = float(np.clip(2.0 + 1.2 * min(1.0, sp_d if goal_d is not None else float(np.hypot(*v_fix))),
                                1.5, 3.6))
            stop_r = sg.get("stop_within")
            for k in range(k_n):
                if goal_d is not None:
                    e_d = goal_d - d.qpos[qa_d:qa_d + 2]
                    dist_d = float(np.hypot(*e_d))
                    if stop_r is not None and dist_d <= float(stop_r):
                        break
                    v_w = sp_d * e_d / max(dist_d, 1e-6) * min(1.0, dist_d / DRIVE_SLOW_R)
                else:
                    v_w = v_fix
                yaw_now = _yaw_of(d.qpos[3:7])
                c_h, s_h = math.cos(yaw_now), math.sin(yaw_now)
                cmd_d = np.asarray([c_h * v_w[0] + s_h * v_w[1], -s_h * v_w[0] + c_h * v_w[1], 0.0, 1.0, 0.0, 0.0,
                                    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f_d], np.float64)
                pairs = set()
                push_at(t)
                step(gb_target(cmd_d, drive=nm_d), pairs)
                t += DT_CTRL
                fell = record(t, pairs)
                if fell:
                    break
            last_pose, last_body = None, {"kind": "body"}
        else:
            if kind in ("stand", "body"):               # a body segment borrows the turn handling below
                cmd0 = stand_cmd()
            else:
                g = sg.get("gait", "trot")
                kn = GAIT_KNOBS.get(g, D.TROT)
                cmd0 = K.cmd_of(g, float(sg.get("v", 0.3)) / (s_scale if V4 else 1.0), float(sg.get("f", kn["f"])),
                                float(sg.get("duty", kn["duty"])), float(sg.get("swing", kn["swing"])))
            off = _sem_targets(w, sg["lower"]) if (kind == "gait" and sg.get("lower")) else np.zeros(12)
            turn = sg.get("turn") or {}
            h_keep = _yaw_of(d.qpos[3:7])
            stop_r = sg.get("stop_within")
            for k in range(k_n):
                cmd = np.array(cmd0, np.float64)
                yaw_now = _yaw_of(d.qpos[3:7])
                goal = None
                if "toward" in turn:
                    goal = _w([float(turn["toward"][0]), float(turn["toward"][1]), 0.0], w.frame)
                elif "toward_object" in turn:
                    gx, gy, _ = d.geom_xpos[w.ogeom[turn["toward_object"]]]
                    ox, oy = (float(v) for v in turn.get("offset", [0.0, 0.0]))
                    off_w = _wv([ox, oy, 0.0], w.frame)
                    goal = (gx + off_w[0], gy + off_w[1], 0.0)
                if goal is not None:
                    tx, ty = goal[0] - d.qpos[0], goal[1] - d.qpos[1]
                    if stop_r is not None and math.hypot(tx, ty) <= float(stop_r):
                        break
                    err = math.atan2(ty, tx) - yaw_now
                    cmd = K.steer(cmd, math.atan2(math.sin(err), math.cos(err)))
                elif "heading" in turn:
                    err = math.radians(float(turn["heading"])) + h0 - yaw_now
                    cmd = K.steer(cmd, math.atan2(math.sin(err), math.cos(err)))
                elif "yaw_rate" in turn:
                    cmd[-1] = math.radians(float(turn["yaw_rate"]))
                elif kind in ("gait", "body"):
                    err = h_keep - yaw_now
                    cmd = K.steer(cmd, math.atan2(math.sin(err), math.cos(err)))
                pairs = set()
                push_at(t)
                if kind == "body":
                    step(gb_target(body_cmd(sg, float(np.clip(cmd[-1], -GB_WZ_MAX, GB_WZ_MAX)))), pairs)
                else:
                    step(net_target(cmd) + off, pairs)
                t += DT_CTRL
                fell = record(t, pairs)
                if fell:
                    break
            last_pose, last_body = None, (sg if kind == "body" else None)
        if fell:
            break
    if not fell:
        h_end = _yaw_of(d.qpos[3:7])
        for _ in range(int(END_S / DT_CTRL)):
            pairs = set()
            push_at(t)
            if last_pose is not None:
                tgt_end = last_pose
            elif last_body is not None:              # v4: GB holds the last body posture, standing still
                e_ = h_end - _yaw_of(d.qpos[3:7])
                wz_ = float(np.clip(K.K_HEAD * math.atan2(math.sin(e_), math.cos(e_)), -K.YAW_RUN, K.YAW_RUN))
                tgt_end = gb_target(body_cmd(dict(last_body, v=0.0, vy=0.0), wz_))
            else:
                tgt_end = net_target(stand_cmd())
            step(tgt_end, pairs)
            t += DT_CTRL
            fell = record(t, pairs)
            if fell:
                break
    rec["fell"], rec["why"] = bool(fell), fell
    if keep_q:
        rec["q"] = np.asarray(Q)
    return rec
