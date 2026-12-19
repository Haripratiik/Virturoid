# ---- gb_world: the world of the general body network GB. train/assemble.py puts it in the trainer; the CPU
# ---- tools import it. Nothing here names an action: the ground is the standard legged-robot terrain set
# ---- (flat, pyramid slopes down, a pit with slopes up, stairs up, stairs down, rough ground with small bumps,
# ---- scattered blocks, gaps) built from one fixed kit of static boxes that each episode places; the loose objects
# ---- are one box and one ball.
import math

try:                            # imported by the CPU tools; in a kernel legs_core's text is pasted above this
    from legs_core import DAMP_RATIO, ITERATIONS, LS_ITERATIONS, TIMESTEP, smooth_step
except ImportError:
    pass

GB_ACLIP = 3.25                 # joint target = ASCALE * action; 0.4 * 3.25 = 1.3 rad reaches the hip's limit
MAX_GEOM_PAIRS = 16             # MJX broad phase: each collision group computes only its 16 nearest pairs
MAX_CONTACT_POINTS = 48         # and the solver gets the 48 deepest contacts of all
# the kit (half sizes, m): 4 blocks and 4 planks, which sink into the floor to show any height up to 1 m, and 16
# bumps for rough ground
KIT = ((("blk0", (0.6, 0.6, 0.5)), ("blk1", (0.6, 0.6, 0.5)), ("blk2", (0.6, 0.6, 0.5)), ("blk3", (0.6, 0.6, 0.5)),
        ("plk0", (1.0, 0.6, 0.04)), ("plk1", (1.0, 0.6, 0.04)), ("plk2", (1.0, 0.6, 0.04)), ("plk3", (1.0, 0.6, 0.04)))
       + tuple((f"bmp{j}", (0.15, 0.15, 0.05)) for j in range(16)))
NK = len(KIT)
KINDS = ("flat", "pyramid", "pit", "stairs_up", "stairs_down", "rough", "blocks", "gap")
KIND_P = (0.12, 0.13, 0.13, 0.12, 0.12, 0.14, 0.12, 0.12)
N_LEVELS = 10
PARK_Z = -5.0                   # unused kit boxes sit far away under the floor


def obj_params(seed):
    """The loose box's half sizes and the ball's radius and both masses for training body ``seed`` (4 to 25 cm,
    0.05 to 3 kg, log-uniform masses): every body's world has its own objects, so the batch covers the range."""
    import numpy as np
    r = np.random.default_rng(10_000 + int(seed))
    box = [float(x) for x in r.uniform(0.02, 0.125, 3)]
    ball = float(r.uniform(0.02, 0.125))
    mbox, mball = (float(math.exp(x)) for x in r.uniform(math.log(0.05), math.log(3.0), 2))
    return {"box": box, "ball": ball, "m_box": mbox, "m_ball": mball}


def gb_xml(xml, seed, max_pairs=MAX_GEOM_PAIRS, max_contacts=MAX_CONTACT_POINTS):
    """A body's MJCF (with its floor) plus the kit (mocap boxes), the two loose objects and the broad-phase cap. The
    robot stays first in the world body, so its free joint and 12 joints keep qpos 0..18; the box's free joint is
    qpos 19..25, the ball's 26..32."""
    o = obj_params(seed)
    kit = "\n".join(
        f'<body name="k_{nm}" mocap="true" pos="{100 + 4 * i} 100 {PARK_Z}">'
        f'<geom name="k_{nm}" type="box" size="{s[0]} {s[1]} {s[2]}" group="3" rgba=".55 .5 .45 1"/></body>'
        for i, (nm, s) in enumerate(KIT))
    b = o["box"]
    objs = (f'<body name="o_box" pos="30 30 {b[2] + 0.01}"><freejoint name="o_box_free"/>'
            f'<geom name="o_box" type="box" size="{b[0]} {b[1]} {b[2]}" mass="{o["m_box"]}" group="3" '
            f'rgba=".85 .45 .2 1"/></body>\n'
            f'<body name="o_ball" pos="33 30 {o["ball"] + 0.01}"><freejoint name="o_ball_free"/>'
            f'<geom name="o_ball" type="sphere" size="{o["ball"]}" mass="{o["m_ball"]}" group="3" '
            f'rgba=".2 .45 .85 1"/></body>')
    assert xml.count("</worldbody>") == 1 and xml.count("</mujoco>") == 1
    xml = xml.replace("</worldbody>", kit + "\n" + objs + "\n</worldbody>")
    custom = (f'<custom><numeric name="max_geom_pairs" data="{int(max_pairs)}"/>'
              f'<numeric name="max_contact_points" data="{int(max_contacts)}"/></custom>')
    return xml.replace("</mujoco>", custom + "\n</mujoco>")


def gb_model(xml):
    """Compile with the settings legs_core.mj_model uses, but every robot part that matters touches things: the trunk,
    the thighs and the lower legs (bits 2/1); the floor and the kit are ground (1/2, so they never collide with each
    other); the loose objects touch everything (3/3). Robot geoms in group 0, the ground in group 3 (the height rays
    see only it), the loose objects in group 4."""
    import re

    import mujoco
    xml = re.sub(r'<mujoco model="[^"]*">', '<mujoco model="quad">', xml, count=1)
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.timestep = TIMESTEP
    m.opt.cone = 0
    m.opt.iterations = ITERATIONS
    m.opt.ls_iterations = LS_ITERATIONS
    for g in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        if int(m.geom_type[g]) == 0 or gname.startswith("k_"):
            m.geom_contype[g], m.geom_conaffinity[g], m.geom_group[g] = 1, 2, 3
        elif gname.startswith("o_"):
            m.geom_contype[g], m.geom_conaffinity[g], m.geom_group[g] = 3, 3, 4
        elif bname.endswith("_abd"):
            m.geom_contype[g], m.geom_conaffinity[g] = 0, 0
        else:                                           # torso, *_hip (thigh), *_knee (lower leg with foot)
            m.geom_contype[g], m.geom_conaffinity[g], m.geom_group[g] = 2, 1, 0
        m.geom_condim[g] = 3
    for u in range(m.nu):
        tau = max(abs(float(m.actuator_ctrlrange[u, 0])), abs(float(m.actuator_ctrlrange[u, 1])))
        m.dof_damping[int(m.jnt_dofadr[int(m.actuator_trnid[u, 0])])] = DAMP_RATIO * tau
    return m


# ---------------------------------------------------------------- layouts (numpy, built once per run)
def _qz(b):
    return (math.cos(b / 2), 0.0, 0.0, math.sin(b / 2))


def _qy(a):
    return (math.cos(a / 2), 0.0, math.sin(a / 2), 0.0)


def _qmul(p, q):
    a1, b1, c1, d1 = p
    a2, b2, c2, d2 = q
    return (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
            a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2)


def _rot(q, v):
    w, x, y, z = q
    R = ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
         (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
         (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))
    return tuple(sum(R[i][j] * v[j] for j in range(3)) for i in range(3))


def _plank_tilted(edge_r, beta, h_edge, alpha, edge="upper"):
    """A plank whose long axis points outward along direction beta and whose TOP face passes through the point at
    distance edge_r, height h_edge. edge 'upper': the plank goes DOWN outward from there at alpha (a pyramid's side);
    'lower_top': the given point is the plank's upper end and the plank goes DOWN inward (a pit's wall)."""
    hl, _, ht = KIT[4][1]
    if edge == "upper":                       # x axis outward and down
        q = _qmul(_qz(beta), _qy(alpha))
        sgn = 1.0
    else:                                     # x axis outward and up; the point is its upper end
        q = _qmul(_qz(beta), _qy(-alpha))
        sgn = -1.0
    xa, za = _rot(q, (1.0, 0.0, 0.0)), _rot(q, (0.0, 0.0, 1.0))
    p = (edge_r * math.cos(beta), edge_r * math.sin(beta), h_edge)
    top_c = tuple(p[i] + sgn * hl * xa[i] for i in range(3))
    c = tuple(top_c[i] - ht * za[i] for i in range(3))
    return c, q


def _block(x, y, top, yaw=0.0):
    return (x, y, top - KIT[0][1][2]), _qz(yaw)


def _flat_plank(r, beta, top):
    """A plank lying flat, long axis outward along beta, inner end at distance r, top face at height top."""
    hl, _, ht = KIT[4][1]
    rc = r + hl
    return (rc * math.cos(beta), rc * math.sin(beta), top - ht), _qz(beta)


def layout(rng, kind, d):
    """One placement of the kit around a robot standing at the origin. d in [0, 1) is the difficulty. Returns kit
    positions (NK, 3), quaternions (NK, 4), the surface height under the robot, and two spots (x, y, surface z) for
    the loose objects (z = nan where there is no clear spot)."""
    import numpy as np
    pos = [(100.0 + 4 * i, 100.0, PARK_Z) for i in range(NK)]
    quat = [(1.0, 0.0, 0.0, 0.0)] * NK
    spawn = 0.0
    spots = [(float("nan"),) * 3, (float("nan"),) * 3]
    four = [k * math.pi / 2 for k in range(4)]

    def ring_spots(r_lo, r_hi, z):
        out = []
        for _ in range(2):
            r_, a_ = rng.uniform(r_lo, r_hi), rng.uniform(0, 2 * math.pi)
            out.append((r_ * math.cos(a_), r_ * math.sin(a_), z))
        return out

    if kind == "flat":
        spots = ring_spots(0.4, 1.2, 0.0)
    elif kind == "pyramid":                   # the robot on top; slopes go down on four sides
        alpha = math.radians(5.0 + 30.0 * d)
        H = min(0.45, 1.9 * math.sin(alpha))
        pos[0], quat[0] = _block(0.0, 0.0, H)
        for k, b in enumerate(four):
            pos[4 + k], quat[4 + k] = _plank_tilted(0.6, b, H, alpha, "upper")
        spawn = H
        spots = ring_spots(0.25, 0.45, H)
    elif kind == "pit":                       # the robot on the floor; slopes go up on four sides to a plateau
        alpha = math.radians(5.0 + 30.0 * d)
        H = min(0.45, 1.9 * math.sin(alpha))
        r0 = rng.uniform(0.4, 0.55)
        rt = r0 + H / math.tan(alpha)
        for k, b in enumerate(four):
            pos[4 + k], quat[4 + k] = _plank_tilted(rt, b, H, alpha, "lower_top")
            pos[k], quat[k] = _block((rt + 0.6) * math.cos(b), (rt + 0.6) * math.sin(b), H, b)
        spots = ring_spots(0.2, max(0.21, r0 - 0.15), 0.0)
    elif kind == "stairs_up":                 # two steps up on four sides
        hs = 0.03 + 0.15 * d
        r1 = rng.uniform(0.45, 0.6)
        tread = rng.uniform(0.25, 0.4)
        for k, b in enumerate(four):
            pos[k], quat[k] = _block((r1 + 0.6) * math.cos(b), (r1 + 0.6) * math.sin(b), hs, b)
            pos[4 + k], quat[4 + k] = _flat_plank(r1 + tread, b, 2 * hs)
    elif kind == "stairs_down":               # the robot on a block; two steps down on four sides
        hs = 0.03 + 0.15 * d
        pos[0], quat[0] = _block(0.0, 0.0, 2 * hs)
        for k, b in enumerate(four):
            pos[4 + k], quat[4 + k] = _flat_plank(0.6, b, hs)
        spawn = 2 * hs
        spots = ring_spots(0.25, 0.45, 2 * hs)
    elif kind == "rough":                     # small bumps (1 to 5 cm) on a jittered grid around the robot
        top_hi = 0.015 + 0.035 * d
        for j in range(16):
            x_ = (j % 4 - 1.5) * 0.55 + rng.uniform(-0.12, 0.12)
            y_ = (j // 4 - 1.5) * 0.55 + rng.uniform(-0.12, 0.12)
            q = _qmul(_qz(rng.uniform(0, 2 * math.pi)), _qy(rng.uniform(0.0, math.radians(8.0 * d))))
            za = _rot(q, (0.0, 0.0, 1.0))
            hz = KIT[8 + j][1][2]
            top = rng.uniform(0.01, top_hi)
            pos[8 + j] = (x_ - hz * za[0], y_ - hz * za[1], top - hz * za[2])
            quat[8 + j] = q
        spawn = top_hi + 0.01                 # the robot is let down onto the bumps
        spots = ring_spots(0.5, 1.0, top_hi)
    elif kind == "blocks":                    # slabs of random height and tilt scattered around
        top_hi = 0.02 + 0.10 * d
        tilt_hi = math.radians(15.0 * d)
        for k in range(8):
            for _ in range(50):
                r_, a_ = rng.uniform(0.9, 2.6), rng.uniform(0, 2 * math.pi)
                x_, y_ = r_ * math.cos(a_), r_ * math.sin(a_)
                yaw = rng.uniform(0, 2 * math.pi)
                hx, hy, hz = KIT[k][1]
                # the origin must stay clear of the slab's footprint (with 0.3 m to spare)
                c_, s_ = math.cos(yaw), math.sin(yaw)
                lx, ly = c_ * (-x_) + s_ * (-y_), -s_ * (-x_) + c_ * (-y_)
                if abs(lx) > hx + 0.3 or abs(ly) > hy + 0.3:
                    break
            top = rng.uniform(0.01, top_hi)
            tilt = rng.uniform(0.0, tilt_hi)
            q = _qmul(_qz(yaw), _qy(tilt))
            za = _rot(q, (0.0, 0.0, 1.0))
            pos[k] = (x_ - hz * za[0], y_ - hz * za[1], top - hz * za[2])
            quat[k] = q
    elif kind == "gap":                       # the robot on a platform; gaps on four sides to other platforms
        H = 0.08 + 0.22 * d
        g = 0.05 + 0.25 * d
        pos[0], quat[0] = _block(0.0, 0.0, H)
        for k, b in enumerate(four[:3]):
            pos[1 + k], quat[1 + k] = _block((1.2 + g) * math.cos(b), (1.2 + g) * math.sin(b), H, b)
        pos[4], quat[4] = _flat_plank(0.6 + g, four[3], H)
        spawn = H
        spots = ring_spots(0.25, 0.45, H)
    else:
        raise ValueError(kind)
    return (np.asarray(pos, np.float32), np.asarray(quat, np.float32), float(spawn),
            np.asarray(spots, np.float32))


def layout_table(seed=0, variants=24):
    """Every kind x level x variant, for the trainer to draw from: dict of numpy arrays with a leading layout axis."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = {"kind": [], "level": [], "pos": [], "quat": [], "spawn": [], "spots": []}
    for ki, kind in enumerate(KINDS):
        for lv in range(N_LEVELS):
            for _ in range(variants):
                d = (lv + rng.uniform()) / N_LEVELS
                p, q, s, sp = layout(rng, kind, d)
                out["kind"].append(ki)
                out["level"].append(lv)
                out["pos"].append(p)
                out["quat"].append(q)
                out["spawn"].append(s)
                out["spots"].append(sp)
    return {k: np.asarray(v) for k, v in out.items()}


def up_target(pitch_deg, roll_deg):
    """The trunk's target "up" in its own frame for a nose-up pitch and a left-side-up roll (degrees)."""
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    return (math.sin(p), math.cos(p) * math.sin(r), math.cos(p) * math.cos(r))


# ---------------------------------------------------------------- GB's input (trainer and CPU alike)
CMD_DIM = 15          # vx vy wz h | ux uy uz | px py pz | FL FR HL HR | f
GB_OBS_DIM = 3 + 3 + 3 + 12 + 12 + 12 + 2 + CMD_DIM + 9      # 71


def gb_actor_obs(xp, qpos, qvel, a_prev, phase, cmd, desc, s_scale):
    """The actor's input from the robot's own state, identical on the CPU (xp = numpy, batch of one) and in MJX.
    The trunk's rotation comes from its quaternion, so it is exact right after a reset."""
    R = quat_mat(xp, qpos[:, 3:7])
    up_b = R[:, 2, :]                                   # world up in the trunk frame
    vb = xp.einsum("bji,bj->bi", R, qvel[:, 0:3])
    wb = qvel[:, 3:6]
    clock = xp.stack([xp.sin(2 * math.pi * phase), xp.cos(2 * math.pi * phase)], 1)
    return xp.concatenate([-up_b, 0.25 * wb, vb / s_scale[:, None], qpos[:, 7:19], 0.05 * qvel[:, 6:18], a_prev,
                           clock, cmd, desc], 1)


def quat_mat(xp, q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    n = xp.sqrt(w * w + x * x + y * y + z * z) + 1e-9
    w, x, y, z = w / n, x / n, y / n, z / n
    return xp.stack([xp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                     xp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                     xp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)


def gb_duty(xp, f):
    return 0.6 - 0.15 * xp.clip((f - 2.0) / 1.2, 0.0, 1.0)


def gb_contact_plan(xp, phase, f):
    """Diagonal pairs (trot): FL and HR on the clock, FR and HL half a cycle later; stance while below the duty."""
    off = xp.asarray([0.0, 0.5, 0.5, 0.0])
    phi = (phase[:, None] + off[None, :]) % 1.0
    d = gb_duty(xp, f)[:, None]
    return smooth_step(xp, phi) * (1.0 - smooth_step(xp, phi - d)) + smooth_step(xp, phi - 1.0) * (
        1.0 - smooth_step(xp, phi - d - 1.0))
