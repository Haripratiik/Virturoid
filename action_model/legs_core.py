# ---- legs_core: one definition of the model settings, gait clock, observation and policy, used by the
# ---- trainers (jax.numpy, batched) and the CPU evaluator (numpy, batch of one). train/assemble.py puts it in every trainer.
import math

TIMESTEP, DECIM, ITERATIONS, LS_ITERATIONS = 0.004, 5, 4, 8
DT_CTRL = TIMESTEP * DECIM                 # 50 Hz control
LEGS = ("fl", "fr", "hl", "hr")
G = 9.81
# The compiler's joint damping (0.6 to 0.8 N m s/rad) was written for bigger bodies: on these 3 to 9 kg bodies it
# eats a third of the motor at walking joint speeds and all of it near 10 rad/s. The family sets it to this share of
# the joint's peak torque per rad/s, about a Go1-size robot's ratio.
DAMP_RATIO = 0.035
KP_DIV, KD_RATIO = 0.5, 0.02               # kp = peak torque / KP_DIV (saturates at that error), kd = KD_RATIO kp
ASCALE, ACLIP = 0.4, 2.5                   # joint target = ASCALE * action, |action| <= ACLIP
FOOT_DOWN_M = 0.012                        # a foot this close to the floor counts as down (training reward only)

GAITS = {                                  # per-leg clock offsets (fl, fr, hl, hr)
    "trot": (0.0, 0.5, 0.5, 0.0),
    "pace": (0.0, 0.5, 0.0, 0.5),
    "bound": (0.0, 0.0, 0.5, 0.5),
    "walk": (0.25, 0.75, 0.0, 0.5),        # lateral sequence: hind left, fore left, hind right, fore right
    "pronk": (0.0, 0.0, 0.0, 0.0),         # NEVER TRAINED: all four feet together
    "bend": (0.0, 0.0, 0.0, 0.0),          # ONE leg lifts and sets down (chosen by the command's leg mask)
}
TRAIN_GAITS = ("trot", "pace", "bound", "walk")
TRAIN_P = (0.35, 0.15, 0.15, 0.35)
# TRAINING RANGES, walking only. Every trained gait keeps each foot down for more than half its cycle, so no
# trained command plans a moment with all four feet up; speeds stop below the run verdict's Froude bar.
V_RANGE = (0.0, 0.40)                      # speed / sqrt(g * stand height); Froude = its square, so at most 0.16
F_RANGE = (1.5, 3.0)                       # gait frequency, Hz
D_RANGE = (0.55, 0.75)                     # duty; the walk gait (0.60, 0.80)
S_RANGE = (0.10, 0.25)                     # swing height / leg length
CMD_KEYS = ("v", "f", "duty", "swing", "o_fl", "o_fr", "o_hl", "o_hr")
# Optional four more: a per-leg mask (1 = the leg follows the gait clock, 0 = its foot stays down all cycle). An
# 8-number command means all four legs, exactly as before the mask existed.
MASK_KEYS = ("m_fl", "m_fr", "m_hl", "m_hr")
DESC_KEYS = ("hx", "hy", "hz", "thigh", "shin", "mass", "leg", "tau", "bend")


def mj_model(xml):
    """The compiled body with the settings every run here uses (MJX training and CPU evaluation alike)."""
    import re

    import mujoco
    xml = re.sub(r'<mujoco model="[^"]*">', '<mujoco model="quad">', xml, count=1)   # MJX keeps names static
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.timestep = TIMESTEP
    m.opt.cone = 0
    m.opt.iterations = ITERATIONS
    m.opt.ls_iterations = LS_ITERATIONS
    for g in range(m.ngeom):
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        if int(m.geom_type[g]) == 0:
            m.geom_contype[g], m.geom_conaffinity[g] = 1, 2
        elif bname.endswith(("_abd", "_hip")):          # only the shins (feet) and the trunk touch the floor: a
            m.geom_contype[g], m.geom_conaffinity[g] = 0, 0   # thigh reaching it is a fall, which ends the episode
        elif int(m.geom_contype[g]) or int(m.geom_conaffinity[g]):
            m.geom_contype[g], m.geom_conaffinity[g] = 2, 1
            m.geom_condim[g] = 3
    for u in range(m.nu):
        tau = max(abs(float(m.actuator_ctrlrange[u, 0])), abs(float(m.actuator_ctrlrange[u, 1])))
        m.dof_damping[int(m.jnt_dofadr[int(m.actuator_trnid[u, 0])])] = DAMP_RATIO * tau
    return m


def body_consts(m, p):
    """Per-body numbers: torque limits, PD gains, foot geoms and their capsule sizes, the descriptor."""
    import mujoco
    import numpy as np
    j = np.asarray(m.actuator_trnid[:, 0], dtype=int)
    assert list(m.jnt_qposadr[j]) == list(range(7, 7 + m.nu)), "actuators must follow joint order"
    tau = np.asarray([max(abs(float(m.actuator_ctrlrange[u, 0])), abs(float(m.actuator_ctrlrange[u, 1])))
                      for u in range(m.nu)])
    feet = []
    for leg in LEGS:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_knee")
        feet.append([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b and int(m.geom_contype[g])][0])
    feet = np.asarray(feet)
    kp = tau / KP_DIV
    desc = np.asarray([p["hx"], p["hy"], p["hz"], p["thigh"], p["shin"], math.log(p["mass"]), p["leg"],
                       math.log(p["tau"]), p["bend"]], dtype=np.float32)
    return {"tau": tau, "kp": kp, "kd": KD_RATIO * kp, "feet": feet, "foot_r": m.geom_size[feet, 0].copy(),
            "foot_hl": m.geom_size[feet, 1].copy(), "leg": float(p["leg"]), "desc": desc}


def settle(m, c, seconds=1.5):
    """Stand the body on the floor under PD to its default pose; returns the settled qpos and trunk height."""
    import mujoco
    import numpy as np
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    for _ in range(int(seconds / m.opt.timestep)):
        q, qd = d.qpos[7:], d.qvel[6:]
        d.ctrl[:] = np.clip(c["kp"] * (0.0 - q) - c["kd"] * qd, -c["tau"], c["tau"])
        mujoco.mj_step(m, d)
    return d.qpos.copy(), float(d.qpos[2])


def smooth_step(xp, x):
    return 1.0 / (1.0 + xp.exp(-x / 0.041))   # ~ normal CDF with sd 0.07 (Walk These Ways' contact smoothing)


def leg_phases(xp, phase, cmd):
    """Per-leg clock phase in [0, 1): stance while below the duty, swing after."""
    return (phase[:, None] + cmd[:, 4:8]) % 1.0


def desired_contact(xp, phi, duty):
    d = duty[:, None]
    return (smooth_step(xp, phi) * (1.0 - smooth_step(xp, phi - d))
            + smooth_step(xp, phi - 1.0) * (1.0 - smooth_step(xp, phi - d - 1.0)))


def contact_plan(xp, phi, cmd):
    """Each foot's intended contact for this command: the clock read through the duty, and a masked leg's foot
    down all cycle (commands with the 4 mask numbers). Identical to desired_contact for an 8-number command."""
    C = desired_contact(xp, phi, cmd[:, 2])
    if cmd.shape[1] > 8:
        m = cmd[:, 8:12]
        C = m * C + (1.0 - m)
    return C


def swing_progress(xp, phi, duty):
    d = duty[:, None]
    return xp.clip((phi - d) / (1.0 - d), 0.0, 1.0)


def foot_state(xp, geom_xpos, geom_xmat, feet, foot_hl, foot_r):
    """Foot tips (distal capsule end) and each foot's lowest point above the floor. geom_xmat (B, ngeom, 3, 3)."""
    P = geom_xpos[:, feet]                               # (B, 4, 3)
    Z = geom_xmat[:, feet][..., :, 2]                    # capsule axis in world
    tip = P - Z * foot_hl[..., None]
    other = P + Z * foot_hl[..., None]
    h = xp.minimum(tip[..., 2], other[..., 2]) - foot_r
    return tip, h


def observe(xp, R, qpos, qvel, a_prev, phi, cmd, desc, s_scale):
    """The policy's input. R (B, 3, 3) is the trunk's rotation (body to world). Each foot's INTENDED contact (the
    clock read through the duty) is given explicitly, one number per foot, besides the clock itself."""
    gb = -R[:, 2, :]                                     # gravity direction in the trunk frame
    vb = xp.einsum("bji,bj->bi", R, qvel[:, 0:3])       # trunk velocity in its own frame
    wb = qvel[:, 3:6]
    clock = xp.concatenate([xp.sin(2 * math.pi * phi), xp.cos(2 * math.pi * phi)], axis=1)
    C = contact_plan(xp, phi, cmd)
    parts = [gb, 0.25 * wb, vb / s_scale[:, None], qpos[:, 7:], 0.05 * qvel[:, 6:], a_prev, clock, C, cmd[:, :4], desc]
    if cmd.shape[1] > 12:
        parts.append(cmd[:, 12:13])                      # a 13-number command adds a yaw rate (rad/s, + = left)
    if cmd.shape[1] > 13:
        parts.append(cmd[:, 13:])                        # past the yaw rate: a prompt (region_spec.prompt_vec)
    return xp.concatenate(parts, axis=1)


OBS_DIM = 3 + 3 + 3 + 12 + 12 + 12 + 8 + 4 + 4 + 9     # one more (71) for a policy with the yaw input,
                                                         # and a prompt's length more for a prompted one


def elu(xp, x):
    return xp.where(x > 0, x, xp.expm1(xp.minimum(x, 0.0)))


def mlp(xp, layers, x):
    n = len(layers)
    for i, (W, b) in enumerate(layers):
        x = x @ W + b
        if i < n - 1:
            x = elu(xp, x)
    return x


def pd_torque(xp, a, q, qd, kp, kd, tau):
    return xp.clip(kp * (ASCALE * a - q) - kd * qd, -tau, tau)
