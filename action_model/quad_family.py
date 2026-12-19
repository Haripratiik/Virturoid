"""A family of generated quadrupeds for the legged walk-to-run work.

One topology: a box trunk and four legs, each with hip abduction about the fore-aft axis (the joint whose absence
made earlier quadrupeds roll over), hip pitch and knee. Every body's proportions, masses and motor torques come from
its own seed. Bodies are built by the product's MorphologyBuilder and compiled by its gene compiler; nothing here
copies a real robot. Joint zero is a bent standing leg (fixed bends at hip and knee), so PD to the default pose
stands, and the default pose is what the policy's offsets are measured from.

For MJX the compiled model gets: pyramidal friction cones, robot geoms that collide only with the floor (contype 2,
conaffinity 1; floor 1/2), and capped solver iterations. The CPU evaluation uses the same settings.

usage: python quad_family.py check N            compile bodies 0..N-1, check one topology, stand each with PD
       python quad_family.py export OUT.npz A B  bodies A..B-1: base XML + every per-body model array that differs
"""
import math
import os
import sys

import numpy as np

FAMILY = 700                      # seed namespace for this family
G = 9.81
LEGS = (("fl", 1, 1), ("fr", 1, -1), ("hl", -1, 1), ("hr", -1, -1))   # name, fore(+1)/hind(-1), left(+1)/right(-1)
TIMESTEP = 0.004                  # physics step (s); the policy runs every DECIM steps
DECIM = 5                         # 50 Hz control
ITERATIONS, LS_ITERATIONS = 4, 8  # capped solver (the MJX speed fix); CPU evaluation uses the same


def draw(seed):
    """The body's numbers, all from its own seed."""
    rng = np.random.default_rng([FAMILY, int(seed)])
    p = {"hx": rng.uniform(0.13, 0.24),        # trunk half-length (m)
         "hy": rng.uniform(0.065, 0.11),       # trunk half-width
         "hz": rng.uniform(0.035, 0.06),       # trunk half-height
         "thigh": rng.uniform(0.10, 0.19),
         "shin_ratio": rng.uniform(0.85, 1.15),
         "density": rng.uniform(0.8, 1.25),
         "bend": rng.uniform(0.45, 0.75),      # hip bend at joint zero (rad); the knee bends back twice this
         "strength": rng.uniform(1.5, 2.3)}    # motor peak torque as a multiple of M g L / 2
    p["shin"] = p["thigh"] * p["shin_ratio"]
    p["m_trunk"] = 8.0 * p["hx"] * p["hy"] * p["hz"] * 450.0 * p["density"]
    p["m_abd"] = 0.03 * p["m_trunk"] + 0.03
    p["m_thigh"] = 0.06 * p["m_trunk"] + 0.05
    p["m_shin"] = 0.04 * p["m_trunk"] + 0.03
    p["mass"] = p["m_trunk"] + 4 * (p["m_abd"] + p["m_thigh"] + p["m_shin"])
    p["leg"] = p["thigh"] + p["shin"]
    p["tau"] = p["strength"] * p["mass"] * G * p["leg"] / 2.0
    return p


def quad_gene(seed):
    from virturoid.services.morphology_builder import MorphologyBuilder
    p = draw(seed)
    b = MorphologyBuilder("legged", base_mount="free", species=f"family{FAMILY}.quad{seed}",
                          gene_id=f"quad{FAMILY}_{seed}")
    b.base("torso", shape="box", length=2 * p["hz"], radius=p["hy"], mass=p["m_trunk"])
    abd_len = 0.035
    r_th = 0.010 + 0.07 * p["thigh"]
    r_sh = 0.8 * r_th
    bend = p["bend"]
    for name, fx, sy in LEGS:
        mount = (fx * (p["hx"] - 0.02), sy * (p["hy"] + 0.01), 0.0)
        b.link(f"{name}_abd", abd_len, axis=(1.0, 0.0, 0.0), lower=-0.6, upper=0.6, torque=0.6 * p["tau"],
               radius=r_th, mass=p["m_abd"], parent="torso", mount_offset=mount, mount_euler=(math.pi, 0.0, 0.0))
        b.link(f"{name}_hip", p["thigh"], axis=(0.0, 1.0, 0.0), lower=-1.3, upper=1.3, torque=p["tau"],
               radius=r_th, mass=p["m_thigh"], mount_euler=(0.0, bend, 0.0))
        b.link(f"{name}_knee", p["shin"], axis=(0.0, 1.0, 0.0), lower=-1.1, upper=1.1, torque=p["tau"],
               radius=r_sh, mass=p["m_shin"], mount_euler=(0.0, -2.0 * bend, 0.0))
    gene = b.build()
    gene.segments[0].cross_section = (p["hx"], p["hy"])
    return gene, p


def mjx_model_from_xml(xml):
    """The compiled model with the MJX settings (cones, collisions, solver), used for training AND evaluation."""
    import re
    import mujoco
    xml = re.sub(r'<mujoco model="[^"]*">', '<mujoco model="quad">', xml, count=1)   # one name: MJX keeps names static
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.timestep = TIMESTEP
    m.opt.cone = 0
    m.opt.iterations = ITERATIONS
    m.opt.ls_iterations = LS_ITERATIONS
    floor = [g for g in range(m.ngeom) if int(m.geom_type[g]) == 0]          # the plane
    for g in range(m.ngeom):
        if g in floor:
            m.geom_contype[g], m.geom_conaffinity[g] = 1, 2
        elif int(m.geom_contype[g]) or int(m.geom_conaffinity[g]):
            m.geom_contype[g], m.geom_conaffinity[g] = 2, 1
            m.geom_condim[g] = 3
    return m


def body_xml(seed):
    """Physics-only MJCF of body ``seed`` standing on the floor (the compiler's own standing spawn height)."""
    from virturoid.services.gene_compiler import compile_gene_to_mjcf, standing_spawn_z
    gene, p = quad_gene(seed)
    xml = compile_gene_to_mjcf(gene, include_floor=True, spawn_z=standing_spawn_z(gene, meshed=False),
                               physics_only=True)
    return xml, p


def structure(m):
    """What must match across bodies for one batched MJX model."""
    return (m.nq, m.nv, m.nu, m.nbody, m.njnt, m.ngeom, tuple(m.geom_type), tuple(m.body_parentid),
            tuple(m.jnt_type), tuple(m.actuator_trnid[:, 0]))


def joint_info(m):
    """Actuated joints in actuator order: qpos and dof addresses, torque limits."""
    j = np.asarray(m.actuator_trnid[:, 0], dtype=int)
    qadr = np.asarray(m.jnt_qposadr[j], dtype=int)
    vadr = np.asarray(m.jnt_dofadr[j], dtype=int)
    lim = np.asarray([max(abs(float(m.actuator_ctrlrange[u, 0])), abs(float(m.actuator_ctrlrange[u, 1])))
                      if m.actuator_ctrllimited[u] else float(m.actuator_gear[u, 0]) for u in range(m.nu)])
    return qadr, vadr, lim


def foot_sites(m, d):
    """Per leg, the shin geom (the foot is its free end). Returns geom ids in LEGS order."""
    import mujoco
    out = []
    for name, _, _ in LEGS:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{name}_knee")
        gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b and int(m.geom_contype[g])]
        out.append(gs[0])
    return out


def stand_check(seed, seconds=3.0):
    import mujoco
    xml, p = body_xml(seed)
    m = mjx_model_from_xml(xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    qadr, vadr, lim = joint_info(m)
    q0 = d.qpos[qadr].copy()
    kp = lim / 0.4
    kd = 0.04 * kp
    z0 = float(d.qpos[2])
    for _ in range(int(seconds / m.opt.timestep)):
        d.ctrl[:] = np.clip(kp * (q0 - d.qpos[qadr]) - kd * d.qvel[vadr], -lim, lim)
        mujoco.mj_step(m, d)
    up = 1.0 - 2.0 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
    return {"seed": seed, "z0": round(z0, 3), "z": round(float(d.qpos[2]), 3), "upright": round(float(up), 3),
            "mass": round(p["mass"], 2), "leg": round(p["leg"], 3), "tau": round(p["tau"], 1),
            "hx": round(p["hx"], 3), "nu": m.nu, "ngeom": m.ngeom}


def main():
    cmd = sys.argv[1]
    if cmd == "check":
        n = int(sys.argv[2])
        ref = None
        for s in range(n):
            xml, _ = body_xml(s)
            st = structure(mjx_model_from_xml(xml))
            ref = ref or st
            r = stand_check(s)
            print(r, "same structure" if st == ref else "DIFFERENT STRUCTURE", flush=True)
    elif cmd == "export":
        out, a, b = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        models, params = [], []
        for s in range(a, b):
            xml, p = body_xml(s)
            m = mjx_model_from_xml(xml)
            if models:
                assert structure(m) == structure(models[0]), f"body {s} differs in structure"
            models.append(m)
            params.append(p)
            if s == a:
                base_xml = xml
        fields = ["body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_inertia", "geom_size",
                  "geom_pos", "geom_quat", "geom_rbound", "jnt_pos", "jnt_range", "actuator_ctrlrange",
                  "actuator_forcerange", "actuator_gear", "qpos0", "dof_armature", "dof_damping", "body_subtreemass",
                  "dof_invweight0", "body_invweight0", "geom_aabb"]
        arrs = {}
        for f in fields:
            vals = [np.asarray(getattr(m, f)) for m in models if hasattr(m, f)]
            if len(vals) == len(models):
                stack = np.stack(vals)
                if not np.allclose(stack, stack[:1]):
                    arrs["m_" + f] = stack.astype(np.float32)
        qadr, vadr, lim0 = joint_info(models[0])
        lims = np.stack([joint_info(m)[2] for m in models]).astype(np.float32)
        keys = ["hx", "hy", "hz", "thigh", "shin", "mass", "leg", "tau", "bend"]
        desc = np.array([[p[k] for k in keys] for p in params], np.float32)
        np.savez_compressed(out, base_xml=np.array(base_xml), seeds=np.arange(a, b), qadr=qadr, vadr=vadr,
                            torque=lims, desc=desc, desc_keys=np.array(keys), **arrs)
        print("exported", out, "bodies", b - a, "varying fields:", sorted(k[2:] for k in arrs), flush=True)


if __name__ == "__main__":
    main()
