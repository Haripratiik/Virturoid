# ---- train_gb: PPO in MJX for the general body network GB. One policy, no task named: it is
# ---- commanded with body-level targets (trunk speeds forward and sideways, turn rate, height, the trunk's target "up",
# ---- one foot's target point, step frequency) on the gb_world ground, with loose objects, shoves and fallen starts.
# ---- The PPO machinery (rollout, GAE, clipped loss, KL-adaptive rate, normalizers, checkpoints) is train_body.py's.
GB_CFG = dict(N=4096, T=24, iters=100000, epochs=5, minibatches=4, lr=1e-3, kl_target=0.01, gamma=0.99, lam=0.95,
              clip=0.2, ent=0.005, vcoef=1.0, hidden=(1024, 512, 256), ep_len=1000, push_p=0.003, push_v=0.6,
              strength_dr=0.1, logstd0=-0.5, logstd_lo=-3.0, logstd_hi=0.0, time_budget_s=4.5 * 3600,
              ckpt_every=100, seed=0, out="train_out", body_seeds=None, p_fallen=0.3, p_obj=0.6,
              cmd_lo=100, cmd_hi=300, mode_p=[0.45, 0.2, 0.15, 0.2], level0_hi=3, up_thr=0.75, down_thr=0.5,
              p_home=0.5, home_r=0.8, max_geom_pairs=16, max_contact_points=48,
              layout_variants=24, w_over={}, init_ckpt=None, kind_p=None, gait_form="mean",
              curr_skip_fallen=False, p_rand_level=0.0, air_t0=0.5, air_t1=1.5, air_lim=0.0, log_feet=False,
              air_h=0.0, air_k0=0.25, bound=0.0, sym=0.0, equi=False)
# command modes: 0 move, 1 posture, 2 reach, 3 stand still
GB_W = dict(vxy=1.5, wz=0.8, up=1.0, h=0.8, foot=1.5, stance=0.3, gait=0.3, slip=0.3, torque=0.02, rate=0.01,
            jlim=0.5, vz=0.0, wxy=0.0, air=0.0)        # vz, wxy: legged_gym's bounce and wobble costs, off
GB_PRIV_DIM = 1 + 9 + 12 + 6 + 6 + 4 + 4 + 4 + len(KINDS)    # 54


def gb_mirror_maps():
    """The left-right mirror of the actor's input (gb_actor_obs, GB_OBS_DIM) and output (12 joint targets) as signed
    permutations: mirrored[i] = sign[i] * x[perm[i]].
    Joints are FL FR HL HR x (abd, hip, knee): legs swap left and right; abduction turns about x and changes sign, hip
    and knee turn about y and do not. Trunk: the up vector and the linear velocity flip y; the angular velocity, a
    pseudo-vector, flips x and z. Clock: the mirror swaps the plan's diagonal pairs, which is the plan half a cycle on,
    so (sin, cos) -> (-sin, -cos). Command: vy, wz, the up target's y and the foot target's y flip; the foot one-hot
    swaps legs. Body descriptor: unchanged (all of it is left-right symmetric)."""
    jperm = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
    jsign = [-1.0, 1.0, 1.0] * 4
    perm, sign = [], []

    def add(idx, sg, base):
        perm.extend(base + i for i in idx)
        sign.extend(float(x) for x in sg)
    add([0, 1, 2], [1, -1, 1], 0)                          # -up_b
    add([0, 1, 2], [-1, 1, -1], 3)                         # 0.25 * angular velocity (trunk frame)
    add([0, 1, 2], [1, -1, 1], 6)                          # linear velocity (trunk frame) / s
    for base in (9, 21, 33):                               # joint angles, joint speeds, previous action
        add(jperm, jsign, base)
    add([0, 1], [-1, -1], 45)                              # clock
    add([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 10, 13, 12, 14],
        [1, -1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1], 47)    # command
    add(list(range(9)), [1] * 9, 62)                       # body descriptor
    assert len(perm) == GB_OBS_DIM and sorted(perm) == list(range(GB_OBS_DIM)), (len(perm), GB_OBS_DIM)
    return perm, sign, jperm, jsign


def train_gb():
    install()
    import jax
    import jax.numpy as jp
    import numpy as np
    import optax
    from mujoco import mjx

    cfg = dict(GB_CFG)
    cfg.update(json.loads(os.environ.get("VRT_CFG", "{}")))
    W = dict(GB_W)
    W.update(cfg["w_over"])
    os.makedirs(cfg["out"], exist_ok=True)
    print("jax", jax.__version__, jax.devices(), "cfg", cfg, "W", W, flush=True)
    N, T = cfg["N"], cfg["T"]
    pack = unpack(BODY_DATA)
    seeds = sorted(pack, key=int)
    if cfg["body_seeds"] is not None:
        seeds = [s for s in seeds if int(s) in set(int(b) for b in cfg["body_seeds"])]
    base = [mj_model(pack[s]["xml"]) for s in seeds]
    consts = [body_consts(m, pack[s]["p"]) for m, s in zip(base, seeds)]
    settled = [settle(m, c) for m, c in zip(base, consts)]
    models = [gb_model(gb_xml(pack[s]["xml"], int(s), cfg["max_geom_pairs"], cfg["max_contact_points"]))
              for s in seeds]
    m0 = models[0]
    assert m0.nq == 33 and m0.nv == 30 and m0.nmocap == NK, (m0.nq, m0.nv, m0.nmocap)
    import mujoco
    gid = lambda nm: mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, nm)
    bid = lambda nm: mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, nm)
    torso_b = bid("torso")
    assert torso_b == 1
    PARTS = [g for g in range(m0.ngeom) if int(m0.geom_contype[g]) == 2]      # trunk, 4 thighs, 4 lower legs
    assert len(PARTS) == 9, PARTS
    PARTS_J = jp.asarray(PARTS)
    FEET_P = jp.asarray([PARTS.index(int(f)) for f in consts[0]["feet"]])   # lower legs, LEGS order
    assert all(np.array_equal(c_["feet"], consts[0]["feet"]) for c_ in consts)
    mx0, tdef, leaves0, stacked = batched_model(models)
    B = len(models)
    print(f"bodies {B} (seeds {seeds[0]}..{seeds[-1]}), varying leaves {len(stacked)}, ncon "
          f"{mjx.make_data(mx0)._impl.ncon}", flush=True)
    rng = np.random.default_rng(cfg["seed"])
    body = np.arange(N) % B
    model, axes = per_env_model(tdef, leaves0, stacked, jp.asarray(body))
    stack = lambda k: np.stack([c[k] for c in consts])
    strength = 1.0 + cfg["strength_dr"] * rng.uniform(-1, 1, (N, 1))
    tau = jp.asarray(stack("tau")[body] * strength, dtype=jp.float32)
    kp = jp.asarray(stack("kp")[body], dtype=jp.float32)
    kd = jp.asarray(stack("kd")[body], dtype=jp.float32)
    feet = jp.asarray(consts[0]["feet"])
    foot_r = jp.asarray(stack("foot_r")[body], dtype=jp.float32)
    foot_hl = jp.asarray(stack("foot_hl")[body], dtype=jp.float32)
    leg = jp.asarray(np.asarray([c["leg"] for c in consts])[body], dtype=jp.float32)
    desc = jp.asarray(stack("desc")[body], dtype=jp.float32)
    z_stand = jp.asarray(np.asarray([z for _, z in settled])[body], dtype=jp.float32)
    s_scale = jp.sqrt(G * z_stand)
    q_set = jp.asarray(np.stack([q for q, _ in settled])[body], dtype=jp.float32)       # (N, 19)
    jl = np.asarray(m0.jnt_range[1:13], np.float32)
    J_LIM = jp.asarray(np.abs(jl).max(1))
    # each body's standing foot tips in its trunk frame: the reach targets are offsets from these
    tips0 = []
    for mb, (q_, _), cfe in zip(base, settled, consts):
        dd = mujoco.MjData(mb)
        dd.qpos[:] = q_
        mujoco.mj_forward(mb, dd)
        Rb = dd.xmat[1].reshape(3, 3)
        tp, _ = foot_state(np, dd.geom_xpos[None], dd.geom_xmat.reshape(1, -1, 3, 3), cfe["feet"],
                           cfe["foot_hl"][None], cfe["foot_r"][None])
        tips0.append((tp[0] - dd.xpos[1][None]) @ Rb)
    TIP0 = jp.asarray(np.stack(tips0)[body], dtype=jp.float32)                           # (N, 4, 3)
    OP = [obj_params(int(s)) for s in seeds]
    obj_half_z = jp.asarray(np.asarray([[o["box"][2], o["ball"]] for o in OP])[body], dtype=jp.float32)   # (N, 2)
    obj_rxy = jp.asarray(np.asarray([[math.hypot(o["box"][0], o["box"][1]), o["ball"]] for o in OP])[body],
                         dtype=jp.float32)                                               # (N, 2)
    LT = layout_table(cfg["seed"], cfg["layout_variants"])
    V = cfg["layout_variants"]
    LAY_POS, LAY_QUAT = jp.asarray(LT["pos"]), jp.asarray(LT["quat"])
    LAY_SPAWN, LAY_SPOTS = jp.asarray(LT["spawn"]), jp.asarray(LT["spots"])
    KIND_PJ = jp.asarray(np.asarray(cfg["kind_p"] or KIND_P) / np.sum(cfg["kind_p"] or KIND_P))
    print(f"layouts {LT['pos'].shape[0]} ({len(KINDS)} kinds x {N_LEVELS} levels x {V}); parts {PARTS}", flush=True)

    MIR = [jp.asarray(x) for x in gb_mirror_maps()]        # obs perm, obs sign, action perm, action sign
    vstep = jax.vmap(mjx.step, in_axes=(axes, 0))
    vfwd = jax.vmap(mjx.forward, in_axes=(axes, 0))
    GG = (0, 0, 0, 1, 0, 0)

    def ray1(m, d, p, v):
        dist, _ = mjx.ray(m, d, p, v, geomgroup=GG)
        return dist
    vray = jax.vmap(jax.vmap(ray1, in_axes=(None, None, 0, 0)), in_axes=(axes, 0, 0, 0))

    d0 = mjx.make_data(mx0)
    first = jax.tree_util.tree_map(lambda x: jp.broadcast_to(x, (N,) + x.shape), d0)

    # ---------------------------------------------------------------- resets and commands
    def qz(yaw):
        return jp.stack([jp.cos(yaw / 2), 0 * yaw, 0 * yaw, jp.sin(yaw / 2)], -1)

    def qmul(p, q):
        a1, b1, c1, d1 = [p[..., i] for i in range(4)]
        a2, b2, c2, d2 = [q[..., i] for i in range(4)]
        return jp.stack([a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
                         a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2], -1)

    def rot_xy(p, yaw):
        c, s = jp.cos(yaw)[:, None], jp.sin(yaw)[:, None]
        return jp.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1], p[..., 2]], -1)

    def reset_state(key, level):
        """Fresh qpos, qvel, mocap for every env (applied where done) and the layout kind drawn."""
        ks = jax.random.split(key, 10)
        kind = jax.random.choice(ks[0], len(KINDS), (N,), p=KIND_PJ)
        var = jax.random.randint(ks[1], (N,), 0, V)
        idx = (kind * N_LEVELS + level) * V + var
        yaw_l = jax.random.uniform(ks[2], (N,), maxval=2 * math.pi)
        mpos = rot_xy(LAY_POS[idx], yaw_l)
        mquat = qmul(jp.broadcast_to(qz(yaw_l)[:, None, :], (N, NK, 4)), LAY_QUAT[idx])
        spawn = LAY_SPAWN[idx]
        spots = rot_xy(LAY_SPOTS[idx], yaw_l)                                              # (N, 2, 3)
        fallen = jax.random.uniform(ks[3], (N,)) < cfg["p_fallen"]
        yaw_r = jax.random.uniform(ks[4], (N,), maxval=2 * math.pi)
        qr = jax.random.normal(ks[5], (N, 4))
        qr = qr / jp.linalg.norm(qr, axis=1, keepdims=True)
        quat = jp.where(fallen[:, None], qr, qz(yaw_r))
        z = jp.where(fallen, spawn + jax.random.uniform(ks[6], (N,), minval=0.45, maxval=0.6),
                     q_set[:, 2] + spawn)
        joints = q_set[:, 7:19] + jp.where(fallen[:, None], jax.random.uniform(ks[7], (N, 12), minval=-0.5,
                                                                                 maxval=0.5), 0.0)
        use_obj = (jax.random.uniform(ks[8], (N, 2)) < cfg["p_obj"]) & jp.isfinite(spots[..., 2])
        r_sp = jp.linalg.norm(spots[..., :2], axis=-1)
        grow = jp.maximum(1.0, (0.3 + obj_rxy) / jp.maximum(r_sp, 1e-3))
        spots = jp.concatenate([spots[..., :2] * grow[..., None], spots[..., 2:] + 0.1], -1)
        park = jp.stack([jp.asarray([30.0, 33.0])[None, :].repeat(N, 0), jp.full((N, 2), 30.0),
                         jp.zeros((N, 2))], -1)
        opos = jp.where(use_obj[..., None], jp.nan_to_num(spots), park)
        opos = opos.at[..., 2].add(obj_half_z + 0.005)
        oq = jp.broadcast_to(jp.asarray([1.0, 0.0, 0.0, 0.0]), (N, 2, 4))
        qpos = jp.concatenate([jp.zeros((N, 2)), z[:, None], quat, joints,
                               opos[:, 0], oq[:, 0], opos[:, 1], oq[:, 1]], 1)
        return qpos, jp.zeros((N, 30)), mpos, mquat, kind, fallen

    def sample_cmd(key, rel_h=None):
        """(N, 15) commands, the mode, and a reach target's sweep (start, end, seconds). rel_h (N, 2): the way
        back to the layout's centre in the heading frame; half the moving commands of a robot more than home_r away
        head that way (no turn), so the robot keeps crossing the ground it was given instead of leaving it."""
        k = jax.random.split(key, 28)
        U = lambda i, lo, hi, shape=(N,): jax.random.uniform(k[i], shape, minval=lo, maxval=hi)
        mode = jax.random.choice(k[0], 4, (N,), p=jp.asarray(cfg["mode_p"]))
        # moving
        vx = jp.where(U(1, 0, 1) < 0.2, 0.0, U(2, -0.5, 1.0))
        vy = jp.where(U(3, 0, 1) < 0.5, 0.0, U(4, -0.5, 0.5))
        wz = jp.where(U(5, 0, 1) < 0.4, 0.0, U(6, -1.5, 1.5))
        h_mv = jp.where(U(7, 0, 1) < 0.6, 1.0, U(8, 0.5, 1.05))
        if rel_h is not None:
            dist = jp.linalg.norm(rel_h, axis=1)
            home = (U(24, 0, 1) < cfg["p_home"]) & (dist > cfg["home_r"])
            th = jp.arctan2(rel_h[:, 1], rel_h[:, 0])
            sp = U(25, 0.2, 0.8)
            vx = jp.where(home, jp.clip(sp * jp.cos(th), -0.5, 1.0), vx)
            vy = jp.where(home, jp.clip(sp * jp.sin(th), -0.5, 0.5), vy)
            wz = jp.where(home, 0.0, wz)
        lean = U(9, 0, 1) < 0.3
        p_mv = jp.where(lean, U(10, -20.0, 20.0), 0.0)
        r_mv = jp.where(lean, U(11, -20.0, 20.0), 0.0)
        # posture: lean, side, back, nose, crouch
        pk = jax.random.choice(k[12], 5, (N,), p=jp.asarray([0.3, 0.25, 0.15, 0.1, 0.2]))
        sgn = jp.where(U(13, 0, 1) < 0.5, -1.0, 1.0)
        p_po = jp.select([pk == 0, pk == 1, pk == 2, pk == 3], [U(14, -35.0, 35.0), U(15, -15.0, 15.0),
                                                                 U(15, -30.0, 30.0), sgn * U(16, 35.0, 70.0)], 0.0)
        r_po = jp.select([pk == 0, pk == 1, pk == 2], [U(17, -35.0, 35.0), sgn * U(18, 70.0, 100.0),
                                                       180.0 + U(18, -30.0, 30.0)], 0.0)
        h_po = jp.select([pk == 0, pk == 4], [U(19, 0.45, 1.05), U(19, 0.3, 0.75)], 1.0)
        mv, po, re = mode == 0, mode == 1, mode == 2
        vx, vy, wz = jp.where(mv, vx, 0.0), jp.where(mv, vy, 0.0), jp.where(mv, wz, 0.0)
        pitch = jp.where(mv, p_mv, jp.where(po, p_po, 0.0))
        roll = jp.where(mv, r_mv, jp.where(po, r_po, 0.0))
        h = jp.where(mv, h_mv, jp.where(po, h_po, jp.where(re, U(20, 0.8, 1.0), 1.0)))
        pr, rr = jp.radians(pitch), jp.radians(roll)
        u = jp.stack([jp.sin(pr), jp.cos(pr) * jp.sin(rr), jp.cos(pr) * jp.cos(rr)], 1)
        # reach: one foot to a point offset from where it stands (scaled by the leg), 50% sweeping there
        legi = jax.random.randint(k[21], (N,), 0, 4)
        side = jp.where((legi == 0) | (legi == 2), 1.0, -1.0)            # outward is +y for left legs
        sc = (leg / 0.33)[:, None]
        rnd = jax.random.uniform(k[22], (N, 2, 3))
        off_end = sc * jp.stack([-0.08 + 0.26 * rnd[:, 0, 0], side * (-0.04 + 0.14 * rnd[:, 0, 1]),
                                 0.02 + 0.16 * rnd[:, 0, 2]], 1)
        off_st = sc * jp.stack([-0.03 + 0.06 * rnd[:, 1, 0], side * 0.03 * rnd[:, 1, 1], 0.02 + 0.04 * rnd[:, 1, 2]], 1)
        base_tip = jp.take_along_axis(TIP0, legi[:, None, None].repeat(3, 2), 1)[:, 0]
        sweep = U(23, 0, 1) < 0.5
        p_end = base_tip + off_end
        p_st = jp.where(sweep[:, None], base_tip + off_st, p_end)
        T_sw = U(27, 0.5, 2.0)
        onehot = jax.nn.one_hot(legi, 4) * re[:, None]
        speed = jp.sqrt(vx ** 2 + vy ** 2)
        f = jp.clip(2.0 + 1.2 * jp.clip(speed, 0.0, 1.0) + U(26, -0.3, 0.3), 1.5, 3.6)
        p0 = p_st * re[:, None]
        cmd = jp.concatenate([vx[:, None], vy[:, None], wz[:, None], h[:, None], u, p0, onehot, f[:, None]], 1)
        return cmd, mode, p_st, p_end, T_sw

    # ---------------------------------------------------------------- one control step
    def parts_touch(d):
        cg = d._impl.contact.geom                          # (N, ncon, 2)
        cd = d._impl.contact.dist                          # (N, ncon)
        near = cd < 0.01
        hit = (cg[..., 0][..., None] == PARTS_J) | (cg[..., 1][..., None] == PARTS_J)   # (N, ncon, 9)
        return jp.any(hit & near[..., None], axis=1).astype(jp.float32)                   # (N, 9)

    def ground_rays(d, R):
        """Height of the trunk above the ground below it, and 4 ground probes ahead/behind/left/right (critic)."""
        c = d.qpos[:, 0:3]
        hx = R[:, :, 0] * jp.asarray([1.0, 1.0, 0.0])
        hx = hx / (jp.linalg.norm(hx, axis=1, keepdims=True) + 1e-6)
        hy = jp.stack([-hx[:, 1], hx[:, 0], 0 * hx[:, 0]], 1)
        offs = jp.stack([0 * hx, 0.3 * hx, -0.3 * hx, 0.3 * hy, -0.3 * hy], 1)                 # (N, 5, 3)
        pnt = c[:, None, :] + offs + jp.asarray([0.0, 0.0, 0.05])
        vec = jp.broadcast_to(jp.asarray([0.0, 0.0, -1.0]), pnt.shape)
        dist = vray(model, d, pnt, vec)                                                        # (N, 5)
        dist = jp.where(dist < 0, 3.0, dist) - 0.05
        return dist[:, 0], dist[:, 1:] - dist[:, :1]

    def priv_obs(d, R, hgt, probes, touch, mode, cmd, phase, kind):
        tip, _ = foot_state(jp, d.geom_xpos, d.geom_xmat, feet, foot_hl, foot_r)
        tip_b = jp.einsum("bji,bkj->bki", R, tip - d.qpos[:, None, 0:3]).reshape(N, 12)
        orel = jp.stack([d.qpos[:, 19:22], d.qpos[:, 26:29]], 1) - d.qpos[:, None, 0:3]
        orel = jp.clip(jp.einsum("bji,bkj->bki", R, orel), -3.0, 3.0).reshape(N, 6)
        ovel = jp.clip(jp.stack([d.qvel[:, 18:21], d.qvel[:, 24:27]], 1).reshape(N, 6), -5.0, 5.0)
        C = gb_contact_plan(jp, phase, cmd[:, 14])
        return jp.concatenate([(hgt / z_stand)[:, None], touch, tip_b, orel, ovel, probes,
                               jax.nn.one_hot(mode, 4), C, jax.nn.one_hot(kind, len(KINDS))], 1)

    def env_step(st, a, key):
        a = jp.clip(a, -GB_ACLIP, GB_ACLIP)
        cmd, mode = st["cmd"], st["mode"]

        def sub(d, _):
            u = pd_torque(jp, a, d.qpos[:, 7:19], d.qvel[:, 6:18], kp, kd, tau)
            return vstep(model, d.replace(ctrl=u)), u
        d, us = jax.lax.scan(sub, st["data"], None, length=DECIM)
        ks = jax.random.split(key, 6)
        push = jax.random.uniform(ks[0], (N,)) < cfg["push_p"]
        dv = cfg["push_v"] * jax.random.uniform(ks[1], (N, 2), minval=-1.0, maxval=1.0)
        d = d.replace(qvel=d.qvel.at[:, 0:2].add(jp.where(push[:, None], dv, 0.0)))
        phase = (st["phase"] + cmd[:, 14] * DT_CTRL) % 1.0
        R = quat_mat(jp, d.qpos[:, 3:7])
        up_b = R[:, 2, :]
        vw = d.qvel[:, 0:3]
        wb = d.qvel[:, 3:6]
        cy, sy = R[:, 0, 0], R[:, 1, 0]
        nrm = jp.sqrt(cy ** 2 + sy ** 2) + 1e-6
        cy, sy = cy / nrm, sy / nrm
        vh = jp.stack([cy * vw[:, 0] + sy * vw[:, 1], -sy * vw[:, 0] + cy * vw[:, 1]], 1)
        wz = jp.einsum("bj,bj->b", R[:, 2, :], wb)
        hgt, probes = ground_rays(d, R)
        hrel = hgt / z_stand
        touch = parts_touch(d)
        down = touch[:, FEET_P]
        tip, _ = foot_state(jp, d.geom_xpos, d.geom_xmat, feet, foot_hl, foot_r)
        vfoot = (tip - st["tip_prev"]) / DT_CTRL
        slip = jp.minimum(jp.linalg.norm(vfoot[..., :2], axis=-1) / (0.1 * s_scale[:, None]), 3.0)
        slip = slip * (1.0 - st["fresh"].astype(jp.float32))[:, None]
        # the reach target sweeps from its start to its end
        tcm = st["tcm"] + 1
        frac = jp.clip(tcm * DT_CTRL / st["T_sw"], 0.0, 1.0)[:, None]
        p_tgt = st["p_st"] + (st["p_end"] - st["p_st"]) * frac
        is_re = (mode == 2).astype(jp.float32)
        cmd = cmd.at[:, 7:10].set(p_tgt * is_re[:, None])
        u_t = cmd[:, 4:7]
        w_h = jp.clip(u_t[:, 2], 0.0, 1.0) ** 2
        tip_b = jp.einsum("bji,bkj->bki", R, tip - d.qpos[:, None, 0:3])
        legi = jp.argmax(cmd[:, 10:14], 1)
        p_f = jp.take_along_axis(tip_b, legi[:, None, None].repeat(3, 2), 1)[:, 0]
        oth = 1.0 - jax.nn.one_hot(legi, 4)
        is_mv = (mode == 0).astype(jp.float32)
        moving = is_mv * ((jp.abs(cmd[:, 0]) + jp.abs(cmd[:, 1]) > 0.05) | (jp.abs(cmd[:, 2]) > 0.1)) * (
            up_b[:, 2] > 0.8)
        # air time (step 7): seconds each foot has been off the ground during this stretch of moving
        air = jp.where((down > 0.5) | (moving <= 0)[:, None], 0.0, st["air"] + DT_CTRL)
        C = gb_contact_plan(jp, phase, cmd[:, 14])
        c_up = jp.sum(up_b * u_t, 1)
        align = jp.clip(c_up, 0.0, 1.0)                 # speed and turn tracking count once the posture is right
        r_vxy = jp.exp(-jp.sum((vh - cmd[:, 0:2]) ** 2, 1) / 0.06) * align
        r_wz = jp.exp(-(wz - cmd[:, 2]) ** 2 / 0.15) * align
        r_up_sharp = jp.exp(-(1.0 - c_up) / 0.04)
        r_up = 0.5 * r_up_sharp + 0.5 * (1.0 + c_up) / 2.0
        r_h = 0.5 * jp.exp(-((hrel - cmd[:, 3]) / 0.08) ** 2) + 0.5 * jp.clip(1.0 - jp.abs(hrel - cmd[:, 3]) / 0.6,
                                                                               0.0, 1.0)
        r_foot = jp.exp(-jp.sum((p_f - p_tgt) ** 2, 1) / 0.0025)
        terms = {
            "vxy": W["vxy"] * r_vxy, "wz": W["wz"] * r_wz, "up": W["up"] * r_up, "h": W["h"] * w_h * r_h,
            "foot": W["foot"] * is_re * r_foot,
            "stance": W["stance"] * is_re * jp.sum(oth * down, 1) / 3.0,
            "gait": W["gait"] * moving * (jp.min(1.0 - jp.abs(C - down), 1) if cfg["gait_form"] == "min"
                                          else jp.mean(1.0 - jp.abs(C - down), 1)),
            "slip": -W["slip"] * jp.mean(down * slip ** 2, 1),
            "torque": -W["torque"] * jp.mean((us[-1] / tau) ** 2, 1),
            "rate": -W["rate"] * jp.mean((a - st["a_prev"]) ** 2, 1),
            "jlim": -W["jlim"] * jp.mean((jp.maximum(jp.abs(d.qpos[:, 7:19]) - 0.9 * J_LIM, 0.0) / 0.1) ** 2, 1),
            "vz": -W["vz"] * is_mv * vw[:, 2] ** 2,
            "wxy": -W["wxy"] * is_mv * (wb[:, 0] ** 2 + wb[:, 1] ** 2),
        }
        if cfg["air_h"] > 0:                            # each foot's height above the ground below it
            fpnt = tip + jp.asarray([0.0, 0.0, 0.05])
            fh = vray(model, d, fpnt, jp.broadcast_to(jp.asarray([0.0, 0.0, -1.0]), fpnt.shape))
            fh = jp.where(fh < 0, cfg["air_h"] + 0.05, fh) - 0.05
            hfac = cfg["air_k0"] + (1.0 - cfg["air_k0"]) * jp.clip(fh / cfg["air_h"], 0.0, 1.0)
        else:
            fh, hfac = None, 1.0
        if W["air"] > 0:
            terms["air"] = -W["air"] * moving * jp.sum(
                jp.clip((air - cfg["air_t0"]) / (cfg["air_t1"] - cfg["air_t0"]), 0.0, 1.0) * hfac, 1)
        rew = sum(terms.values())
        finite = jp.isfinite(d.qpos).all(1) & jp.isfinite(d.qvel).all(1)
        wild = (jp.abs(d.qvel) > 100.0).any(1) | (jp.abs(d.qpos[:, 0:2]) > 40.0).any(1)
        term = ~finite | wild
        air_bad = ((moving > 0) & jp.any(air > cfg["air_lim"], 1)) if cfg["air_lim"] > 0 else jp.zeros_like(term)
        term = term | air_bad
        t = st["t"] + 1
        trunc = (t >= cfg["ep_len"]) & ~term
        rew = jp.where(term, 0.0, jp.nan_to_num(rew))
        score = (r_vxy + r_wz + r_up_sharp) / 3.0
        ep_score = st["ep_score"] + score
        cobs_f = jp.concatenate([gb_actor_obs(jp, d.qpos, d.qvel, a, phase, cmd, desc, s_scale),
                                 priv_obs(d, R, hgt, probes, touch, mode, cmd, phase, st["kind"])], 1)
        done = term | trunc
        info = {"r_" + k_: v_ for k_, v_ in terms.items()}
        info.update({"score": score, "fall": (up_b[:, 2] < 0.3).astype(jp.float32), "term": term.astype(jp.float32),
                     "e_vxy": jp.sqrt(jp.sum((vh - cmd[:, 0:2]) ** 2, 1)), "e_up_deg": jp.degrees(jp.arccos(
                         jp.clip(jp.sum(up_b * u_t, 1), -1.0, 1.0))), "level": st["level"].astype(jp.float32),
                     "e_foot": jp.sqrt(jp.sum((p_f - p_tgt) ** 2, 1)), "touch_trunk": touch[:, 0],
                     "mode_f": mode.astype(jp.float32), "up_raw": r_up_sharp})
        if cfg["log_feet"]:
            info.update({"mv": moving, "air_bad": air_bad.astype(jp.float32),
                         **{f"dn_mv{j_}": down[:, j_] * moving for j_ in range(4)}})
            if fh is not None:
                info.update({f"fh_mv{j_}": jp.clip(fh[:, j_], 0.0, 1.0) * moving for j_ in range(4)})
        # curriculum at the end of an episode, then resets
        mean_sc = ep_score / jp.maximum(t, 1)
        chg = (done & ~st["fstart"]) if cfg["curr_skip_fallen"] else done
        lvl = st["level"] + jp.where(chg & (mean_sc > cfg["up_thr"]), 1, 0) - jp.where(chg & (mean_sc < cfg[
            "down_thr"]), 1, 0)
        lvl = jp.clip(lvl, 0, N_LEVELS - 1)
        if cfg["p_rand_level"] > 0:
            kr1, kr2 = jax.random.split(jax.random.fold_in(ks[2], 7))
            rnd = done & (jax.random.uniform(kr1, (N,)) < cfg["p_rand_level"])
            lvl = jp.where(rnd, jax.random.randint(kr2, (N,), 0, N_LEVELS), lvl)
        qpos_n, qvel_n, mpos_n, mquat_n, kind_n, fall_n = reset_state(ks[2], lvl)
        dm = done[:, None]
        d = d.replace(qpos=jp.where(dm, qpos_n, d.qpos), qvel=jp.where(dm, qvel_n, d.qvel),
                      mocap_pos=jp.where(done[:, None, None], mpos_n, d.mocap_pos),
                      mocap_quat=jp.where(done[:, None, None], mquat_n, d.mocap_quat),
                      qacc_warmstart=jp.where(dm, 0.0, d.qacc_warmstart))
        kind = jp.where(done, kind_n, st["kind"])
        tc = st["tc"] - 1
        rel_w = -d.qpos[:, 0:2]                         # the layout's centre is the start point (0, 0)
        rel_h = jp.stack([cy * rel_w[:, 0] + sy * rel_w[:, 1], -sy * rel_w[:, 0] + cy * rel_w[:, 1]], 1)
        rel_h = jp.where(done[:, None], 0.0, rel_h)
        new_cmd, new_mode, n_pst, n_pend, n_T = sample_cmd(ks[3], rel_h)
        resample = done | (tc <= 0)
        cmd = jp.where(resample[:, None], new_cmd, cmd)
        mode = jp.where(resample, new_mode, mode)
        p_st = jp.where(resample[:, None], n_pst, st["p_st"])
        p_end = jp.where(resample[:, None], n_pend, st["p_end"])
        T_sw = jp.where(resample, n_T, st["T_sw"])
        tcm = jp.where(resample, 0, tcm)
        tc = jp.where(resample, jax.random.randint(ks[4], (N,), cfg["cmd_lo"], cfg["cmd_hi"]), tc)
        phase = jp.where(done, jax.random.uniform(ks[5], (N,)), phase)
        t = jp.where(done, 0, t)
        a_prev = jp.where(dm, 0.0, a)
        st = dict(data=d, cmd=cmd, mode=mode, phase=phase, a_prev=a_prev, t=t, tc=tc, tcm=tcm, p_st=p_st,
                  p_end=p_end, T_sw=T_sw, tip_prev=tip, level=lvl, ep_score=jp.where(done, 0.0, ep_score),
                  kind=kind, fresh=done, fstart=jp.where(done, fall_n, st["fstart"]),
                  air=jp.where(dm, 0.0, air))
        obs = gb_actor_obs(jp, d.qpos, d.qvel, a_prev, phase, cmd, desc, s_scale)
        cobs = jp.concatenate([obs, priv_obs(d, R, hgt, probes, touch, mode, cmd, phase, kind)], 1)
        return st, jp.nan_to_num(obs), jp.nan_to_num(cobs), rew, term, trunc, jp.nan_to_num(cobs_f), info

    def env_reset_all(key):
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        level = jax.random.randint(k1, (N,), 0, cfg["level0_hi"] + 1)
        qpos, qvel, mpos, mquat, kind, fallen = reset_state(k2, level)
        d = first.replace(qpos=qpos, qvel=qvel, mocap_pos=mpos, mocap_quat=mquat)
        d = jax.jit(lambda dd: vfwd(model, dd))(d)
        cmd, mode, p_st, p_end, T_sw = sample_cmd(k3)
        tip, _ = foot_state(jp, d.geom_xpos, d.geom_xmat, feet, foot_hl, foot_r)
        return dict(data=d, cmd=cmd, mode=mode, phase=jax.random.uniform(k4, (N,)), a_prev=jp.zeros((N, 12)),
                    t=jax.random.randint(k5, (N,), 0, cfg["ep_len"]), tc=jp.full((N,), cfg["cmd_hi"]),
                    tcm=jp.zeros((N,), jp.int32), p_st=p_st, p_end=p_end, T_sw=T_sw, tip_prev=tip,
                    level=level, ep_score=jp.zeros((N,)), kind=kind, fresh=jp.ones((N,), bool),
                    fstart=fallen, air=jp.zeros((N, 4)))

    # ---------------------------------------------------------------- PPO (train_body.py's)
    OD, CD = GB_OBS_DIM, GB_OBS_DIM + GB_PRIV_DIM

    def init_mlp(key, sizes, out_gain):
        layers = []
        ks = jax.random.split(key, len(sizes) - 1)
        for i, (a_, b_) in enumerate(zip(sizes[:-1], sizes[1:])):
            gain = out_gain if i == len(sizes) - 2 else math.sqrt(2.0)
            W_ = jax.nn.initializers.orthogonal(gain)(ks[i], (a_, b_), jp.float32)
            layers.append((W_, jp.zeros((b_,), jp.float32)))
        return layers

    key = jax.random.PRNGKey(cfg["seed"])
    key, ka, kc_ = jax.random.split(key, 3)
    H = list(cfg["hidden"])
    params = {"actor": init_mlp(ka, [OD] + H + [12], 0.01), "critic": init_mlp(kc_, [CD] + H + [1], 1.0),
              "logstd": jp.full((12,), cfg["logstd0"], jp.float32)}
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())
    opt_state = opt.init(params)

    def norm_init(dim):
        return {"mean": jp.zeros(dim), "var": jp.ones(dim), "count": jp.asarray(1e-4)}

    def norm_update(nm, x):
        x = x.reshape(-1, x.shape[-1])
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        tot = nm["count"] + bc
        delta = bm - nm["mean"]
        mean = nm["mean"] + delta * bc / tot
        m2 = nm["var"] * nm["count"] + bv * bc + delta ** 2 * nm["count"] * bc / tot
        return {"mean": mean, "var": m2 / tot, "count": tot}

    def nrm(nm, x):
        return jp.clip((x - nm["mean"]) / jp.sqrt(nm["var"] + 1e-8), -10.0, 10.0)

    def logstd_of(p):
        ls = jp.clip(p["logstd"], cfg["logstd_lo"], cfg["logstd_hi"])
        if cfg["equi"]:                                 # step 9: one std per mirror pair of joints
            ls = 0.5 * (ls + ls[MIR[2]])
        return ls

    def actor_mean(pa, xn):
        """The actor's mean on normalized inputs. With equi (step 9) the average of the network and its mirror, so a
        mirrored input gives exactly the mirrored output: pi(M_s x) = M_a pi(x)."""
        m1 = mlp(jp, pa, xn)
        if not cfg["equi"]:
            return m1
        m2 = mlp(jp, pa, xn[:, MIR[0]] * MIR[1])
        return 0.5 * (m1 + m2[:, MIR[2]] * MIR[3])

    def obs_norm_update(nm, x):
        if not cfg["equi"]:
            return norm_update(nm, x)
        x = x.reshape(-1, x.shape[-1])                  # step 9: each sample and its mirror, then exactly symmetric
        nm = norm_update(nm, jp.concatenate([x, x[:, MIR[0]] * MIR[1]], 0))
        return {"mean": 0.5 * (nm["mean"] + nm["mean"][MIR[0]] * MIR[1]), "var": 0.5 * (nm["var"] + nm["var"][MIR[0]]),
                "count": nm["count"]}

    def fold_equi(layers):
        """The equivariant actor as one plain MLP twice as wide (what eval_policy.load_policy reads): branch one sees
        x, branch two M_s x, the last layer averages branch one with the mirror M_a of branch two."""
        perm, sign, jperm, jsign = [np.asarray(v) for v in gb_mirror_maps()]
        L_ = [(np.asarray(W_, np.float64), np.asarray(b_, np.float64)) for W_, b_ in layers]
        out = []
        for i, (W_, b_) in enumerate(L_):
            if i == 0:                                  # (x[perm] * sign) @ W == x @ W2 with W2[perm[k]] = sign[k] W[k]
                W2 = np.zeros_like(W_)
                W2[perm] = W_ * np.asarray(sign, np.float64)[:, None]
                Wf, bf = np.concatenate([W_, W2], 1), np.concatenate([b_, b_])
            elif i < len(L_) - 1:
                Z = np.zeros_like(W_)
                Wf, bf = np.block([[W_, Z], [Z, W_]]), np.concatenate([b_, b_])
            else:                                       # (y[jperm] * jsign) for branch two, then the average
                js = np.asarray(jsign, np.float64)
                Wf = np.concatenate([0.5 * W_, 0.5 * W_[:, jperm] * js[None, :]], 0)
                bf = 0.5 * (b_ + b_[jperm] * js)
            out.append((Wf.astype(np.float32), bf.astype(np.float32)))
        assert len(L_) >= 2
        return out

    def rollout(params, norms, st, obs, cobs, key):
        def one(carry, k):
            st, obs, cobs = carry
            ka_, ke = jax.random.split(k)
            mean = actor_mean(params["actor"], nrm(norms["obs"], obs))
            ls = logstd_of(params)
            a = mean + jp.exp(ls) * jax.random.normal(ka_, mean.shape)
            logp = jp.sum(-0.5 * ((a - mean) / jp.exp(ls)) ** 2 - ls - 0.5 * math.log(2 * math.pi), -1)
            v = mlp(jp, params["critic"], nrm(norms["cobs"], cobs))[:, 0]
            st2, obs2, cobs2, rew, term, trunc, cobs_f, info = env_step(st, a, ke)
            vf = mlp(jp, params["critic"], nrm(norms["cobs"], cobs_f))[:, 0]
            rew = rew + cfg["gamma"] * trunc * vf
            out = dict(obs=obs, cobs=cobs, a=a, logp=logp, mean=mean, v=v, rew=rew,
                       done=(term | trunc).astype(jp.float32), info=info)
            return (st2, obs2, cobs2), out
        (st, obs, cobs), traj = jax.lax.scan(one, (st, obs, cobs), jax.random.split(key, T))
        last_v = mlp(jp, params["critic"], nrm(norms["cobs"], cobs))[:, 0]
        return st, obs, cobs, traj, last_v

    def gae(traj, last_v):
        def f(carry, x):
            adv_n, v_n = carry
            r, v, dn = x
            delta = r + cfg["gamma"] * v_n * (1 - dn) - v
            adv = delta + cfg["gamma"] * cfg["lam"] * (1 - dn) * adv_n
            return (adv, v), adv
        _, adv = jax.lax.scan(f, (jp.zeros(N), last_v), (traj["rew"], traj["v"], traj["done"]), reverse=True)
        return adv, adv + traj["v"]

    def loss_fn(p, norms, mb):
        mean = actor_mean(p["actor"], nrm(norms["obs"], mb["obs"]))
        ls = logstd_of(p)
        std = jp.exp(ls)
        logp = jp.sum(-0.5 * ((mb["a"] - mean) / std) ** 2 - ls - 0.5 * math.log(2 * math.pi), -1)
        ratio = jp.exp(logp - mb["logp"])
        adv = (mb["adv"] - mb["adv"].mean()) / (mb["adv"].std() + 1e-8)
        pg = -jp.mean(jp.minimum(ratio * adv, jp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv))
        v = mlp(jp, p["critic"], nrm(norms["cobs"], mb["cobs"]))[:, 0]
        vc = mb["v"] + jp.clip(v - mb["v"], -cfg["clip"], cfg["clip"])
        vl = jp.mean(jp.maximum((v - mb["ret"]) ** 2, (vc - mb["ret"]) ** 2))
        ent = jp.sum(ls + 0.5 * math.log(2 * math.pi * math.e))
        extra = 0.0
        if cfg["bound"] > 0:
            extra = extra + cfg["bound"] * jp.mean(jp.sum(jp.maximum(jp.abs(mean) - GB_ACLIP, 0.0) ** 2, -1))
        if cfg["sym"] > 0:
            mean_m = actor_mean(p["actor"], nrm(norms["obs"], mb["obs"][:, MIR[0]] * MIR[1]))
            extra = extra + cfg["sym"] * jp.mean(jp.sum((mean - mean_m[:, MIR[2]] * MIR[3]) ** 2, -1))
        return pg - cfg["ent"] * ent + cfg["vcoef"] * vl + extra, (pg, vl, ent)

    def kl_of(p, norms, mb, ls_old):
        mean = actor_mean(p["actor"], nrm(norms["obs"], mb["obs"]))
        ls = logstd_of(p)
        return jp.mean(jp.sum(ls - ls_old + (jp.exp(2 * ls_old) + (mb["mean"] - mean) ** 2) / (2 * jp.exp(2 * ls))
                              - 0.5, -1))

    M = cfg["minibatches"]

    def update(params, opt_state, lr, norms, batch, key):
        ls_old = logstd_of(params)
        n_all = N * T
        size = n_all // M

        def epoch(carry, k):
            params, opt_state, lr = carry
            perm = jax.random.permutation(k, n_all)

            def mstep(carry, i):
                params, opt_state, lr = carry
                idx = jax.lax.dynamic_slice_in_dim(perm, i * size, size)
                mb = jax.tree_util.tree_map(lambda x: x[idx], batch)
                kl = kl_of(params, norms, mb, ls_old)
                lr = jp.where(kl > 2 * cfg["kl_target"], jp.maximum(1e-5, lr / 1.5),
                              jp.where(kl < cfg["kl_target"] / 2, jp.minimum(1e-2, lr * 1.5), lr))
                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, norms, mb)
                upd, opt_state = opt.update(grads, opt_state, params)
                params = jax.tree_util.tree_map(lambda p_, u_: p_ - lr * u_, params, upd)
                return (params, opt_state, lr), (loss, kl) + aux
            (params, opt_state, lr), stats = jax.lax.scan(mstep, (params, opt_state, lr), jp.arange(M))
            return (params, opt_state, lr), stats
        (params, opt_state, lr), stats = jax.lax.scan(epoch, (params, opt_state, lr),
                                                      jax.random.split(key, cfg["epochs"]))
        return params, opt_state, lr, jax.tree_util.tree_map(lambda x: x.mean(), stats)

    def info_mean(info):
        out = {k_: v_.mean() for k_, v_ in info.items() if k_ not in ("mode_f", "up_raw", "e_foot")}
        for i_, nm_ in enumerate(("move", "posture", "reach", "stand")):
            w_ = (info["mode_f"] == i_).astype(jp.float32)
            den = jp.maximum(w_.sum(), 1.0)
            out[f"m_{nm_}_score"] = jp.sum(w_ * info["score"]) / den
            out[f"m_{nm_}_up"] = jp.sum(w_ * info["up_raw"]) / den
            out[f"m_{nm_}_eup"] = jp.sum(w_ * info["e_up_deg"]) / den
            out[f"m_{nm_}_evxy"] = jp.sum(w_ * info["e_vxy"]) / den
        w_ = (info["mode_f"] == 2).astype(jp.float32)
        out["e_foot"] = jp.sum(w_ * info["e_foot"]) / jp.maximum(w_.sum(), 1.0)
        return out

    @jax.jit
    def iteration(params, opt_state, lr, norms, st, obs, cobs, key):
        k1, k2 = jax.random.split(key)
        st, obs, cobs, traj, last_v = rollout(params, norms, st, obs, cobs, k1)
        adv, ret = gae(traj, last_v)
        batch = {k: traj[k].reshape((N * T,) + traj[k].shape[2:]) for k in ("obs", "cobs", "a", "logp", "mean", "v")}
        batch["adv"] = adv.reshape(-1)
        batch["ret"] = ret.reshape(-1)
        params, opt_state, lr, stats = update(params, opt_state, lr, norms, batch, k2)
        norms = {"obs": obs_norm_update(norms["obs"], traj["obs"]), "cobs": norm_update(norms["cobs"], traj["cobs"])}
        info = info_mean(traj["info"])
        info["rew"] = traj["rew"].mean()
        if cfg["log_feet"]:                             # the batch's mirror error and bound excess (diagnostics)
            o_ = batch["obs"][:4096]
            m1 = actor_mean(params["actor"], nrm(norms["obs"], o_))
            m2 = actor_mean(params["actor"], nrm(norms["obs"], o_[:, MIR[0]] * MIR[1]))
            info["sym_err"] = jp.mean(jp.sum((m1 - m2[:, MIR[2]] * MIR[3]) ** 2, -1))
            info["bound_ex"] = jp.mean(jp.sum(jp.maximum(jp.abs(m1) - GB_ACLIP, 0.0) ** 2, -1))
        info["done"] = traj["done"].mean()
        lv = st["level"]
        for i_ in range(N_LEVELS):
            info[f"lv{i_}"] = jp.mean(lv == i_)
        return params, opt_state, lr, norms, st, obs, cobs, info, stats

    key, kr = jax.random.split(key)
    st = env_reset_all(kr)
    norms = {"obs": norm_init(OD), "cobs": norm_init(CD)}
    jstep = jax.jit(env_step)
    t0 = time.time()
    obs = cobs = None
    for i in range(20):
        key, k1, k2 = jax.random.split(key, 3)
        st, obs, cobs, *_ = jstep(st, 0.3 * jax.random.normal(k1, (N, 12)), k2)
        norms = {"obs": obs_norm_update(norms["obs"], obs), "cobs": norm_update(norms["cobs"], cobs)}
    print(f"warm-up done in {time.time() - t0:.1f}s (includes compile)", flush=True)

    def save(tag, it, info):
        arrs = {"logstd": np.asarray(logstd_of(params)), "obs_mean": np.asarray(norms["obs"]["mean"]),
                "obs_var": np.asarray(norms["obs"]["var"]), "cobs_mean": np.asarray(norms["cobs"]["mean"]),
                "cobs_var": np.asarray(norms["cobs"]["var"]),
                # resume state: raw log-std, optimizer, learning rate, normalizer counts, curriculum levels
                "logstd_raw": np.asarray(params["logstd"]), "lr": np.asarray(lr),
                "obs_count": np.asarray(norms["obs"]["count"]), "cobs_count": np.asarray(norms["cobs"]["count"]),
                "level": np.asarray(st["level"])}
        for i, leaf in enumerate(jax.tree_util.tree_leaves(opt_state)):
            arrs[f"opt{i}"] = np.asarray(leaf)
        for i, (W_, b_) in enumerate(fold_equi(params["actor"]) if cfg["equi"] else params["actor"]):
            arrs[f"aW{i}"], arrs[f"ab{i}"] = np.asarray(W_), np.asarray(b_)
        if cfg["equi"]:                                 # the trained network itself, for resume
            for i, (W_, b_) in enumerate(params["actor"]):
                arrs[f"rW{i}"], arrs[f"rb{i}"] = np.asarray(W_), np.asarray(b_)
        for i, (W_, b_) in enumerate(params["critic"]):
            arrs[f"cW{i}"], arrs[f"cb{i}"] = np.asarray(W_), np.asarray(b_)
        info = {k_: float(v_) for k_, v_ in (info or {}).items()}
        meta = {"iter": it, "cfg": cfg, "W": W, "seeds": [int(s) for s in seeds], "info": info, "net": "gb",
                "obs_dim": OD, "cmd_dim": CMD_DIM, "aclip": GB_ACLIP}
        np.savez(os.path.join(cfg["out"], f"ckpt_{tag}.npz"), meta=np.asarray(json.dumps(meta)), **arrs)

    lr = jp.asarray(cfg["lr"])
    start_it = 0
    if cfg["init_ckpt"]:
        import glob
        found = sorted(glob.glob(cfg["init_ckpt"], recursive=True))
        found = [f for f in found if not f.endswith("ckpt_final.npz")] or found
        assert found, f"no checkpoint matches {cfg['init_ckpt']}"
        path = max(found, key=lambda f: json.loads(str(np.load(f)["meta"]))["iter"])
        z_ = np.load(path)
        meta0 = json.loads(str(z_["meta"]))
        ak = "r" if (cfg["equi"] and "rW0" in z_.files) else "a"
        assert ak == "r" or "rW0" not in z_.files, "an equi checkpoint resumes only with equi on"
        params = {"actor": [(jp.asarray(z_[f"{ak}W{i}"]), jp.asarray(z_[f"{ak}b{i}"]))
                            for i in range(len(params["actor"]))],
                  "critic": [(jp.asarray(z_[f"cW{i}"]), jp.asarray(z_[f"cb{i}"]))
                             for i in range(len(params["critic"]))],
                  "logstd": jp.asarray(z_["logstd_raw"])}
        leaves, tdef = jax.tree_util.tree_flatten(opt.init(params))
        opt_state = jax.tree_util.tree_unflatten(tdef, [jp.asarray(z_[f"opt{i}"]) for i in range(len(leaves))])
        lr = jp.asarray(z_["lr"])
        norms = {k_: {"mean": jp.asarray(z_[f"{k_}_mean"]), "var": jp.asarray(z_[f"{k_}_var"]),
                      "count": jp.asarray(z_[f"{k_}_count"])} for k_ in ("obs", "cobs")}
        if cfg["equi"]:                                 # the statistics of each sample and its mirror
            m_, v_ = norms["obs"]["mean"], norms["obs"]["var"]
            mm_ = m_[MIR[0]] * MIR[1]
            norms["obs"] = {"mean": 0.5 * (m_ + mm_), "var": 0.5 * (v_ + v_[MIR[0]]) + 0.25 * (m_ - mm_) ** 2,
                            "count": norms["obs"]["count"]}
        assert z_["level"].shape == (N,), (z_["level"].shape, N)
        st = dict(st, level=jp.asarray(z_["level"]))
        start_it = int(meta0["iter"])
        print(f"resumed from {path} at iteration {start_it} (lr {float(lr):.2e})", flush=True)
    log = open(os.path.join(cfg["out"], "train_log.jsonl"), "a")
    t_train = time.time()
    it = start_it
    for it in range(start_it, cfg["iters"]):
        key, k = jax.random.split(key)
        params, opt_state, lr, norms, st, obs, cobs, info, stats = iteration(params, opt_state, lr, norms, st, obs,
                                                                             cobs, k)
        if it % 10 == 0 or it == cfg["iters"] - 1:
            info = {k_: round(float(v_), 4) for k_, v_ in info.items()}
            loss, kl, pg, vl, ent = [round(float(x), 6) for x in stats]
            el = time.time() - t_train
            row = {"it": it, "t": round(el, 1), "lr": round(float(lr), 6), "kl": kl, "vl": vl, "ent": ent, **info}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if it % 50 == 0:
                lv_mean = sum(i_ * info[f"lv{i_}"] for i_ in range(N_LEVELS))
                print(f"it {it} t {el:.0f}s rew {info['rew']:.3f} score {info['score']:.3f} | move "
                      f"{info['m_move_score']:.3f} (e_v {info['m_move_evxy']:.3f}) posture {info['m_posture_score']:.3f}"
                      f" (e_up {info['m_posture_eup']:.1f} deg) reach {info['m_reach_score']:.3f} (e_foot "
                      f"{info['e_foot']:.3f}) stand {info['m_stand_score']:.3f} | fall {info['fall']:.3f} term "
                      f"{info['term']:.4f} level {lv_mean:.2f} | lr {float(lr):.2e} kl {kl:.4f} ent {ent:.2f}",
                      flush=True)
        if (it + 1) % cfg["ckpt_every"] == 0:
            save(f"{it + 1:05d}", it + 1, info if isinstance(info, dict) else {})
        if time.time() - t_train > cfg["time_budget_s"]:
            print(f"time budget reached at iteration {it}", flush=True)
            break
    save("final", it + 1, {})
    print(f"done: {it + 1} iterations, {time.time() - t_train:.0f}s training, {time.time() - T_START:.0f}s total",
          flush=True)


if os.environ.get("VRT_ROLE", "worker") == "worker":
    train_gb()
