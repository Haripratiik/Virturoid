# ---- gait-conditioned PPO on a family of generated quadrupeds (MJX), walking gaits only ----
CFG = dict(N=4096, T=24, iters=4000, epochs=5, minibatches=4, lr=1e-3, kl_target=0.01, gamma=0.99, lam=0.95,
           clip=0.2, ent=0.005, vcoef=1.0, hidden=(512, 256, 128), ep_len=1000, cmd_every=250, push_p=0.004,
           push_v=0.25, strength_dr=0.1, logstd0=-0.5, logstd_lo=-3.0, logstd_hi=0.0, time_budget_s=4.0 * 3600,
           ckpt_every=100, seed=0, out="train_out",
           gaits=list(TRAIN_GAITS), gait_p=list(TRAIN_P), v_range=list(V_RANGE), f_range=list(F_RANGE),
           d_range=list(D_RANGE), d_range_walk=[0.60, 0.80], s_range=list(S_RANGE),
           init_ckpt=None, norm_freeze=False, body_seeds=None, save_actor_only=False, slip_any=False, w_over={},
           warm_zero_const=False, per_moving_leg=False, warm_logstd=None, yaw_cmd=False, yaw_sig2=0.1,
           regions=None, region_tau=1.5, region_env_tau=4.0, online_names=None, online_scale=None, critic_lr=None,
           critic_warmup=0, region_only=False, region_pos=False, prompt_set=None, prompt_actor=True, region_each=False,
           region_side_w=0.0, stop_p=0.0, stop_from=0.45, stop_gait="trot@h", stop_slow=0.0,
           norm_freeze_actor=False, anchor_gaits=None, anchor_mse=0.003, anchor_w0=10.0, anchor_release_s=0.0)
# region_only: on a region's commands the words are the whole task: the command-following terms (vel, lat, swing,
# stance, clear, yawt) are off there and slip is charged to the feet touching the floor, not the planned ones.
# prompt_set: a list of meaning sets; each becomes its own command box (clock offsets region_spec.prompt_gait, knob
# ranges region_spec.prompt_box) rewarded by its own words (region_spec.spec). With prompt_actor the policy also READS
# the words: region_spec.prompt_vec rides after the yaw number (one policy prompted like a language model); without it
# only the critic reads them (the control: the same training, the policy blind to everything but its command box).
# region_each: the region's shape is the MEAN over its bounds of 4 (1 - tanh(v_i / 4)), v_i each bound's own scaled
# violation, instead of 4 (1 - tanh(d / 4)) of their sum d. With the sum, far bounds flatten the slope of every other
# (at d = 8 the slope is 7% of its value at 0, at d = 12 it is 1%); with the mean, each bound keeps its own slope
# whatever the others do. The all-hold bonus is unchanged.
# region_pos: the region reward is 4 (1 - tanh(d / 4)) times its weight (the same slope as the default form, shifted
# up by 3 weights) so it is never negative: a policy scored badly cannot escape the score by falling over.
# regions: {gait box name: region_spec.spec(meanings)}. Commands drawn from that box are ALSO rewarded for the motion
# the words mean, read from online estimates (region_spec.ONLINE; averages over region_tau s, envelopes leaking over
# region_env_tau s; a foot touches when its lowest point is at or below the floor, the product's loaded rule, not the
# 1.2 cm the gait terms use). The critic reads the estimates (online_scale) and a has-region flag; the policy does not,
# so a warm start's actor is unchanged. critic_lr: the critic's own fixed rate (None: the actor's adaptive rate).
# critic_warmup: iterations at the start that train the critic only (the actor and the KL-adapted rate stay put).
# yaw_cmd: the command gains a 13th number, a yaw rate (rad/s, + = left) drawn per region from gait_ranges[...]["yaw"]
# (default 0), read by the policy as a 71st input and tracked by the reward ("yawt"); a 70-input checkpoint grows that
# input with zero weights, so the known skill is unchanged until the new input is learned.
# Live training from a known skill: init_ckpt loads a trained checkpoint's networks, log-std and observation
# statistics (a glob is allowed; the first match is used); norm_freeze keeps those statistics fixed so the policy
# reads its inputs as it learned them; body_seeds trains on those bodies only. norm_freeze_actor fixes only the
# policy's statistics (a fresh critic still needs its own from this run's states).
# anchor_gaits: learning without forgetting. On commands from these boxes (and not stop practice) the loss also
# charges aw * mean squared difference between the policy's mean action and the warm start's own (its weights and
# statistics, frozen), on the states this run visits. aw adapts each iteration, as the rate does to KL: up 1.5x when
# that difference is above 2 * anchor_mse, down when below half. Boxes left out (new abilities) learn freely.
# anchor_release_s: the anchor is also off for that many seconds after a command change away from a fast command
# (|v| >= stop_from): steady states keep the old skill, and slowing down from speed (where the student topples) is
# free to learn.
W = dict(vel=1.5, lat=1.0, yaw=0.05, swing=0.6, stance=0.6, slip=0.6, clear=10.0, up=2.0, height=2.0, vz=0.5,
         wxy=0.02, torque=0.05, rate=0.02, alive=0.25, fall=5.0, yawt=0.75,      # yawt: used only with yaw_cmd
         region=1.5, region_all=0.5)                                             # region*: used only with regions


def train():
    install()
    import jax
    import jax.numpy as jp
    import numpy as np
    import optax
    from mujoco import mjx

    cfg = dict(CFG)
    cfg.update(json.loads(os.environ.get("VRT_CFG", "{}")))
    if os.environ.get("VRT_CFG_FILE"):               # a config too big for one environment variable
        with open(os.environ["VRT_CFG_FILE"]) as fh_:
            cfg.update(json.load(fh_))
    W.update(cfg["w_over"])          # per-run reward weights (round 1 used the defaults)
    os.makedirs(cfg["out"], exist_ok=True)
    show_ = {k_: v_ for k_, v_ in cfg.items() if k_ != "prompt_set"}
    if cfg.get("prompt_set"):
        show_["prompt_set"] = f"{len(cfg['prompt_set'])} prompts, e.g. {cfg['prompt_set'][:3]}"
    print("jax", jax.__version__, jax.devices(), "cfg", show_, flush=True)
    PROMPTS_NP = None
    if cfg.get("prompt_set"):
        import region_spec as RS_
        P_SET = [sorted(m_) for m_ in cfg["prompt_set"]]
        names_ = [f"{RS_.prompt_gait(m_)}@p{i_}" for i_, m_ in enumerate(P_SET)]
        cfg["gaits"], cfg["gait_p"] = names_, [1.0 / len(names_)] * len(names_)
        cfg["gait_ranges"] = {n_: RS_.prompt_box(m_) for n_, m_ in zip(names_, P_SET)}
        cfg["regions"] = {n_: RS_.spec(m_) for n_, m_ in zip(names_, P_SET)}
        cfg["online_names"], cfg["online_scale"] = list(RS_.ONLINE), [RS_.FEAT_SCALE[n_] for n_ in RS_.ONLINE]
        PROMPTS_NP = np.asarray([RS_.prompt_vec(m_) for m_ in P_SET], np.float32)
        assert cfg["yaw_cmd"] and cfg["region_only"], "a prompt rides after the yaw number; the words are the task"
        print(f"prompt set: {len(P_SET)} prompts of {min(map(len, P_SET))} to {max(map(len, P_SET))} meanings, prompt "
              f"length {PROMPTS_NP.shape[1]}; the policy {'READS' if cfg['prompt_actor'] else 'does NOT read'} it",
              flush=True)
    P_ACT = PROMPTS_NP is not None and bool(cfg["prompt_actor"])
    P_CRI = PROMPTS_NP is not None and not cfg["prompt_actor"]
    P_LEN = 0 if PROMPTS_NP is None else int(PROMPTS_NP.shape[1])
    PROMPT_J = None if PROMPTS_NP is None else jp.asarray(PROMPTS_NP)
    N, T = cfg["N"], cfg["T"]
    pack = unpack(BODY_DATA)
    seeds = sorted(pack, key=int)
    if cfg["body_seeds"] is not None:
        seeds = [s for s in seeds if int(s) in set(int(b) for b in cfg["body_seeds"])]
        assert seeds, f"none of {cfg['body_seeds']} is packed"
    models = [mj_model(pack[s]["xml"]) for s in seeds]
    consts = [body_consts(m, pack[s]["p"]) for m, s in zip(models, seeds)]
    settled = [settle(m, c) for m, c in zip(models, consts)]
    for m, (q, _) in zip(models, settled):
        m.qpos0[:] = q                                     # resets start from the settled stance
    mx0, tdef, leaves0, stacked = batched_model(models)
    B = len(models)
    print(f"bodies {B} (seeds {seeds[0]}..{seeds[-1]}), varying leaves {len(stacked)}, "
          f"stand heights {min(z for _, z in settled):.3f}..{max(z for _, z in settled):.3f} m", flush=True)

    rng = np.random.default_rng(cfg["seed"])
    body = np.arange(N) % B
    model, axes = per_env_model(tdef, leaves0, stacked, jp.asarray(body))
    stack = lambda k: np.stack([c[k] for c in consts])
    strength = 1.0 + cfg["strength_dr"] * rng.uniform(-1, 1, (N, 1))
    tau = jp.asarray(stack("tau")[body] * strength, dtype=jp.float32)
    kp = jp.asarray(stack("kp")[body], dtype=jp.float32)
    kd = jp.asarray(stack("kd")[body], dtype=jp.float32)
    feet = jp.asarray(consts[0]["feet"])
    assert all((c["feet"] == consts[0]["feet"]).all() for c in consts)
    foot_r = jp.asarray(stack("foot_r")[body], dtype=jp.float32)
    foot_hl = jp.asarray(stack("foot_hl")[body], dtype=jp.float32)
    leg = jp.asarray(np.asarray([c["leg"] for c in consts])[body], dtype=jp.float32)
    desc = jp.asarray(stack("desc")[body], dtype=jp.float32)
    z_stand = jp.asarray(np.asarray([z for _, z in settled])[body], dtype=jp.float32)
    s_scale = jp.sqrt(G * z_stand)
    # a gait named "trot@run" is the trot footfall over its own command box (gait_ranges["trot@run"]), so one
    # footfall can be trained over two regions, each with its own share of commands
    offs = jp.asarray([GAITS[g.split("@")[0]] for g in cfg["gaits"]], dtype=jp.float32)

    vstep = jax.vmap(mjx.step, in_axes=(axes, 0))
    vfwd = jax.vmap(mjx.forward, in_axes=(axes, 0))
    d0 = mjx.make_data(mx0)
    q0 = jp.asarray(np.stack([q for q, _ in settled])[body], dtype=jp.float32)
    first = jax.tree_util.tree_map(lambda x: jp.broadcast_to(x, (N,) + x.shape), d0).replace(qpos=q0)
    first = jax.jit(vfwd)(model, first)
    first_tip, first_h = foot_state(jp, first.geom_xpos, first.geom_xmat, feet, foot_hl, foot_r)

    KNOBS = ("v", "f", "duty", "swing") + (("yaw",) if cfg["yaw_cmd"] else ())

    def gait_box(g):
        over = (cfg.get("gait_ranges") or {}).get(g, {})
        dflt = {"v": cfg["v_range"], "f": cfg["f_range"],
                "duty": cfg["d_range_walk"] if g.split("@")[0] == "walk" else cfg["d_range"], "swing": cfg["s_range"],
                "yaw": [0.0, 0.0]}
        return [over.get(k, dflt[k]) for k in KNOBS]
    boxes = np.asarray([gait_box(g) for g in cfg["gaits"]], dtype=np.float32)      # (gaits, 4, 2)
    LO_g, HI_g = jp.asarray(boxes[:, :, 0]), jp.asarray(boxes[:, :, 1])
    if len(cfg["gaits"]) <= 50:
        print("command boxes per gait:", {g: boxes[i].tolist() for i, g in enumerate(cfg["gaits"])}, flush=True)

    is_bend = jp.asarray([gn == "bend" for gn in cfg["gaits"]])

    # ---- words -> reward: per gait box, the constraints its meanings put on the online estimates ----
    REG = cfg["regions"] or {}
    USE_REG = bool(REG)
    A_E = DT_CTRL / cfg["region_tau"]
    A_V = DT_CTRL / cfg["region_env_tau"]
    q_stand = q0[:, 7:]
    PI_, PJ_ = jp.asarray([0, 2, 0, 1, 0, 1]), jp.asarray([1, 3, 2, 3, 3, 2])   # motion_vec.PAIRS, leg order fl fr hl hr
    if USE_REG:
        assert set(REG) <= set(cfg["gaits"]), (sorted(REG), cfg["gaits"])
        M_EST = len(cfg["online_scale"])
        KMAX = max(len(r_["idx"]) for r_ in REG.values())
        ng_ = len(cfg["gaits"])
        rl, rh = np.full((ng_, KMAX), -1e9, np.float32), np.full((ng_, KMAX), 1e9, np.float32)
        rs, ri, ron = np.ones((ng_, KMAX), np.float32), np.zeros((ng_, KMAX), np.int32), np.zeros((ng_, KMAX), np.float32)
        for gi, gn in enumerate(cfg["gaits"]):
            if gn in REG:
                r_ = REG[gn]
                k_ = len(r_["idx"])
                rl[gi, :k_], rh[gi, :k_], rs[gi, :k_] = r_["lo"], r_["hi"], r_["scale"]
                ri[gi, :k_], ron[gi, :k_] = r_["idx"], 1.0
        R_LO, R_HI, R_SC, R_IX, R_ON = (jp.asarray(x) for x in (rl, rh, rs, ri, ron))
        HAS_REG = jp.asarray((ron.sum(1) > 0).astype(np.float32))
        FEAT_SC = jp.asarray(np.asarray(cfg["online_scale"], np.float32))
        ONL = {n_: i_ for i_, n_ in enumerate(cfg["online_names"])}
        assert len(ONL) == M_EST == 60, (len(ONL), M_EST)
        G_LOG = [gi for gi, gn in enumerate(cfg["gaits"]) if gn in REG][0]     # the region whose constraints are logged
        LOG_NAMES = list(REG[cfg["gaits"][G_LOG]]["names"])
        if len(REG) <= 50:
            print("regions:", {g_: (r_["meanings"], r_["names"]) for g_, r_ in REG.items()}, flush=True)

    def euler_rp(R):
        return jp.arctan2(R[:, 2, 1], R[:, 2, 2]), jp.arcsin(jp.clip(-R[:, 2, 0], -1.0, 1.0))

    def est_fresh(d, h):
        """The online estimates of a body standing still in this pose (an episode's start)."""
        roll, pitch = euler_rp(d.xmat[:, 1])
        qj, z = d.qpos[:, 7:], d.qpos[:, 2]
        n_ = d.qpos.shape[0]
        t_ = (h <= 0.0).astype(jp.float32)
        return dict(n=jp.zeros(n_), vel=jp.zeros((n_, 2)), wz=jp.zeros(n_), touch=t_, prod=t_[:, PI_] * t_[:, PJ_],
                    air=jp.zeros(n_), onset=jp.zeros(n_), lifts=jp.zeros((n_, 4)), bent=jp.zeros((n_, 12)),
                    jhi=qj, jlo=qj, phi=pitch, plo=pitch, rhi=roll, rlo=roll, pabs=jp.abs(pitch), rabs=jp.abs(roll),
                    zhi=z, zlo=z, fpk=jp.maximum(h, 0.0), tprev=t_, aprev=(t_.sum(1) == 0).astype(jp.float32))

    def est_step(e, d, h, vh, wz):
        """One control step of the online estimates; vh is the trunk's velocity in its heading frame (m/s)."""
        roll, pitch = euler_rp(d.xmat[:, 1])
        qj, z = d.qpos[:, 7:], d.qpos[:, 2]
        t_ = (h <= 0.0).astype(jp.float32)          # touching (calib_touch.py: the product's loaded rule)
        air = (t_.sum(1) == 0).astype(jp.float32)
        avg = lambda old, x: old + A_E * (x - old)
        up_ = lambda hi, x: jp.maximum(x, hi - A_V * (hi - x))
        dn_ = lambda lo, x: jp.minimum(x, lo + A_V * (x - lo))
        return dict(n=e["n"] + 1.0, vel=avg(e["vel"], vh), wz=avg(e["wz"], wz), touch=avg(e["touch"], t_),
                    prod=avg(e["prod"], t_[:, PI_] * t_[:, PJ_]), air=avg(e["air"], air),
                    onset=avg(e["onset"], air * (1.0 - e["aprev"]) / DT_CTRL),
                    lifts=avg(e["lifts"], e["tprev"] * (1.0 - t_) / DT_CTRL),
                    bent=avg(e["bent"], jp.degrees(qj - q_stand)),
                    jhi=up_(e["jhi"], qj), jlo=dn_(e["jlo"], qj), phi=up_(e["phi"], pitch), plo=dn_(e["plo"], pitch),
                    rhi=up_(e["rhi"], roll), rlo=dn_(e["rlo"], roll), pabs=up_(e["pabs"], jp.abs(pitch)),
                    rabs=up_(e["rabs"], jp.abs(roll)), zhi=up_(e["zhi"], z), zlo=dn_(e["zlo"], z),
                    fpk=up_(e["fpk"], jp.maximum(h, 0.0)), tprev=t_, aprev=air)

    EYE4 = jp.eye(4)

    def estimates(e):
        """(N, 60): the online estimates in region_spec.ONLINE order."""
        jr = jp.degrees(e["jhi"] - e["jlo"])
        load = e["touch"]
        lift = e["fpk"] / leg[:, None]
        act = jr.reshape(-1, 4, 3).sum(2)
        alone = jp.stack([jp.min(jp.where(EYE4[i][None, :] > 0, 2.0, load), 1) - load[:, i] for i in range(4)], 1)
        sp = jp.sqrt(jp.sum(e["vel"] ** 2, 1) + 1e-12)
        tot = act.sum(1) + 1e-6
        var = jp.maximum(load - load ** 2, 0.0)
        corr = (e["prod"] - load[:, PI_] * load[:, PJ_]) / jp.sqrt(var[:, PI_] * var[:, PJ_] + 1e-4)
        col = lambda x: x[:, None]
        return jp.concatenate([
            jr, e["bent"], load, lift, act, alone,
            col(e["air"]), col(e["onset"]), col(load.mean(1)), col(e["lifts"].mean(1)), col(e["lifts"].sum(1)),
            col(lift.mean(1)), col(12.0 * e["vel"][:, 0]), col(12.0 * sp), col(sp ** 2 / (G * z_stand)),
            col(jp.degrees(e["wz"])), col(jp.degrees(e["phi"] - e["plo"])), col(jp.degrees(e["rhi"] - e["rlo"])),
            col(jp.degrees(e["pabs"])), col(jp.degrees(e["rabs"])), col((e["zhi"] - e["zlo"]) / leg),
            col((act[:, 0] + act[:, 1] - act[:, 2] - act[:, 3]) / tot),
            col((act[:, 0] + act[:, 2] - act[:, 1] - act[:, 3]) / tot),
            col(corr[:, 4:6].mean(1)), col(corr[:, 2:4].mean(1)), col(corr[:, 0:2].mean(1))], 1)

    def region_terms(E, g, n):
        """d = the summed violation of the region's constraints, each in its own scale (the L1 distance from the
        estimates to the region): the reward is 1 - 4 tanh(d / 4) (1 inside, falling by 1 per unit at first, never below
        -3), plus a bonus while every constraint holds; it phases in over region_tau s after a reset or a new command.
        A sum, not a mean: the pull of a missing meaning does not shrink when the words say more."""
        lo, hi, sc, ix, on = R_LO[g], R_HI[g], R_SC[g], R_IX[g], R_ON[g]
        e = jp.take_along_axis(E, ix, axis=1)
        viol = (jp.maximum(lo - e, 0.0) + jp.maximum(e - hi, 0.0)) / sc * on
        dist = viol.sum(1)
        allsat = (dist <= 0.0).astype(jp.float32)
        ramp = jp.clip(n * DT_CTRL / cfg["region_tau"], 0.0, 1.0)
        has = HAS_REG[g]
        if cfg["region_each"]:
            k_on = jp.maximum(on.sum(1), 1.0)
            shape = 4.0 * jp.sum(on * (1.0 - jp.tanh(viol / 4.0)), 1) / k_on
        elif cfg["region_pos"]:
            shape = 4.0 * (1.0 - jp.tanh(dist / 4.0))
        else:
            shape = 1.0 - 4.0 * jp.tanh(dist / 4.0)
        return (has * ramp * (W["region"] * shape + W["region_all"] * allsat), viol, allsat, has, ramp)

    def sample_cmd_g(key, n):
        k = jax.random.split(key, 3)
        g = jax.random.choice(k[0], len(cfg["gaits"]), (n,), p=jp.asarray(cfg["gait_p"]))
        vals = LO_g[g] + (HI_g[g] - LO_g[g]) * jax.random.uniform(k[1], (n, len(KNOBS)))
        v = jp.where(jax.random.uniform(k[2], (n,)) < 0.1, 0.0, vals[:, 0])
        # leg mask: a "bend" command moves one leg, chosen at random; every other gait moves all four (the key for
        # the leg is folded from k[2], so the other draws are the ones an 8-number trainer made)
        one = jax.nn.one_hot(jax.random.randint(jax.random.fold_in(k[2], 7), (n,), 0, 4), 4)
        mask = jp.where(is_bend[g][:, None], one, 1.0)
        # a bend's clock offsets are random: only the moving leg's clock matters, and each leg must be read from its
        # own clock (all four in phase would let any clock stand in for the moving leg's, which walking breaks)
        off = jp.where(is_bend[g][:, None], jax.random.uniform(jax.random.fold_in(k[2], 11), (n, 4)), offs[g])
        tail_ = ([vals[:, 4:5]] if cfg["yaw_cmd"] else []) + ([PROMPT_J[g]] if P_ACT else [])
        return jp.concatenate([v[:, None], vals[:, 1:4], off, mask] + tail_, 1), g

    def stand_cmd(key, n):
        """Standing still in stop_gait's box (speed 0, yaw 0, the box's other knobs at random, all four legs), or with
        probability stop_slow a command from that whole box (slowing to a walk, turning, backing up)."""
        gi = cfg["gaits"].index(cfg["stop_gait"])
        g = jp.full((n,), gi, jp.int32)
        k1, k2 = jax.random.split(key)
        vals = LO_g[g] + (HI_g[g] - LO_g[g]) * jax.random.uniform(k1, (n, len(KNOBS)))
        slow = jax.random.uniform(k2, (n,)) < cfg["stop_slow"]
        v = jp.where(slow, vals[:, 0], 0.0)
        tail_ = ([jp.where(slow, vals[:, 4], 0.0)[:, None]] if cfg["yaw_cmd"] else []) + ([PROMPT_J[g]] if P_ACT else [])
        return jp.concatenate([v[:, None], vals[:, 1:4], offs[g], jp.ones((n, 4))] + tail_, 1), g

    def sample_cmd(key, n):
        return sample_cmd_g(key, n)[0]

    def obs_of(d, a_prev, phase, cmd, E=None, g=None):
        R = d.xmat[:, 1]
        phi = leg_phases(jp, phase, cmd)
        o = observe(jp, R, d.qpos, d.qvel, a_prev, phi, cmd, desc, s_scale)
        tip, h = foot_state(jp, d.geom_xpos, d.geom_xmat, feet, foot_hl, foot_r)
        C = contact_plan(jp, phi, cmd)
        co = jp.concatenate([o, h / leg[:, None], C, (d.qpos[:, 2:3] / z_stand[:, None])], 1)   # critic extras
        if USE_REG:
            co = jp.concatenate([co, jp.clip(E / FEAT_SC, -5.0, 5.0), HAS_REG[g][:, None]]
                                + ([PROMPT_J[g]] if P_CRI else []), 1)
        return jp.nan_to_num(o), jp.nan_to_num(co)

    def bmask(done, x):
        return done.reshape((N,) + (1,) * (x.ndim - 1))

    def env_reset_all(key):
        k1, k2, k3 = jax.random.split(key, 3)
        cmd, g = sample_cmd_g(k1, N)
        phase = jax.random.uniform(k2, (N,))
        st = dict(data=first, phase=phase, cmd=cmd, a_prev=jp.zeros((N, 12)),
                  t=jax.random.randint(k3, (N,), 0, cfg["ep_len"]), tc=jp.full((N,), cfg["cmd_every"]),
                  tip_prev=first_tip, g=g, sp=jp.zeros((N,)), pf=jp.zeros((N,)))
        if USE_REG:
            st["est"] = est0
        return st

    def env_step(st, a, key):
        a = jp.clip(a, -ACLIP, ACLIP)
        cmd = st["cmd"]

        def sub(d, _):
            u = pd_torque(jp, a, d.qpos[:, 7:], d.qvel[:, 6:], kp, kd, tau)
            return vstep(model, d.replace(ctrl=u)), u
        d, us = jax.lax.scan(sub, st["data"], None, length=DECIM)
        kpush, kdv, kc, kph = jax.random.split(key, 4)
        push = jax.random.uniform(kpush, (N,)) < cfg["push_p"]
        dv = cfg["push_v"] * s_scale[:, None] * jax.random.uniform(kdv, (N, 2), minval=-1.0, maxval=1.0)
        d = d.replace(qvel=d.qvel.at[:, 0:2].add(jp.where(push[:, None], dv, 0.0)))
        phase = (st["phase"] + cmd[:, 1] * DT_CTRL) % 1.0
        phi = leg_phases(jp, phase, cmd)
        C = contact_plan(jp, phi, cmd)
        R = d.xmat[:, 1]
        tip, h = foot_state(jp, d.geom_xpos, d.geom_xmat, feet, foot_hl, foot_r)
        vfoot = (tip - st["tip_prev"]) / DT_CTRL
        vw = d.qvel[:, 0:3]
        wb = d.qvel[:, 3:6]
        cy, sy = R[:, 0, 0], R[:, 1, 0]
        nrm = jp.sqrt(cy ** 2 + sy ** 2) + 1e-6
        cy, sy = cy / nrm, sy / nrm
        vx = (cy * vw[:, 0] + sy * vw[:, 1]) / s_scale
        vy = (-sy * vw[:, 0] + cy * vw[:, 1]) / s_scale
        wz = jp.einsum("bj,bj->b", R[:, 2, :], wb)
        if USE_REG:
            vh = jp.stack([cy * vw[:, 0] + sy * vw[:, 1], -sy * vw[:, 0] + cy * vw[:, 1]], 1)     # m/s, heading frame
            est = est_step(st["est"], d, h, vh, wz)
            E = estimates(est)
            r_reg, viol, allsat, has, ramp = region_terms(E, st["g"], est["n"])
        gb = -R[:, 2, :]
        z = d.qpos[:, 2]
        down = (h < FOOT_DOWN_M).astype(jp.float32)
        u_sw = swing_progress(jp, phi, cmd[:, 2])
        h_des = cmd[:, 3:4] * leg[:, None] * jp.sin(math.pi * u_sw)
        slip = jp.minimum(jp.linalg.norm(vfoot[..., :2], axis=-1) / (0.1 * s_scale[:, None]), 3.0)
        # per_moving_leg: the swing and clearance terms are means over four feet, so a command that moves one leg
        # charged that leg a quarter of its cost for staying down. Scaling by 4 / (legs the mask moves) charges each
        # moving leg the same whether one or four move; four-leg gaits are unchanged (factor 1).
        k_mov = (4.0 / jp.maximum(cmd[:, 8:12].sum(1), 1.0)) if cfg["per_moving_leg"] else 1.0
        terms = {
            "vel": W["vel"] * jp.exp(-(vx - cmd[:, 0]) ** 2 / 0.02),
            "lat": -W["lat"] * vy ** 2 - W["yaw"] * (wz - (cmd[:, 12] if cfg["yaw_cmd"] else 0.0)) ** 2,
            "swing": -W["swing"] * k_mov * jp.mean((1.0 - C) * down, 1),
            "stance": -W["stance"] * jp.mean(C * (1.0 - down), 1),
            # slip_any: a planned-stance foot is penalized for moving whether or not it counts as down. Round 1
            # (slip only when down, within 1.2 cm) left a loophole: hovering a sliding foot just above 1.2 cm costs
            # the stance term (0.6) instead of up to 5.4 of slip.
            "slip": -W["slip"] * jp.mean(C * (1.0 if cfg["slip_any"] else down) * slip ** 2, 1),
            "clear": -W["clear"] * k_mov * jp.mean((1.0 - C) * ((h - h_des) / leg[:, None]) ** 2, 1),
            "up": -W["up"] * (gb[:, 0] ** 2 + gb[:, 1] ** 2),
            "height": -W["height"] * ((z - z_stand) / z_stand) ** 2,
            "vz": -W["vz"] * (vw[:, 2] / s_scale) ** 2,
            "wxy": -W["wxy"] * (wb[:, 0] ** 2 + wb[:, 1] ** 2),
            "torque": -W["torque"] * jp.mean((us[-1] / tau) ** 2, 1),
            "rate": -W["rate"] * jp.mean((a - st["a_prev"]) ** 2, 1),
        }
        if cfg["yaw_cmd"]:
            terms["yawt"] = W["yawt"] * jp.exp(-(wz - cmd[:, 12]) ** 2 / cfg["yaw_sig2"])
        if USE_REG:
            terms["region"] = r_reg
            if cfg["region_only"]:
                keep = 1.0 - has
                for k_ in ("vel", "lat", "swing", "stance", "clear", "yawt"):
                    if k_ in terms:
                        terms[k_] = keep * terms[k_]
                # a foot touching the floor (h <= 0: the trainer's reading of the product's loaded rule, 99.5% agreement
                # per foot) must not slide; the 1.2 cm band also caught feet just lifting off or landing
                touch = (h <= 0.0).astype(jp.float32)
                terms["slip"] = keep * terms["slip"] - has * W["slip"] * jp.mean(touch * slip ** 2, 1)
                if cfg["region_side_w"] > 0.0:
                    # none of the words asks for sideways motion: a word-trained command is still charged for moving
                    # sideways to where it faces (vy: heading frame, speed units). Turning the command-following terms
                    # off had removed this, and the words-trained run crabbed about 13 degrees.
                    terms["side"] = -has * cfg["region_side_w"] * vy ** 2
        finite = jp.isfinite(d.qpos).all(1) & jp.isfinite(d.qvel).all(1)
        term = (-gb[:, 2] < 0.4) | (z < 0.45 * z_stand) | ~finite
        t = st["t"] + 1
        trunc = (t >= cfg["ep_len"]) & ~term
        rew = sum(terms.values()) + W["alive"]
        rew = jp.where(term, -W["fall"], jp.nan_to_num(rew))
        obs_f, cobs_f = obs_of(d, a, phase, cmd, *((E, st["g"]) if USE_REG else ()))
        done = term | trunc
        # flight in the training sense: no foot down this step (the verdicts use contact forces, on the CPU)
        info = {"v_err": jp.abs(vx - cmd[:, 0]), "match": jp.mean(1.0 - jp.abs(C - down), 1),
                "flight": (down.sum(1) == 0).astype(jp.float32), "fall": term.astype(jp.float32),
                "vx": vx, "cmd_v": cmd[:, 0]}
        if cfg["yaw_cmd"]:
            info["w_err"] = jp.abs(wz - cmd[:, 12])
        if USE_REG:
            full = has * (ramp >= 1.0)                      # region commands whose estimates have had time to form
            info.update({"reg_any": has, "reg_den": full, "reg_r_num": r_reg, "reg_sat_num": allsat * full,
                         "flight_strict": ((h <= 0.0).sum(1) == 0).astype(jp.float32)})
            for nm_ in ("air", "flights", "duty", "froude", "progress", "c_diag", "cadence"):
                info[f"e_{nm_}_num"] = E[:, ONL[nm_]] * full
            lg_ = (st["g"] == G_LOG).astype(jp.float32) * (ramp >= 1.0)
            info["rv_den"] = lg_
            for k_, nm_ in enumerate(LOG_NAMES):
                info[f"rv_{nm_}_num"] = viol[:, k_] * lg_
        info.update({"r_" + k: v for k, v in terms.items()})
        # reset finished envs; resample commands that are due
        d = jax.tree_util.tree_map(lambda x, y: jp.where(bmask(done, x), y, x), d, first)
        tc = st["tc"] - 1
        new_cmd, new_g = sample_cmd_g(kc, N)
        if cfg["stop_p"] > 0.0:
            # stop practice: a command that changes mid-episode after a fast one (|v| >= stop_from) becomes standing
            # still with probability stop_p. Commands change to a random box, so a stop from the run was about 0.5%
            # of changes, and half the test bodies fell when a plan stopped them from a run.
            s_cmd, s_g = stand_cmd(jax.random.fold_in(kc, 101), N)
            pick = ((~done) & (tc <= 0) & (jp.abs(cmd[:, 0]) >= cfg["stop_from"])
                    & (jax.random.uniform(jax.random.fold_in(kc, 103), (N,)) < cfg["stop_p"]))
            new_cmd = jp.where(pick[:, None], s_cmd, new_cmd)
            new_g = jp.where(pick, s_g, new_g)
            info["stop_pick"] = pick.astype(jp.float32)
            sp_new = pick.astype(jp.float32)
        else:
            sp_new = jp.zeros((N,))
        resample = done | (tc <= 0)
        cmd = jp.where(resample[:, None], new_cmd, cmd)
        g = jp.where(resample, new_g, st["g"])
        tc = jp.where(resample, cfg["cmd_every"], tc)
        phase = jp.where(done, jax.random.uniform(kph, (N,)), phase)
        t = jp.where(done, 0, t)
        a_prev = jp.where(done[:, None], 0.0, a)
        tip_prev = jp.where(done[:, None, None], first_tip, tip)
        sp = jp.where(resample, sp_new, st["sp"])          # 1 while a stop-practice command is in force
        # 1 while the command in force followed a fast one (an episode's first command never did)
        pf = jp.where(resample, ((~done) & (jp.abs(st["cmd"][:, 0]) >= cfg["stop_from"])).astype(jp.float32), st["pf"])
        st = dict(data=d, phase=phase, cmd=cmd, a_prev=a_prev, t=t, tc=tc, tip_prev=tip_prev, g=g, sp=sp, pf=pf)
        if USE_REG:
            est = jax.tree_util.tree_map(lambda x, y: jp.where(bmask(done, x), y, x), est, est0)
            est = dict(est, n=jp.where(resample, 0.0, est["n"]))     # a new command phases its region in again
            st["est"] = est
            obs, cobs = obs_of(d, a_prev, phase, cmd, estimates(est), g)
        else:
            obs, cobs = obs_of(d, a_prev, phase, cmd)
        return st, obs, cobs, rew, term, trunc, cobs_f, info

    est0 = jax.jit(est_fresh)(first, first_h) if USE_REG else None

    # ---- networks ----
    OD = OBS_DIM + (1 if cfg["yaw_cmd"] else 0) + (P_LEN if P_ACT else 0)
    CD = OD + 4 + 4 + 1 + ((M_EST + 1) if USE_REG else 0) + (P_LEN if P_CRI else 0)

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
    init_norms = None
    if cfg["init_ckpt"]:
        import glob as _glob
        hits = sorted(_glob.glob(cfg["init_ckpt"], recursive=True))
        assert hits, f"no checkpoint matches {cfg['init_ckpt']}"
        z = np.load(hits[0])
        na = sum(1 for k_ in z.files if k_.startswith("aW"))
        nc = sum(1 for k_ in z.files if k_.startswith("cW"))
        params = {"actor": [(jp.asarray(z[f"aW{i}"]), jp.asarray(z[f"ab{i}"])) for i in range(na)],
                  # an actor-only checkpoint (save_actor_only, not final) keeps the fresh critic made above
                  "critic": ([(jp.asarray(z[f"cW{i}"]), jp.asarray(z[f"cb{i}"])) for i in range(nc)] if nc
                             else params["critic"]),
                  "logstd": jp.asarray(z["logstd"])}
        big = jp.asarray(1e6)
        init_norms = {"obs": {"mean": jp.asarray(z["obs_mean"]), "var": jp.asarray(z["obs_var"]), "count": big},
                      "cobs": ({"mean": jp.asarray(z["cobs_mean"]), "var": jp.asarray(z["cobs_var"]), "count": big}
                               if nc else None)}
        if not nc:
            print("warm start: the checkpoint has no critic; a fresh one learns from this run", flush=True)
        print(f"warm start from {hits[0]} (iter {json.loads(str(z['meta']))['iter']})", flush=True)
        if cfg["yaw_cmd"] and np.asarray(z["aW0"]).shape[0] == OBS_DIM:
            # grow the yaw input (index OBS_DIM in both the policy's and the critic's inputs) with zero weights; its
            # normalizer starts at the command distribution's own mean and variance
            yc = np.asarray(sample_cmd(jax.random.PRNGKey(12345), 65536)[:, 12])
            ym, yv = float(yc.mean()), float(yc.var() + 1e-6)
            grow = lambda W_: jp.asarray(np.insert(np.asarray(W_), OBS_DIM, 0.0, axis=0))
            params["actor"][0] = (grow(params["actor"][0][0]), params["actor"][0][1])
            if nc:
                params["critic"][0] = (grow(params["critic"][0][0]), params["critic"][0][1])
            for k_ in ("obs", "cobs") if nc else ("obs",):
                init_norms[k_]["mean"] = jp.asarray(np.insert(np.asarray(init_norms[k_]["mean"]), OBS_DIM, ym))
                init_norms[k_]["var"] = jp.asarray(np.insert(np.asarray(init_norms[k_]["var"]), OBS_DIM, yv))
            print(f"warm start: yaw input grown with zero weights (command yaw mean {ym:.3f}, var {yv:.3f})",
                  flush=True)
        n_have = int(np.asarray(params["critic"][0][0]).shape[0])
        if USE_REG and n_have < CD:
            # the critic gains the online estimates and the has-region flag (appended last) with zero weights; they
            # arrive already scaled, so their statistics start at mean 0, variance 1
            n_new = CD - n_have
            cW0 = np.asarray(params["critic"][0][0])
            params["critic"][0] = (jp.asarray(np.concatenate([cW0, np.zeros((n_new, cW0.shape[1]), cW0.dtype)], 0)),
                                   params["critic"][0][1])
            init_norms["cobs"]["mean"] = jp.asarray(np.concatenate([np.asarray(init_norms["cobs"]["mean"]),
                                                                    np.zeros(n_new, np.float32)]))
            init_norms["cobs"]["var"] = jp.asarray(np.concatenate([np.asarray(init_norms["cobs"]["var"]),
                                                                   np.ones(n_new, np.float32)]))
            print(f"warm start: critic input grown by {n_new} (online estimates + region flag), zero weights", flush=True)
        if cfg["warm_logstd"] is not None:
            # a converged skill explores almost nothing (action noise about 0.1); a new task can need the search back
            params["logstd"] = jp.full((12,), float(cfg["warm_logstd"]), jp.float32)
            print(f"warm start: action log-std reset to {cfg['warm_logstd']}", flush=True)
        if cfg["warm_zero_const"] and nc:
            # An input the previous stage never saw vary (a bend-only stage's speed command is always 0) still has
            # its random first-layer weights; reading a new value through them would jolt the learned skill. They
            # start at zero (the skill is kept exactly until the new input is learned), and the input's scale
            # restarts at 1 so the running statistics take it from the new data.
            oc = np.asarray(init_norms["obs"]["var"]) < 1e-6      # the checkpoint's (a grown yaw input's is > 0)
            cc = np.asarray(init_norms["cobs"]["var"]) < 1e-6
            aW0 = np.asarray(params["actor"][0][0]).copy()
            cW0 = np.asarray(params["critic"][0][0]).copy()
            aW0[oc, :] = 0.0
            cW0[cc, :] = 0.0
            params["actor"][0] = (jp.asarray(aW0), params["actor"][0][1])
            params["critic"][0] = (jp.asarray(cW0), params["critic"][0][1])
            init_norms["obs"]["var"] = jp.where(jp.asarray(oc), 1.0, init_norms["obs"]["var"])
            init_norms["cobs"]["var"] = jp.where(jp.asarray(cc), 1.0, init_norms["cobs"]["var"])
            print(f"warm start: inputs never varied before, weights zeroed: actor {np.flatnonzero(oc).tolist()}, "
                  f"critic {np.flatnonzero(cc).tolist()}", flush=True)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())
    opt_state = opt.init(params)
    USE_ANC = bool(cfg["anchor_gaits"])
    if USE_ANC:
        assert cfg["init_ckpt"], "the anchor holds a warm start's own actions"
        assert set(cfg["anchor_gaits"]) <= set(cfg["gaits"]), (cfg["anchor_gaits"], cfg["gaits"])
        ref_actor = jax.tree_util.tree_map(lambda x: jp.asarray(x), params["actor"])
        ref_norm = {k_: jp.asarray(v_) for k_, v_ in init_norms["obs"].items()}
        IS_ANC = jp.asarray([1.0 if g_ in cfg["anchor_gaits"] else 0.0 for g_ in cfg["gaits"]], jp.float32)
        REL_STEPS = int(round(cfg["anchor_release_s"] / DT_CTRL))
        print(f"anchor: {sorted(cfg['anchor_gaits'])} held to the warm start (target {cfg['anchor_mse']}, "
              f"weight from {cfg['anchor_w0']})", flush=True)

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
        return jp.clip(p["logstd"], cfg["logstd_lo"], cfg["logstd_hi"])

    def rollout(params, norms, st, obs, cobs, key):
        def one(carry, k):
            st, obs, cobs = carry
            ka_, ke = jax.random.split(k)
            mean = mlp(jp, params["actor"], nrm(norms["obs"], obs))
            ls = logstd_of(params)
            a = mean + jp.exp(ls) * jax.random.normal(ka_, mean.shape)
            logp = jp.sum(-0.5 * ((a - mean) / jp.exp(ls)) ** 2 - ls - 0.5 * math.log(2 * math.pi), -1)
            v = mlp(jp, params["critic"], nrm(norms["cobs"], cobs))[:, 0]
            st2, obs2, cobs2, rew, term, trunc, cobs_f, info = env_step(st, a, ke)
            vf = mlp(jp, params["critic"], nrm(norms["cobs"], cobs_f))[:, 0]
            rew = rew + cfg["gamma"] * trunc * vf
            out = dict(obs=obs, cobs=cobs, a=a, logp=logp, mean=mean, v=v, rew=rew,
                       done=(term | trunc).astype(jp.float32), info=info)
            if USE_ANC:
                out["ref"] = mlp(jp, ref_actor, nrm(ref_norm, obs))
                rel = st["pf"] * ((cfg["cmd_every"] - st["tc"]) < REL_STEPS).astype(jp.float32)
                out["anc"] = IS_ANC[st["g"]] * (1.0 - st["sp"]) * (1.0 - rel)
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

    def loss_fn(p, norms, mb, actor_on, aw):
        mean = mlp(jp, p["actor"], nrm(norms["obs"], mb["obs"]))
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
        if USE_ANC:
            amse = jp.sum(mb["anc"] * jp.mean((mean - mb["ref"]) ** 2, -1)) / jp.maximum(jp.sum(mb["anc"]), 1.0)
        else:
            amse = jp.asarray(0.0)
        return actor_on * (pg - cfg["ent"] * ent + aw * amse) + cfg["vcoef"] * vl, (pg, vl, ent, amse)

    def kl_of(p, norms, mb, ls_old):
        mean = mlp(jp, p["actor"], nrm(norms["obs"], mb["obs"]))
        ls = logstd_of(p)
        return jp.mean(jp.sum(ls - ls_old + (jp.exp(2 * ls_old) + (mb["mean"] - mean) ** 2) / (2 * jp.exp(2 * ls))
                              - 0.5, -1))

    M = cfg["minibatches"]

    def update(params, opt_state, lr, norms, batch, key, actor_on, aw):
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
                lr_new = jp.where(kl > 2 * cfg["kl_target"], jp.maximum(1e-5, lr / 1.5),
                                  jp.where(kl < cfg["kl_target"] / 2, jp.minimum(1e-2, lr * 1.5), lr))
                lr = jp.where(actor_on > 0, lr_new, lr)      # critic warm-up: the actor's rate is not adapted
                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, norms, mb, actor_on, aw)
                upd, opt_state = opt.update(grads, opt_state, params)
                lrc = lr if cfg["critic_lr"] is None else cfg["critic_lr"]
                params = {"actor": jax.tree_util.tree_map(lambda p_, u_: p_ - lr * u_, params["actor"], upd["actor"]),
                          "critic": jax.tree_util.tree_map(lambda p_, u_: p_ - lrc * u_, params["critic"],
                                                           upd["critic"]),
                          "logstd": params["logstd"] - lr * upd["logstd"]}
                return (params, opt_state, lr), (loss, kl) + aux
            (params, opt_state, lr), stats = jax.lax.scan(mstep, (params, opt_state, lr), jp.arange(M))
            return (params, opt_state, lr), stats
        (params, opt_state, lr), stats = jax.lax.scan(epoch, (params, opt_state, lr),
                                                      jax.random.split(key, cfg["epochs"]))
        return params, opt_state, lr, jax.tree_util.tree_map(lambda x: x.mean(), stats)

    @jax.jit
    def iteration(params, opt_state, lr, norms, st, obs, cobs, key, actor_on, aw):
        k1, k2 = jax.random.split(key)
        st, obs, cobs, traj, last_v = rollout(params, norms, st, obs, cobs, k1)
        adv, ret = gae(traj, last_v)
        batch = {k: traj[k].reshape((N * T,) + traj[k].shape[2:])
                 for k in ("obs", "cobs", "a", "logp", "mean", "v") + (("ref", "anc") if USE_ANC else ())}
        batch["adv"] = adv.reshape(-1)
        batch["ret"] = ret.reshape(-1)
        params, opt_state, lr, stats = update(params, opt_state, lr, norms, batch, k2, actor_on, aw)
        tgt = cfg["anchor_mse"]
        amse_ = stats[5]
        aw = jp.where(actor_on > 0, jp.clip(jp.where(amse_ > 2 * tgt, aw * 1.5,
                                                     jp.where(amse_ < tgt / 2, aw / 1.5, aw)), 1e-2, 1e4), aw)
        if not cfg["norm_freeze"]:
            norms = {"obs": norms["obs"] if cfg["norm_freeze_actor"] else norm_update(norms["obs"], traj["obs"]),
                     "cobs": norm_update(norms["cobs"], traj["cobs"])}
        info = jax.tree_util.tree_map(lambda x: x.mean(), traj["info"])
        info["rew"] = traj["rew"].mean()
        info["done"] = traj["done"].mean()
        if USE_ANC:
            info["anc_frac"] = traj["anc"].mean()                 # share of steps the anchor holds
        # in-range flight: share of steps with no foot down among envs commanded to move
        mv = (traj["info"]["cmd_v"] > 0.05).astype(jp.float32)
        info["flight_moving"] = (traj["info"]["flight"] * mv).sum() / jp.maximum(1.0, mv.sum())
        if USE_REG:
            # the same flight with the product's touch rule; region scores among region commands (formed estimates)
            info["flight_strict_moving"] = (traj["info"]["flight_strict"] * mv).sum() / jp.maximum(1.0, mv.sum())
            den = jp.maximum(info.pop("reg_den"), 1e-6)
            info["reg_r"] = info.pop("reg_r_num") / jp.maximum(info.pop("reg_any"), 1e-6)
            info["reg_sat"] = info.pop("reg_sat_num") / den
            for k_ in [k for k in list(info) if k.startswith("e_") and k.endswith("_num")]:
                info[k_[:-4]] = info.pop(k_) / den
            rden = jp.maximum(info.pop("rv_den"), 1e-6)
            for k_ in [k for k in list(info) if k.startswith("rv_") and k.endswith("_num")]:
                info[k_[:-4]] = info.pop(k_) / rden
        return params, opt_state, lr, norms, st, obs, cobs, info, stats, aw

    # ---- warm-up: observation statistics from a short random-action rollout ----
    key, kr = jax.random.split(key)
    st = env_reset_all(kr)
    obs, cobs = jax.jit(obs_of)(st["data"], st["a_prev"], st["phase"], st["cmd"],
                                *((jax.jit(estimates)(st["est"]), st["g"]) if USE_REG else ()))
    norms = {"obs": init_norms["obs"] if init_norms else norm_init(OD),
             "cobs": (init_norms or {}).get("cobs") or norm_init(CD)}
    jstep = jax.jit(env_step)
    t0 = time.time()
    for i in range(20):
        key, k1, k2 = jax.random.split(key, 3)
        st, obs, cobs, *_ = jstep(st, 0.3 * jax.random.normal(k1, (N, 12)), k2)
        if init_norms is None:
            norms = {"obs": norm_update(norms["obs"], obs), "cobs": norm_update(norms["cobs"], cobs)}
        elif init_norms["cobs"] is None:                 # a fresh critic's input statistics
            norms = {"obs": norms["obs"], "cobs": norm_update(norms["cobs"], cobs)}
    print(f"warm-up done in {time.time() - t0:.1f}s (includes compile)", flush=True)

    def save(tag, it, info):
        arrs = {"logstd": np.asarray(logstd_of(params)), "obs_mean": np.asarray(norms["obs"]["mean"]),
                "obs_var": np.asarray(norms["obs"]["var"])}
        for i, (W_, b_) in enumerate(params["actor"]):
            arrs[f"aW{i}"], arrs[f"ab{i}"] = np.asarray(W_), np.asarray(b_)
        if not cfg["save_actor_only"] or tag == "final":
            for i, (W_, b_) in enumerate(params["critic"]):
                arrs[f"cW{i}"], arrs[f"cb{i}"] = np.asarray(W_), np.asarray(b_)
            arrs["cobs_mean"], arrs["cobs_var"] = (np.asarray(norms["cobs"]["mean"]),
                                                   np.asarray(norms["cobs"]["var"]))
        info = {k_: float(v_) for k_, v_ in (info or {}).items()}
        big_ = ("regions", "gait_ranges", "gaits", "gait_p") if cfg.get("prompt_set") else ()
        meta = {"iter": it, "cfg": {k_: v_ for k_, v_ in cfg.items() if k_ not in big_}, "W": W,
                "seeds": [int(s) for s in seeds], "info": info,
                "train_gaits": sorted({g_.split("@")[0] for g_ in cfg["gaits"]}) if big_ else cfg["gaits"]}
        np.savez(os.path.join(cfg["out"], f"ckpt_{tag}.npz"), meta=np.asarray(json.dumps(meta)), **arrs)

    lr = jp.asarray(cfg["lr"])
    aw = jp.asarray(float(cfg["anchor_w0"]))
    log = open(os.path.join(cfg["out"], "train_log.jsonl"), "a")
    t_train = time.time()
    for it in range(cfg["iters"]):
        key, k = jax.random.split(key)
        actor_on = jp.asarray(1.0 if it >= cfg["critic_warmup"] else 0.0)
        params, opt_state, lr, norms, st, obs, cobs, info, stats, aw = iteration(params, opt_state, lr, norms, st,
                                                                                obs, cobs, k, actor_on, aw)
        if it % 10 == 0 or it == cfg["iters"] - 1:
            info = {k_: round(float(v_), 4) for k_, v_ in info.items()}
            loss, kl, pg, vl, ent, amse = [round(float(x), 6) for x in stats]
            el = time.time() - t_train
            row = {"it": it, "t": round(el, 1), "lr": round(float(lr), 6), "kl": kl, "vl": vl, "ent": ent, **info}
            if USE_ANC:
                row.update(amse=amse, aw=round(float(aw), 4))
            log.write(json.dumps(row) + "\n")
            log.flush()
            if it % 50 == 0:
                print(f"it {it} t {el:.0f}s rew {info['rew']:.3f} v_err {info['v_err']:.3f} match "
                      f"{info['match']:.3f} flight {info['flight_moving']:.4f} fall {info['fall']:.4f} "
                      f"lr {float(lr):.2e} kl {kl:.4f} ent {ent:.2f}"
                      + (f" w_err {info['w_err']:.3f}" if "w_err" in info else "")
                      + (f" anchor mse {amse:.4f} w {float(aw):.2f}" if USE_ANC else "")
                      + (f" | region r {info['reg_r']:.3f} sat {info['reg_sat']:.3f} flight* "
                         f"{info['flight_strict_moving']:.4f} air {info['e_air']:.3f} Fr {info['e_froude']:.3f} "
                         f"duty {info['e_duty']:.3f}" if "reg_r" in info else ""), flush=True)
        if (it + 1) % cfg["ckpt_every"] == 0:
            save(f"{it + 1:05d}", it + 1, info if isinstance(info, dict) else {})
        if time.time() - t_train > cfg["time_budget_s"]:
            print(f"time budget reached at iteration {it}", flush=True)
            save(f"{it + 1:05d}", it + 1, {})
            break
    save("final", it + 1, {})
    print(f"done: {it + 1} iterations, {time.time() - t_train:.0f}s training, {time.time() - T_START:.0f}s total",
          flush=True)


if os.environ.get("VRT_ROLE", "worker") == "worker":
    train()
