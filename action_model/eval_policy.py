"""Run a trained gait policy on one body on the CPU and judge it with the product's verdicts.

The rollout mirrors the trainer exactly (legs_core: same model settings, settle, observation, clock, PD) and records
what ``morph_policy.recipe_rollout_morph`` records, with the product's own recorders (``_FootClearance`` for feet,
skid and flight timing, ``_Inversion`` for flips), so ``gait_quality.classify`` and ``task_verdicts.judge`` read it
like any product rollout.

usage: python eval_policy.py CKPT.npz SEED GAIT V F DUTY SWING [STEPS]
"""
import json
import math
import sys

import mujoco
import numpy as np

import foot_pattern as FP

from legs_core import (ACLIP, ASCALE, DECIM, DT_CTRL, G, GAITS, OBS_DIM, body_consts, contact_plan, leg_phases, mj_model,
                       mlp, observe, pd_torque, settle)


def load_policy(path):
    z = np.load(path, allow_pickle=False)
    layers, i = [], 0
    while f"aW{i}" in z.files:
        layers.append((z[f"aW{i}"].astype(np.float64), z[f"ab{i}"].astype(np.float64)))
        i += 1
    return {"layers": layers, "mean": z["obs_mean"].astype(np.float64),
            "std": np.sqrt(z["obs_var"].astype(np.float64) + 1e-8), "meta": json.loads(str(z["meta"])),
            "path": path}


def act(pol, obs):
    x = np.clip((obs - pol["mean"]) / pol["std"], -10.0, 10.0)
    return np.clip(mlp(np, pol["layers"], x), -ACLIP, ACLIP)


def make_cmd(gait, v, f, duty, swing, leg=None, yaw=None):
    """8 numbers for a gait; "bend" adds the leg mask (12 numbers), ``leg`` 0..3 = fl, fr, hl, hr. A yaw rate
    (rad/s, + = left) makes it 13 numbers (mask of ones for a gait), for a policy with the yaw input."""
    if gait == "bend" or yaw is not None:
        mask = [1.0 if i == int(leg or 0) else 0.0 for i in range(4)] if gait == "bend" else [1.0] * 4
        tail = [] if yaw is None else [float(yaw)]
        return np.asarray([v, f, duty, swing, *GAITS[gait], *mask, *tail], dtype=np.float64)
    return np.asarray([v, f, duty, swing, *GAITS[gait]], dtype=np.float64)


def fit_cmd(pol, cmd):
    """The command as this policy reads it. A policy with the yaw input (71 inputs) reads 13 numbers: an 8- or
    12-number command gets a mask of ones and yaw 0. A policy without it cannot be asked to turn."""
    cmd = np.asarray(cmd, dtype=np.float64)
    if len(pol["mean"]) == OBS_DIM + 1:
        if len(cmd) == 8:
            cmd = np.concatenate([cmd, np.ones(4)])
        if len(cmd) == 12:
            cmd = np.concatenate([cmd, [0.0]])
    elif len(cmd) == 13:
        assert cmd[12] == 0.0, "this policy has no yaw input"
        cmd = cmd[:12]
    return cmd


_BODY_CACHE = {}


def body(seed):
    """Compiled model, per-body constants and settled stance for family body ``seed`` (cached)."""
    if seed not in _BODY_CACHE:
        from quad_family import body_xml
        xml, p = body_xml(seed)
        m = mj_model(xml)
        c = body_consts(m, p)
        q0, z = settle(m, c)
        _BODY_CACHE[seed] = (xml, p, c, q0, z)
    return _BODY_CACHE[seed]


# PERTURB (set by a caller, default None = untouched): a dict with any of
#   "kick_every_s": s, "kick_frac": f   a horizontal velocity kick of f * sqrt(g * stance height) every s seconds of
#                                       each rollout (first at s / 2), directions turning +x, +y, -x, -y (world)
#   "slope_deg": a                      gravity tilted by a degrees about the world y axis (uphill for +x travel)
#   "trunk_mass": k                     the trunk's mass and inertia times k
#   "friction": k                       every geom's sliding friction times k
PERTURB = None

# SCENE (set by a caller, default None = the open floor): {"boxes": [{"name", "size": [half x, half y, half z],
# "pos": [x, y, z], "yaw_deg"}, ...]} in the START frame (metres, from the settled stance, x along its heading).
# Static walls and boxes are appended to the world (no joints, so the robot's qpos and the observation are
# unchanged), and each rollout reports the steps on which any robot geom touched one, and which ones.
SCENE = None


def _scene_xml(xml, q0):
    x0, y0 = float(q0[0]), float(q0[1])
    w, qx, qy, qz = (float(v) for v in q0[3:7])
    h0 = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    c, s = math.cos(h0), math.sin(h0)
    geoms = []
    for b in SCENE["boxes"]:
        bx, by, bz = (float(v) for v in b["pos"])
        wx, wy = x0 + c * bx - s * by, y0 + s * bx + c * by
        yaw = h0 + math.radians(float(b.get("yaw_deg", 0.0)))     # a quaternion: the body files compile angles
        qw, qz = math.cos(yaw / 2), math.sin(yaw / 2)              # in radians, so euler degrees would be wrong
        sx, sy, sz = (float(v) for v in b["size"])
        rgba = b.get("rgba", "0.62 0.58 0.52 1")
        geoms.append(f'<geom name="scene_{b["name"]}" type="box" size="{sx} {sy} {sz}" '
                     f'pos="{wx:.5f} {wy:.5f} {bz}" quat="{qw:.6f} 0 0 {qz:.6f}" rgba="{rgba}"/>')
    # doors: a light panel on a vertical hinge (no actuator, no contact with the floor or walls); hinge = [x, y] of
    # the hinge, the panel runs `width` along yaw_deg when closed and opens counterclockwise up to open_deg
    excl, n_door = [], 0
    for dr in SCENE.get("doors", []):
        hx_, hy_ = (float(v) for v in dr["hinge"])
        wx, wy = x0 + c * hx_ - s * hy_, y0 + s * hx_ + c * hy_
        yaw = h0 + math.radians(float(dr.get("yaw_deg", 0.0)))
        qw, qz = math.cos(yaw / 2), math.sin(yaw / 2)
        w, t, hz = float(dr["width"]), float(dr.get("thick", 0.03)), float(dr.get("half_h", 0.2))
        hi = math.radians(float(dr.get("open_deg", 110.0)))
        geoms.append(f'<body name="scene_door_{dr["name"]}" pos="{wx:.5f} {wy:.5f} {0.01 + hz:.4f}" '
                     f'quat="{qw:.6f} 0 0 {qz:.6f}">'
                     f'<joint name="scene_hinge_{dr["name"]}" type="hinge" axis="0 0 1" range="0 {hi:.4f}" '
                     f'damping="{float(dr.get("damping", 0.05))}" stiffness="{float(dr.get("closer", 0.0))}" '
                     f'springref="0" armature="0.002" frictionloss="0.02"/>'
                     f'<geom name="scene_{dr["name"]}" type="box" size="{w / 2 - 0.005:.4f} {t / 2} {hz}" '
                     f'pos="{w / 2:.4f} 0 0" mass="{float(dr.get("mass", 0.4))}" rgba="0.72 0.52 0.32 1"/></body>')
        excl.append(f'<exclude body1="world" body2="scene_door_{dr["name"]}"/>')
        n_door += 1
    assert xml.count("</worldbody>") == 1
    xml = xml.replace("</worldbody>", "\n".join(geoms) + "\n</worldbody>")
    if n_door:
        assert xml.count("<contact>") == 1
        xml = xml.replace("<contact>", "<contact>\n" + "\n".join(excl))
        import re as _re
        xml = _re.sub(r'(<key [^>]*qpos=")([^"]*)(")', lambda mm: mm.group(1) + mm.group(2) + " 0" * n_door
                      + mm.group(3), xml)
    return xml


def _perturb_model(m):
    P = PERTURB or {}
    if "slope_deg" in P:
        a = math.radians(float(P["slope_deg"]))
        m.opt.gravity[:] = [-G * math.sin(a), 0.0, -G * math.cos(a)]
    if "trunk_mass" in P:
        k = float(P["trunk_mass"])
        m.body_mass[1] *= k
        m.body_inertia[1] *= k
    if "friction" in P:
        m.geom_friction[:, 0] *= float(P["friction"])


def rollout(pol, seed, cmd, *, steps=3000, frame_every=10, phase0=0.0, cmd_at=None, record_trace=False,
            init_state=None, controller=None):
    """``cmd`` is the command vector (see legs_core.CMD_KEYS); ``cmd_at(t_seconds)`` may override it over time.
    ``init_state`` (a previous rollout's ``final_state``) continues that motion instead of starting from the
    settled stance: a second task segment judged on its own, with fresh recorders, and no reset in between."""
    from virturoid.services.appendage_map import build_appendage_map
    from virturoid.services.morph_graph import encode_robot
    from virturoid.services.morph_policy import _FootClearance, _Inversion, upright_height_ratio

    xml, p, c, q0, z_st = body(seed)
    if SCENE:
        xml = _scene_xml(xml, q0)
    m = mj_model(xml)
    scene_ids = {}
    if SCENE:
        scene_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"scene_{b['name']}"): b["name"]
                     for b in SCENE["boxes"]}
        for dr in SCENE.get("doors", []):
            scene_ids[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"scene_{dr['name']}")] = dr["name"]
        door_adr = {dr["name"]: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT,
                                                                    f"scene_hinge_{dr['name']}")])
                    for dr in SCENE.get("doors", [])}
        door_max = {k: 0.0 for k in door_adr}
        for g in scene_ids:                  # the floor's bits (mj_model gives every other geom the robot's 2/1,
            m.geom_contype[g], m.geom_conaffinity[g] = 1, 2      # which never collide with each other)
    touch_steps, touched, touch_by = 0, set(), {}
    if PERTURB:
        _perturb_model(m)
    d = mujoco.MjData(m)
    if init_state is None:
        d.qpos[:] = 0.0                      # a scene's doors start closed (hinge 0); the robot as settled
        d.qpos[:len(q0)] = q0
    else:
        d.qpos[:] = np.asarray(init_state["qpos"])
    d.qvel[:] = 0.0 if init_state is None else np.asarray(init_state["qvel"])
    mujoco.mj_forward(m, d)
    dt = float(m.opt.timestep)
    NQ_R, NV_R = 7 + m.nu, 6 + m.nu         # the robot's own qpos and qvel (a scene's doors come after)
    s_scale = math.sqrt(G * z_st)
    graph = encode_robot(m)
    feet = _FootClearance(m, d, build_appendage_map(m).legs, graph.act_u)
    foot_h = np.empty((steps + 1, feet.n))
    foot_h[0] = feet.heights(d)
    feet.begin_skid()
    names = FP.stations(m, d, feet)                  # foot index -> FL/FR/HL/HR, from where the feet sit now
    on_seq, n_s, prev_on = [], 0, feet._on_n.copy()  # the product's per-foot loaded state, per skid sample
    inv = _Inversion()
    tau_up = upright_height_ratio(feet.n)
    z0, x0 = float(q0[2]), float(d.qpos[0])        # the settled stance height (same value as before for a fresh start)
    # `forward` is the projection on the START heading (the product's own definition: delta-x for a body that starts
    # facing +x). A continued segment starts facing wherever the last one left it (6 s walks ended 17 to 27 deg off
    # +x, which read their runs 7 to 30% short), so it is projected on that heading instead.
    y0 = float(d.qpos[1])
    if init_state is not None:
        _w, _x, _y, _z = (float(v) for v in d.qpos[3:7])
        _psi0 = math.atan2(2 * (_w * _z + _x * _y), 1 - 2 * (_y * _y + _z * _z))
        hx0, hy0 = math.cos(_psi0), math.sin(_psi0)
    phase = float(phase0) if init_state is None else float(init_state["phase"])
    a = np.zeros(12)
    a_prev = np.zeros(12) if init_state is None else np.asarray(init_state["a_prev"], float)
    # ``controller(t_seconds, m, d)`` -> 12 joint targets (rad, actuator order) replaces the policy: hand-written
    # control measured by exactly the same recorders (the benchmark's Claude-writes-the-code arm)
    cmd = fit_cmd(pol, cmd) if controller is None else np.asarray(cmd, dtype=np.float64)
    alive, up_steps, frames = steps, 0, []
    trace = {"t": [], "C": [], "a": [], "phase": []} if record_trace else None
    hr = 1.0
    for t in range(steps):
        if t % DECIM == 0:
            cmd_t = fit_cmd(pol, cmd_at(t * dt)) if cmd_at is not None else cmd
            if controller is not None:
                a = np.clip(np.asarray(controller(t * dt, m, d), dtype=np.float64) / ASCALE, -ACLIP, ACLIP)
            else:
                R = d.xmat[1].reshape(1, 3, 3)
                phi = leg_phases(np, np.asarray([phase]), cmd_t[None])
                obs = observe(np, R, d.qpos[None, :NQ_R], d.qvel[None, :NV_R], a_prev[None], phi, cmd_t[None], c["desc"][None],
                              np.asarray([s_scale]))
                a = act(pol, obs[0])
            if trace is not None:
                trace["t"].append(t * dt)
                trace["C"].append(contact_plan(np, phi, cmd_t[None])[0].tolist())
                trace["a"].append(a.tolist())
                trace["phase"].append(phase)
            a_prev = a
            phase = (phase + float(cmd_t[1]) * DT_CTRL) % 1.0
        if PERTURB and "kick_every_s" in PERTURB:
            every = max(1, int(round(float(PERTURB["kick_every_s"]) / dt)))
            if t % every == every // 2:
                k = (t // every) % 4
                dv = float(PERTURB.get("kick_frac", 0.3)) * s_scale
                d.qvel[0:2] += [(dv, 0.0), (0.0, dv), (-dv, 0.0), (0.0, -dv)][k]
        d.ctrl[:] = pd_torque(np, a, d.qpos[7:NQ_R], d.qvel[6:NV_R], c["kp"], c["kd"], c["tau"])
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            alive = t
            break
        if scene_ids:
            hit, hit_names = False, set()
            for i in range(d.ncon):
                g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
                for ga, gb in ((g1, g2), (g2, g1)):
                    if ga in scene_ids and gb not in scene_ids and int(m.geom_bodyid[gb]) != 0:
                        touched.add(scene_ids[ga])
                        hit_names.add(scene_ids[ga])
                        hit = True
            touch_steps += int(hit)
            for nm in hit_names:
                touch_by[nm] = touch_by.get(nm, 0) + 1
            for k_, adr in door_adr.items():
                door_max[k_] = max(door_max[k_], float(d.qpos[adr]))
        feet.note_skid(d, dt, d.qpos[0], d.qpos[1], d.qpos[2])
        if len(feet._trunk_xy) != n_s:               # this step was sampled: which feet the floor carried
            n_s = len(feet._trunk_xy)
            on_seq.append(feet._on_n - prev_on)
            prev_on = feet._on_n.copy()
        if t % frame_every == 0:
            frames.append(d.qpos.copy())
        q = d.qpos[3:7]
        upr = 1.0 - 2.0 * (float(q[1]) ** 2 + float(q[2]) ** 2)
        if upr < 0.0:
            inv.note(t, q, upr)
        z = float(d.qpos[2])
        hr = min(1.0, max(0.0, z / z0))
        if z < 0.5 * z0:
            alive = t
            break
        if z > tau_up * z0 and upr > 0.6:
            up_steps += 1
        foot_h[t + 1] = feet.heights(d)
    lifts, support_steps = feet.count(foot_h[:alive + 1])
    H_ = foot_h[:alive + 1]
    lift_m = float(np.median(np.percentile(H_ - feet.levels(H_), 95, axis=0))) if len(H_) > 10 else 0.0
    if init_state is None:
        forward = float(d.qpos[0] - x0)
    else:
        forward = float((d.qpos[0] - x0) * hx0 + (d.qpos[1] - y0) * hy0)
    T_ = max(1, alive) * dt
    by_height = bool(alive >= steps and hr > 0.6)
    r = {"finite": True, "forward": round(forward, 3), "height_ratio": round(hr, 3), "alive": alive,
         "survived": by_height and inv.at is None, "speed": round(forward / max(1, steps) / dt, 3),
         "active_speed": round(forward / T_, 3), "cadence": round(lifts / T_, 2),
         "upright_frac": round(up_steps / max(1, alive), 3), "support_frac": round(support_steps / max(1, alive), 3),
         "upright_tau": round(tau_up, 3), "n_feet": int(feet.n), "steps": steps, "frame_every": frame_every,
         "qpos_frames": [f.tolist() for f in frames]}
    r.update(inv.disclose(alive, by_height))
    r.update(feet.skid_disclosure())
    r.update(feet.timing_disclosure())
    r.update(FP.classify(np.asarray(on_seq), names, feet._dt or dt))
    # per foot, after the same settle: the share of time the floor carries it, and how high it lifts (95th percentile
    # above its own ground level); general measurements for any gait (a bend reads them for the moving foot)
    _on = np.asarray(on_seq, float)
    if _on.ndim == 2 and _on.shape[1] == len(names):
        _on = _on[int(round(FP.SETTLE_S / (feet._dt or dt))):]
        if len(_on):
            r["foot_on"] = {names[i]: round(float(_on[:, i].mean()), 3) for i in range(_on.shape[1])}
    if len(H_) > 10:
        _p95 = np.percentile(H_ - feet.levels(H_), 95, axis=0)
        r["foot_lift"] = {names[i]: round(float(_p95[i]), 4) for i in range(len(_p95)) if i in names}
    r["v_hat"] = round(r["speed"] / s_scale, 3)
    r["lift_m"] = round(lift_m, 4)
    r["leg_m"] = round(float(c["leg"]), 4)
    r["stand_z"] = round(z_st, 3)
    if trace is not None:
        r["trace"] = trace
    r["final_state"] = {"qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "a_prev": a_prev.tolist(), "phase": phase}
    if SCENE:
        r["scene_touch_steps"], r["scene_touched"] = touch_steps, sorted(touched)
        r["scene_touch_by"] = touch_by
        r["scene_door_deg"] = {k: round(math.degrees(v), 1) for k, v in door_max.items()}
    return r


def verdicts(r):
    from virturoid.services.gait_quality import classify
    from virturoid.services.task_verdicts import froude, gait_style, judge
    out = {"classify": classify(r), "style": gait_style(r), "froude": froude(r)}
    for task in ("walk", "run", "hop"):
        out[task] = judge(r, task)["passed"]
    return out


def summary(r, v):
    keys = ("speed", "v_hat", "forward", "cadence", "support_frac", "upright_frac", "airborne_frac", "flights_per_s",
            "duty_mean", "foot_skid_max", "stand_height_m", "lift_m", "leg_m", "survived", "pattern", "pattern_corr",
            "foot_on", "foot_lift")
    s = {k: r.get(k) for k in keys}
    s.update({"froude": None if v["froude"] is None else round(v["froude"], 3), "style": v["style"],
              "verdict": v["classify"], "walk": v["walk"], "run": v["run"], "hop": v["hop"]})
    return s


def main():
    ck, seed, gait = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    v, f, duty, swing = (float(x) for x in sys.argv[4:8])
    steps = int(sys.argv[8]) if len(sys.argv) > 8 else 3000
    pol = load_policy(ck)
    r = rollout(pol, seed, make_cmd(gait, v, f, duty, swing), steps=steps)
    print(json.dumps(summary(r, verdicts(r))), flush=True)


if __name__ == "__main__":
    main()
