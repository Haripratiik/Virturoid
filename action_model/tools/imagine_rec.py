"""One imagined try with the motion RECORDED: what the robot can measure on itself, for any check written from words.

imagine_rec() is rt_skills.imagine line for line (the same crossing verdict), with the whole 13-number burst command
free (spec["offs"]: the four footfall offsets; spec["mask"]: the four leg-mask numbers) and every contact logged at
the physics rate. motion() turns the log into a plain record that holds nothing about any one motion:
  stances    per foot (FL FR HL HR): [t_down, t_up] intervals on the ground, seconds from the switch to the new command
  airborne   [t0, t1] intervals with nothing of the robot touching anything
  touchdowns per foot: [t, x] where each stance began, x in metres past the trench's near edge
  height     [t, dz]: the trunk's height against its settled stance height, 50 per second
  pitch      [t, deg]: nose up positive; x: [t, metres past the near edge] of the trunk's centre
  near, far  0 and the trench's width; crossed, fell (the runtime's verdict); inside: [t, part, cm below the rim]
judge() is the registered hop check (hoptest.hop_numbers), used only to JUDGE."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
import commands as D  # noqa: E402
import rt_skills as K  # noqa: E402

FEET = ("FL", "FR", "HL", "HR")
_M = {}


def model(seed, width):
    key = (seed, round(width, 5))
    if key not in _M:
        _M[key] = K._model(seed, {"kind": "trench", "width": width, "depth": 0.4})
    return _M[key]


def burst_cmd(spec):
    offs = spec.get("offs") or K.GAITS[spec["gait_b"]]
    mask = spec.get("mask") or (1.0, 1.0, 1.0, 1.0)
    return np.asarray([spec["v_b"], spec["f_b"], spec["duty_b"], spec["swing_b"], *offs, *mask, 0.0], np.float64)


def resid_at(spec, tb):
    """A new skill's own joint motion (spec["dq"]: K keyframes of the 12 action numbers, legs in the order fl fr hl
    hr, each abduction hip knee), added to the network's action during the burst: zero at the switch and at the
    burst's end, keyframe i at T_b * i / (K + 1), straight lines between. None when the skill has none."""
    dq = spec.get("dq")
    if dq is None:
        return None
    dq = np.asarray(dq, float).reshape(-1, 12)
    n = len(dq)
    u = tb / max(float(spec["T_b"]), 1e-6) * (n + 1)
    if u <= 0.0 or u >= n + 1:
        return np.zeros(12)
    i = int(u)
    f = u - i
    lo = np.zeros(12) if i == 0 else dq[i - 1]
    hi = np.zeros(12) if i == n else dq[i]
    return (1.0 - f) * lo + f * hi


def imagine_rec(seed, spec, width, start_dx=0.0, start_dy=0.0, start_dh=0.0, keep_q=False):
    import mujoco
    import eval_policy as E
    from legs_core import ACLIP, DECIM, DT_CTRL, G, body_consts, leg_phases, observe, pd_torque
    m, (x0, y0, h0), p, c, q0, z_st, far = model(seed, width)
    d = mujoco.MjData(m)
    d.qpos[:] = 0.0
    d.qpos[:len(q0)] = q0
    ch, sh = math.cos(h0), math.sin(h0)
    d.qpos[0] += ch * start_dx - sh * start_dy
    d.qpos[1] += sh * start_dx + ch * start_dy
    if start_dh:
        w1, x1, y1, z1 = math.cos(start_dh / 2), 0.0, 0.0, math.sin(start_dh / 2)
        w2, x2, y2, z2 = (float(v) for v in d.qpos[3:7])
        d.qpos[3:7] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                       w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
    mujoco.mj_forward(m, d)
    pol = K._pol()
    NQ, NV = 7 + m.nu, 6 + m.nu
    s_scale = math.sqrt(G * z_st)
    hx = float(p["hx"])
    root = m.body_rootid[m.jnt_bodyid[0]]
    robot = np.array([m.body_rootid[m.geom_bodyid[g]] == root for g in range(m.ngeom)])
    feet = [int(g) for g in body_consts(m, p)["feet"]]          # this model's ids (the trench slabs shift them)
    fidx = {g: i for i, g in enumerate(feet)}
    c_a = K.cmd_of("trot", spec["v_a"], D.TROT["f"], D.TROT["duty"], D.TROT["swing"])
    c_b = burst_cmd(spec)
    phase, a_prev, t_sw = 0.0, np.zeros(12), None
    zmin = 1e9
    dt = float(m.opt.timestep)
    T, C, FX, A, ins, tz, Q = [], [], [], [], [], [], []
    verdict = None
    for k in range(int(K.T_MAX / DT_CTRL)):
        fx = (d.qpos[0] - x0) * ch + (d.qpos[1] - y0) * sh
        tt = k * DT_CTRL
        w_, qx, qy, qz = (float(v) for v in d.qpos[3:7])
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w_ * qy - qz * qx)))))
        tz.append((tt, float(fx), float(d.qpos[2]), -pitch))
        if keep_q:
            Q.append(np.concatenate([[tt], d.qpos]))
        if t_sw is None and fx + hx >= K.X0 - spec["d_trig"]:
            t_sw = tt
        cmd = c_b if (t_sw is not None and tt - t_sw < spec["T_b"]) else c_a
        if t_sw is not None and tt - t_sw >= spec["T_b"]:
            e_h = h0 - K._yaw(d.qpos[3:7])
            cmd = K.steer(c_a, math.atan2(math.sin(e_h), math.cos(e_h)))
        cmd_t = E.fit_cmd(pol, cmd)
        R = d.xmat[1].reshape(1, 3, 3)
        phi = leg_phases(np, np.asarray([phase]), cmd_t[None])
        obs = observe(np, R, d.qpos[None, :NQ], d.qvel[None, :NV], a_prev[None], phi, cmd_t[None], c["desc"][None],
                      np.asarray([s_scale]))
        a = E.act(pol, obs[0])
        if spec.get("dq") is not None and t_sw is not None and tt - t_sw < spec["T_b"]:
            a = np.clip(a + resid_at(spec, tt - t_sw), -ACLIP, ACLIP)
        a_prev = a
        phase = (phase + float(cmd_t[1]) * DT_CTRL) % 1.0
        for j in range(DECIM):
            d.ctrl[:] = pd_torque(np, a, d.qpos[7:NQ], d.qvel[6:NV], c["kp"], c["kd"], c["tau"])
            mujoco.mj_step(m, d)
            on, fxs, any_t = [False] * 4, [np.nan] * 4, False
            for i in range(d.ncon):
                con = d.contact[i]
                if con.dist > 0.002:
                    continue
                g1, g2 = int(con.geom1), int(con.geom2)
                if robot[g1] == robot[g2]:
                    continue
                g = g1 if robot[g1] else g2
                any_t = True
                px = (con.pos[0] - x0) * ch + (con.pos[1] - y0) * sh
                if g in fidx:
                    on[fidx[g]] = True
                    fxs[fidx[g]] = float(px)
                if K.X0 < px < far and con.pos[2] < -0.003:
                    ins.append((tt + (j + 1) * dt, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}",
                                -float(con.pos[2])))
            T.append(tt + (j + 1) * dt)
            C.append(on)
            FX.append(fxs)
            A.append(any_t)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            verdict = {"ok": False, "fell": True, "why": "diverged"}
            break
        up = 1.0 - 2.0 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        zmin = min(zmin, float(d.qpos[2]) - float(q0[2]))
        if up < 0.4 or d.qpos[2] < 0.45 * z_st:
            verdict = {"ok": False, "fell": True, "why": "fell"}
            break
        e_h = h0 - K._yaw(d.qpos[3:7])
        if fx > far + 0.6 and t_sw is not None and tt - t_sw >= spec["T_b"] + K.STEADY and \
                abs(math.atan2(math.sin(e_h), math.cos(e_h))) <= K.H_LAND:
            verdict = {"ok": zmin > -0.1, "fell": False, "why": "crossed" if zmin > -0.1 else "dipped"}
            break
    if verdict is None:
        verdict = {"ok": False, "fell": False, "why": "short"}
    return {"verdict": verdict, "t_sw": t_sw, "far": float(far), "z_st": float(q0[2]),
            "T": np.asarray(T), "C": np.asarray(C, bool), "FX": np.asarray(FX, float), "A": np.asarray(A, bool),
            "ins": ins, "tz": tz, "Q": np.asarray(Q), "x0y0h0": (x0, y0, h0)}


GAP_S, MIN_S = 0.016, 0.010    # a contact sensor's debounce: gaps under 16 ms are merged, blips under 10 ms dropped


def _intervals(t, flag, gap=GAP_S, min_s=MIN_S):
    raw, start = [], None
    for ti, f in zip(t, flag):
        if f and start is None:
            start = float(ti)
        elif not f and start is not None:
            raw.append([start, float(ti)])
            start = None
    if start is not None:
        raw.append([start, float(t[-1])])
    out = []
    for a, b in raw:
        if out and a - out[-1][1] < gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [[round(a, 3), round(b, 3)] for a, b in out if b - a >= min_s]


def motion(rec):
    """The record a check written from words reads (see the module docstring). Times from the switch to the new
    command (the run-up before it is negative), x from the trench's near edge."""
    t0 = rec["t_sw"] if rec["t_sw"] is not None else 0.0
    T = rec["T"] - t0
    X0, far = K.X0, rec["far"]
    out = {"near": 0.0, "far": round(far - X0, 3), "crossed": bool(rec["verdict"]["ok"]),
           "fell": bool(rec["verdict"]["fell"]), "stances": {}, "touchdowns": {}}
    for i, f in enumerate(FEET):
        out["stances"][f] = _intervals(T, rec["C"][:, i])
        tds = []
        for a, _ in out["stances"][f]:                  # where each (debounced) stance began
            k = int(np.searchsorted(T, a - 1e-9))
            tds.append([a, round(float(rec["FX"][min(k, len(T) - 1), i] - X0), 3)])
        out["touchdowns"][f] = tds
    out["airborne"] = _intervals(T, ~rec["A"], gap=0.0)
    out["height"] = [[round(t - t0, 2), round(z - rec["z_st"], 4)] for t, _, z, _ in rec["tz"]]
    out["pitch"] = [[round(t - t0, 2), round(pt, 2)] for t, _, _, pt in rec["tz"]]
    out["x"] = [[round(t - t0, 2), round(x - X0, 3)] for t, x, _, _ in rec["tz"]]
    out["inside"] = [[round(t - t0, 3), part, round(dep * 100, 1)] for t, part, dep in rec["ins"]]
    return out


def judge(rec):
    """The registered hop check: crossed, both hind feet leave the near floor within
    0.03 s, nothing touches for 0.10 s after the later of the two, nothing touches inside deeper than 1 cm."""
    import hoptest as H
    deep = max([dep for _, _, dep in rec["ins"]], default=0.0)
    h = H.hop_numbers(rec["T"], rec["C"], rec["FX"], rec["A"], rec["far"], [(x, z) for _, x, z, _ in rec["tz"]], deep)
    h["hop"] = bool(rec["verdict"]["ok"] and h["sync"] is not None and h["sync"] <= H.SYNC_S
                    and h["flight"] >= H.FLIGHT_S and h["deep_cm"] < H.DEEP * 100)
    return h
