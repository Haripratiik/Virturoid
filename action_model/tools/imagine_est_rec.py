"""One imagined try on the robot's OWN sensing, with the motion recorded in tools/imagine_rec.py's format.

imagine_est_rec() is rt_skills.imagine_est line for line (rt_world's noisy IMU, encoders and foot forces; rt_fusion's
estimate is what the network reads; stand-mode settle; the run-up on the skill phase; the switch fires on the BELIEVED
pose), with the skill's burst exactly as the runtime runs it (skill_motion.burst_cmd, and skill_motion.resid_at added
to the action during the burst when the skill has its own joint motion), and every contact logged at the physics
rate through rt_world's on_substep hook. It returns imagine_rec's record (verdict, t_sw, far, z_st, T, C, FX, A, ins,
tz), so imagine_rec.motion() and imagine_rec.judge() read it unchanged. Coordinates are the room frame, where the
trench's near edge is at rt_skills.X0, as imagine_rec's.

Why: the jointlearn searches imagine on the simulator's TRUE state (imagine_rec). The runtime decides on its own
sensing (rt_skills.imagine_est). This measures whether a skill found the first way still works the second way."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
import rt_skills as K  # noqa: E402
import skill_motion as SM  # noqa: E402


def _room_xy(w, px, py):
    """A world point in the room frame (rt_world.World.true_pose's transform)."""
    q0 = w.q0
    h0 = math.atan2(2 * (q0[3] * q0[6] + q0[4] * q0[5]), 1 - 2 * (q0[5] ** 2 + q0[6] ** 2))
    dx, dy = px - q0[0], py - q0[1]
    rx, ry = math.cos(-h0) * dx - math.sin(-h0) * dy, math.sin(-h0) * dx + math.cos(-h0) * dy
    sx, sy, syaw = __import__("rt_world").TASKS[w.task]["start"]
    a = math.radians(syaw)
    return sx + math.cos(a) * rx - math.sin(a) * ry, sy + math.sin(a) * rx + math.cos(a) * ry


def imagine_est_rec(seed, spec, width, start_dx=0.0, start_dy=0.0, start_dh=0.0, noise=0, bel=None, phase0=None,
                    width_err=0.0, keep_q=False):
    """start_* is where the robot truly stands, bel (dx, dy, dh) where it believes it stands (None: exactly there);
    width_err: the trench is this much wider than the robot believes (the skill was made for `width`).
    keep_q: also keep the robot's pose at every control step in imagine_rec's model frame (Q: time, qpos), for
    tools/hopviz.py's renderer; x0y0h0 is then that model's start pose."""
    import mujoco
    import eval_policy as E
    import rt_fusion as F
    import rt_world as W
    feature = {"kind": "trench", "width": max(0.02, float(width) + float(width_err)), "depth": 0.4}
    room = K.feature_room(feature)
    w = W.World(seed, f"dev:{room}:{start_dx:.4f}:{start_dy:.4f}:{math.degrees(start_dh):.3f}", net=K.NET,
                noise_seed=noise, est_obs=True)
    f = F.Fusion(seed, w.lidar_pose_in_trunk(), w.camera_pose_in_trunk(), w.z_st)
    hx = float(E.body(seed)[1]["hx"])
    X0 = K.X0
    far = X0 + float(feature["width"])
    dip = -0.1
    st = {"gyro": np.zeros(3)}
    m = w.m
    root = m.body_rootid[w.torso]
    robot = np.array([m.body_rootid[m.geom_bodyid[g]] == root for g in range(m.ngeom)])
    fidx = {int(g): i for i, g in enumerate(w.feet)}
    gnear = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor_near")
    rim = float(w.d.geom_xpos[gnear][2] + m.geom_size[gnear][2]) if gnear >= 0 else 0.0

    def sense():
        imu = w.imu()
        f.on_imu(imu)
        if imu:
            st["gyro"] = imu[-1][1]
        q_, qd_ = w.encoders()
        f.on_legs(w.t, q_, qd_, w.foot_contacts(), st["gyro"])
    stand = 0.0
    for _ in range(int(K.SETTLE_S / 0.02)):
        q, qd = w.encoders()
        stand = min(1.0, stand + 0.05)
        w.step(W.command("walk", 0.0, 0.0), est=f.est_for_policy(q, qd, st["gyro"]), stand=stand)
        sense()
    w.phase = K.run_up_phase(w.pol) if phase0 is None else float(phase0) % 1.0
    z0 = float(w.d.qpos[2])
    c_a = K.cmd_of("trot", spec["v_a"], K.D.TROT["f"], K.D.TROT["duty"], K.D.TROT["swing"])
    c_b = SM.burst_cmd(spec)
    bdx, _, bdh = bel if bel is not None else (start_dx, start_dy, start_dh)
    ch, sh = math.cos(bdh), math.sin(bdh)
    t0, zmin = w.t, 0.0
    run = {"t_sw": None}
    T, C, FX, A, ins, tz = [], [], [], [], [], []

    def rec(w_):
        d = w_.d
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
            px, _ = _room_xy(w_, float(con.pos[0]), float(con.pos[1]))
            if g in fidx:
                on[fidx[g]] = True
                fxs[fidx[g]] = float(px)
            if X0 < px < far and con.pos[2] < rim - 0.003:
                ins.append((w_.t - t0, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}",
                            rim - float(con.pos[2])))
        T.append(w_.t - t0)
        C.append(on)
        FX.append(fxs)
        A.append(any_t)
    w.on_substep = rec
    Q, x0y0h0 = [], (0.0, 0.0, 0.0)
    if keep_q:                                     # rt_world's frame -> imagine_rec.model's frame (same trench)
        import imagine_rec as R
        mm, x0y0h0 = R.model(seed, float(width) + float(width_err))[:2]
        assert mm.nq == w.NQ_R, (mm.nq, w.NQ_R)
        mx0, my0, mh0 = x0y0h0
        q0 = w.q0
        h0w = math.atan2(2 * (q0[3] * q0[6] + q0[4] * q0[5]), 1 - 2 * (q0[5] ** 2 + q0[6] ** 2))
        a_st = math.radians(W.TASKS[w.task]["start"][2])
        dl = mh0 + a_st - h0w
        qa = (math.cos(dl / 2), 0.0, 0.0, math.sin(dl / 2))

        def q_model():
            qp = np.array(w.d.qpos[:w.NQ_R], float)
            rx, ry = _room_xy(w, qp[0], qp[1])
            qp[0] = mx0 + rx * math.cos(mh0) - ry * math.sin(mh0)
            qp[1] = my0 + rx * math.sin(mh0) + ry * math.cos(mh0)
            w1, x1, y1, z1 = qa
            w2, x2, y2, z2 = (float(v) for v in qp[3:7])
            qp[3:7] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                       w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
            return qp
    verdict = None
    while w.t - t0 < K.T_MAX:
        if keep_q:
            Q.append(np.concatenate([[w.t - t0], q_model()]))
        px, py, _ = f.pose()
        fx = bdx + px * ch - py * sh - X0                           # believed: the trunk centre past the near edge
        tt = w.t - t0
        xt_, _, _ = (float(v) for v in w.true_pose())
        wq, qx, qy, qz = (float(v) for v in w.d.qpos[3:7])
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (wq * qy - qz * qx)))))
        tz.append((tt, xt_, float(w.d.qpos[2]), -pitch))
        if run["t_sw"] is None and fx + hx >= -spec["d_trig"]:
            run["t_sw"] = tt
        t_sw = run["t_sw"]
        burst = t_sw is not None and tt - t_sw < spec["T_b"]
        q, qd = w.encoders()
        c = c_b if burst else c_a
        if t_sw is not None and not burst:                  # the run-on holds the way across, as on the robot
            hf = f.pose()[2]
            c = K.steer(c_a, math.atan2(math.sin(-bdh - hf), math.cos(-bdh - hf)))
        res = SM.resid_at(spec, tt - t_sw) if burst else None
        w.step(c, est=f.est_for_policy(q, qd, st["gyro"]), stand=0.0, resid=res)
        sense()
        if w.d.warning[K.mujoco_warn()].number > 0:
            verdict = {"ok": False, "fell": True, "why": "diverged"}
            break
        if w.fell:
            verdict = {"ok": False, "fell": True, "why": "fell", "x": round(float(w.true_pose()[0] - X0), 2)}
            break
        zmin = min(zmin, float(w.d.qpos[2]) - z0)
        xt, _, ht = (float(v) for v in w.true_pose())
        if xt > far + 0.6 and t_sw is not None and tt - t_sw >= spec["T_b"] + K.STEADY and \
                abs(math.atan2(math.sin(ht), math.cos(ht))) <= K.H_LAND:
            verdict = {"ok": zmin > dip, "fell": False, "why": "crossed" if zmin > dip else "dipped",
                       "t": round(tt, 2)}
            break
    if verdict is None:
        verdict = {"ok": False, "fell": False, "why": "short", "x": round(float(w.true_pose()[0] - X0), 2)}
    w.on_substep = None
    rec_rim = rim
    return {"rim": rec_rim, "verdict": verdict, "t_sw": run["t_sw"], "far": float(far), "z_st": z0,
            "T": np.asarray(T), "C": np.asarray(C, bool).reshape(-1, 4), "FX": np.asarray(FX, float).reshape(-1, 4),
            "A": np.asarray(A, bool), "ins": ins, "tz": tz, "Q": np.asarray(Q) if keep_q else np.zeros((0, 1)),
            "x0y0h0": x0y0h0}


def learner_try(seed, spec, width, start_dx=0.0, start_dy=0.0, start_dh=0.0, keep_q=False):
    """One try of a search in the runtime's imagination (tools/estlearn.py), as rt_skills.check imagines a jump: the
    robot BELIEVES it stands at (start_dx, start_dy, start_dh); it truly stands up to 3 cm off along and across and
    1.5 deg turned from that, on a trench up to 1 cm wider or narrower than the skill was made for, and its sensors
    draw their own noise. All of these are drawn from the try itself (body, start, width), so the same candidate
    from the same start gets the same draw (the search's common random numbers). keep_q is accepted for
    imagine_rec's signature and ignored."""
    import hashlib
    key = f"{int(seed)}:{start_dx:.7f}:{start_dy:.7f}:{start_dh:.7f}:{float(width):.5f}"
    g = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    e = (float(g.uniform(-0.03, 0.03)), float(g.uniform(-0.03, 0.03)), math.radians(float(g.uniform(-1.5, 1.5))))
    werr = float(g.uniform(-0.01, 0.01))
    noise = int(g.integers(0, 100000))
    return imagine_est_rec(seed, spec, width, start_dx + e[0], start_dy + e[1], start_dh + e[2], noise=noise,
                           bel=(start_dx, start_dy, start_dh), width_err=werr)


def learner_init(src):
    """A pool worker's initializer for tools/estlearn.py: every imagined try in this worker (wordlearn._work calls
    imagine_rec.imagine_rec) runs learner_try, then the check's score is loaded as jointlearn's worker does."""
    import imagine_rec as R
    import wordlearn as WL
    R.imagine_rec = learner_try
    if src is not None:
        WL._init(src)
