"""Can the action layer hop? Its command space searched, in imagination, for a two-hind-leg push and a flight.

A dog's hop: both hind legs push at once, then it is in the air. The hop check on one
imagined try: it crosses (rt_skills.imagine's rule: 0.6 m past the far edge, upright, steady again, no leg left in the
trench), both hind feet leave the near floor within SYNC_S of each other, all four feet then stay off the ground for
at least FLIGHT_S, and nothing of the robot touches the trench's walls or bottom deeper than 1 cm.

Arms (each a cross-entropy search starting from the bank's bound, its tries on run-up errors drawn as the learner's):
  crossing  the learner as it is: bound's seven numbers (rt_skills.SPACE), scored by crossings alone
  hopbound  the same seven numbers, scored by the hop check (plus a shaping term toward it)
  hopfree   also the footfall offsets of three legs against the front left one (which legs move together)
The best candidate of each search and the final search mean are then tried N_VAL times on fresh run-up errors, beside
the bank's bound and run unchanged.

usage: python tools/hoptest.py ARM OUT.jsonl --bodies 6125,6154,6157,6158 --widths 0.15,0.40 [--pool N]"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import commands as D  # noqa: E402
import rt_skills as K  # noqa: E402

SYNC_S, FLIGHT_S, DEEP = 0.03, 0.10, 0.01
PERT = (0.08, 0.05, math.radians(4.0))          # run-up errors: along, across (m), heading (rad), as the learner's
N_VAL = 16
_M = {}


def model(seed, width):
    key = (seed, round(width, 4))
    if key not in _M:
        _M[key] = K._model(seed, {"kind": "trench", "width": width, "depth": 0.4})
    return _M[key]


def imagine_hop(seed, spec, width, start_dx=0.0, start_dy=0.0, start_dh=0.0):
    """rt_skills.imagine, line for line, with the burst's footfall offsets taken from spec['offs'] and every contact
    logged at the physics rate; returns imagine's verdict plus the hop check's numbers."""
    import mujoco
    import eval_policy as E
    from legs_core import DECIM, DT_CTRL, G, leg_phases, observe, pd_torque
    feature = {"kind": "trench", "width": width, "depth": 0.4}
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
    from legs_core import body_consts
    feet = [int(g) for g in body_consts(m, p)["feet"]]      # this model's ids: the trench slabs shift every robot geom
    fidx = {g: i for i, g in enumerate(feet)}
    c_a = K.cmd_of("trot", spec["v_a"], D.TROT["f"], D.TROT["duty"], D.TROT["swing"])
    offs = spec.get("offs") or K.GAITS[spec["gait_b"]]
    c_b = np.asarray([spec["v_b"], spec["f_b"], spec["duty_b"], spec["swing_b"], *offs, 1.0, 1.0, 1.0, 1.0, 0.0],
                     np.float64)
    phase, a_prev, t_sw = 0.0, np.zeros(12), None
    zmin = 1e9
    dt = float(m.opt.timestep)
    T, C, FX, A = [], [], [], []
    deep = 0.0
    tz = []
    verdict = None
    for k in range(int(K.T_MAX / DT_CTRL)):
        fx = (d.qpos[0] - x0) * ch + (d.qpos[1] - y0) * sh
        tt = k * DT_CTRL
        tz.append((float(fx), float(d.qpos[2])))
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
        a_prev = a
        phase = (phase + float(cmd_t[1]) * DT_CTRL) % 1.0
        for j in range(DECIM):
            d.ctrl[:] = pd_torque(np, a, d.qpos[7:NQ], d.qvel[6:NV], c["kp"], c["kd"], c["tau"])
            mujoco.mj_step(m, d)
            on = [False] * 4
            fxs = [np.nan] * 4
            any_t = False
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
                if K.X0 < px < far and con.pos[2] < 0.0:
                    deep = max(deep, -float(con.pos[2]))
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
    verdict.update(hop_numbers(np.asarray(T), np.asarray(C, bool), np.asarray(FX, float), np.asarray(A, bool), far,
                               tz, deep))
    verdict["hop"] = bool(verdict["ok"] and verdict["sync"] is not None and verdict["sync"] <= SYNC_S
                          and verdict["flight"] >= FLIGHT_S and verdict["deep_cm"] < DEEP * 100)
    return verdict


def hop_numbers(T, C, FX, A, far, tz, deep):
    """Hind take-off: each hind foot's last contact on the near floor before its first contact past the far edge.
    sync = the gap between the two; flight = from the later take-off to the next touch of anything."""
    out = {"sync": None, "flight": 0.0, "deep_cm": round(deep * 100, 1)}
    t_off = []
    for leg in (2, 3):
        on = C[:, leg]
        near_on = on & (FX[:, leg] < K.X0 + 0.005)
        far_on = on & (FX[:, leg] > far - 0.005)
        i_far = int(np.argmax(far_on)) if far_on.any() else len(T)
        idx = np.where(near_on[:i_far])[0]
        if len(idx) == 0:
            break
        t_off.append(float(T[idx[-1]]))
    zr = [z for f, z in tz if K.X0 - 0.9 <= f <= K.X0 - 0.4]
    zo = [z for f, z in tz if K.X0 - 0.3 <= f <= far + 0.3]
    out["rise_cm"] = round((max(zo) - float(np.median(zr))) * 100, 1) if zr and zo else None
    if len(t_off) < 2:
        return out
    out["sync"] = round(abs(t_off[0] - t_off[1]), 3)
    t_late = max(t_off)
    nxt = np.where((T > t_late) & A)[0]
    out["flight"] = round(float(T[nxt[0]] - t_late) if len(nxt) else float(T[-1] - t_late), 3)
    return out


def _work(a):
    seed, spec, width, dx, dy, dh = a
    try:
        return imagine_hop(seed, spec, width, dx, dy, dh)
    except Exception as ex:  # noqa: BLE001
        return {"ok": False, "fell": False, "why": f"error {ex!r}"[:80], "sync": None, "flight": 0.0, "deep_cm": 0.0,
                "hop": False}


def score(arm, rs):
    cr = np.mean([r["ok"] for r in rs])
    if arm == "crossing":
        return float(cr - 0.01 * np.mean([r["fell"] for r in rs]))
    hop = np.mean([r["hop"] for r in rs])
    sh = []
    for r in rs:
        if not r["ok"] or r["sync"] is None:
            sh.append(0.0)
            continue
        q = 0.5 * (np.clip(1 - r["sync"] / 0.15, 0, 1) + np.clip(r["flight"] / 0.15, 0, 1))
        sh.append(q * (0.5 if r["deep_cm"] >= DEEP * 100 else 1.0))
    return float(hop + 0.3 * np.mean(sh) + 0.1 * cr)


def spec_of(x, o, keys):
    s = K.base_spec("bound")
    s.update({k: float(v) for k, v in zip(keys, x)})
    if o is not None:
        s["offs"] = [0.0] + [float(v) % 1.0 for v in o]
    s["name"] = "cand"
    return s


def summarize(rs):
    sy = [r["sync"] for r in rs if r["sync"] is not None]
    return {"n": len(rs), "hop": int(sum(r["hop"] for r in rs)), "crossed": int(sum(r["ok"] for r in rs)),
            "fell": int(sum(r["fell"] for r in rs)), "sync_med": round(float(np.median(sy)), 3) if sy else None,
            "flight_med": round(float(np.median([r["flight"] for r in rs])), 3),
            "flight_max": round(float(max(r["flight"] for r in rs)), 3),
            "deep": int(sum(r["deep_cm"] >= DEEP * 100 for r in rs)),
            "rise_med": round(float(np.median([r["rise_cm"] for r in rs if r.get("rise_cm") is not None] or [0])), 1)}


def search(arm, seed, width, pool, pop, iters, n_pert, rng, say):
    keys = [k for k, _, _ in K.SPACE]
    lo = np.asarray([lv for _, lv, _ in K.SPACE])
    hi = np.asarray([hv for _, _, hv in K.SPACE])
    base = K.base_spec("bound")
    mu = np.asarray([base[k] for k in keys], float)
    sd = 0.25 * (hi - lo)
    free = arm == "hopfree"
    mu_o = np.asarray(K.GAITS["bound"][1:], float)
    sd_o = np.full(3, 0.3)
    best = (-1e9, None, None)
    hist = []
    n_el = max(4, pop // 5)
    for it in range(iters):
        X = np.clip(mu + sd * rng.standard_normal((pop, len(keys))), lo, hi)
        O = (mu_o + sd_o * rng.standard_normal((pop, 3))) % 1.0 if free else [None] * pop
        starts = [tuple(rng.uniform(-v, v) for v in PERT) for _ in range(n_pert)]
        specs = [spec_of(X[i], O[i], keys) for i in range(pop)]
        res = pool.map(_work, [(seed, s, width, *st) for s in specs for st in starts])
        sc = np.asarray([score(arm, res[i * n_pert:(i + 1) * n_pert]) for i in range(pop)])
        order = np.argsort(-sc)
        el = order[:n_el]
        if sc[order[0]] >= best[0]:
            best = (float(sc[order[0]]), specs[order[0]], res[order[0] * n_pert:(order[0] + 1) * n_pert])
        mu = 0.7 * X[el].mean(0) + 0.3 * mu
        sd = np.maximum(0.7 * X[el].std(0) + 0.3 * sd, 0.02 * (hi - lo))
        if free:
            ang = 2 * math.pi * np.asarray([O[i] for i in el])
            mu_o = (np.arctan2(np.sin(ang).mean(0), np.cos(ang).mean(0)) / (2 * math.pi)) % 1.0
            R_ = np.hypot(np.sin(ang).mean(0), np.cos(ang).mean(0))
            sd_o = np.clip(np.sqrt(-2 * np.log(np.clip(R_, 1e-6, 1.0))) / (2 * math.pi), 0.03, 0.35)
        top = res[order[0] * n_pert:(order[0] + 1) * n_pert]
        hist.append({"it": it, "best": round(float(sc[order[0]]), 3), "mean": round(float(sc.mean()), 3),
                     "best_hop": int(sum(r["hop"] for r in top)), "best_crossed": int(sum(r["ok"] for r in top)),
                     "pop_hop": round(float(np.mean([r["hop"] for r in res])), 3)})
        say(f"{arm} {seed} w{width:.2f} it {it}: best {sc[order[0]]:.3f} mean {sc.mean():.3f} best hops "
            f"{hist[-1]['best_hop']}/{n_pert} crossed {hist[-1]['best_crossed']}/{n_pert} pop hop rate "
            f"{hist[-1]['pop_hop']:.3f}" + (f" offs {np.round(mu_o, 2).tolist()}" if free else ""))
    mean_spec = spec_of(mu, mu_o if free else None, keys)
    return best, mean_spec, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["crossing", "hopbound", "hopfree"])
    ap.add_argument("out")
    ap.add_argument("--bodies", default="6125,6154,6157,6158")
    ap.add_argument("--widths", default="0.15,0.40")
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--n-pert", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()

    def say(*x):
        print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
    pool = mp.Pool(a.pool)
    for seed in [int(v) for v in a.bodies.split(",")]:
        for width in [float(v) for v in a.widths.split(",")]:
            rng = np.random.default_rng(seed * 1000 + int(width * 100) + {"crossing": 1, "hopbound": 2, "hopfree": 3}[a.arm])
            best, mean_spec, hist = search(a.arm, seed, width, pool, a.pop, a.iters, a.n_pert, rng, say)
            vr = np.random.default_rng(seed * 7 + int(width * 100))          # the same validation starts in every arm
            vst = [tuple(vr.uniform(-v, v) for v in PERT) for _ in range(N_VAL)]
            row = {"arm": a.arm, "body": seed, "width": width, "hist": hist, "best_spec": best[1], "mean_spec": mean_spec}
            for nm, sp in (("best", best[1]), ("mean", mean_spec), ("bank_bound", K.base_spec("bound")),
                           ("bank_run", K.base_spec("run"))):
                rs = pool.map(_work, [(seed, sp, width, *st) for st in vst])
                row[nm] = summarize(rs)
                row[nm + "_tries"] = [{k: r.get(k) for k in ("ok", "fell", "why", "sync", "flight", "deep_cm", "hop",
                                                              "rise_cm")} for r in rs]
                say(f"VAL {a.arm} {seed} w{width:.2f} {nm}: hops {row[nm]['hop']}/{N_VAL}, crossed {row[nm]['crossed']}"
                    f", fell {row[nm]['fell']}, hind sync median {row[nm]['sync_med']} s, flight median "
                    f"{row[nm]['flight_med']} s (max {row[nm]['flight_max']}), deep touches {row[nm]['deep']}, trunk "
                    f"rise median {row[nm]['rise_med']} cm")
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
    pool.close()
    say("DONE")


if __name__ == "__main__":
    main()
