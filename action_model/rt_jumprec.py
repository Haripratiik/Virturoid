"""A physics-rate record of every live crossing, for the registered hop judge (tools/imagine_rec.judge).

rt_server attaches a JumpRec through rt_world's on_substep hook (substep patch) while a skill runs, and saves it
when the run ends: jump_<k>.npz, plus one line in jumps.jsonl. It only reads the simulator (contacts, the trunk's
pose), so what the robot does is unchanged. It records the way tools/imagine_est_rec.py records an imagined try,
in the frame of the TRUE trench being crossed with its near edge at rt_skills.X0, so imagine_rec.judge reads a
real jump and an imagined one the same way:
  T, C, FX, A  every physics step: time since the skill's start; which feet touch anything that is not the robot
               (contact distance <= 2 mm); where each touching foot touches (x across the trench); whether any part
               of the robot touches anything;
  ins          touches inside the trench below its rim (time, geom, depth below the rim);
  tz           every control step, before it: (time, trunk x across the trench, trunk z, pitch nose-up in deg);
  Q            every control step: (time, qpos) in the world frame, for slow-motion renders.
The record ends as an imagined try does: when the trunk is truly 0.6 m past the far edge, the burst is T_b + STEADY
s old and the heading is within H_LAND of the way across (crossed; dipped when the trunk fell more than 0.1 m below
its start height on the way), or when the robot falls. A run that ends before either is "short".
Trenches: rt_scene's true geometry (the yard's two, the terrace's one), across the room's x. A skill run with no
true trench ahead (a step) is not recorded."""
import json
import math
import os

import mujoco
import numpy as np

import rt_scene as S
import rt_skills as K

DIP = -0.1           # imagine_est's rule for a trench (no rise): the trunk 0.1 m below its start height is a dip


def true_trenches(room):
    """(x from, x to, rim height) of each true trench of a room, across the room's x."""
    if room == "yard":
        return [(float(a), float(b), 0.0) for a, b in S.TRENCHES]
    if room == "terrace":
        a, b = S.TERRACE["trench"]
        return [(float(a), float(b), float(S.TERRACE["rise"]))]
    return []


def room_xy(w, px, py):
    """A world point in the room frame (rt_world.World.true_pose's transform; = tools/imagine_est_rec._room_xy)."""
    import rt_world as W
    q0 = w.q0
    h0 = math.atan2(2 * (q0[3] * q0[6] + q0[4] * q0[5]), 1 - 2 * (q0[5] ** 2 + q0[6] ** 2))
    dx, dy = px - q0[0], py - q0[1]
    rx, ry = math.cos(-h0) * dx - math.sin(-h0) * dy, math.sin(-h0) * dx + math.cos(-h0) * dy
    sx, sy, syaw = W.TASKS[w.task]["start"]
    a = math.radians(syaw)
    return sx + math.cos(a) * rx - math.sin(a) * ry, sy + math.sin(a) * rx + math.cos(a) * ry


class JumpRec:
    def __init__(self, w, run, room):
        self.run = run                                   # the executor's skill_run (the same dict, read live)
        self.spec = dict(run["spec"])
        x, _, _ = (float(v) for v in w.true_pose())
        self.sgn = 1.0 if float(run["n"][0]) >= 0 else -1.0          # the way across: +x or -x of the room
        best = None
        for a, b, rim in true_trenches(room):
            near, far = (a, b) if self.sgn > 0 else (b, a)
            ahead = (near - x) * self.sgn
            if ahead > -0.3 and (best is None or ahead < best[0]):
                best = (ahead, near, far, rim)
        self.active = best is not None
        self.near, self.far_room, self.rim = (best[1], best[2], best[3]) if best else (0.0, 0.0, 0.0)
        self.width = abs(self.far_room - self.near)
        self.far = K.X0 + self.width                    # the far edge in the trench frame
        m = w.m
        self.m = m
        root = m.body_rootid[w.torso]
        self.robot = np.array([m.body_rootid[m.geom_bodyid[g]] == root for g in range(m.ngeom)])
        self.fidx = {int(g): i for i, g in enumerate(w.feet)}
        self.t0 = float(w.t)
        self.z0 = float(w.d.qpos[2])
        self.T, self.C, self.FX, self.A, self.ins, self.tz, self.Q = [], [], [], [], [], [], []
        self.zmin = 0.0
        self.tt = 0.0
        self.verdict = None                              # set when the record closes
        self.closed = not self.active

    def tr(self, px):
        """Room x -> the trench frame (the near edge at rt_skills.X0, the way across positive)."""
        return K.X0 + (px - self.near) * self.sgn

    def t_sw(self):
        t = self.run.get("t_sw")
        return None if t is None else float(t) - self.t0

    def __call__(self, w_):                              # after every physics step (rt_world.on_substep)
        if self.closed:
            return
        d = w_.d
        on, fxs, any_t = [False] * 4, [np.nan] * 4, False
        for i in range(d.ncon):
            con = d.contact[i]
            if con.dist > 0.002:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            if self.robot[g1] == self.robot[g2]:
                continue
            g = g1 if self.robot[g1] else g2
            any_t = True
            px = self.tr(room_xy(w_, float(con.pos[0]), float(con.pos[1]))[0])
            if g in self.fidx:
                on[self.fidx[g]] = True
                fxs[self.fidx[g]] = float(px)
            if K.X0 < px < self.far and con.pos[2] < self.rim - 0.003:
                self.ins.append((round(w_.t - self.t0, 4),
                                 mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}",
                                 round(self.rim - float(con.pos[2]), 4)))
        self.T.append(w_.t - self.t0)
        self.C.append(on)
        self.FX.append(fxs)
        self.A.append(any_t)

    def pre(self, w):                                    # before each control step, as imagination records tz
        if self.closed:
            return
        self.tt = float(w.t) - self.t0
        xr, _, _ = (float(v) for v in w.true_pose())
        wq, qx, qy, qz = (float(v) for v in w.d.qpos[3:7])
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (wq * qy - qz * qx)))))
        self.tz.append((self.tt, self.tr(xr), float(w.d.qpos[2]), -pitch))
        self.Q.append(np.concatenate([[self.tt], w.d.qpos]).astype(np.float32))

    def post(self, w):                                   # after each control step: imagination's verdict rule
        if self.closed:
            return
        if w.fell:
            self.close({"ok": False, "fell": True, "why": "fell",
                        "x": round(self.tr(float(w.true_pose()[0])) - K.X0, 2)})
            return
        self.zmin = min(self.zmin, float(w.d.qpos[2]) - self.z0)
        xr, _, hr = (float(v) for v in w.true_pose())
        xt = self.tr(xr)
        h_rel = hr - (0.0 if self.sgn > 0 else math.pi)
        t_sw = self.t_sw()
        if xt > self.far + 0.6 and t_sw is not None and self.tt - t_sw >= float(self.spec["T_b"]) + K.STEADY and \
                abs(math.atan2(math.sin(h_rel), math.cos(h_rel))) <= K.H_LAND:
            ok = self.zmin > DIP
            self.close({"ok": ok, "fell": False, "why": "crossed" if ok else "dipped", "t": round(self.tt, 2)})

    def close(self, verdict):
        self.verdict = verdict
        self.closed = True

    def record(self):
        """imagine_rec's record (what imagine_rec.judge reads), from this live crossing."""
        v = self.verdict or {"ok": False, "fell": False, "why": "short",
                             "x": round((self.tz[-1][1] - K.X0) if self.tz else 0.0, 2)}
        return {"rim": self.rim, "verdict": v, "t_sw": self.t_sw(), "far": float(self.far), "z_st": self.z0,
                "T": np.asarray(self.T), "C": np.asarray(self.C, bool).reshape(-1, 4),
                "FX": np.asarray(self.FX, float).reshape(-1, 4), "A": np.asarray(self.A, bool), "ins": self.ins,
                "tz": self.tz}

    def save(self, ep, k, extra=None):
        """jump_<k>.npz and a line in jumps.jsonl; returns the line (None if nothing was recorded)."""
        if not self.active:
            return None
        rec = self.record()
        np.savez_compressed(os.path.join(ep, f"jump_{k}.npz"), T=rec["T"], C=rec["C"], FX=rec["FX"], A=rec["A"],
                            tz=np.asarray(self.tz, float).reshape(-1, 4),
                            Q=np.asarray(self.Q, np.float32) if self.Q else np.zeros((0, 1), np.float32))
        line = {"k": k, "skill": self.spec.get("name"), "t0": round(self.t0, 3), "t_sw": rec["t_sw"],
                "trench_room": [self.near, self.far_room], "width": round(self.width, 4), "rim": self.rim,
                "far": rec["far"], "z_st": self.z0, "verdict": rec["verdict"], "ins": rec["ins"],
                "trench_id": self.run.get("id"), "believed_w": round(float(self.run.get("w", 0.0)), 4),
                "spec": self.spec, **(extra or {})}
        with open(os.path.join(ep, "jumps.jsonl"), "a") as fh:
            fh.write(json.dumps(line, default=float) + "\n")
        return line


def load(ep, line):
    """A saved live crossing as imagine_rec's record (for imagine_rec.judge)."""
    z = np.load(os.path.join(ep, f"jump_{line['k']}.npz"))
    return {"rim": line["rim"], "verdict": line["verdict"], "t_sw": line["t_sw"], "far": line["far"],
            "z_st": line["z_st"], "T": z["T"], "C": z["C"], "FX": z["FX"], "A": z["A"],
            "ins": [tuple(x) for x in line["ins"]], "tz": [tuple(r) for r in z["tz"]], "Q": z["Q"]}
