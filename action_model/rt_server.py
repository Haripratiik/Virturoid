"""The live runtime. The world runs on the wall clock (real time): the robot keeps living while the LLM
thinks. Local loop: action network 50 Hz (reading the fused estimate, not the simulator's trunk state), fusion at
the IMU and encoder rate with the lidar at 10 Hz, the sub-goal executor and its checks at 10 Hz, the camera at 5 Hz
into a detector in its own process. The LLM is woken only when all sub-goals are done, an issue is raised, or a
search finds its object; it reads a page of words and numbers (no picture unless it asks with 'look').

  python rt_server.py EPDIR TASK BODY [--det owlv2|seg] [--speed 1.0] [--max-s 600]
The agent talks to it through rt_cli.py (start, go, page, look, done)."""
import argparse
import json
import math
import os
import sys
import threading
import time
from multiprocessing.connection import Listener

for _k, _v in (("VRT_TRAVEL_FRAME", "1"), ("VRT_JOINT_WORDS", "1"), ("VRT_HEAD_FIRST", "1"), ("EMB_TAG", "_v2"),
               ("ACT_Q", "1"), ("ACT_Q_GRID", "1")):
    os.environ.setdefault(_k, _v)

import numpy as np

# the detector's weights come from the local Hugging Face cache (README.md says how to fetch them once); they are
# never downloaded while the robot runs
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import rt_control as C
import rt_fusion as F
import rt_memory as M
import rt_perception as PER
import rt_world as W
import rt_skills as K
import rt_terrain as T
import rt_jumprec as JR                             # jumprec: a physics-rate record of each crossing

WAKE = ("all_done", "issue", "found", "done", "over")
SKILL_WORKERS = int(os.environ.get("RT_SKILL_WORKERS", "7"))   # imagination workers (poolenv)
CHECK_N = K.CHECK_N                                  # imagined tries before a real jump (K.check_decision: when)
OWN_TEST = os.environ.get("RT_OWNTEST", "0") == "1"   # owntest: a banked skill's own word-written test in its check
LEARN_LOOK_S = 10.0                                  # while standing for a 'learn': one camera look every 10 s
VOCAB = ["door", "box", "shelf", "chair", "table", "person"]
PROMPT = {"door": "a door", "box": "a box", "shelf": "a shelf", "chair": "a chair", "table": "a table",
          "person": "a person"}
# thresholds at the best F1 on labelled renders of these rooms (det_images_rt.py); words without a measurement get 0.25
MIN_SCORE = {"owlv2@640": {"door": 0.15, "box": 0.19, "shelf": 0.23, "chair": 0.25, "table": 0.25, "person": 0.25},
             "owlv2@768": {"door": 0.14, "box": 0.19, "shelf": 0.21, "chair": 0.25, "table": 0.25, "person": 0.25},
             "owlv2": {"door": 0.15, "box": 0.18, "shelf": 0.18, "chair": 0.25, "table": 0.25, "person": 0.25}}


def body_dims(seed):
    import ego
    L, Wd, _ = ego.body_size(seed)
    return L, Wd


class Runtime:
    def __init__(self, a):
        self.a = a
        self.ep = a.ep
        os.makedirs(self.ep, exist_ok=True)
        self.w = W.World(a.body, a.task, est_obs=True, noise_seed=a.noise_seed)
        self.f = F.Fusion(a.body, self.w.lidar_pose_in_trunk(), self.w.camera_pose_in_trunk(), self.w.z_st)
        self.mem = M.Memory(self.f.grid)
        self.mem.vocab = list(VOCAB)                       # the kinds a search may name
        L, Wd = body_dims(a.body)
        self.ex = C.Executor(self.mem, self.f, L, Wd, self.w.s_scale)
        self.banked = []                               # livebank: skills banked before this episode (RT_BANK: a
        bank = os.environ.get("RT_BANK")               # JSON list of specs, each with its name and body), called
        if bank:                                       # by name as if made here; only this body's are loaded
            for sp in json.load(open(bank)):
                nm_ = str(sp.get("name", "")).lower()   # banklower: sub-goals are read in lower case
                if int(sp.get("body", a.body)) == int(a.body) and nm_ and nm_ not in K.BASE:
                    self.ex.skills[nm_] = dict(sp, name=nm_)
                    self.banked.append(nm_)
        self.jrec, self.jrec_k = None, 0               # jumprec: the crossing being recorded, and how many so far
        self.jrec_on = os.environ.get("RT_JUMPREC", "1") != "0"
        self.ter = T.Terrain()
        self.pool, self.pool_thread, self.jobs = None, None, {}
        try:
            import eval_policy as E
            self.ex.hx = float(E.body(a.body)[1]["hx"])      # trunk centre to nose, as the imagination measures it
        except Exception:  # noqa: BLE001
            pass
        if a.det == "seg":
            self.ex.look_rate = min(C.YAW_MAX, math.radians(50) / a.seg_latency)
            self.ex.look_hold = 2.2 * a.seg_latency + 0.3
        self.dims = (L, Wd)
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.pending = []                                   # events that wake the LLM, not yet read
        self.progress = []                                  # sub-goals finished and finds, for the next page
        self.shown_t = -1.0                                 # clock time of the last page the LLM was given
        self.log = open(os.path.join(self.ep, "events.jsonl"), "a")
        if self.banked:                                # livebank: what this episode starts with, in its log
            self.note("bank", {"skills": self.banked, "from": os.environ.get("RT_BANK")})
        self.truth = open(os.path.join(self.ep, "truth.jsonl"), "a")
        self.frames = []
        self.fid = 0
        self.frame_store = {}
        self.last_frame_t = -1e9                       # the robot clock of the last camera frame taken
        self.seg_pending = None
        self.look_want, self.look_evt = None, threading.Event()
        self.started = threading.Event()
        self.prescan_done = threading.Event()
        self.stand_now = 0.0
        self.page_h = None                             # the heading on the last page served
        self.over = False
        self.t_wall0 = None
        self.calls = []                                     # LLM decisions: (wall t woken, wall t answered)
        self.woken_wall = None
        self.lag = []
        self.cmd = (0.0, 0.0)
        self.det = None
        self.geom_label = {}
        if a.det == "seg":
            import mujoco
            import det_images_rt as DR
            for g in range(self.w.m.ngeom):
                o = DR.owner(mujoco.mj_id2name(self.w.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
                if o:
                    self.geom_label[g] = (o, DR.OBJ[o])
            self.stand_in = PER.SegStandIn(self.geom_label, np.random.default_rng(a.body))
        else:
            self.det = PER.Detector(a.det, [(w_, PROMPT[w_]) for w_ in VOCAB], threads=a.det_threads,
                                    min_score=MIN_SCORE.get(a.det, {}))
            self.det.wait_ready()
        self.note("start", {"task": a.task, "body": a.body, "det": a.det, "speed": a.speed, "words": W.TASKS[a.task]["words"]})

    def note(self, kind, data):
        self.log.write(json.dumps({"wall": round(time.time(), 3), "t": round(self.w.t, 3), "kind": kind, **data}) + "\n")
        self.log.flush()

    # ------------------------------------------------------------ the loop
    def run(self):
        w, f = self.w, self.f
        gyro_mean = np.zeros(3)
        k = 0
        # the robot is on and sensing before the task arrives: lidar sweeps and two camera frames at the start pose
        # (a track is confirmed on its second sighting)
        with self.lock:
            for _ in range(3):
                f.on_lidar(w.t, *w.lidar())
        for _ in range(2 if self.det is not None else 1):
            with self.lock:
                self._camera()
            t_end = time.time() + 20.0
            while self.det is not None and time.time() < t_end:
                with self.lock:
                    self._detections()
                    if not self.det.busy:
                        break
                time.sleep(0.05)
        self.prescan_done.set()
        # the clock starts when the task is given (the agent's first 'start'), not when the program is ready
        self.started.wait()
        self.t_wall0 = time.time()
        while not self.over:
            with self.lock:
                q, qd = w.encoders()
                v, yaw = self.cmd
                # stand mode blends in over 0.4 s and out over 0.3 s (feet planted while the robot stays put)
                rate = 0.02 / (0.4 if self.ex.stand_goal > self.stand_now else 0.3)
                self.stand_now += float(np.clip(self.ex.stand_goal - self.stand_now, -rate, rate))
                if self.ex.skill_run is not None:
                    if "clock" not in self.ex.skill_run:   # a skill starts on the clock its imagined tries did
                        self.ex.skill_run["clock"] = (round(float(w.phase), 3), round(self.stand_now, 2))
                        w.phase = K.run_up_phase(w.pol)
                        self.note("skill_clock", {"was": self.ex.skill_run["clock"][0], "set": round(w.phase, 3),
                                                  "stand": self.ex.skill_run["clock"][1]})
                    self.stand_now = 0.0
                    if self.jrec is not None and self.jrec.run is not self.ex.skill_run:
                        self._jrec_save()                  # another skill run began: close the last one's record
                    if self.jrec is None and self.jrec_on:  # jumprec: record this crossing at physics rate
                        self.jrec = JR.JumpRec(w, self.ex.skill_run, W.TASKS[w.task]["room"] if w.task in W.TASKS
                                               else "")
                        w.on_substep = self.jrec
                    if self.jrec is not None:
                        self.jrec.pre(w)
                    w.step(self.ex.skill_cmd(w.t, f.pose(), f.odo()), est=f.est_for_policy(q, qd, gyro_mean), stand=0.0,
                           resid=self.ex.skill_resid(w.t))
                    if self.jrec is not None:
                        self.jrec.post(w)
                else:
                    if self.jrec is not None:              # the skill run ended: save its record
                        self._jrec_save()
                    w.step(W.command("walk", v, yaw), est=f.est_for_policy(q, qd, gyro_mean), stand=self.stand_now)
                imu = w.imu()
                f.on_imu(imu)
                gyro_mean = imu[-1][1] if imu else gyro_mean      # the newest sample (the mean lagged ~10 ms)
                q, qd = w.encoders()
                f.on_legs(w.t, q, qd, w.foot_contacts(), gyro_mean)
                if k % 5 == 0:
                    f.on_lidar(w.t, *w.lidar())
                    self.mem.watch_doors(w.t, getattr(f, "last_obst", (None, None))[1], f.pose())
                    self.slip_s = getattr(self, "slip_s", 0.0) + 0.1 if f.flags.get("slip") else 0.0
                    flags = dict(f.flags, slip_s=self.slip_s)
                    self.mem.predict(0.1)
                    self.cmd = self.ex.tick(w.t, flags, w.touch(), 0.1)
                    self._events()
                if k % 5 == 0:
                    self._camera()
                if k % 20 == 10 and self.ex.skill_run is None:
                    cp_, cR_ = f.camera_pose_map()
                    self.ter.update(w.t, w.depth(), cp_, cR_, w.camera_intrinsics(), robot_xy=f.pose()[:2])
                    self.mem.sync_terrain(w.t, self.ter, f.grid.occupied())
                if k % 5 == 0:
                    self._skill_jobs()
                self._detections()
                if self.look_want:
                    from PIL import Image
                    Image.fromarray(w.camera(depth=False, seg=False)["rgb"]).save(self.look_want)
                    self.look_want = None
                    self.look_evt.set()
                if k % 2 == 0:
                    self.frames.append(np.concatenate([[w.t], w.d.qpos]).astype(np.float32))
                if k % 5 == 0:
                    x, y, h = w.true_pose()
                    ex_, ey_, eh_ = f.pose()
                    self.truth.write(json.dumps({"t": round(w.t, 2), "true": [round(x, 3), round(y, 3), round(h, 3)],
                                                 "est": [round(ex_, 3), round(ey_, 3), round(eh_, 3)],
                                                 "cmd": [round(self.cmd[0], 3), round(self.cmd[1], 3)],
                                                 "status": self.ex.status, "door": w.door_deg(),
                                                 "door_est": self.mem.door_belief(),
                                                 "touch": {kk: round(vv, 2) for kk, vv in w.touch_by.items()},
                                                 "match": dict(getattr(f, "match", {}) or {}),
                                                 **self._est_err(q, qd, gyro_mean)}) + "\n")
                if w.fell and not self.over:
                    if self.jrec is not None:
                        self._jrec_save()
                    r_ = self.ex.skill_run
                    if r_ is not None:                     # a fall during a crossing counts in the skill's record
                        sp_ = self.ex.skills.get(r_["spec"]["name"])
                        if sp_ is not None:
                            sp_.setdefault("real", []).append({"t": round(w.t, 1), "ok": False, "fell": True,
                                                               "trench": r_["id"], "width": round(r_["w"], 3)})
                            self.ex.bank_dirty = True
                    self._wake_ev("over", "you have fallen over; the episode is over")
                    self.over = True
                if w.t >= self.a.max_s and not self.over:
                    self._wake_ev("over", f"the time limit ({self.a.max_s:.0f} s) is reached; the episode is over")
                    self.over = True
            k += 1
            target = self.t_wall0 + w.t / self.a.speed
            lag = time.time() - target
            if lag < 0:
                time.sleep(-lag)
            elif k % 50 == 0:
                self.lag.append(lag)
                if lag > 1.0 and w.t - getattr(self, "lag_note_t", -1e9) >= 5.0:      # (lagnote)
                    self.lag_note_t = w.t
                    self.note("lag", {"lag_s": round(lag, 2), "learning": self.ex.learn_req is not None or
                                      "learn" in getattr(self, "jobs", {}), "checking": "check" in
                                      getattr(self, "jobs", {}), "pool_ready": self.pool is not None})
        self.finish()

    def _camera(self):
        """A frame is taken only when the detector is free to look at it (one frame in flight, like a real robot
        whose detector is slower than its camera). The stand-in waits as long as the real detector would."""
        w, f = self.w, self.f
        seg = self.a.det == "seg"
        if (self.det is not None and self.det.busy) or (seg and self.seg_pending is not None):
            return
        cur = self.ex.cur
        thinking = (cur is not None and cur.get("kind") == "learn") or "check" in getattr(self, "jobs", {})
        if thinking and w.t - self.last_frame_t < LEARN_LOOK_S:
            return                                       # standing to think (a learn, a check): a look every few seconds
        self.last_frame_t = w.t
        c = w.camera(depth=True, seg=seg)
        cam_pos, cam_R = f.camera_pose_map()
        self.fid += 1
        rec = {"t": w.t, "depth": c["depth"], "rgb": c["rgb"], "pos": cam_pos, "R": cam_R}
        if seg:
            self.seg_pending = (w.t + self.a.seg_latency, rec, self.stand_in(c["seg"]))
        elif self.det.submit(self.fid, c["rgb"]):
            self.frame_store = {self.fid: rec}

    def _detections(self):
        done = []
        if self.det is not None:
            for fid, dets in self.det.poll():
                rec = self.frame_store.pop(fid, None)
                if rec is not None:
                    done.append((rec, dets))
            if self.det.latency:
                lat = max(0.3, float(np.median(self.det.latency[-5:])))
                self.ex.look_rate = min(C.YAW_MAX, math.radians(50) / lat)
                self.ex.look_hold = 2.2 * lat + 0.3
        elif self.seg_pending is not None and self.w.t >= self.seg_pending[0]:
            done.append(self.seg_pending[1:])
            self.seg_pending = None
        for rec, dets in done:
            # only floor a detector has actually looked at counts as searched
            self.mem.looked_at(rec["pos"], rec["R"], rec["depth"], self.w.camera_intrinsics(), t=rec["t"])
            self._localize(rec, dets)

    def _localize(self, rec, dets):
        intr = self.w.camera_intrinsics()
        obs = []
        for lab, score, box in dets:
            ob = PER.localize(box, rec["depth"], rec["rgb"], *intr, rec["pos"], rec["R"])
            if ob is None or ob["range"] > 7.0:
                continue
            ob.update(label=lab, score=score)
            obs.append(ob)
        self.mem.observe(self.w.t, obs, rec["pos"], rec["R"], rec["depth"], intr)
        if obs:
            self.note("dets", {"n": len(obs), "latency": round(self.w.t - rec["t"], 2),
                               "d": [[o["label"], round(o["score"], 2), o["colour"], round(float(o["xy"][0]), 2),
                                      round(float(o["xy"][1]), 2), round(o["range"], 1)] for o in obs]})

    def _events(self):
        for t, kind, text in self.ex.events:
            self.note(kind, {"text": text})
            if kind in ("goal_done", "found_go_on"):
                self.progress.append((t, kind, text))
            if kind in WAKE:
                self._wake_ev(kind, text)
            if kind == "done":
                self.over = True
        self.ex.events = []
        # a change that matters: an object the current sub-goal depends on is not there any more
        cur = self.ex.cur
        dep = set()
        if cur is not None:
            for r in [cur.get("ref")] + list(cur.get("through", [])):
                tr = self.mem.get(r) if r is not None else None
                if tr is not None:
                    dep.add(tr.id)
        for t, kind, tid in self.mem.events:
            self.note("memory_" + kind, {"id": tid})
            if kind == "gone" and tid in dep:
                self.ex._fail(t, "changed", f"#{tid} is not where you remembered it")
                self._events()
        self.mem.events = []

    def _skill_jobs(self):
        """Skill searches and checks: worker processes imagine the tries while the robot stands."""
        ex = self.ex
        if self.pool is None and self.pool_thread is None and \
                (self.mem.ground or ex.learn_req is not None or ex.check_req is not None):
            def start():
                pool = K.make_pool(SKILL_WORKERS, low=True)
                pool.map(K.warm, range(SKILL_WORKERS))
                self.pool = pool
            self.pool_thread = threading.Thread(target=start, daemon=True)
            self.pool_thread.start()
            self.note("skill_pool", {"workers": SKILL_WORKERS})
        if self.pool is None:
            return
        for kind in ("learn", "check"):
            req = getattr(ex, kind + "_req")
            if req is None or kind in self.jobs:
                continue
            setattr(ex, kind + "_req", None)
            box = {}

            def work(req=req, box=box, kind=kind):
                try:
                    rs = int(req["t"] * 10) % 100000
                    if kind == "learn":
                        best, rate, trace = K.learn(self.a.body, req["parent"], req["feature"], pool=self.pool,
                                                    rng_seed=rs, bank=req.get("bank"))
                        par = trace[-1].get("parent") or req["parent"]["name"]
                        box["res"] = {"spec": dict(best, name=req["name"], parent=par), "parent": par,
                                      "ok": trace[-1]["val_ok"], "n": trace[-1]["val_n"],
                                      "rounds": trace[-1]["rounds"], "stopped": trace[-1].get("stopped"),
                                      "seen": trace[-1].get("seen"), "race": trace[-1].get("race"),
                                      "trace": trace}
                    else:
                        own = OWN_TEST and "own_test" in req["spec"]      # owntest: also the skill's own test
                        if own:
                            r, why, sc = K.check_own(self.pool, self.a.body, req["spec"], req["feature"], req["dx"],
                                                     req["dh"], n=CHECK_N, rng_seed=rs)
                        else:
                            r, why = K.check(self.pool, self.a.body, req["spec"], req["feature"], req["dx"],
                                             req["dh"], n=CHECK_N, rng_seed=rs)
                        k = int(round(r * len(why)))
                        if K.check_decision(k, len(why), tuple(req.get("prior", (0, 0))),
                                            why.count("fell")) == "more":
                            if own:
                                r2, why2, sc2 = K.check_own(self.pool, self.a.body, req["spec"], req["feature"],
                                                            req["dx"], req["dh"], n=K.CHECK_MORE, rng_seed=rs + 7919)
                                sc = sc + sc2
                            else:
                                r2, why2 = K.check(self.pool, self.a.body, req["spec"], req["feature"], req["dx"],
                                                   req["dh"], n=K.CHECK_MORE, rng_seed=rs + 7919)
                            why = why + why2
                            r = (k + int(round(r2 * len(why2)))) / len(why)
                        box["res"] = {"rate": r, "why": why}
                        if own:
                            box["res"].update(own=round(float(np.mean(sc)), 4), own_ref=float(req["spec"]["own_value"]),
                                              own_scores=[round(x, 3) for x in sc])
                except Exception as e:  # noqa: BLE001
                    box["res"] = {"error": repr(e), "rate": 0.0, "why": ["error"]}
            th = threading.Thread(target=work, daemon=True)
            th.start()
            self.jobs[kind] = (th, box)
            self.note(kind + "_start", {k_: v_ for k_, v_ in req.items() if k_ != "parent"} if kind == "check" else
                      {"name": req["name"], "parent": req["parent"]["name"], "feature": req["feature"]})
        for kind, (th, box) in list(self.jobs.items()):
            if not th.is_alive():
                res = box.get("res", {"error": "no result", "rate": 0.0, "why": ["error"]})
                setattr(ex, kind + "_res", res)
                self.note(kind + "_done", dict(res))
                del self.jobs[kind]

    def _est_err(self, q, qd, gyro):
        """For the judge's log only: the angle between the believed and the true 'up' in the body (deg) and the
        body-frame velocity error (m/s) of what the action network reads."""
        try:
            R, _, _, _, _ = self.f.est_for_policy(q, qd, gyro)
            w_, x_, y_, z_ = (float(v) for v in self.w.d.qpos[3:7])
            Rt = np.asarray([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_)],
                             [2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_)],
                             [2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)]])
            c = float(np.clip(np.dot(np.asarray(R)[2, :], Rt[2, :]), -1.0, 1.0))
            vt = Rt.T @ np.asarray(self.w.d.qvel[0:3], float)
            ve = np.asarray(self.f.v_b, float) - vt
            return {"tilt_err": round(math.degrees(math.acos(c)), 2), "vb_err": [round(float(v), 3) for v in ve],
                    "vb_true": [round(float(v), 3) for v in vt]}
        except Exception:  # noqa: BLE001
            return {}

    def _wake_ev(self, kind, text):
        self.pending.append({"kind": kind, "text": text, "t": round(self.w.t, 2)})
        if self.woken_wall is None:
            self.woken_wall = time.time()
        self.wake.set()

    # ------------------------------------------------------------ what the LLM reads
    def page(self):
        w, f = self.w, self.f
        pose = f.pose()
        self.page_h = pose[2]
        self.last_page_t = w.t
        tw = W.TASKS[self.a.task]
        you = [f"you are a four-legged robot {self.dims[0]:.2f} m long and {self.dims[1]:.2f} m wide; "
               f"{'FALLEN' if f.flags.get('fall') else 'upright'}; now {self.ex.status}"]
        touch = [kk for kk, vv in w.touch().items() if vv > 1.0]
        if touch:
            you.append(f"touching something on your {', '.join(touch)}")
        lines = [f"TASK: {tw['words']}", f"clock: {w.t:.1f} s since the start (it keeps running while you think)"]
        ev = [f"  {e['kind']}: {e['text']} (at {e['t']:.1f} s)" for e in self.pending]
        if ev:
            lines.append("why you are asked now:")
            lines += ev
        prog = [pr for pr in self.progress if pr[0] > self.shown_t]
        if prog:
            lines.append("done since your last page:")
            for t_, kind, text in prog[-8:]:
                if kind == "found_go_on":
                    text = text.replace("found what you searched for: ", "found ").replace("; going on", "")
                elif text.startswith("done: "):
                    text = text[len("done: "):]
                lines.append(f"  {text} (at {t_:.1f} s)")
        self.shown_t = w.t
        focus = [x.strip(".,").lower() for x in tw["words"].split()]
        lines += self.mem.page(pose, (f.sig_xy, f.sig_yaw), w.t, {"you": you, "focus": focus})
        learned = [sp for sp in self.ex.skills.values() if sp.get("parent") is not None]
        if self.mem.ground or learned:
            lines.append("skills (each is a point in the action layer's command space; 'go to X across #T with NAME' "
                         "runs one over a trench or up or down a step; 'learn NAME from SKILL for #T: WORDS' makes a "
                         "new one from an existing one by imagining tries on that trench or step, while you stand):")
            lines += ["  " + K.bank_line(sp) for sp in self.ex.skills.values()]
        return "\n".join(lines)

    def _jrec_save(self):
        """jumprec: save the crossing being recorded (jump_<k>.npz, a line in jumps.jsonl) and detach it."""
        jr, self.jrec = self.jrec, None
        self.w.on_substep = None
        try:
            line = jr.save(self.ep, self.jrec_k, {"done": bool(jr.run.get("done")), "t_end": round(self.w.t, 3)})
            if line is not None:
                self.jrec_k += 1
                self.note("jump_record", {"k": line["k"], "skill": line["skill"], "verdict": line["verdict"]})
        except Exception as e:  # noqa: BLE001
            print("jump record not saved:", repr(e), flush=True)

    def finish(self):
        if self.jrec is not None:
            self._jrec_save()
        np.save(os.path.join(self.ep, "frames.npy"), np.asarray(self.frames))
        np.save(os.path.join(self.ep, "grid.npy"), self.f.grid.L)
        try:                                             # the planner's layers at each issue and at the end
            for i_, dmp in enumerate(getattr(self.ex, "dumps", [])):
                np.savez_compressed(os.path.join(self.ep, f"layers_{i_:02d}_{dmp['kind']}.npz"),
                                    **{k_: np.asarray(v_) for k_, v_ in dmp.items() if k_ != "kind"})
            ter_ = getattr(self.mem, "ter", None)
            lid_ = self.f.grid.occupied()
            np.savez_compressed(os.path.join(self.ep, "layers_end.npz"), lidar=lid_, occ=self.ex._occ(()),
                                drops=ter_.drops() if ter_ is not None else np.zeros_like(lid_))
        except Exception as e:  # noqa: BLE001
            print("layers not saved:", repr(e), flush=True)
        def _hd(tr):
            hd = self.mem.holder(tr) if not tr.virtual else None
            return hd.id if hd is not None else None
        json.dump([{"name": (f"#{tr.id} {tr.label}" if not tr.virtual else tr.name), "xy": [float(v) for v in tr.xy],
                    "virtual": tr.virtual, "label": tr.label, "colour": tr.colour,
                    "size": [round(float(v), 3) for v in tr.size], "yaw": round(float(tr.yaw), 3),
                    "z": [round(float(v), 3) for v in tr.z], "hits": tr.hits, "gone": tr.gone,
                    "holder": _hd(tr)} for tr in self.mem.tracks if tr.confirmed or tr.virtual],
                  open(os.path.join(self.ep, "objects.json"), "w"))
        json.dump(self.ex.skills, open(os.path.join(self.ep, "skills.json"), "w"), indent=1, default=float)
        json.dump([{"id": g.id, "label": g.label, "xy": [float(v) for v in g.xy], "size": [float(v) for v in g.size],
                    "yaw": float(g.yaw), "z": [float(v) for v in g.z], "n": list(getattr(g, "n", ())),
                    "ends": {str(k_): v_ for k_, v_ in getattr(g, "ends", {}).items()},
                    "views": getattr(g, "views", 0)} for g in self.mem.ground],
                  open(os.path.join(self.ep, "ground.json"), "w"))
        if self.pool is not None:
            self.pool.terminate()
        x, y, h = self.w.true_pose()
        summ = {"task": self.a.task, "body": self.a.body, "det": self.a.det, "robot_s": round(self.w.t, 2),
                "end_room": [round(x, 3), round(y, 3), round(math.degrees(h), 1)], "fell": bool(self.w.fell),
                "touch_by_s": {k: round(v, 3) for k, v in self.w.touch_by.items()},
                "door_max_deg": {k: round(math.degrees(v), 1) for k, v in self.w.door_max.items()},
                "declared_done": any(e for e in open(os.path.join(self.ep, "events.jsonl")) if '"kind": "done"' in e),
                "llm_calls": len(self.calls), "think_s": round(sum(b - a_ for a_, b in self.calls), 2),
                "lag_max_s": round(max(self.lag), 3) if self.lag else 0.0,
                "det_latency_s": round(float(np.median(self.det.latency)), 3) if self.det and self.det.latency else None}
        self.truth.flush()
        self.truth.close()
        json.dump(summ, open(os.path.join(self.ep, "summary.json"), "w"), indent=1)
        self.note("end", summ)
        if self.det:
            self.det.close()

    # ------------------------------------------------------------ the agent's requests
    def serve(self):
        lis = Listener(("127.0.0.1", 0), authkey=b"vrt-rt")
        with open(os.path.join(self.ep, "port"), "w") as fh:
            fh.write(str(lis.address[1]))
        while True:
            conn = lis.accept()
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            req = conn.recv()
            ans = self._answer(req)
            with self.lock:
                with open(os.path.join(self.ep, "pages.jsonl"), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"t": round(self.w.t, 2), "wall": round(time.time(), 3), "cmd": req.get("cmd"),
                                         "text": req.get("text"), "answer": ans.get("text")}) + "\n")
            conn.send(ans)
        except Exception as e:  # noqa: BLE001
            try:
                conn.send({"text": f"ERROR: {e!r}"})
            except Exception:  # noqa: BLE001
                pass
        finally:
            conn.close()

    def _answer(self, req):
        cmd = req.get("cmd")
        if cmd == "page":
            with self.lock:
                return {"text": self.page()}
        if cmd == "look":
            # the renderer belongs to the loop's thread: ask the loop for a picture and wait for it
            with self.lock:
                p = os.path.join(self.ep, f"look_{int(self.w.t * 10):05d}.png")
                self.look_evt.clear()
                self.look_want = p
            self.look_evt.wait(timeout=10)
            with self.lock:
                self.note("look", {"file": p})
            return {"text": f"camera picture: {os.path.abspath(p)}"}
        if cmd in ("go", "done"):
            text = req.get("text", "done") if cmd == "go" else "done"
            with self.lock:
                if self.over:
                    return {"text": "The episode is over.\n" + self.page()}
                try:
                    goals = C.parse(text, self.mem, self.f.pose(), skills=self.ex.skills)
                except ValueError as e:
                    return {"text": f"NOT ACCEPTED: {e}\n(the robot keeps doing what it was doing)"}
                now = time.time()
                if self.woken_wall is not None:
                    self.calls.append((self.woken_wall, now))
                    self.woken_wall = None
                self.pending = []
                self.wake.clear()
                self.ex.set_goals(goals, self.w.t, ref_h=self.page_h)
                self.note("goals", {"text": text, "think_s": round(self.calls[-1][1] - self.calls[-1][0], 2) if self.calls else None})
            if cmd == "done":
                time.sleep(0.3)
                return {"text": "Noted: you say the task is complete."}
            self.wake.wait(timeout=float(req.get("max_wait", 90.0)))
            with self.lock:
                if not self.pending:
                    self._wake_ev("check", "no event for a while; here is the situation")
                return {"text": self.page()}
        if cmd == "wait":
            # wait for the current sub-goals without changing them; events already shown do not wake it again
            with self.lock:
                if self.over:
                    return {"text": "The episode is over.\n" + self.page()}
                if self.woken_wall is not None:
                    self.calls.append((self.woken_wall, time.time()))
                    self.woken_wall = None
                self.pending = [e for e in self.pending if e["t"] > getattr(self, "last_page_t", -1.0)]
                idle = self.ex.cur is None and not self.ex.goals
                if self.pending:
                    self.wake.set()
                else:
                    self.wake.clear()
                self.note("wait", {"text": "wait"})
            if idle and not self.pending:
                with self.lock:
                    return {"text": "Nothing to wait for: no sub-goals are running.\n" + self.page()}
            self.wake.wait(timeout=float(req.get("max_wait", 90.0)))
            with self.lock:
                if not self.pending:
                    self._wake_ev("check", "no event for a while; here is the situation")
                return {"text": self.page()}
        if cmd == "start":
            self.prescan_done.wait(timeout=45.0)          # before the clock starts
            with self.lock:
                self.woken_wall = time.time()
                self._detections()                     # what the camera saw before the task arrived
                page = self.page()
            self.started.set()
            return {"text": page}
        return {"text": f"unknown command {cmd}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ep")
    ap.add_argument("task")
    ap.add_argument("body", type=int)
    ap.add_argument("--det", default="owlv2@640")
    ap.add_argument("--det-threads", type=int, default=6)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--max-s", type=float, default=600.0)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--seg-latency", type=float, default=3.5, help="stand-in only: seconds a detection takes")
    a = ap.parse_args()
    PER.no_throttle()
    rt = Runtime(a)
    threading.Thread(target=rt.serve, daemon=True).start()
    rt.run()
    time.sleep(1.0)


if __name__ == "__main__":
    main()
