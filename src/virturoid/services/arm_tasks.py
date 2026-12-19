"""Arm tasks judged from physics: reach, wave, clap and folding a cloth in half, so arm skills are tasks the way
walk and run are.

The product's arms had one task family (reach, grasp, pick-and-place) and its humanoid could not bring its hands
together at all (one shoulder joint and an elbow on the same axis: 0.57 m apart at rest, 0.20 m at their
closest). ``humanoid_anatomy.build_anthropometric_humanoid(shoulder_dof=True)`` adds the shoulder roll that lets
the hands meet, and ``grippers=True`` a two-joint wrist and a parallel gripper on each arm. This module says
whether a rollout reached, waved, clapped or folded.

Every verdict reads a RECORD of the rollout (:class:`HandRecorder`: both hands' positions, the gap between
them, the force between them and any other contact, every physics step; for the fold, :class:`ClothRecorder`:
the cloth's own vertices and which fingers touch it) and never the controller's settings, so a scripted
program, an exported controller and a learned policy are judged the same way. What each verdict refuses is what
an optimiser would otherwise find:
  * clap: hands placed together and held, or pressed and vibrated in place, count as one clap at most (the hands
    must open to ``CLAP_MIN_GAP_M`` between claps and close at ``CLAP_MIN_SPEED``); forearms or anything else
    meeting do not count (the contact must be hand on hand and nothing else may touch during it); hands driven
    into each other deeper than ``CLAP_MAX_OVERLAP_M`` (the soft contact absorbing an impact) do not count.
  * wave: a hand that stays below its shoulder, or sways less than ``WAVE_MIN_PP_M``, or touches anything.
  * reach: passing through the target; the hand must stay within ``REACH_TOL_M`` for ``REACH_HOLD_S``.
  * fold: a cloth still held or still sliding; the whole cloth dragged instead of one half lifted over; a half
    laid short of the far edge, beside the other or under it; the cloth pushed off the table.

THE THRESHOLDS ARE PROVISIONAL, set from first principles and the scripted teachers in this module, and are to be
re-checked against renders and against every new task's corpus, the way the walking verdict's were.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: Seconds at the start of a rollout that no verdict reads: the arms are being raised into position.
SETTLE_S = 1.0

#: A clap is hand-to-hand normal force above this ...
CLAP_MIN_FORCE_N = 1.0
#: ... after the hands were at least this far apart (geom to geom) since the last clap ...
CLAP_MIN_GAP_M = 0.10
#: ... closing at least this fast over the CLAP_SPEED_WINDOW_S before contact.
CLAP_MIN_SPEED = 0.3
CLAP_SPEED_WINDOW_S = 0.04
#: Hands may sink at most this far into each other during a clap. MuJoCo's default contact acts like a spring
#: with a 20 ms time constant, so a moderate clap (2.2 m/s closing) sinks 1.4 cm and a hard one (4.8 m/s) 3 cm;
#: past this, an optimiser could drive the hands through each other and still collect contacts.
CLAP_MAX_OVERLAP_M = 0.02
#: At least this many claps, at a rate (claps per second from the first to the last) inside CLAP_HZ.
CLAP_MIN_COUNT = 4
CLAP_HZ = (0.5, 4.0)

#: A wave: the hand above its shoulder for at least this share of the judged window ...
WAVE_UP_FRAC = 0.8
#: ... swaying side to side at least this far, peak to peak ...
WAVE_MIN_PP_M = 0.10
#: ... for at least this many full cycles, at a rate inside WAVE_HZ, touching nothing.
WAVE_MIN_CYCLES = 3
WAVE_HZ = (0.5, 3.0)

#: A reach: the hand within this distance of the target ...
REACH_TOL_M = 0.03
#: ... for at least this long without a break.
REACH_HOLD_S = 0.5

#: A fold in half: after release, the moved half lies on the half that stayed, each moved vertex within this
#: (mean, horizontal) of the vertex it was folded onto ...
FOLD_TOL_M = 0.025
#: ... the moved half's outer edge, the part that travels farthest, within this of the opposite edge ...
FOLD_EDGE_TOL_M = 0.03
#: ... on top of it (higher) for at least this share of the pairs more than FOLD_CREASE_M from the fold line (the
#: cloth there turns over, so neither half is on top) ...
FOLD_LAYERED_FRAC = 0.8
FOLD_CREASE_M = 0.02
#: ... while the half that stays moves at most this far (mean): dragging the whole cloth is not folding it.
FOLD_MAX_DRAG_M = 0.02
#: The verdict reads the cloth at the end of the record, which must hold this long with no finger on the cloth
#: and no vertex moving more than FOLD_REST_MOVE_M in its last quarter: a fold still held, or still sliding
#: off, is not a fold yet.
FOLD_RELEASED_S = 0.5
FOLD_REST_MOVE_M = 0.005

#: Finger servo gains (N/m, N s/m): the contact-grasp evaluator's stiffness and damping (``physics_evaluator``).
#: The damping is applied outside MuJoCo's integrator, so it must stay under twice the finger's moving mass (finger
#: plus armature, 50 g) over the 2 ms step, 50 N s/m: measured at 60, a finger chatters between its force limits.
#: A program limits how fast the fingers close by how fast it moves their target.
FINGER_KP, FINGER_KD = 500.0, 18.0

TASKS = ("reach", "wave", "clap", "fold")
_SIDES = ("l", "r")


def _subtree(model, root: int) -> set[int]:
    """Body ``root`` and every body below it (MuJoCo numbers a child after its parent)."""
    out = {int(root)}
    for b in range(int(root) + 1, model.nbody):
        if int(model.body_parentid[b]) in out:
            out.add(b)
    return out


class HandRecorder:
    """Records both hands every physics step: positions (centre of mass of the ``l_hand``/``r_hand`` body), the
    gap between the hands, the normal force between them, and how many other contacts involve a hand, two robot
    parts, or the robot and a prop (a free body's feet on the floor are not counted). A hand is its body and
    everything below it, so a gripper's fingers are part of its hand and a finger touching its own hand is not
    contact with anything else. Shoulders are each arm's first body.

    The gap is the solver's contact depth while the hands touch and the geometric distance while they are apart:
    ``mj_geomDistance`` misreads two box faces that sit exactly flush (measured on two closed fingers: -24.6 mm
    in 6 of 1500 steps while the solver's own contacts never went deeper than 1 mm). ``robot_nbody`` is the number
    of bodies the robot's own model has; bodies past it are props. None = every body is the robot's."""

    def __init__(self, model, data, *, robot_nbody: int | None = None):
        import mujoco
        self._mj = mujoco
        self.m = model
        bid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b): b for b in range(model.nbody)}
        missing = [f"{s}_hand" for s in _SIDES if f"{s}_hand" not in bid]
        if missing:
            raise ValueError(f"arm tasks need bodies named l_hand and r_hand; missing {missing}")
        self.hand = {s: bid[f"{s}_hand"] for s in _SIDES}
        self.shoulder = {s: bid.get(f"{s}_shoulder", bid.get(f"{s}_uparm")) for s in _SIDES}
        sub = {s: _subtree(model, self.hand[s]) for s in _SIDES}
        self.hand_geoms = {s: [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in sub[s]
                               and (model.geom_contype[g] or model.geom_conaffinity[g])] for s in _SIDES}
        self._hg = {g: s for s in _SIDES for g in self.hand_geoms[s]}
        body = np.asarray(model.geom_bodyid)
        nb = model.nbody if robot_nbody is None else int(robot_nbody)
        self._robot = (body != 0) & (body < nb)                     # feet on the floor are not "touching"
        self._prop = body >= nb
        self._ft = np.zeros(6)
        self._f6 = np.zeros(6)
        self.t: list = []
        self.pos: list = []
        self.sh: list = []
        self.gap: list = []
        self.force: list = []
        self.other: list = []

    def _is(self, mask, g: int) -> bool:
        return g >= 0 and bool(mask[g])

    def note(self, data, t: float) -> None:
        m, mj = self.m, self._mj
        self.t.append(float(t))
        self.pos.append([data.xipos[self.hand[s]].copy() for s in _SIDES])
        self.sh.append([data.xpos[self.shoulder[s]].copy() for s in _SIDES])
        f, other, depth = 0.0, 0, None
        for i in range(int(data.ncon)):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)            # -1 on the side that is a flex (cloth)
            s1, s2 = self._hg.get(g1), self._hg.get(g2)
            if s1 is not None and s2 is not None:
                if s1 != s2:
                    mj.mj_contactForce(m, data, i, self._f6)
                    f += abs(float(self._f6[0]))
                    depth = float(c.dist) if depth is None else min(depth, float(c.dist))
            elif (s1 is not None or s2 is not None
                  or (self._is(self._robot, g1) and (self._is(self._robot, g2) or g2 < 0 or self._prop[g2]))
                  or (self._is(self._robot, g2) and (g1 < 0 or self._prop[g1]))):
                other += 1
        if depth is None:
            depth = max(0.0, min((mj.mj_geomDistance(m, data, a, b, 1.0, self._ft)
                                  for a in self.hand_geoms["l"] for b in self.hand_geoms["r"]), default=1.0))
        self.gap.append(float(depth))
        self.force.append(f)
        self.other.append(other)

    def record(self) -> dict:
        return {"t": np.asarray(self.t), "hand_pos": np.asarray(self.pos), "shoulder_pos": np.asarray(self.sh),
                "hand_gap": np.asarray(self.gap), "hand_force": np.asarray(self.force),
                "other_contacts": np.asarray(self.other)}


def _window(rec: dict) -> np.ndarray:
    return rec["t"] >= SETTLE_S


def judge_clap(rec: dict) -> dict:
    """Claps counted from the record; passes on ``CLAP_MIN_COUNT`` clean claps at a rate inside ``CLAP_HZ``."""
    t, gap, f, other = rec["t"], rec["hand_gap"], rec["hand_force"], rec["other_contacts"]
    if len(t) < 2:
        return {"task": "clap", "passed": False, "claps": 0, "reason": "empty record"}
    dt = float(t[1] - t[0])
    k = max(1, round(CLAP_SPEED_WINDOW_S / dt))
    on = f > CLAP_MIN_FORCE_N
    win = _window(rec)
    claps, refused = [], {"no_open": 0, "slow": 0, "too_deep": 0, "other_contact": 0}
    opened = True                                   # the arms start apart
    i = 1
    while i < len(t):
        if gap[i] >= CLAP_MIN_GAP_M:
            opened = True
        if not (on[i] and not on[i - 1] and win[i]):
            i += 1
            continue
        end = i                                     # the contact lasts until the force lets go
        while end + 1 < len(t) and on[end + 1]:
            end += 1
        j = max(0, i - k)
        speed = (gap[j] - gap[i]) / max(dt, (i - j) * dt)
        lo, hi = max(0, i - k), min(len(t), end + k)
        if not opened:
            refused["no_open"] += 1
        elif speed < CLAP_MIN_SPEED:
            refused["slow"] += 1
        elif -float(gap[i:end + 1].min()) > CLAP_MAX_OVERLAP_M:
            refused["too_deep"] += 1
        elif other[lo:hi].any():
            refused["other_contact"] += 1
        else:
            claps.append(float(t[i]))
        opened = False
        i = end + 1
    n = len(claps)
    rate = (n - 1) / (claps[-1] - claps[0]) if n >= 2 and claps[-1] > claps[0] else 0.0
    passed = n >= CLAP_MIN_COUNT and CLAP_HZ[0] <= rate <= CLAP_HZ[1]
    if passed:
        reason = f"{n} claps at {rate:.2f} per second"
    elif n < CLAP_MIN_COUNT:
        reason = (f"{n} clean claps (needs {CLAP_MIN_COUNT}); refused contacts: {refused['no_open']} without the "
                  f"hands opening, {refused['slow']} too slow, {refused['too_deep']} with the hands sunk more "
                  f"than {CLAP_MAX_OVERLAP_M} m into each other, {refused['other_contact']} with something else "
                  f"touching")
    else:
        reason = f"{n} claps at {rate:.2f} per second, outside {CLAP_HZ}"
    return {"task": "clap", "passed": bool(passed), "claps": n, "rate_hz": round(rate, 3), "refused": refused,
            "reason": reason}


def _cycles(y: np.ndarray) -> int:
    """Full side-to-side cycles of ``y`` about its mean, with hysteresis at a quarter of the swing."""
    if y.size < 3:
        return 0
    c = y - y.mean()
    h = 0.25 * (c.max() - c.min())
    state, flips = 0, 0
    for v in c:
        s = 1 if v > h else (-1 if v < -h else 0)
        if s and s != state:
            flips += state != 0
            state = s
    return flips // 2


def judge_wave(rec: dict, side: str | None = None) -> dict:
    """A hand held above its shoulder and swung side to side; ``side`` ``"l"``/``"r"``, or None for either."""
    win = _window(rec)
    t = rec["t"][win]
    dur = float(t[-1] - t[0]) if t.size > 1 else 0.0
    touched = bool(rec["hand_force"][win].any() or rec["other_contacts"][win].any())
    best = None
    for k, s in enumerate(_SIDES):
        if side is not None and s != side:
            continue
        p, sh = rec["hand_pos"][win, k], rec["shoulder_pos"][win, k]
        up = float(np.mean(p[:, 2] > sh[:, 2])) if p.size else 0.0
        y = p[:, 1] if p.size else np.zeros(0)
        pp = float(y.max() - y.min()) if y.size else 0.0
        cyc = _cycles(y)
        hz = cyc / dur if dur > 0 else 0.0
        ok = (up >= WAVE_UP_FRAC and pp >= WAVE_MIN_PP_M and cyc >= WAVE_MIN_CYCLES
              and WAVE_HZ[0] <= hz <= WAVE_HZ[1] and not touched)
        cand = {"side": s, "up_frac": round(up, 3), "sway_pp_m": round(pp, 3), "cycles": cyc,
                "rate_hz": round(hz, 3), "passed": ok}
        if best is None or (cand["passed"], cand["up_frac"] * cand["sway_pp_m"]) > (best["passed"],
                                                                                  best["up_frac"] * best["sway_pp_m"]):
            best = cand
    if best is None:
        raise ValueError(f"side must be 'l', 'r' or None (got {side!r})")
    if best["passed"]:
        reason = (f"the {best['side']} hand waved {best['cycles']} times at {best['rate_hz']} per second, "
                  f"{best['sway_pp_m']} m side to side")
    elif touched:
        reason = "a hand touched something while waving"
    else:
        reason = (f"best hand ({best['side']}): above the shoulder {100 * best['up_frac']:.0f}% of the time, "
                  f"swayed {best['sway_pp_m']} m, {best['cycles']} cycles at {best['rate_hz']} per second")
    return dict(best, task="wave", touched=touched, reason=reason)


def judge_reach(rec: dict, target, side: str | None = None) -> dict:
    """A hand within ``REACH_TOL_M`` of ``target`` (world, metres) for ``REACH_HOLD_S`` without a break."""
    target = np.asarray(target, float)
    t = rec["t"]
    dt = float(t[1] - t[0]) if t.size > 1 else 0.0
    best = None
    for k, s in enumerate(_SIDES):
        if side is not None and s != side:
            continue
        dist = np.linalg.norm(rec["hand_pos"][:, k] - target, axis=1)
        inside, run, longest = dist <= REACH_TOL_M, 0, 0
        for v in inside:
            run = run + 1 if v else 0
            longest = max(longest, run)
        cand = {"side": s, "closest_m": round(float(dist.min()), 4), "held_s": round(longest * dt, 3)}
        if best is None or cand["held_s"] > best["held_s"] or (cand["held_s"] == best["held_s"]
                                                               and cand["closest_m"] < best["closest_m"]):
            best = cand
    if best is None:
        raise ValueError(f"side must be 'l', 'r' or None (got {side!r})")
    passed = best["held_s"] >= REACH_HOLD_S
    reason = (f"the {best['side']} hand held within {REACH_TOL_M} m for {best['held_s']} s" if passed else
              f"closest {best['closest_m']} m, held within {REACH_TOL_M} m for {best['held_s']} s")
    return dict(best, task="reach", passed=bool(passed), reason=reason)


def judge(rec: dict, task: str, **kw) -> dict:
    """The verdict for ``task`` on a hand record; a fold is judged on the cloth's record, passed as ``cloth=``."""
    if task == "clap":
        return judge_clap(rec)
    if task == "wave":
        return judge_wave(rec, **kw)
    if task == "reach":
        return judge_reach(rec, **kw)
    if task == "fold":
        if "cloth" not in kw:
            raise ValueError("a fold is judged on the cloth: pass cloth=<the ClothRecorder record>")
        return judge_fold(kw.pop("cloth"), **kw)
    raise ValueError(f"unknown arm task {task!r}; known: {TASKS}")


#: Default class for every prop's joints. A robot's own defaults give each joint damping, armature and friction
#: loss sized for motors: inherited by a cloth's vertex joints (measured: damping 0.8, armature 0.01 on a 0.17 g
#: vertex, friction loss 0.05 N, thirty times its weight) they would turn the cloth into a heavy, sticky sheet.
_PROP_DEFAULTS = '<default><default class="prop"><joint damping="0" armature="0" frictionloss="0"/></default></default>'


def with_props(robot_xml: str, props: str) -> str:
    """The robot's MJCF with ``props`` (MJCF bodies using ``childclass="prop"``, e.g. :func:`table_xml` and
    :func:`cloth_xml`) added to its world. Props come after the robot, so the robot's coordinates keep their place
    at the front of ``qpos``."""
    if not props:
        return robot_xml
    if robot_xml.count("</worldbody>") != 1 or robot_xml.count("<worldbody>") != 1:
        raise ValueError("expected one <worldbody> in the robot's MJCF")
    return (robot_xml.replace("<worldbody>", _PROP_DEFAULTS + "\n  <worldbody>")
            .replace("</worldbody>", props + "\n  </worldbody>"))


def arm_task_rollout(gene, targets, *, seconds: float = 6.0, kp: float = 40.0, kd: float = 2.0,
                     gravity_comp: bool = True, props: str = "", finger_kp: float = FINGER_KP,
                     finger_kd: float = FINGER_KD, recorders: dict | None = None,
                     solver_iterations: int | None = None) -> dict:
    """Run joint targets ``targets(t) -> {joint name: rad, or metres for a finger}`` under PD torque control
    (joints not named hold their rest angle) and return ``{"record", "diverged", "steps"}`` plus one entry per
    extra recorder. One PD gain pair for every hinge, clamped to each motor's torque range, the crawl's law, plus
    (``gravity_comp``) the torque that holds the arm up against gravity, from the body's own mass model, which
    arm controllers on real robots also add: without it kp 40 lets a raised arm sag about 0.2 rad, 10 cm at the
    hand. Sliding fingers take ``finger_kp``/``finger_kd`` instead.

    ``props`` adds objects to the scene (:func:`with_props`); ``recorders`` maps a name to a class built as
    ``cls(model, data)`` and fed every step, e.g. ``{"cloth": ClothRecorder}``. ``solver_iterations`` overrides
    the robot model's cap (20, set for GPU speed), which a cloth's hundreds of edge constraints need raised.
    Divergence is read from MuJoCo's warning counters, never from finite positions (MuJoCo resets a diverged
    state silently)."""
    import mujoco

    from virturoid.services.morph_policy import (
        _reset_to_rest,
        compiled_model,
        robot_mjcf,
    )
    robot_xml = robot_mjcf(gene)
    model = compiled_model(with_props(robot_xml, props), solver_iterations=solver_iterations)
    robot_model = compiled_model(robot_xml) if props else model
    data = mujoco.MjData(model)
    _reset_to_rest(model, data)
    if props:
        # MuJoCo fills the coordinates a keyframe does not cover with zeros, which puts a free prop at the world
        # origin; props start where the scene placed them.
        data.qpos[robot_model.nq:] = model.qpos0[robot_model.nq:]
    mujoco.mj_forward(model, data)
    jnt = [int(model.actuator_trnid[u, 0]) for u in range(model.nu)]
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in jnt]
    qa = np.array([model.jnt_qposadr[j] for j in jnt])
    va = np.array([model.jnt_dofadr[j] for j in jnt])
    slide = np.array([model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE for j in jnt], dtype=bool)
    kps, kds = np.where(slide, finger_kp, kp), np.where(slide, finger_kd, kd)
    lo, hi = model.actuator_ctrlrange[:, 0].copy(), model.actuator_ctrlrange[:, 1].copy()
    rest = data.qpos[qa].copy()
    rec = HandRecorder(model, data, robot_nbody=robot_model.nbody)
    extra = {k: cls(model, data) for k, cls in (recorders or {}).items()}
    bad = (mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL)
    steps = round(seconds / model.opt.timestep)

    def out(diverged: bool, n: int) -> dict:
        return {"record": rec.record(), **{k: r.record() for k, r in extra.items()}, "diverged": diverged,
                "steps": n}

    for i in range(steps):
        t = i * model.opt.timestep
        want = targets(t)
        tgt = np.array([float(want.get(n, r)) for n, r in zip(names, rest)])
        tau = kps * (tgt - data.qpos[qa]) - kds * data.qvel[va]
        if gravity_comp:
            tau = tau + data.qfrc_bias[va]
        data.ctrl[:] = np.clip(tau, lo, hi)
        mujoco.mj_step(model, data)
        if any(data.warning[w].number for w in bad):
            return out(True, i + 1)
        rec.note(data, t + model.opt.timestep)
        for r in extra.values():
            r.note(data, t + model.opt.timestep)
    return out(False, steps)


@dataclass(frozen=True)
class ClapProgram:
    """Both arms raised forward to ``pitch``, elbows at ``elbow``, swung between ``open`` and ``close`` (left
    arm's roll; the right mirrors it) ``freq`` times a second, after a ``ramp_s`` raise. ``close`` past the
    touching roll presses the hands together; short of it, they never meet."""
    pitch: float = 1.8
    open: float = 0.3
    close: float = -0.36
    elbow: float = -0.6
    freq: float = 1.2
    ramp_s: float = 0.8

    def __call__(self, t: float) -> dict:
        s = min(1.0, t / self.ramp_s)
        ph = 0.5 * (1.0 - math.cos(2.0 * math.pi * self.freq * (t - self.ramp_s))) if t > self.ramp_s else 0.0
        roll = s * (self.open + (self.close - self.open) * ph)
        return {"l_shoulder_joint": s * self.pitch, "r_shoulder_joint": s * self.pitch,
                "l_uparm_joint": roll, "r_uparm_joint": -roll,
                "l_forearm_joint": s * self.elbow, "r_forearm_joint": s * self.elbow}


@dataclass(frozen=True)
class WaveProgram:
    """One arm (``side``) raised out to the side with the forearm up, then the elbow swung ``amp`` either side
    ``freq`` times a second, so the hand sways side to side above the shoulder; the other arm rests. On the
    shoulder-roll arm, shoulder pitch ``pitch`` -1.6, roll ``out`` 1.5 away from the body and elbow -1.5 put the
    upper arm level out to the side and the forearm vertical, the hand 0.36 m above the shoulder (measured)."""
    side: str = "r"
    pitch: float = -1.6
    out: float = 1.5
    elbow: float = -1.5
    amp: float = 0.5
    freq: float = 1.5
    ramp_s: float = 0.8

    def __call__(self, t: float) -> dict:
        s = min(1.0, t / self.ramp_s)
        sway = self.amp * math.sin(2.0 * math.pi * self.freq * (t - self.ramp_s)) if t > self.ramp_s else 0.0
        away = -1.0 if self.side == "r" else 1.0
        return {f"{self.side}_shoulder_joint": s * self.pitch, f"{self.side}_uparm_joint": s * away * self.out,
                f"{self.side}_forearm_joint": s * self.elbow + sway}


def fingertip_point(gene, side: str = "r") -> tuple[float, float, float]:
    """The point midway between ``side``'s fingertips, in the hand's own frame (``build_anthropometric_humanoid(
    grippers=True)``): what a pinch puts on the cloth."""
    fingers = [s for s in gene.segments if s.parent == f"{side}_hand" and s.joint_type == "prismatic"]
    if not fingers:
        raise ValueError(f"{side}_hand carries no fingers; build the body with grippers=True")
    hand = next(s for s in gene.segments if s.name == f"{side}_hand")
    return (0.0, 0.0, round(hand.length_m + max(f.mount_offset[2] + f.length_m for f in fingers), 6))


def solve_reach(gene, target, side: str = "r", *, point=None, down: float = 0.0, grip_axis=None,
                either_way: bool = True, seed: dict | None = None, iters: int = 400,
                damping: float = 0.05) -> dict:
    """Joint angles that put a point of ``side``'s hand on ``target`` (world, metres), by damped least squares on
    the arm's own hinges within their ranges, the rest of the body at its rest pose. The point is the hand's centre
    of mass, or ``point`` (in the hand's frame, e.g. :func:`fingertip_point`). ``down`` > 0 also turns the hand's
    axis toward the floor, weighted as metres of position error per radian of tilt; an arm without enough joints
    for both keeps the position and reports the tilt left over. ``grip_axis`` (with ``down``) also turns the hand
    about its own axis until the fingers close along that world direction, with the same weight; that takes a
    wrist roll. Either way along it, unless ``either_way`` is False: then the hand's y (from its finger b toward
    its finger a) points along ``grip_axis`` itself, which is how a program turns a gripper past a half turn. The
    search starts from the rest pose, or from ``seed`` ({joint: rad}, e.g. the previous pose's targets): the arm
    has more than one way to reach most targets, and a program's poses should come from the same one. Returns
    ``{"targets": {joint: rad}, "residual_m": distance left, "tilt_rad": angle from straight down, "twist_rad":
    angle between the fingers' line and grip_axis, "axis": the hand's own axis (its z) in the world,
    "finger_axis": its y}`` (twist 0 without a grip axis); an unreachable target returns the closest pose found and
    says how far it fell short."""
    import mujoco

    from virturoid.services.morph_policy import (
        _reset_to_rest,
        compiled_model,
        robot_mjcf,
    )
    model = compiled_model(robot_mjcf(gene))
    data = mujoco.MjData(model)
    _reset_to_rest(model, data)
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hand")
    if hand < 0:
        raise ValueError(f"no body named {side}_hand")
    joints = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
              and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith(f"{side}_")]
    qa = np.array([model.jnt_qposadr[j] for j in joints])
    va = np.array([model.jnt_dofadr[j] for j in joints])
    lim = np.array([model.jnt_range[j] if model.jnt_limited[j] else (-np.pi, np.pi) for j in joints])
    for j, a in zip(joints, qa):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if seed and name in seed:
            data.qpos[a] = float(seed[name])
    target = np.asarray(target, float)
    local = None if point is None else np.asarray(point, float)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    floor = np.array([0.0, 0.0, -1.0])
    line = None if grip_axis is None else np.asarray(grip_axis, float) / float(np.linalg.norm(grip_axis))

    def where():
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        if local is None:
            return data.xipos[hand].copy()
        return data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ local

    def twist(R) -> np.ndarray:
        """The turn about the hand's own axis that brings the fingers' line (the hand's y) over ``line`` (the
        nearer way along it when ``either_way``). Only about that axis: asking the full rotation would also ask a
        tilt the arm is already trading against position."""
        y, z = R[:, 1], R[:, 2]
        aim = line - float(line @ z) * z
        if float(np.linalg.norm(aim)) < 1e-9:
            return np.zeros(3)
        aim = aim / float(np.linalg.norm(aim))
        aim = -aim if either_way and float(y @ aim) < 0.0 else aim
        return math.atan2(float(np.cross(y, aim) @ z), float(y @ aim)) * z

    for _ in range(iters):
        p = where()
        err = target - p
        R = data.xmat[hand].reshape(3, 3)
        rows = [] if down <= 0 else [np.cross(R[:, 2], floor)] + ([twist(R)] if line is not None else [])
        if float(np.linalg.norm(err)) < 1e-4 and all(float(np.linalg.norm(r)) < 1e-3 for r in rows):
            break
        if local is None:
            mujoco.mj_jacBodyCom(model, data, jacp, jacr, hand)
        else:
            mujoco.mj_jac(model, data, jacp, jacr, p, hand)
        J = np.vstack([jacp[:, va]] + [down * jacr[:, va]] * len(rows))
        e = np.concatenate([err] + [down * r for r in rows])
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(len(e)), e)
        data.qpos[qa] = np.clip(data.qpos[qa] + dq, lim[:, 0], lim[:, 1])
    p = where()
    R = data.xmat[hand].reshape(3, 3)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
    return {"targets": {n: float(data.qpos[a]) for n, a in zip(names, qa)},
            "residual_m": round(float(np.linalg.norm(target - p)), 4),
            "tilt_rad": round(float(np.arccos(np.clip(R[:, 2] @ floor, -1.0, 1.0))), 4),
            "twist_rad": 0.0 if line is None else round(float(np.linalg.norm(twist(R))), 4),
            "axis": tuple(float(v) for v in R[:, 2]), "finger_axis": tuple(float(v) for v in R[:, 1])}


@dataclass(frozen=True)
class HoldProgram:
    """Ramp from the rest pose to fixed joint ``targets`` over ``ramp_s`` and hold them (a reach, once the
    targets come from :func:`solve_reach`)."""
    targets: tuple = ()
    ramp_s: float = 1.0

    @classmethod
    def of(cls, targets: dict, ramp_s: float = 1.0) -> HoldProgram:
        return cls(tuple(sorted(targets.items())), ramp_s)

    def __call__(self, t: float) -> dict:
        s = min(1.0, t / self.ramp_s)
        return {n: s * q for n, q in self.targets}


@dataclass(frozen=True)
class KeyframeProgram:
    """Joint targets through ``keys`` ((time, ((joint, value), ...)), ...), eased between consecutive keys
    (smoothstep) and held after the last. :meth:`of` carries each joint's value forward into keys that leave it
    out; a joint the first key leaves out starts from 0, the station's rest angle."""
    keys: tuple = ()

    @classmethod
    def of(cls, keys) -> KeyframeProgram:
        filled, last = [], {}
        for tk, targets in sorted(keys, key=lambda k: k[0]):
            last = {**last, **targets}
            filled.append((float(tk), tuple(sorted(last.items()))))
        return cls(tuple(filled))

    def __call__(self, t: float) -> dict:
        if not self.keys:
            return {}
        if t <= self.keys[0][0]:
            return dict(self.keys[0][1])
        for (t0, a), (t1, b) in zip(self.keys, self.keys[1:]):
            if t < t1:
                s = (t - t0) / (t1 - t0)
                s = s * s * (3.0 - 2.0 * s)
                da = dict(a)
                return {n: da.get(n, 0.0) + (q - da.get(n, 0.0)) * s for n, q in b}
        return dict(self.keys[-1][1])


def arm_clearance(gene, targets, seconds: float, *, every: float = 0.05) -> dict:
    """How close the two arms come to each other along a program, posed without dynamics (every joint exactly at
    its target) every ``every`` seconds: ``{"gap_m": the smallest distance, negative when one arm is inside the
    other, "at_s": when}``. Each arm's inverse kinematics knows nothing of the other arm, and a program whose
    targets put the arms through each other is carried out by arms shoving each other aside: measured on the first
    fold program, 7 cm deep at its hover and inside each other for 2.45 of its 5.8 s. An arm is every body named
    for its side. This is for programs whose arms are never meant to touch: a clap's targets press the hands (and
    so the forearms, 3 cm) past touching on purpose, contact stops them, and its verdict judges what touched.
    ``mj_geomDistance`` returns exactly 0 for some box pairs it cannot resolve, so those readings are skipped and
    overlap is read from the collision detector's own contacts as well."""
    import mujoco

    from virturoid.services.morph_policy import (
        _reset_to_rest,
        compiled_model,
        robot_mjcf,
    )
    model = compiled_model(robot_mjcf(gene))
    data = mujoco.MjData(model)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)]
    side = {g: names[int(model.geom_bodyid[g])][:2] for g in range(model.ngeom)
            if (model.geom_contype[g] or model.geom_conaffinity[g])
            and names[int(model.geom_bodyid[g])][:2] in ("l_", "r_")}
    left = [g for g, s in side.items() if s == "l_"]
    right = [g for g, s in side.items() if s == "r_"]
    if not left or not right:
        raise ValueError("arm_clearance needs bodies named l_* and r_*")
    adr = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): int(model.jnt_qposadr[j])
           for j in range(model.njnt)}
    fromto = np.zeros(6)
    best, when = float("inf"), 0.0
    for t in np.arange(0.0, float(seconds) + 1e-9, float(every)):
        _reset_to_rest(model, data)
        for name, q in targets(float(t)).items():
            if name in adr:
                data.qpos[adr[name]] = float(q)
        mujoco.mj_forward(model, data)
        gaps = [float(c.dist) for c in data.contact[:data.ncon]
                if {side.get(int(c.geom1)), side.get(int(c.geom2))} == {"l_", "r_"}]
        gaps += [v for v in (mujoco.mj_geomDistance(model, data, a, b, 0.2, fromto) for a in left for b in right)
                 if v != 0.0]
        if gaps and min(gaps) < best:
            best, when = min(gaps), float(t)
    return {"gap_m": round(best, 4), "at_s": round(when, 2)}


# --------------------------------------------------------------------------- cloth
#: MuJoCo 3.9 keeps at most 50 contacts between a flex and any one body. Measured: a 13 x 13 cloth on a one-body
#: table had 90 of its 169 vertices sunk up to 5 mm into the table, and a gripper pressing on it touched only the
#: table; on nine static tiles, each its own body, it rested on 450 contacts. So a table top is tiles.
TABLE_TILE_M = 0.10

#: The fold scene for the default station (H = 0.205 m): a 20 cm napkin on a table top at 0.80 m, where the
#: gripper can point straight down at the table top (within 1 cm) from 0.15 to 0.40 m in front of the robot (from
#: 0.15 to 0.30 m at 0.75 m). Its centre is 0.31 m out, where the fold keeps the arms 12 mm apart: each arm's reach
#: ignores the other, and at 0.27 m, the first choice, the arms overlap by 6 mm at the hover (the first fold
#: program's poses put them 7 cm into each other there; :func:`arm_clearance`).
FOLD_TABLE_TOP = 0.80
FOLD_CLOTH_CENTER = (0.31, 0.0)
FOLD_CLOTH_SIZE = 0.20


def table_xml(top_z: float, *, x: tuple = (0.15, 0.55), y: tuple = (-0.30, 0.30), tile: float = TABLE_TILE_M,
              thickness: float = 0.03, friction: float = 0.5) -> str:
    """A table with its top at ``top_z`` over ``x`` by ``y`` (world, metres): static tiles about ``tile`` across
    (TABLE_TILE_M says why), on four legs that touch nothing."""
    nx, ny = max(1, round((x[1] - x[0]) / tile)), max(1, round((y[1] - y[0]) / tile))
    w, h, zc = (x[1] - x[0]) / nx, (y[1] - y[0]) / ny, top_z - thickness / 2
    tiles = "".join(
        f'<body name="table_{i}_{j}" pos="{x[0] + w * (i + .5):.4f} {y[0] + h * (j + .5):.4f} {zc:.4f}">'
        f'<geom name="table_{i}_{j}" type="box" size="{w / 2:.4f} {h / 2:.4f} {thickness / 2:.4f}" '
        f'friction="{friction} 0.005 0.0001" rgba="0.62 0.53 0.42 1"/></body>'
        for i in range(nx) for j in range(ny))
    leg = (top_z - thickness) / 2
    legs = "".join(
        f'<geom type="box" size="0.02 0.02 {leg:.4f}" pos="{lx:.4f} {ly:.4f} {leg:.4f}" contype="0" '
        f'conaffinity="0" mass="0" rgba="0.36 0.31 0.26 1"/>'
        for lx in (x[0] + 0.03, x[1] - 0.03) for ly in (y[0] + 0.03, y[1] - 0.03))
    return f'{tiles}<body name="table_legs">{legs}</body>'


def cloth_xml(center, size: float = FOLD_CLOTH_SIZE, *, n: int = 11, mass: float = 0.02, radius: float = 0.003,
              friction: float = 0.5, name: str = "cloth") -> str:
    """A square cloth ``size`` metres across, ``n`` x ``n`` vertices, lying flat with its centre over ``center``
    (a point on the table top): edges that do not stretch, no bending stiffness, the fingertip pads' stiff 4 ms
    contact, and collisions with itself, so a folded layer lies on the one under it."""
    sp = size / (n - 1)
    x, y, z = (float(v) for v in center)
    return (f'<body name="{name}_frame" childclass="prop">'
            f'<flexcomp name="{name}" type="grid" count="{n} {n} 1" spacing="{sp:.5f} {sp:.5f} {sp:.5f}" '
            f'pos="{x:.4f} {y:.4f} {z + radius + 0.0005:.4f}" radius="{radius}" dim="2" mass="{mass}" '
            f'rgba="0.80 0.33 0.27 1">'
            f'<contact condim="3" selfcollide="auto" friction="{friction} 0.005 0.0001" solref="0.004 1" '
            f'solimp="0.95 0.99 0.0001"/>'
            f'<edge equality="true" damping="0.01"/></flexcomp></body>')


def fold_scene(center=FOLD_CLOTH_CENTER, size: float = FOLD_CLOTH_SIZE, table_top: float = FOLD_TABLE_TOP,
               *, n: int = 11) -> str:
    """The table and the cloth on it, as ``arm_task_rollout(props=...)``."""
    return table_xml(table_top) + cloth_xml((center[0], center[1], table_top), size, n=n)


class ClothRecorder:
    """The cloth every ``every`` physics steps: its vertices, and which fingers touch it. Fingers are the bodies
    with ``_finger_`` in their name, in name order (``record()["fingers"]``)."""

    def __init__(self, model, data, *, name: str = "cloth", every: int = 10):
        import mujoco
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
        if fid < 0:
            raise ValueError(f"no flex named {name!r}; add one with cloth_xml()")
        self.fid, self.every, self._k = int(fid), int(every), 0
        self.a, self.n = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])
        names = {b: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)}
        fingers = sorted((nm, b) for b, nm in names.items() if "_finger_" in nm)
        self.fingers = [nm for nm, _ in fingers]
        col = {b: i for i, (_, b) in enumerate(fingers)}
        self._fg = {g: col[int(model.geom_bodyid[g])] for g in range(model.ngeom)
                    if int(model.geom_bodyid[g]) in col}
        self.t: list = []
        self.verts: list = []
        self.touch: list = []

    def note(self, data, t: float) -> None:
        self._k += 1
        if self._k % self.every:
            return
        self.t.append(float(t))
        self.verts.append(data.flexvert_xpos[self.a:self.a + self.n].copy())
        touch = np.zeros(len(self.fingers), dtype=bool)
        for i in range(int(data.ncon)):
            c = data.contact[i]
            if self.fid in (int(c.flex[0]), int(c.flex[1])):
                g = int(c.geom1) if int(c.geom1) >= 0 else int(c.geom2)
                if g in self._fg:
                    touch[self._fg[g]] = True
        self.touch.append(touch)

    def record(self) -> dict:
        return {"t": np.asarray(self.t), "verts": np.asarray(self.verts), "fingers": list(self.fingers),
                "touch": np.asarray(self.touch, dtype=bool).reshape(len(self.t), len(self.fingers))}


def _grid_ranks(v: np.ndarray) -> tuple[np.ndarray, int]:
    """Each coordinate's grid line, counted from the lowest, and how many lines: the coordinates to the
    millimetre, measured from the lowest. Rounding the coordinates themselves split every line of a cloth set down
    half a millimetre off the millimetre, since settling moves it a few hundredths of a millimetre either way."""
    keys = np.round(v - v.min(), 3)
    uniq = np.unique(keys)
    return np.searchsorted(uniq, keys), len(uniq)


def judge_fold(cloth: dict, *, crease: str = "y", table_top: float | None = None) -> dict:
    """Whether the cloth ends folded in half with the crease running along ``crease`` ("y": across the robot,
    so one half is carried toward or away from it onto the other). Read from the cloth's own vertices (a
    :class:`ClothRecorder` record); the first frame is the flat cloth, the last the result. The half that moved
    must lie on the half that stayed, vertex on its mirror vertex (``FOLD_TOL_M``, its outer edge
    ``FOLD_EDGE_TOL_M``), above it (``FOLD_LAYERED_FRAC``), with the half that stayed in place
    (``FOLD_MAX_DRAG_M``), on the table, released and at rest. Either half may be the one folded over."""
    t, V, touch = cloth["t"], cloth["verts"], cloth["touch"]
    base = {"task": "fold", "passed": False}
    if len(t) < 4:
        return dict(base, reason="empty record")
    if crease not in ("x", "y"):
        raise ValueError(f"crease must be 'x' or 'y', not {crease!r}")
    start, end = V[0], V[-1]
    k = 0 if crease == "y" else 1                          # the coordinate that runs across the crease
    iu, nu = _grid_ranks(start[:, k])
    iw, nw = _grid_ranks(start[:, 1 - k])
    if nu * nw != len(start):
        return dict(base, reason="the first frame is not a flat grid")
    idx = {(int(a), int(b)): v for v, (a, b) in enumerate(zip(iu, iw))}
    mid = (nu - 1) / 2.0
    low = [v for v in range(len(start)) if iu[v] < mid]
    high = [v for v in range(len(start)) if iu[v] > mid]
    mirror = {v: idx[(nu - 1 - int(iu[v]), int(iw[v]))] for v in low + high}
    disp = np.linalg.norm((end - start)[:, :2], axis=1)
    moved, stayed = (low, high) if disp[low].mean() >= disp[high].mean() else (high, low)
    err = {v: float(np.linalg.norm(end[v, :2] - end[mirror[v], :2])) for v in moved}
    edge_rank = 0 if moved is low else nu - 1
    line = float(np.mean(start[:, k]))
    off_crease = [v for v in moved if abs(float(start[v, k]) - line) > FOLD_CREASE_M + 1e-6]
    dt = float(t[1] - t[0])
    window = max(2, round(FOLD_RELEASED_S / dt))
    settle = V[-max(2, window // 2):]
    out = dict(base,
               moved_half="near" if moved is low else "far",
               mean_err_m=round(float(np.mean(list(err.values()))), 4),
               edge_err_m=round(float(np.mean([err[v] for v in moved if iu[v] == edge_rank])), 4),
               layered_frac=round(float(np.mean([end[v, 2] > end[mirror[v], 2] for v in off_crease])), 3)
               if off_crease else 0.0,
               drag_m=round(float(disp[stayed].mean()), 4),
               released=bool(not touch[-window:].any()),
               rest_move_m=round(float(np.max(np.linalg.norm(settle[-1] - settle[0], axis=-1))), 4),
               lowest_z=round(float(end[:, 2].min()), 4))
    checks = (
        ("still held at the end", out["released"]),
        ("still moving at the end", out["rest_move_m"] <= FOLD_REST_MOVE_M),
        ("off the table", table_top is None or out["lowest_z"] > table_top - 0.005),
        ("the half that should stay was dragged", out["drag_m"] <= FOLD_MAX_DRAG_M),
        ("the moved half does not lie on the other", out["mean_err_m"] <= FOLD_TOL_M),
        ("the moved edge did not reach the opposite edge", out["edge_err_m"] <= FOLD_EDGE_TOL_M),
        ("the moved half is not on top", out["layered_frac"] >= FOLD_LAYERED_FRAC),
    )
    failed = next((why for why, ok in checks if not ok), None)
    return dict(out, passed=failed is None, reason=failed or "folded in half")


def fold_program(gene, center=FOLD_CLOTH_CENTER, size: float = FOLD_CLOTH_SIZE,
                 table_top: float = FOLD_TABLE_TOP, *, edge_in: float = 0.02, inset: float = 0.013,
                 pre_grip: float = 0.5, press: float = 0.015, slack: float = 0.025, thickness: float = 0.006,
                 lay: float = 0.01, place: float = 0.012, release: float = 0.0, slide: float = 0.03,
                 lift: float = 0.08, hover: float = 0.04, wide: float = 0.06, high: float = 0.10,
                 step_s: float = 0.25, down: float = 0.3) -> tuple[KeyframeProgram, dict]:
    """The scripted half fold on the gripper station (``build_anthropometric_humanoid(shoulder_dof=True,
    upper_body=True, grippers=True)``): the near half laid over the far half. The arms bend at the elbows, pass a
    pose ``wide`` further out to the sides and ``high`` above the table, and stop ``hover`` over the near edge.
    Each gripper points down with its centre ``edge_in`` inside a side edge and ``inset`` behind the near edge,
    its fingers closing toward that edge (along x) and open to ``pre_grip`` closed, so the edge lies against the
    inner face of the finger nearer the robot. Aimed ``press`` below the table top, the arm presses the cloth; the
    fingers close, gathering the edge into a pleat; the pinch goes round the crease on an arc (radius: the cloth
    between pinch and crease less ``slack``) while each gripper turns half a turn about its own axis, so the
    finger holding the edge ends on the far side. Laid ``lay`` past the arc's end and ``place`` above the table,
    the fingers open to ``release`` closed, the hand slides toward a point ``slide`` further from the crease (at
    the default placement that point is 1.8 cm out of reach, so the hand moves about 1.2 cm) and lifts ``lift``.

    Each step answers a failure measured on :func:`fold_scene`'s cloth. Fingers closing along the edge (y)
    folded the strip beyond the pinch back under it. A finger set down outside the edge closed the edge round its
    own tip and kept it after release. Lifting straight up instead of the arc dragged the far half 4 cm. Without
    the turn the edge stayed on the crease side of the pinch and landed 6 cm short; both grippers turning the
    same way round laid the half rotated, a corner 8 cm out, so they turn as mirror images, the edge fingers
    passing inward (outward: mean error 3 to 5 cm). Lifting straight up after opening carried the cloth off on
    the crease-side finger in 3 of 4 settings, the strip between crease and pinch wrapped round it; sliding away
    first, in 1. A joint-space move from rest drove the fingers 13 cm below the table top past its near edge,
    hence the elbows-first, wide, high approach.

    It is a baseline, not a robust fold: the cloth flops, and moving the cloth, or the cloth and the program
    together, by 2.5 to 5 mm changes which runs pass (5 of 12 such runs did). Every pose is :func:`solve_reach`
    for the fingertips, the gripper pointing down. Returns the program and the worst IK residual, tilt and twist
    over its poses."""
    cx, cy = float(center[0]), float(center[1])
    half = size / 2.0
    fingers = {s: [g for g in gene.segments if g.parent == f"{s}_hand" and g.joint_type == "prismatic"]
               for s in _SIDES}
    if not all(fingers.values()):
        raise ValueError("the fold needs fingers on both hands; build the body with grippers=True")
    close = float(fingers["l"][0].joint_upper)
    axis, yc = (1.0, 0.0, 0.0), half - edge_in          # the fingers' line; each gripper's centre off the centre line
    tips = {s: fingertip_point(gene, s) for s in _SIDES}
    worst = {"residual_m": 0.0, "tilt_rad": 0.0, "twist_rad": 0.0}
    last: dict = {}
    frame: dict = {}

    def pose(x: float, z: float, grip: float, y: float = yc, aim: dict | None = None) -> dict:
        out = {}
        for s, sg in (("l", 1.0), ("r", -1.0)):
            r = solve_reach(gene, (x, cy + sg * y, z), s, point=tips[s], down=down,
                            grip_axis=axis if aim is None else aim[s], either_way=aim is None, seed=last.get(s))
            last[s] = r["targets"]
            frame[s] = (np.asarray(r["axis"]), np.asarray(r["finger_axis"]))
            out.update(r["targets"])
            worst.update({k: max(v, r[k]) for k, v in worst.items()})
            out.update({f"{f.name}_joint": grip * close for f in fingers[s]})
        return out

    grab, top = cx - half + inset, table_top
    r, zc = half - inset - slack, top + thickness
    drop = cx + r + lay
    pressed = pose(grab, top - press, pre_grip)       # first, from rest; every later pose from the one before
    press_frame, spin = dict(frame), {}
    for s, inward in (("l", 1.0), ("r", -1.0)):      # the edge fingers' sense about +z, seen from above
        k, d0 = press_frame[s]
        name, roll = f"{s}_hand_joint", next(g for g in gene.segments if g.name == f"{s}_hand")
        spin[s] = inward * (1.0 if k[2] > 0 else -1.0)            # the roll's own way for that sense
        q0 = last[s][name]
        if not roll.joint_lower <= q0 + spin[s] * math.pi <= roll.joint_upper:
            q0 -= spin[s] * math.pi                               # the fingers are alike: hold it the other way
            if not roll.joint_lower <= q0 <= roll.joint_upper:
                raise ValueError(f"the {s} wrist roll has no room for a half turn")
            last[s] = dict(last[s], **{name: q0})
            pressed[name] = q0
            press_frame[s] = (k, -d0)
    at_press = dict(last)
    above = pose(grab, top + hover, pre_grip)
    out = pose(grab, top + high, pre_grip, y=yc + wide)
    keys = [(0.0, {}), (0.6, {n: q for n, q in out.items() if n.endswith("_forearm_joint")}), (1.4, out),
            (2.2, above), (2.8, pressed),
            (3.4, dict(pressed, **{f"{f.name}_joint": close for s in _SIDES for f in fingers[s]}))]
    t = 3.4
    last.update(at_press)

    def turned(th: float) -> dict:
        """Each hand's finger line at the press, turned ``th`` about the hand's own axis its way (Rodrigues; the
        line is square to the axis)."""
        return {s: math.cos(th) * d0 + spin[s] * math.sin(th) * np.cross(k, d0) for s, (k, d0) in press_frame.items()}

    for deg in (20, 45, 70, 90, 110, 135, 160, 180):              # round the crease, not up and over
        t += step_s
        th = math.radians(deg)
        keys.append((t, pose(cx - r * math.cos(th), zc + r * math.sin(th), 1.0, aim=turned(th))))
    end = turned(math.pi)
    keys += [(t + 0.4, pose(drop, top + place, 1.0, aim=end)),
             (t + 0.8, pose(drop, top + place, release, aim=end)),
             (t + 1.2, pose(drop + slide, top + place, release, aim=end)),
             (t + 1.8, pose(drop + slide, top + lift, release, aim=end))]
    return KeyframeProgram.of(keys), worst
