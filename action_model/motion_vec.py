"""The MOTION VECTOR of one legged rollout: which limbs and joints move and how much, how the legs are timed
against each other, and how the whole body moves. Every number is measured from the rollout itself (joint angles
every 0.02 s, each foot's load and height, the trunk's pose); none is read from the command. Named dimensions in a
fixed order, so a vector can be read, compared, subtracted and searched.

  per joint (12: abduction, hip swing, knee on each of FL FR HL HR)
      <leg>_<joint>_range  how far it moves (5th to 95th percentile of its angle, degrees)
      <leg>_<joint>_bent   how far it sits from its standing angle on average (degrees, signed)
  per leg (4)
      <leg>_load           share of the time its foot bears load
      <leg>_lift           how high its foot rises (95th percentile above its floor level, in leg lengths)
      <leg>_activity       its three joint ranges summed (degrees)
      <leg>_alone          the least-loaded other foot's load share minus this one's (a leg lifted on its own: high)
  per pair of legs (6)
      sync_<a>_<b>         how together the two hips swing: +1 in step, -1 opposite, 0 a quarter apart or a leg still
  whole body
      froude, airborne_frac, flights_per_s, duty_mean, step_rate, lift_rel, forward_m, yaw_rate (deg/s, + = left),
      pitch_range, roll_range (degrees), bob (trunk height range, leg lengths), front_minus_hind and left_minus_right
      (activity shares, -1..1), credible (1 = the product's credible-locomotion verdict), pattern_<p> (footfall
      pattern the product read from the feet, one-hot)

usage: python motion_vec.py CKPT SEED GAIT V F DUTY SWING [LEG]   (prints the vector)
"""
import math
import os
import sys

import numpy as np

LEGS = ("fl", "fr", "hl", "hr")
JOINTS = ("abd", "hip", "knee")
PAIRS = (("fl", "fr"), ("hl", "hr"), ("fl", "hl"), ("fr", "hr"), ("fl", "hr"), ("fr", "hl"))
PATTERNS = ("trot", "pace", "bound", "walk", "pronk")
SETTLE_S = 1.0
FRAME_EVERY = 5                     # one frame per 0.02 s (control step 0.004 s)
CTRL_DT = 0.004
STILL_DEG = 6.0                     # a leg whose three joints move less than this in total counts as still

KEYS = (tuple(f"{lg}_{j}_{q}" for lg in LEGS for j in JOINTS for q in ("range", "bent"))
        + tuple(f"{lg}_{q}" for lg in LEGS for q in ("load", "lift", "activity"))
        + tuple(f"{lg}_alone" for lg in LEGS)
        + tuple(f"sync_{a}_{b}" for a, b in PAIRS)
        + ("froude", "airborne_frac", "flights_per_s", "duty_mean", "step_rate", "lift_rel", "forward_m", "yaw_rate",
           "pitch_range", "roll_range", "bob", "front_minus_hind", "left_minus_right", "credible")
        + tuple("pattern_" + p for p in PATTERNS))
# VRT_TRAVEL_FRAME=1 adds the motion judged in the body's OWN frame of travel (travel_frame below), and the meanings
# for travel and speed read these instead of the start-heading projection (motion_bands); unset, nothing changes.
TRAVEL_FRAME = os.environ.get("VRT_TRAVEL_FRAME") == "1"
TRAVEL_KEYS = ("progress_m", "travel_m", "froude_t", "credible_any")
if TRAVEL_FRAME:
    KEYS = KEYS + TRAVEL_KEYS


def joint_table(m):
    """Actuated joints -> {(leg, joint): qpos address}, from the joints' own names (fl_hip_joint ...)."""
    import mujoco
    out = {}
    for u in range(m.nu):
        j = int(m.actuator_trnid[u, 0])
        name = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").removesuffix("_joint")
        leg, _, jt = name.partition("_")
        out[(leg, jt)] = int(m.jnt_qposadr[j])
    return out


_TAB = {}


def _euler(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def from_rollout(r, seed, s):
    """The motion vector (dict in KEYS order) of rollout ``r`` (frames kept) with product summary ``s``."""
    from eval_policy import body
    from legs_core import mj_model
    xml, p, c, q0, _ = body(seed)
    if seed not in _TAB:
        _TAB[seed] = joint_table(mj_model(xml))
    tab = _TAB[seed]
    Q = np.asarray(r["qpos_frames"], float)
    dt = float(r.get("frame_every", FRAME_EVERY)) * CTRL_DT
    Q = Q[int(round(SETTLE_S / dt)):]
    leg_len = float(r.get("leg_m") or c["leg"])
    v = {}
    act, hip = {}, {}
    for leg in LEGS:
        tot = 0.0
        for jt in JOINTS:
            adr = tab[(leg, jt)]
            ang = np.degrees(Q[:, adr])
            rng_ = float(np.percentile(ang, 95) - np.percentile(ang, 5)) if len(ang) else 0.0
            v[f"{leg}_{jt}_range"] = rng_
            v[f"{leg}_{jt}_bent"] = float(np.mean(ang) - math.degrees(float(q0[adr]))) if len(ang) else 0.0
            tot += rng_
            if jt == "hip":
                hip[leg] = ang - ang.mean() if len(ang) else ang
        act[leg] = tot
    on = r.get("foot_on") or {}
    lift = r.get("foot_lift") or {}
    for leg in LEGS:
        v[f"{leg}_load"] = float(on.get(leg.upper(), 0.0))
        v[f"{leg}_lift"] = float(lift.get(leg.upper(), 0.0)) / leg_len
        v[f"{leg}_activity"] = act[leg]
    # pair timing: the phase of each moving hip at the strongest common swing frequency
    moving = [lg for lg in LEGS if act[lg] >= STILL_DEG]
    ph = {}
    if moving and len(Q) > 16:
        win = np.hanning(len(Q))
        spec = {lg: np.fft.rfft(hip[lg] * win) for lg in moving}
        power = sum(np.abs(sp) ** 2 for sp in spec.values())
        k = int(np.argmax(power[1:]) + 1)
        ph = {lg: float(np.angle(spec[lg][k])) for lg in moving}
    for a, b in PAIRS:
        v[f"sync_{a}_{b}"] = math.cos(ph[a] - ph[b]) if (a in ph and b in ph) else 0.0
    v["froude"] = float(s.get("froude") or 0.0)
    v["airborne_frac"] = float(s.get("airborne_frac") or 0.0)
    v["flights_per_s"] = float(s.get("flights_per_s") or 0.0)
    v["duty_mean"] = float(s.get("duty_mean") or 0.0)
    v["step_rate"] = float(s.get("cadence") or 0.0) / 4.0
    v["lift_rel"] = float(s.get("lift_m") or 0.0) / leg_len
    v["forward_m"] = float(s.get("forward") or 0.0)
    if len(Q) > 2:
        eul = np.asarray([_euler(q[3:7]) for q in Q])
        yaw = np.unwrap(eul[:, 2])
        v["yaw_rate"] = float(math.degrees(yaw[-1] - yaw[0]) / (dt * (len(Q) - 1)))
        v["pitch_range"] = float(np.degrees(np.percentile(eul[:, 1], 95) - np.percentile(eul[:, 1], 5)))
        v["roll_range"] = float(np.degrees(np.percentile(eul[:, 0], 95) - np.percentile(eul[:, 0], 5)))
        v["bob"] = float((np.percentile(Q[:, 2], 95) - np.percentile(Q[:, 2], 5)) / leg_len)
    else:
        v["yaw_rate"] = v["pitch_range"] = v["roll_range"] = v["bob"] = 0.0
    augment(v)
    total = sum(act.values()) + 1e-9
    v["front_minus_hind"] = float((act["fl"] + act["fr"] - act["hl"] - act["hr"]) / total)
    v["left_minus_right"] = float((act["fl"] + act["hl"] - act["fr"] - act["hr"]) / total)
    v["credible"] = 1.0 if (str(s.get("verdict", "")).startswith("CREDIBLE") and s.get("survived", True)) else 0.0
    for pt in PATTERNS:
        v["pattern_" + pt] = 1.0 if s.get("pattern") == pt else 0.0
    if TRAVEL_FRAME:
        v.update(travel_frame(r))
    return {k: v[k] for k in KEYS}


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def travel_frame(r):
    """The motion in the body's OWN frame of travel. The product's verdict asks "did it walk somewhere along the
    heading it started on": travel is the start-heading projection and a heading that swings past 90 degrees fails
    the course gate. Both are right for that claim and make turning and backing up impossible to credit. Here every
    step of the trunk's path is read along the heading the body had at that moment (progress) and across it, so a
    body that walks a curve unrolls into a straight line and one that walks tail first has negative progress; the
    heading is taken out of the trunk's orientation (roll and pitch are untouched), and the SAME verdict is run on
    that trace, along the net direction of travel. Every other gate (stepping, upright, level, a rate that holds,
    no milling, no skating, no fall) is unchanged.
      progress_m    signed distance along the body's own heading (backwards < 0)
      travel_m      distance covered in that frame (forward, backward, sideways; a turn in place is about 0)
      froude_t      the Froude number of that travel
      credible_any  1 when the product's verdict on the travel-frame trace is credible
    """
    from virturoid.services.gait_quality import classify
    F = np.asarray(r.get("qpos_frames") or [], float)
    if len(F) < 3:
        return {"progress_m": 0.0, "travel_m": 0.0, "froude_t": 0.0, "credible_any": 0.0}
    yaw = np.unwrap([_euler(q)[2] for q in F[:, 3:7]])
    mid = 0.5 * (yaw[1:] + yaw[:-1])
    dP = np.diff(F[:, 0:2], axis=0)
    step = np.stack([dP[:, 0] * np.cos(mid) + dP[:, 1] * np.sin(mid),
                     -dP[:, 0] * np.sin(mid) + dP[:, 1] * np.cos(mid)], 1)
    U = np.vstack([[0.0, 0.0], np.cumsum(step, 0)])             # the path, unrolled along the heading
    progress, travel = float(U[-1, 0]), float(np.hypot(*U[-1]))
    th = math.atan2(U[-1, 1], U[-1, 0]) if travel > 1e-9 else 0.0
    X = U[:, 0] * math.cos(th) + U[:, 1] * math.sin(th)          # along the net direction of travel
    Y = -U[:, 0] * math.sin(th) + U[:, 1] * math.cos(th)
    frames = F.copy()
    frames[:, 0], frames[:, 1] = F[0, 0] + X, F[0, 1] + Y
    for k in range(len(F)):
        frames[k, 3:7] = _qmul((math.cos(0.5 * yaw[k]), 0.0, 0.0, -math.sin(0.5 * yaw[k])), F[k, 3:7])
    rt = dict(r)
    rt["qpos_frames"] = frames.tolist()
    rt["forward"] = float(X[-1] - X[0])
    for k in ("path_m", "net_m", "heading_dev_p95_deg", "heading_dev_max_deg"):
        rt.pop(k, None)
    steps = max(1, int(r.get("steps") or 0))
    h = float(r.get("stand_height_m") or 0.0)
    speed = travel / (steps * CTRL_DT)
    froude_t = speed ** 2 / (9.81 * h) if h > 0 else 0.0
    ok = str(classify(rt)).startswith("CREDIBLE") and bool(r.get("survived", True))
    return {"progress_m": progress, "travel_m": travel, "froude_t": float(froude_t), "credible_any": 1.0 if ok else 0.0}


def augment(v):
    """<leg>_alone: how much more the least-loaded OTHER foot bears than this one (a leg lifted on its own is near +1;
    in a trot, where every foot is up about half the time, near 0)."""
    for lg in LEGS:
        v[f"{lg}_alone"] = min(float(v[f"{o}_load"]) for o in LEGS if o != lg) - float(v[f"{lg}_load"])
    return v


def as_array(v):
    return np.asarray([float(v[k]) for k in KEYS])


def record(pol, seed, cmd, steps=3000, init_state=None):
    """One rollout with frames kept: (rollout, product summary, motion vector)."""
    from eval_policy import rollout, summary, verdicts
    r = rollout(pol, seed, cmd, steps=steps, frame_every=FRAME_EVERY, init_state=init_state)
    s = summary(r, verdicts(r))
    return r, s, from_rollout(r, seed, s)


def main():
    from eval_policy import load_policy, make_cmd
    a = sys.argv[1:]
    pol = load_policy(a[0])
    seed, gait = int(a[1]), a[2]
    knobs = [float(x) for x in a[3:7]]
    leg = int(a[7]) if len(a) > 7 else None
    r, s, v = record(pol, seed, make_cmd(gait, *knobs, leg=leg))
    print("verdict", s.get("verdict"), "pattern", s.get("pattern"))
    for key, val in v.items():
        print(f"{key:22s} {round(val, 3)}")


if __name__ == "__main__":
    main()
