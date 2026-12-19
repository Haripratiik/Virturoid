"""How a skill's burst drives the locked network: one definition for imagination and the live runtime.

A learned skill may carry more than the seven burst numbers:
- spec["offs"]: its own four footfall offsets (which legs move together), instead of its gait's;
- spec["mask"]: its own four leg-mask numbers;
- spec["dq"]: its own joint motion, K keyframes of the 12 action numbers (legs fl fr hl hr, each abduction hip knee)
  added to the network's action during the burst: zero at the switch and at the burst's end, keyframe i at
  T_b * i / (K + 1), straight lines between, the sum clipped to the action limit.
burst_cmd and resid_at are copies of tools/imagine_rec.burst_cmd and resid_at (tools/check_skill_motion.py checks they
agree), so a skill runs live exactly as it was imagined.
"""
import numpy as np

from legs_core import ACLIP
import rt_skills as K


def motion_key(spec, nd=9):
    """poolnums: every number imagination and the live runtime read from a skill to move the robot (the burst's
    command as burst_cmd builds it, the trigger, the burst length, the run-up speed and the joint motion),
    rounded. Two skills with the same key are one motion under two names, so their imagined checks pool."""
    def r(v):
        return round(float(v), nd)
    offs = spec.get("offs") or K.GAITS[spec["gait_b"]]
    mask = spec.get("mask") or (1.0, 1.0, 1.0, 1.0)
    dq = spec.get("dq")
    return (tuple(r(spec[k]) for k in ("v_b", "f_b", "duty_b", "swing_b", "d_trig", "T_b", "v_a")),
            tuple(r(v) for v in offs), tuple(r(v) for v in mask),
            None if dq is None else tuple(r(v) for v in np.asarray(dq, float).ravel()))


def burst_cmd(spec):
    """The 13-number command during the burst. For a skill with none of its own offsets or masks this is exactly
    rt_skills.cmd_of(gait_b, v_b, f_b, duty_b, swing_b)."""
    offs = spec.get("offs") or K.GAITS[spec["gait_b"]]
    mask = spec.get("mask") or (1.0, 1.0, 1.0, 1.0)
    return np.asarray([spec["v_b"], spec["f_b"], spec["duty_b"], spec["swing_b"], *offs, *mask, 0.0], np.float64)


def resid_at(spec, tb):
    """The skill's own joint motion tb seconds after the switch (12 action numbers), zero outside the burst; None when
    the skill has none."""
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


def with_resid(a, resid):
    """The network's action plus a skill's joint motion, clipped to the action limit (as imagined)."""
    if resid is None:
        return a
    return np.clip(a + resid, -ACLIP, ACLIP)
