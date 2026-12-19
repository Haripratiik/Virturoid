"""WHICH FEET MOVE TOGETHER, measured, so a caption or a check never takes a gait's pattern from
the command it was given.

The input is the product's own per-foot LOADED state (``morph_policy._FootClearance``: the floor carries at least
its share of the body's weight on that foot), sampled as for the skid and the gait timing. Feet are named by where
they sit on the trunk at the start (front or hind, left or right), not by the trainer's leg order.

Decided from the correlation between the loaded signals of each pair of feet after the first second:
  diag = mean of corr(FL, HR) and corr(FR, HL); lat = corr(FL, HL), corr(FR, HR); fore = corr(FL, FR), corr(HL, HR)
  pronk  all three pairings at least 0.5
  trot   diag at least 0.5, the other two below it and below 0.5    (pace: lat; bound: fore)
  walk   no pairing reaches 0.5 (the feet do not move in pairs)
  unclear otherwise, or when a foot never lifts or never lands (no correlation)
On ideal patterns (``selftest``) every gait at duty 0.35 to 0.80 is named right: an in-phase pair correlates at
1.0, a half-cycle pair at -0.33 to -1.0, a quarter-cycle pair (the walk) at -0.33 to 0.2.
"""
import math

import numpy as np

NAMES = ("FL", "FR", "HL", "HR")
PAIRS = {"diag": (("FL", "HR"), ("FR", "HL")), "lat": (("FL", "HL"), ("FR", "HR")),
         "fore": (("FL", "FR"), ("HL", "HR"))}
GAIT_OF = {"diag": "trot", "lat": "pace", "fore": "bound"}
IN_PHASE = 0.5
SETTLE_S = 1.0


def stations(m, d, feet):
    """Map the recorder's foot index to FL/FR/HL/HR from where each foot's geoms sit relative to the trunk, in the
    trunk's HEADING frame. World axes are right only for a body facing +x: a continued segment starts wherever the last
    one left it, and after a walk and a run world axes gave two feet the same name (pattern read "unclear")."""
    leg_of = np.asarray(feet._leg_of)
    out = {}
    x0, y0 = float(d.qpos[0]), float(d.qpos[1])
    w, qx, qy, qz = (float(v) for v in d.qpos[3:7])
    yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))   # eval_policy's heading convention
    c, s = math.cos(yaw), math.sin(yaw)
    for i in range(feet.n):
        g = np.flatnonzero(leg_of == i)
        p = d.geom_xpos[g].mean(axis=0)
        dx, dy = p[0] - x0, p[1] - y0
        out[i] = ("F" if c * dx + s * dy > 0 else "H") + ("L" if -s * dx + c * dy > 0 else "R")
    return out


def classify(on, names, dt):
    """``on``: (samples, feet) 0/1 loaded; ``names``: foot index -> FL/FR/HL/HR; ``dt``: seconds per sample."""
    on = np.asarray(on, float)
    if on.ndim != 2 or on.shape[1] != 4 or sorted(names.values()) != sorted(NAMES):
        return {"pattern": "unclear", "pattern_corr": None, "pattern_why": "not four feet at four corners"}
    on = on[int(round(SETTLE_S / dt)):]
    if len(on) < 20:
        return {"pattern": "unclear", "pattern_corr": None, "pattern_why": "too short (it fell)"}
    col = {names[i]: on[:, i] for i in range(4)}
    sd = {k: float(v.std()) for k, v in col.items()}
    if min(sd.values()) < 1e-6:
        return {"pattern": "unclear", "pattern_corr": None, "pattern_why": "a foot never lifts or never lands"}
    c = {}
    for k, prs in PAIRS.items():
        c[k] = round(float(np.mean([np.corrcoef(col[a], col[b])[0, 1] for a, b in prs])), 3)
    hi = [k for k, v in c.items() if v >= IN_PHASE]
    if len(hi) == 3:
        pat = "pronk"
    elif len(hi) == 1:
        pat = GAIT_OF[hi[0]]
    elif not hi:
        pat = "walk"
    else:
        pat = "unclear"
    return {"pattern": pat, "pattern_corr": c}


def selftest():
    """Ideal loaded signals for every gait, duty 0.35 to 0.80, 2 Hz, 12 s at the skid's 0.01 s samples."""
    import legs_core as LC
    names = dict(enumerate(NAMES))                       # the trainer's leg order is FL, FR, HL, HR
    t = np.arange(0, 12, 0.01)
    bad = []
    for gait, off in LC.GAITS.items():
        want = {"walk": "walk", "trot": "trot", "pace": "pace", "bound": "bound", "pronk": "pronk"}[gait]
        for duty in (0.35, 0.45, 0.55, 0.65, 0.75, 0.8):
            ph = (2.0 * t[:, None] + np.asarray(off)[None, :]) % 1.0
            on = (ph < duty).astype(float)
            got = classify(on, names, 0.01)
            if got["pattern"] != want:
                bad.append((gait, duty, got))
    return bad


if __name__ == "__main__":
    import json
    b = selftest()
    print("selftest:", "all named right" if not b else json.dumps(b, indent=1))
