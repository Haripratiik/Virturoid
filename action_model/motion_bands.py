"""The MEANINGS a legged command can carry, each a range on the measured motion vector (motion_vec.KEYS).
A command means a set of these; a motion satisfies it when every range holds. Groups marked exclusive hold at most
one meaning at a time (a speed is slow OR fast). The same table judges every try, captions every banked motion, and is
what the independent test author labelled commands with (by id and meaning, never by wording).
"""
import os

import numpy as np

LEG_NAME = {"fl": "front left", "fr": "front right", "hl": "hind left", "hr": "hind right"}

# id: (group, exclusive, meaning in plain words, ranges)
BANDS = {
    # how far and how fast the body travels
    "travels": ("travel", False, "moves along the ground as credible locomotion (at least 0.3 m in 12 s, judged a "
                "real gait by the product)", {"forward_m": (0.3, None), "credible": (0.5, None)}),
    "stays_put": ("travel", False, "stays in place (travels less than 0.3 m in 12 s)", {"forward_m": (-0.3, 0.3)}),
    "backwards": ("travel", False, "moves backwards (at least 0.3 m)", {"forward_m": (None, -0.3)}),
    "slow": ("speed", True, "slow (Froude number below 0.03)", {"froude": (None, 0.03), "forward_m": (0.3, None)}),
    "medium": ("speed", True, "medium pace (Froude 0.03 to 0.09)", {"froude": (0.03, 0.09)}),
    "fast": ("speed", True, "fast, brisk but not all out (Froude 0.09 to 0.2)", {"froude": (0.09, 0.2)}),
    "very_fast": ("speed", True, "very fast, a full run (Froude 0.2 or more)", {"froude": (0.2, None)}),
    # flight
    "grounded": ("flight", True, "never leaves the ground (all four feet up less than 1.2% of the time)",
                 {"airborne_frac": (None, 0.012)}),
    "bouncy": ("flight", True, "leaves the ground now and then (1.2% to 7.5% of the time)",
               {"airborne_frac": (0.012, 0.075)}),
    "flight": ("flight", True, "leaves the ground between steps (7.5% or more, at least one flight per second)",
               {"airborne_frac": (0.075, None), "flights_per_s": (1.0, None)}),
    # share of the stride each foot is down
    "duty_high": ("duty", True, "feet down most of the time (each foot down 70% or more of its stride)",
                  {"duty_mean": (0.7, None)}),
    "duty_mid": ("duty", True, "feet down a bit more than half the time (50% to 70%)", {"duty_mean": (0.5, 0.7)}),
    "duty_low": ("duty", True, "feet down less than half the time (under 50%)", {"duty_mean": (None, 0.5)}),
    # step rate (steps per second per foot)
    "steps_slow": ("steps", True, "slow, long steps (under 2 steps a second per foot)", {"step_rate": (None, 2.0)}),
    "steps_quick": ("steps", True, "quick steps (2 to 3 a second per foot)", {"step_rate": (2.0, 3.0)}),
    "steps_very_quick": ("steps", True, "very quick, short steps (3 or more a second per foot)",
                         {"step_rate": (3.0, None)}),
    # how high the feet rise (in leg lengths)
    "feet_low": ("height", True, "low steps, feet barely clear the ground (under 0.12 leg lengths)",
                 {"lift_rel": (None, 0.12)}),
    "feet_high": ("height", True, "high steps (0.12 to 0.25 leg lengths)", {"lift_rel": (0.12, 0.25)}),
    "feet_very_high": ("height", True, "very high steps, knees pulled up (0.25 leg lengths or more)",
                       {"lift_rel": (0.25, None)}),
    # which feet land together (the product's footfall reading)
    "pat_trot": ("pattern", True, "diagonal feet together (a trot)", {"pattern_trot": (0.5, None)}),
    "pat_pace": ("pattern", True, "same-side feet together (a pace)", {"pattern_pace": (0.5, None)}),
    "pat_bound": ("pattern", True, "front feet together and hind feet together (a bound)",
                  {"pattern_bound": (0.5, None)}),
    "pat_walk": ("pattern", True, "one foot at a time, four beats (a walk footfall)", {"pattern_walk": (0.5, None)}),
    "pat_pronk": ("pattern", True, "all four feet together (a pronk)", {"pattern_pronk": (0.5, None)}),
    # the body
    "level": ("pitch", False, "the body stays level (pitches and rolls less than 5 degrees)",
              {"pitch_range": (None, 5.0), "roll_range": (None, 5.0)}),
    "rocks": ("pitch", False, "the body rocks nose to tail (pitch swings 8 degrees or more)", {"pitch_range": (8.0, None)}),
    "sways": ("roll", False, "the body rolls side to side (8 degrees or more)", {"roll_range": (8.0, None)}),
    "bob_big": ("bob", True, "the body bounces up and down a lot (height swings 0.10 leg lengths or more)",
                {"bob": (0.10, None)}),
    "bob_small": ("bob", True, "the body glides, hardly bobbing (height swings under 0.04 leg lengths)",
                  {"bob": (None, 0.04)}),
    "straight": ("turn", True, "goes straight (turns less than 5 degrees a second)", {"yaw_rate": (-5.0, 5.0)}),
    "turn_left": ("turn", True, "turns left (10 degrees a second or more)", {"yaw_rate": (10.0, None)}),
    "turn_right": ("turn", True, "turns right (10 degrees a second or more)", {"yaw_rate": (None, -10.0)}),
    "front_work": ("effort", True, "the front legs do most of the moving", {"front_minus_hind": (0.15, None)}),
    "hind_work": ("effort", True, "the hind legs do most of the moving", {"front_minus_hind": (None, -0.15)}),
}
for _lg, _nm in LEG_NAME.items():
    # fixed before the test set was read: the other three feet must each bear at least 0.3 more of the time than this
    # one, so a trot (every foot up about half the time) is not "lifting the front left leg"
    BANDS[f"lift_{_lg}"] = ("leg_" + _lg, False, f"lifts the {_nm} leg (its foot down half the time or less, rising "
                            f"0.15 leg lengths or more, the other feet bearing clearly more)",
                            {f"{_lg}_load": (None, 0.5), f"{_lg}_lift": (0.15, None), f"{_lg}_alone": (0.3, None)})
    BANDS[f"plant_{_lg}"] = ("leg_" + _lg, False, f"keeps the {_nm} foot planted (down 90% of the time or more)",
                             {f"{_lg}_load": (0.9, None)})
# a meaning outside this inventory (standing on two legs, jumping over something, sitting): never satisfiable
if os.environ.get("VRT_TRAVEL_FRAME") == "1":
    # travel and speed in the body's own frame of travel (motion_vec.travel_frame): the same words, now true of a body
    # that curves or backs up; "travels" is any direction (a command that wants reverse says "backwards" too)
    BANDS.update({
        "travels": ("travel", False, BANDS["travels"][2], {"travel_m": (0.3, None), "credible_any": (0.5, None)}),
        "stays_put": ("travel", False, BANDS["stays_put"][2], {"travel_m": (None, 0.3)}),
        "backwards": ("travel", False, BANDS["backwards"][2], {"progress_m": (None, -0.3)}),
        "slow": ("speed", True, BANDS["slow"][2], {"froude_t": (None, 0.03), "travel_m": (0.3, None)}),
        "medium": ("speed", True, BANDS["medium"][2], {"froude_t": (0.03, 0.09)}),
        "fast": ("speed", True, BANDS["fast"][2], {"froude_t": (0.09, 0.2)}),
        "very_fast": ("speed", True, BANDS["very_fast"][2], {"froude_t": (0.2, None)}),
    })
if os.environ.get("VRT_JOINT_WORDS") == "1":
    # words about the joints themselves (added 2026-12-10, before the second held-out suite was written): how far each
    # hip swings through a stride and how far each knee bends, read from the per-joint ranges of the motion vector.
    # Thresholds from the practice motions that travel credibly: every hip 40+ degrees 19% of them, 20- degrees 8%,
    # every knee 25- degrees 9%. The v2 descriptions say what the travel-frame meanings measure.
    _g, _x, _, _r = BANDS["steps_slow"]
    BANDS["steps_slow"] = (_g, _x, "slow steps (under 2 steps a second per foot)", _r)
    BANDS["long_strides"] = ("stride", True, "long, reaching strides (every hip swings through 40 degrees or more)",
                             {f"{lg}_hip_range": (40.0, None) for lg in LEG_NAME})
    BANDS["short_strides"] = ("stride", True, "short strides (every hip swings through 20 degrees or less)",
                              {f"{lg}_hip_range": (None, 20.0) for lg in LEG_NAME})
    BANDS["stiff_legs"] = ("knees", False, "stiff legs (every knee bends through 25 degrees or less)",
                           {f"{lg}_knee_range": (None, 25.0) for lg in LEG_NAME})
    if os.environ.get("VRT_TRAVEL_FRAME") == "1":
        for _b, _d in (("travels", "moves along the ground, in any direction, as credible locomotion (at least 0.3 m "
                                   "along its own path in 12 s, judged a real gait by the product; curving counts)"),
                       ("backwards", "moves tail first (at least 0.3 m backwards along its own heading)"),
                       ("stays_put", "stays in place (less than 0.3 m along its own path in 12 s)")):
            BANDS[_b] = (BANDS[_b][0], BANDS[_b][1], _d, BANDS[_b][3])
BANDS["unsupported"] = ("unsupported", False, "something this inventory cannot express (for example stand on the hind "
                        "legs, sit, lie down, jump over an obstacle, wag)", {"__never__": (1.0, None)})

GROUPS = sorted({g for g, *_ in BANDS.values()})
# VRT_HEAD_FIRST=1 (with the travel frame, added 2026-12-10 before the second held-out suite was read or run): words
# that ask for locomotion and do not say backwards mean head first, so "travels" without "backwards" also needs
# progress along the body's own heading; travel in any direction no longer meets "walk to the door".
HEAD_FIRST = os.environ.get("VRT_HEAD_FIRST") == "1" and os.environ.get("VRT_TRAVEL_FRAME") == "1"
HEAD_FIRST_RANGE = ("progress_m", (0.3, None))


def head_first(bands):
    return HEAD_FIRST and "travels" in bands and "backwards" not in bands


def region(bands):
    """Intersect the ranges of a set of band ids into one region {key: (lo, hi)}."""
    reg = {}
    for b in list(bands) + (["__head_first__"] if head_first(bands) else []):
        if b == "__head_first__":
            k, (lo, hi) = HEAD_FIRST_RANGE
            olo, ohi = reg.get(k, (None, None))
            reg[k] = (lo if olo is None else max(lo, olo), ohi)
            continue
        for k, (lo, hi) in BANDS[b][3].items():
            olo, ohi = reg.get(k, (None, None))
            lo2 = lo if olo is None else (olo if lo is None else max(lo, olo))
            hi2 = hi if ohi is None else (ohi if hi is None else min(hi, ohi))
            reg[k] = (lo2, hi2)
    return reg


def band_holds(b, v):
    for k, (lo, hi) in BANDS[b][3].items():
        x = v.get(k)
        if x is None:
            return False
        if lo is not None and x < lo:
            return False
        if hi is not None and x > hi:
            return False
    return True


def _head_first_ok(v):
    k, (lo, _) = HEAD_FIRST_RANGE
    return v.get(k) is not None and v[k] >= lo


def holds(bands, v):
    """Every meaning holds for motion vector ``v`` (a dict over motion_vec.KEYS)."""
    return all(band_holds(b, v) for b in bands) and (not head_first(bands) or _head_first_ok(v))


def missed(bands, v):
    return [b for b in bands if not band_holds(b, v)] + (["head_first"] if head_first(bands) and not _head_first_ok(v)
                                                          else [])


def caption(v):
    """The meanings a measured motion satisfies (the words banked with it)."""
    return [b for b in BANDS if b != "unsupported" and band_holds(b, v)]


def caption_text(v):
    return ". ".join(BANDS[b][2].split(" (")[0] for b in caption(v)) + "."


def shortfall(reg, mu, sd=None, bold=0.0):
    """Distance of motion vectors ``mu`` (n, len(KEYS) array) from a region, each key in its own scale."""
    from motion_vec import KEYS
    mu = np.atleast_2d(mu)
    sd = np.zeros_like(mu) if sd is None else np.atleast_2d(sd)
    out = np.zeros(len(mu))
    for k, (lo, hi) in reg.items():
        if k not in KEYS:
            out += 10.0
            continue
        j = KEYS.index(k)
        sc = SCALE.get(k, 1.0)
        if lo is not None:
            out += np.maximum(0.0, lo - (mu[:, j] + bold * sd[:, j])) / sc
        if hi is not None:
            out += np.maximum(0.0, (mu[:, j] - bold * sd[:, j]) - hi) / sc
    return out


def p_region(reg, mu, sd):
    """Probability that each imagined motion lands inside the region (keys independent, Gaussian doubt)."""
    from scipy.stats import norm
    from motion_vec import KEYS
    mu, sd = np.atleast_2d(mu), np.atleast_2d(sd)
    P = np.ones(len(mu))
    for k, (lo, hi) in reg.items():
        if k not in KEYS:
            return np.zeros(len(mu))
        j = KEYS.index(k)
        s_ = np.maximum(sd[:, j], 1e-6)
        up = norm.cdf((hi - mu[:, j]) / s_) if hi is not None else 1.0
        dn = norm.cdf((lo - mu[:, j]) / s_) if lo is not None else 0.0
        P = P * np.clip(up - dn, 0.0, 1.0)
    return P


# the scale of one unit of shortfall per key (roughly a band's width)
SCALE = {"froude": 0.05, "airborne_frac": 0.04, "flights_per_s": 1.0, "duty_mean": 0.1, "step_rate": 0.5,
         "lift_rel": 0.05, "forward_m": 0.5, "credible": 0.5, "pitch_range": 3.0, "roll_range": 3.0, "bob": 0.03,
         "yaw_rate": 5.0, "front_minus_hind": 0.1, "left_minus_right": 0.1,
         "progress_m": 0.5, "travel_m": 0.5, "froude_t": 0.05, "credible_any": 0.5,
         **{f"pattern_{p}": 0.5 for p in ("trot", "pace", "bound", "walk", "pronk")},
         **{f"{lg}_load": 0.2 for lg in LEG_NAME}, **{f"{lg}_lift": 0.05 for lg in LEG_NAME}, **{f"{lg}_alone": 0.2 for lg in LEG_NAME}}
if os.environ.get("VRT_JOINT_WORDS") == "1":
    SCALE.update({**{f"{lg}_hip_range": 10.0 for lg in LEG_NAME}, **{f"{lg}_knee_range": 10.0 for lg in LEG_NAME}})
