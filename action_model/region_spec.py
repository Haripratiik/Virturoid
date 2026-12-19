"""WORDS -> a TRAINING REWARD, through the same meaning table that judges every try (motion_bands).

A command's meanings intersect into one region of the motion vector (motion_bands.region: {key: (lo, hi)}). The
trainer cannot measure a 12 s motion vector while it trains, so each key is read from an ONLINE estimate the trainer
keeps per environment (exponential averages over about 1.5 s, leaky envelopes over about 4 s; train_body.py
computes them in the order of ONLINE below). The reward for a region is 1 - 4 tanh(d / 4), d the summed violation of
its constraints each in its own scale (the L1 distance from the estimates to the region), plus a bonus while every
constraint holds. Nothing here is written for one task: any set of meanings the table can express becomes a reward
the same way.

How each key is read online (the product's rule for the same quantity in brackets):
  per joint range / bent      leaky max minus leaky min of the angle (5th..95th percentile) / mean offset from stance
  per foot load               share of time the foot TOUCHES, h <= 0 (the floor pushing with 0.5% of body weight;
                              calib_touch.py: 99.5% per-foot agreement on a runner, 99.8% on a walker)
  per foot lift               leaky max of the foot's height, in leg lengths (95th percentile above its floor level)
  airborne_frac, flights/s    share of time no foot touches; flight onsets per second (the same, spells >= 0.02 s)
  duty_mean, step_rate        mean touch share; lift-offs per second per foot (cadence / 4)
  progress / travel / froude  12 s x the averaged velocity along / in the body's own heading frame; |v|^2 / (g h)
  yaw_rate                    averaged yaw rate, degrees a second
  pitch / roll range, bob     leaky envelopes of the trunk's pitch, roll (degrees) and height (leg lengths)
  credible, credible_any      the verdict's stepping and level gates: cadence >= 1 lift a second, |roll| <= 35 and
                              |pitch| <= 20 degrees (gait_quality _MIN_CADENCE, _CLEAN_ROLL_MAX, _CLEAN_PITCH_MAX);
                              upright, no skating and no fall are already in every reward
  pattern_<p>                 foot_pattern's rule on the pairs' touch correlations (diag, lat, fore at 0.5), and
                              every foot both lifts and lands
Keys with no online reading (sync_*) and the "unsupported" meaning raise: the reward is never silently partial.
"""
import motion_bands as MB

LEGS = ("fl", "fr", "hl", "hr")
JOINTS = ("abd", "hip", "knee")
ONLINE = (tuple(f"jr_{lg}_{j}" for lg in LEGS for j in JOINTS)
          + tuple(f"jb_{lg}_{j}" for lg in LEGS for j in JOINTS)
          + tuple(f"load_{lg}" for lg in LEGS) + tuple(f"lift_{lg}" for lg in LEGS)
          + tuple(f"act_{lg}" for lg in LEGS) + tuple(f"alone_{lg}" for lg in LEGS)
          + ("air", "flights", "duty", "steprate", "cadence", "liftrel", "progress", "travel", "froude", "yaw",
             "pitch", "roll", "pitchabs", "rollabs", "bob", "fmh", "lmr", "c_diag", "c_lat", "c_fore"))
# typical size of each estimate: the critic reads estimate / size (the policy never reads them)
FEAT_SCALE = {**{f"jr_{lg}_{j}": 30.0 for lg in LEGS for j in JOINTS},
              **{f"jb_{lg}_{j}": 20.0 for lg in LEGS for j in JOINTS},
              **{f"load_{lg}": 1.0 for lg in LEGS}, **{f"lift_{lg}": 0.2 for lg in LEGS},
              **{f"act_{lg}": 60.0 for lg in LEGS}, **{f"alone_{lg}": 1.0 for lg in LEGS},
              "air": 0.1, "flights": 2.0, "duty": 1.0, "steprate": 3.0, "cadence": 10.0, "liftrel": 0.2,
              "progress": 2.0, "travel": 2.0, "froude": 0.3, "yaw": 30.0, "pitch": 10.0, "roll": 10.0,
              "pitchabs": 10.0, "rollabs": 10.0, "bob": 0.1, "fmh": 0.5, "lmr": 0.5,
              "c_diag": 1.0, "c_lat": 1.0, "c_fore": 1.0}

DIRECT = {**{f"{lg}_{j}_range": f"jr_{lg}_{j}" for lg in LEGS for j in JOINTS},
          **{f"{lg}_{j}_bent": f"jb_{lg}_{j}" for lg in LEGS for j in JOINTS},
          **{f"{lg}_load": f"load_{lg}" for lg in LEGS}, **{f"{lg}_lift": f"lift_{lg}" for lg in LEGS},
          **{f"{lg}_activity": f"act_{lg}" for lg in LEGS}, **{f"{lg}_alone": f"alone_{lg}" for lg in LEGS},
          "airborne_frac": "air", "flights_per_s": "flights", "duty_mean": "duty", "step_rate": "steprate",
          "lift_rel": "liftrel", "forward_m": "progress", "progress_m": "progress", "travel_m": "travel",
          "froude": "froude", "froude_t": "froude", "yaw_rate": "yaw", "pitch_range": "pitch",
          "roll_range": "roll", "bob": "bob", "front_minus_hind": "fmh", "left_minus_right": "lmr"}
# the verdict's own thresholds (virturoid.services.gait_quality), copied so the kernel needs no product import
MIN_CADENCE, CLEAN_ROLL_MAX, CLEAN_PITCH_MAX = 1.0, 35.0, 20.0
CREDIBLE = {"cadence": (MIN_CADENCE, None), "rollabs": (None, CLEAN_ROLL_MAX), "pitchabs": (None, CLEAN_PITCH_MAX)}
IN_PHASE = 0.5                                   # foot_pattern.IN_PHASE
PATTERN = {"trot": {"c_diag": (IN_PHASE, None), "c_lat": (None, IN_PHASE), "c_fore": (None, IN_PHASE)},
           "pace": {"c_lat": (IN_PHASE, None), "c_diag": (None, IN_PHASE), "c_fore": (None, IN_PHASE)},
           "bound": {"c_fore": (IN_PHASE, None), "c_diag": (None, IN_PHASE), "c_lat": (None, IN_PHASE)},
           "pronk": {"c_diag": (IN_PHASE, None), "c_lat": (IN_PHASE, None), "c_fore": (IN_PHASE, None)},
           "walk": {"c_diag": (None, IN_PHASE), "c_lat": (None, IN_PHASE), "c_fore": (None, IN_PHASE)}}
LIFTS_AND_LANDS = {f"load_{lg}": (0.05, 0.95) for lg in LEGS}
DERIVED_SCALE = {"cadence": 0.5, "rollabs": 5.0, "pitchabs": 5.0, "c_diag": 0.25, "c_lat": 0.25, "c_fore": 0.25,
                 **{f"load_{lg}": 0.2 for lg in LEGS}}
BIG = 1e9


def _merge(out, name, lo, hi, scale):
    olo, ohi, osc = out.get(name, (None, None, scale))
    lo2 = lo if olo is None else (olo if lo is None else max(lo, olo))
    hi2 = hi if ohi is None else (ohi if hi is None else min(hi, ohi))
    out[name] = (lo2, hi2, min(scale, osc))


def constraints(meanings):
    """{online name: (lo, hi, scale)} for a set of meanings (motion_bands ids)."""
    if "unsupported" in meanings:
        raise ValueError("the words ask for something the meaning table cannot express")
    out = {}
    for key, (lo, hi) in MB.region(meanings).items():
        if key in DIRECT:
            sc = MB.SCALE.get(key, 10.0 if key.endswith(("_range", "_bent")) else 1.0)
            _merge(out, DIRECT[key], lo, hi, sc)
        elif key in ("credible", "credible_any"):
            assert lo is not None and lo > 0.0 and hi is None, (key, lo, hi)
            for n, (a, b) in CREDIBLE.items():
                _merge(out, n, a, b, DERIVED_SCALE[n])
        elif key.startswith("pattern_"):
            assert lo is not None and lo > 0.0 and hi is None, (key, lo, hi)
            for n, (a, b) in {**PATTERN[key.removeprefix("pattern_")], **LIFTS_AND_LANDS}.items():
                _merge(out, n, a, b, DERIVED_SCALE[n])
        else:
            raise ValueError(f"no online reading of {key}")
    return out


def spec(meanings):
    """The trainer's form: index into ONLINE, lower and upper bound (+-1e9 for none), scale, and names."""
    c = constraints(meanings)
    names = sorted(c)
    return {"meanings": sorted(meanings), "names": names, "idx": [ONLINE.index(n) for n in names],
            "lo": [-BIG if c[n][0] is None else float(c[n][0]) for n in names],
            "hi": [BIG if c[n][1] is None else float(c[n][1]) for n in names],
            "scale": [float(c[n][2]) for n in names]}



# ---- the words as a policy's INPUT (a prompt): one fixed-length vector per set of meanings ----
PROMPT_DIM = 2 * len(ONLINE)
PROMPT_OPEN = 6.0                      # an open side reads as -6 / +6; a bound itself is clipped to +-5
PATTERN_GAIT = {"pat_trot": "trot", "pat_pace": "pace", "pat_bound": "bound", "pat_pronk": "pronk", "pat_walk": "walk"}


def conflicted(meanings):
    """True when the meanings bound one estimate to an empty or zero-width range (no motion can hold them all)."""
    return any(lo is not None and hi is not None and lo >= hi for lo, hi, _ in constraints(meanings).values())


def prompt_vec(meanings):
    """The words as a policy reads them: for every online estimate, its lower and upper bound in that estimate's own
    size (FEAT_SCALE), clipped to +-5, an open side -6 or +6. Meanings that bound the same estimates alike give nearby
    vectors ("fast" and "very fast" share a side), so similar words read as similar inputs."""
    c = constraints(meanings)
    out = []
    for n in ONLINE:
        lo, hi, _ = c.get(n, (None, None, None))
        out.append(-PROMPT_OPEN if lo is None else max(-5.0, min(5.0, lo / FEAT_SCALE[n])))
        out.append(PROMPT_OPEN if hi is None else max(-5.0, min(5.0, hi / FEAT_SCALE[n])))
    return out


def prompt_gait(meanings):
    """The clock's per-leg offsets the words imply: their footfall pattern, else trot's."""
    for m in sorted(meanings):
        if m in PATTERN_GAIT:
            return PATTERN_GAIT[m]
    return "trot"


def prompt_box(meanings):
    """The command box (v, f, duty, swing, yaw) a prompt is trained at. The clock's frequency is drawn within the step
    rate the words allow and the duty knob within their duty range (each is the same quantity the words bound); speed,
    swing and yaw are left uninformative (the prompt carries what the words say about them)."""
    c = constraints(meanings)

    def within(name, lo0, hi0, dflt):
        if name not in c:
            return list(dflt)
        lo, hi, _ = c[name]
        a, b = (lo0 if lo is None else max(lo0, lo)), (hi0 if hi is None else min(hi0, hi))
        return [a, b] if a < b else list(dflt)
    return {"v": [0.0, 0.4], "f": within("steprate", 1.0, 4.5, (1.5, 3.5)),
            "duty": within("duty", 0.25, 0.85, (0.35, 0.75)), "swing": [0.08, 0.25], "yaw": [0.0, 0.0]}


def prompt_centre(meanings):
    """The command a prompt is tested at: the centre of its box (v, f, duty, swing; yaw 0)."""
    b = prompt_box(meanings)
    return [round((b[k][0] + b[k][1]) / 2.0, 4) for k in ("v", "f", "duty", "swing")]

if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(spec(sys.argv[1].split(",")), indent=1))
