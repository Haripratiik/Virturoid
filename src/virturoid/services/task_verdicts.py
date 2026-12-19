"""Task verdicts: which TASK a rollout performed, judged from physics, so "walk" and "run" are two tasks.

``gait_quality.classify`` answers one question: is this credible legged locomotion (upright, stepping, holding its
course, loaded feet planted). It does not say which gait. Neither does anything else the product has: the skill
library maps walk, trot, run, crawl and gallop to ONE task type, trains one policy for all five and scores it with
one number (forward speed while upright), so a request to run is served by the walking policy and the bank cannot
tell the two apart. A model that is meant to adapt from one task to another needs the tasks told apart first, by a
test as hard to game as the walking verdict.

THE TIMING THAT TELLS THEM APART, measured 2026-12-08 on the 42 credible walks the product fit adopted on the 32
corpus bodies (both crawl laws), from ``morph_policy._FootClearance.timing_disclosure``:

  * 21 never really leave the ground: at most 0.9% of the rollout airborne, at most 0.33 flights a second.
  * 9 bounce now and then: 1.6 to 3.8% airborne, 0.58 to 1.33 flights a second.
  * 2 sit between: 5.6 and 6.3% airborne, 1.7 flights a second.
  * 10 leave the ground over and over: 8.8 to 47.5% airborne, 3.0 to 8.75 flights a second, flights of 29 to
    54 ms on average. All ten pass ``classify`` as CREDIBLE WALK. Six of them also move fast for their size
    (Froude number 0.21 to 0.53: the short-legged hexapod, the heavy quadruped, the tiny hexapod, the four-legged
    walking robot); four bounce slowly (Froude 0.01 to 0.10: the giraffe, the eight-legged robot, the long-legged
    quad under the shipped law).

What did NOT work: duty factor. Biomechanics calls a gait a run once each foot is on the ground for less than half
its stride, and by the floor's contact forces every one of the 42 is below 0.5 (0.14 to 0.49), the scorpion's
0.07 m/s crawl included. Stride frequency from the step count does not work either (cadence over feet came out
0.3 to 3.2 times the controller's frequency), so nothing here reads a controller's own settings: every input is
defined the same way for the crawl, the recipe rollout, an exported program or a learned policy.

THE THRESHOLDS ARE PROVISIONAL. They sit in the gaps of that one measurement (no walk above 0.9% airborne, no
bouncer above 6.3%, no flight gait below 8.8%), and the Froude bar between a hop and a run is set at 0.2, below
the 0.5 at which animals change gait, because these bodies' fastest flight gaits reach 0.53. They are to be
re-checked against renders and against every new task's corpus, the way the walking verdict's were.
"""

from __future__ import annotations

#: At most this share of the rollout in flight and the body still counts as walking: the highest of the 21 walks
#: measured is 0.9%, the lowest bouncer 1.6%.
WALK_MAX_AIRBORNE = 0.012
#: A FLIGHT GAIT spends at least this share of the rollout in the air (the lowest of the ten measured is 8.8%, the
#: highest bouncer 6.3%) ...
FLIGHT_MIN_AIRBORNE = 0.075
#: ... and leaves the ground at least this often, so one jump, or a fall off a step, is not a gait.
FLIGHT_MIN_RATE = 1.0
#: A flight gait at or above this Froude number is a RUN; below it, a HOP (bouncing along slowly).
RUN_MIN_FROUDE = 0.2
_G = 9.81

TASKS = ("walk", "run", "hop")


def froude(r: dict) -> float | None:
    """``speed^2 / (g * stand_height_m)``: speed on the scale of the body's own height, so a mouse and a horse can
    be compared. ``None`` when the rollout did not report the trunk's height."""
    h = r.get("stand_height_m")
    if not h or float(h) <= 0.0:
        return None
    return float(r.get("speed", 0.0)) ** 2 / (_G * float(h))


def gait_style(r: dict) -> str | None:
    """``"walk"``, ``"bouncing"``, ``"hop"`` or ``"run"`` from the rollout's timing; ``None`` for a rollout that
    did not measure it (older stored dicts, a body with no feet). A style is a description of the timing only: it
    says nothing about whether the locomotion was credible, which is ``gait_quality.classify``'s question."""
    air = r.get("airborne_frac")
    if air is None:
        return None
    air = float(air)
    rate = float(r.get("flights_per_s", 0.0))
    if air <= WALK_MAX_AIRBORNE:
        return "walk"
    if air >= FLIGHT_MIN_AIRBORNE and rate >= FLIGHT_MIN_RATE:
        fr = froude(r)
        return "run" if fr is not None and fr >= RUN_MIN_FROUDE else "hop"
    return "bouncing"


def judge(r: dict, task: str) -> dict:
    """Did rollout ``r`` perform ``task``? ``{"task", "passed", "style", "locomotion", "froude", "reason"}``.

    A task passes only if the locomotion is credible (``classify``: every walking gate but the gait's timing) AND
    the timing is that task's. So a run that tipped, skated or circled fails as a run, and a credible walk fails as
    a run however fast it went."""
    from virturoid.services.gait_quality import classify

    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; known: {TASKS}")
    verdict = classify(r)
    style = gait_style(r)
    fr = froude(r)
    credible = verdict.startswith("CREDIBLE")
    passed = credible and style == task
    if not credible:
        reason = f"not credible locomotion: {verdict}"
    elif style is None:
        reason = "the rollout did not measure its gait timing"
    elif style == task:
        reason = f"credible {task}"
    else:
        reason = (f"credible locomotion, but a {style}: {100 * float(r.get('airborne_frac', 0.0)):.1f}% airborne, "
                  f"{float(r.get('flights_per_s', 0.0)):.2f} flights/s, Froude "
                  + (f"{fr:.2f}" if fr is not None else "unknown"))
    return {"task": task, "passed": bool(passed), "style": style, "locomotion": verdict,
            "froude": round(fr, 4) if fr is not None else None, "reason": reason}
