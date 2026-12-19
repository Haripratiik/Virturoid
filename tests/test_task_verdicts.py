"""Walking and running are two tasks, told apart by physics.

MEASURED 2026-12-08 (see ``services/task_verdicts.py``): of the 42 credible walks the product fit adopted on the
corpus bodies, ten leave the ground over and over (8.8 to 47.5% of the rollout airborne) and still read CREDIBLE
WALK, and the skill library served "run" with the walking policy. The gait's timing is now measured from the floor's
contact forces (``morph_policy._FootClearance.timing_disclosure``) and ``task_verdicts.judge`` says which task a
rollout performed.
"""
from __future__ import annotations

import math

import pytest

from virturoid.services.task_verdicts import (
    FLIGHT_MIN_AIRBORNE,
    RUN_MIN_FROUDE,
    WALK_MAX_AIRBORNE,
    froude,
    gait_style,
    judge,
)

mujoco = pytest.importorskip("mujoco")


def _credible(**timing) -> dict:
    r = {"survived": True, "upright_frac": 0.95, "height_ratio": 0.95, "cadence": 4.0, "support_frac": 0.6,
         "forward": 2.0, "speed": 0.5, "stand_height_m": 0.2}
    r.update(timing)
    return r


def test_the_style_comes_from_flight_time_rate_and_froude():
    assert gait_style(_credible()) is None                                  # a dict that never measured it
    assert gait_style(_credible(airborne_frac=0.004, flights_per_s=0.2)) == "walk"
    assert gait_style(_credible(airborne_frac=0.03, flights_per_s=1.0)) == "bouncing"
    fast = _credible(airborne_frac=0.3, flights_per_s=6.0, speed=0.9)       # Froude 0.81 / 2 = 0.41
    slow = _credible(airborne_frac=0.3, flights_per_s=6.0, speed=0.1)
    assert froude(fast) == pytest.approx(0.9 ** 2 / (9.81 * 0.2))
    assert gait_style(fast) == "run" and gait_style(slow) == "hop"
    one_jump = _credible(airborne_frac=0.2, flights_per_s=0.5, speed=0.9)  # in the air a lot, but once
    assert gait_style(one_jump) == "bouncing"
    assert WALK_MAX_AIRBORNE < FLIGHT_MIN_AIRBORNE and RUN_MIN_FROUDE > 0


def test_a_task_passes_only_when_the_locomotion_is_credible_and_the_timing_is_the_tasks():
    run = _credible(airborne_frac=0.3, flights_per_s=6.0, speed=0.9)
    assert judge(run, "run")["passed"] and not judge(run, "walk")["passed"]
    assert "a run" in judge(run, "walk")["reason"]
    hop = dict(run, speed=0.1)                                               # Froude 0.005
    assert judge(hop, "hop")["passed"] and not judge(hop, "run")["passed"]
    fell = dict(run, survived=False, height_ratio=0.3)
    j = judge(fell, "run")
    assert not j["passed"] and j["reason"].startswith("not credible locomotion")
    skated = dict(run, foot_skid=[0.7, 0.0], foot_skid_max=0.7)
    assert not judge(skated, "run")["passed"]
    assert not judge(_credible(), "walk")["passed"]                          # unmeasured is never a pass
    with pytest.raises(ValueError):
        judge(run, "gallop")


def test_a_box_dropped_20_cm_is_in_the_air_for_the_time_free_fall_takes():
    """The flight measurement against physics with a known answer: one flight of sqrt(2h/g)."""
    from virturoid.services import morph_policy as MP
    xml = """<mujoco><option timestep="0.002"/><worldbody>
      <geom name="floor" type="plane" size="5 5 0.1"/>
      <body name="box" pos="0 0 0.25"><freejoint/><geom type="box" size="0.1 0.1 0.05" mass="2"/></body>
    </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    feet = MP._FootClearance(model, data, [], [])
    feet.begin_skid()
    for _ in range(500):                                                    # 1.0 s
        mujoco.mj_step(model, data)
        feet.note_skid(data, model.opt.timestep, data.qpos[0], data.qpos[1], data.qpos[2])
    t = feet.timing_disclosure()
    fall = math.sqrt(2 * 0.2 / 9.81)                                        # bottom face starts 0.20 m up
    assert t["flights_per_s"] == pytest.approx(1.0, abs=0.01)               # one flight in one second
    assert t["airborne_frac"] == pytest.approx(fall, abs=0.02)              # 0.202 s of it in the air
    assert t["stand_height_m"] == pytest.approx(0.05, abs=0.01)             # then resting on its half-height


@pytest.fixture(scope="module")
def default_gait_rollouts():
    from virturoid.services import morph_policy as MP
    from virturoid.services.gait_flywheel import _DEFAULT_GAIT, _SETTLE_STEPS
    from virturoid.services.morphology_composer import compose_robot
    return {label: MP.crawl_gait_rollout(compose_robot(label, llm=None), steps=_SETTLE_STEPS, record_qpos=True,
                                         **_DEFAULT_GAIT)
            for label in ("a large hexapod robot", "a hexapod with short legs")}


def test_the_same_controller_walks_one_hexapod_and_runs_the_other(default_gait_rollouts):
    walker = default_gait_rollouts["a large hexapod robot"]
    runner = default_gait_rollouts["a hexapod with short legs"]
    assert judge(walker, "walk")["passed"], judge(walker, "walk")
    assert not judge(walker, "run")["passed"]
    assert judge(runner, "run")["passed"], judge(runner, "run")
    assert not judge(runner, "walk")["passed"]
    assert walker["airborne_frac"] < WALK_MAX_AIRBORNE < FLIGHT_MIN_AIRBORNE < runner["airborne_frac"]
    # Both read CREDIBLE WALK to the product's own locomotion verdict, which is why the timing had to be measured.
    from virturoid.services.gait_quality import classify
    assert classify(walker) == classify(runner) == "CREDIBLE WALK"
