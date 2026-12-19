"""The crawl rollout can run the controller a package ships, and when it does, it IS that controller.

MEASURED 2026-12-08 on 25 composed bodies at their own operating points (1200 steps): 22 were a CREDIBLE WALK
under ``crawl_gait_rollout`` and 8 under the exported ``GaitController`` driven by
``gene_build._run_exported_controller``. Two differences in the target law explained all of it, and neither was
visible to the verdict certificate, which compares the control-law NAME and the operating point:

* the shipped controller clamps every target to the joint's range, and about 5% of crawl targets (16% on the
  spider) ask a joint to go up to 1 rad past it; the rollout pressed those joints into their stops;
* the shipped controller is sampled at 50 Hz and held, the rollout recomputed the target every physics step.

``as_shipped=True`` makes the rollout execute the exported controller source at the export rate. These tests hold
it to the export harness bit for bit, so a tuner that uses it is tuning the program that ships, and hold the
package's own verification to the horizon the product judges a walk at.
"""
from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from virturoid.services import gene_build as GB  # noqa: E402
from virturoid.services.morph_policy import crawl_gait_rollout  # noqa: E402


@pytest.fixture(scope="module", params=["a simple four-legged walking robot", "a six-legged hexapod robot"])
def body(request):
    from virturoid.services.morphology_composer import compose_robot
    return compose_robot(request.param, llm=None, ensure_walkable=True)


def test_as_shipped_is_the_export_harness_bit_for_bit(body):
    r = crawl_gait_rollout(body, steps=800, record_qpos=True, return_control_plan=True, as_shipped=True)
    plan = r["control_plan"]
    assert plan["tuned_law"]["as_shipped"] is True and plan["tuned_law"]["hold_steps"] == 10
    e = GB._run_exported_controller(body, {"control_frequency_hz": 50.0, **plan}, GB._CRAWL_CONTROLLER_SOURCE,
                                    steps=800)
    assert len(r["qpos_frames"]) == len(e["qpos_frames"])
    assert all(np.array_equal(a, b) for a, b in zip(r["qpos_frames"], e["qpos_frames"]))
    assert r["forward"] == e["forward"]


def test_the_default_law_is_untouched_and_says_nothing_new(body):
    r = crawl_gait_rollout(body, steps=300, return_control_plan=True)
    assert "target_law" not in r and "tuned_law" not in r["control_plan"]


def test_as_shipped_rejects_inputs_the_shipped_controller_does_not_have(body):
    with pytest.raises(ValueError, match="steering"):
        crawl_gait_rollout(body, steps=50, as_shipped=True, turn_bias=0.2)
    with pytest.raises(ValueError, match="as_shipped"):
        crawl_gait_rollout(body, steps=50, control_hz=50.0)


def test_a_shipped_plan_is_verified_by_running_it(body):
    """``extract_crawl_gait_params`` may only call a plan a walk if the exported controller, run through the
    export harness, walks it, and the numbers it quotes must be that run's."""
    from virturoid.services.gait_flywheel import _SETTLE_STEPS
    from virturoid.services.morph_policy import extract_crawl_gait_params
    plan = extract_crawl_gait_params(body)
    if plan is None:
        pytest.skip("no crawl program walks this body as shipped")
    e = GB._run_exported_controller(body, {"control_frequency_hz": 50.0, **plan}, GB._CRAWL_CONTROLLER_SOURCE,
                                    steps=_SETTLE_STEPS)
    assert e["verdict"] == plan["sim_verdict"] and e["verdict"].startswith("CREDIBLE")
    assert e["forward"] == plan["sim_forward_m"]
    assert plan["verified_walk"] is True and plan["tuned_law"]["as_shipped"] is True


def test_a_package_is_verified_at_the_horizon_a_walk_is_judged_at():
    """It was 1200 steps (2.4 s), where the settling gate is off. MEASURED 2026-12-08 on the 32 corpus bodies: 12
    packages were verified there and 4 of them fell within 6 s. The composed hexapod's plan walks all 12 s."""
    from virturoid.services.gait_flywheel import _SETTLE_STEPS
    from virturoid.services.morph_policy import extract_crawl_gait_params
    from virturoid.services.morphology_composer import compose_robot
    hexapod = compose_robot("a six-legged hexapod robot", llm=None)
    plan = extract_crawl_gait_params(hexapod)
    assert plan is not None and plan["verified_walk"] is True
    v = GB._verify_exported_gait(hexapod, {"control_frequency_hz": float(GB._EXPORT_CONTROL_HZ), **plan},
                                 GB._CRAWL_CONTROLLER_SOURCE)
    assert v["measured_by"]["horizon_steps"] == _SETTLE_STEPS
    assert v["credible"] and v["forward_m"] == plan["sim_forward_m"]


def test_a_plan_that_rears_over_after_two_seconds_is_not_exported_as_a_walk():
    """The small composed quadruped's export-tuned plan is a CREDIBLE WALK over 1200 steps and rears over
    backwards at step 1596 (3.2 s). Judged where a walk is judged, there is no crawl program to ship."""
    from virturoid.services.morph_policy import extract_crawl_gait_params
    from virturoid.services.morphology_composer import compose_robot
    quad = compose_robot("a small four-legged robot", llm=None)
    assert extract_crawl_gait_params(quad, verify_steps=1200) is not None
    assert extract_crawl_gait_params(quad) is None


def test_the_fit_evaluates_the_shipped_controller(body):
    """``gait_search.evaluate_gait`` is the one door every fit, bank write, certificate and reward search goes
    through. It must run the program that ships: its forward travel is the shipped run's to the bit, and on this
    body the old law travels a different distance, so a path that leaked back to it would move this number."""
    from virturoid.services.gait_search import _clip, evaluate_gait
    p = _clip({"freq": 1.5, "hip_amp": 0.9, "knee_amp": 1.0, "kp": 32.0, "kd": 2.0})
    kw = dict(freq=p["freq"], hip_amp=p["hip_amp"], knee_amp=p["knee_amp"], kp=p["kp"], kd=p["kd"], record_qpos=True)
    shipped = crawl_gait_rollout(body, steps=600, as_shipped=True, **kw)
    old_law = crawl_gait_rollout(body, steps=600, **kw)
    assert shipped["forward"] != old_law["forward"]
    assert evaluate_gait(body, p, steps=600)["forward"] == shipped["forward"]


def test_every_rollout_a_fit_and_a_verify_run_is_the_shipped_controller(body, monkeypatch):
    """Not just the door: count every crawl rollout a whole per-body fit and the customer's verdict run, and
    require each to be the shipped controller."""
    from virturoid.services import ai_native_tools as AT
    from virturoid.services import morph_policy as MP
    from virturoid.services.gait_flywheel import fit_gait_for_body
    real, laws = MP.crawl_gait_rollout, []

    def recording(gene, **kw):
        laws.append(bool(kw.get("as_shipped", False)))
        return real(gene, **kw)
    monkeypatch.setattr(MP, "crawl_gait_rollout", recording)
    fit_gait_for_body(body, deploy_steps=600, search_steps=600, max_evals=4, warm_evals=2, generations=1, pop=4,
                      seed_restarts=1, bank=False)
    AT._honest_gait(body, steps=600)
    assert laws and all(laws), f"{laws.count(False)} of {len(laws)} rollouts ran the old law"
