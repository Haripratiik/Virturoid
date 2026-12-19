"""A walk whose loaded feet slide along the floor is not a walk.

MEASURED 2026-12-08 (see ``gait_quality._MAX_FOOT_SKID``): the product fit, run on the 32 corpus bodies under both
crawl laws, adopted 42 walks that every other gate passed, and two of them skated. The long-legged quad at the
shipped default gait paddles: its front feet slide back further than the body travels while they carry weight,
and its hind feet are dragged forward. ``morph_policy._FootClearance`` now measures each foot's skid with the
audit's own instrument, and ``classify`` refuses a walk once a loaded foot has slid half as far as the body went.
"""
from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from virturoid.services import gene_build as GB  # noqa: E402
from virturoid.services import morph_policy as MP  # noqa: E402
from virturoid.services.gait_flywheel import _DEFAULT_GAIT, _SETTLE_STEPS  # noqa: E402
from virturoid.services.gait_quality import _MAX_FOOT_SKID, classify  # noqa: E402


def _walk(**extra) -> dict:
    r = {"survived": True, "upright_frac": 0.95, "height_ratio": 0.95, "cadence": 4.0, "support_frac": 0.8,
         "forward": 2.0}
    r.update(extra)
    return r


def test_a_foot_that_slides_half_the_travel_is_refused():
    assert classify(_walk()) == "CREDIBLE WALK"                   # a stored dict that never measured the skid
    assert classify(_walk(foot_skid=[-0.1, 0.2, 0.05, 0.0], foot_skid_max=0.2)) == "CREDIBLE WALK"
    v = classify(_walk(foot_skid=[-0.6, -0.1, 0.3, 0.0], foot_skid_max=0.6))
    assert v.startswith("SKATES") and "foot 0 slid back 60%" in v
    at_bar = classify(_walk(foot_skid=[0.0, _MAX_FOOT_SKID], foot_skid_max=_MAX_FOOT_SKID))
    assert at_bar.startswith("SKATES") and "slid forward" in at_bar


def test_a_fall_is_still_a_fall_whatever_the_feet_did():
    assert not classify(_walk(survived=False, height_ratio=0.3, foot_skid=[0.9], foot_skid_max=0.9)).startswith(
        ("SKATES", "CREDIBLE"))


@pytest.fixture(scope="module")
def long_legs():
    from virturoid.services.morphology_composer import compose_robot
    return compose_robot("a four-legged robot with long legs", llm=None)


def test_the_long_legged_quad_skates_at_the_default_gait(long_legs):
    r = MP.crawl_gait_rollout(long_legs, steps=_SETTLE_STEPS, record_qpos=True, **_DEFAULT_GAIT)
    front, hind = r["foot_skid"][:2], r["foot_skid"][2:]
    assert all(s < -1.0 for s in front)                           # pushed back further than the body went
    assert all(s > 0.5 for s in hind)                             # dragged forward
    assert classify(r).startswith("SKATES")
    # Every other gate passes it: before the skid was measured this read as a walk.
    unmeasured = {k: v for k, v in r.items() if not k.startswith("foot_skid")}
    assert classify(unmeasured) == "CREDIBLE WALK"


def test_a_hexapod_that_steps_is_still_a_walk():
    from virturoid.services.morphology_composer import compose_robot
    hexapod = compose_robot("a six-legged hexapod robot", llm=None)
    r = MP.crawl_gait_rollout(hexapod, steps=_SETTLE_STEPS, record_qpos=True, **_DEFAULT_GAIT)
    assert classify(r) == "CREDIBLE WALK"
    assert r["foot_skid_max"] < 0.15


def test_measuring_the_skid_changes_nothing_it_measures(long_legs, monkeypatch):
    r = MP.crawl_gait_rollout(long_legs, steps=1500, record_qpos=True, **_DEFAULT_GAIT)
    monkeypatch.setattr(MP._FootClearance, "note_skid", lambda self, *a: None)
    q = MP.crawl_gait_rollout(long_legs, steps=1500, record_qpos=True, **_DEFAULT_GAIT)
    assert "foot_skid" in r and "foot_skid" not in q
    assert len(r["qpos_frames"]) == len(q["qpos_frames"])
    assert all(np.array_equal(a, b) for a, b in zip(r["qpos_frames"], q["qpos_frames"]))
    assert (r["forward"], r["cadence"], r["support_frac"]) == (q["forward"], q["cadence"], q["support_frac"])


def test_the_crawl_and_the_export_harness_measure_the_same_skid():
    """The crawl runs its direction/frequency probes through the same foot counter before it walks, the harness
    does not, so this also holds the probes out of the walk's skid."""
    from virturoid.services.morphology_composer import compose_robot
    body = compose_robot("a simple four-legged walking robot", llm=None, ensure_walkable=True)
    r = MP.crawl_gait_rollout(body, steps=1500, return_control_plan=True, as_shipped=True)
    e = GB._run_exported_controller(body, {"control_frequency_hz": 50.0, **r["control_plan"]},
                                    GB._CRAWL_CONTROLLER_SOURCE, steps=1500)
    assert r["forward"] == e["forward"]
    assert r["foot_skid"] == e["foot_skid"] and r["foot_skid_max"] == e["foot_skid_max"]


def test_the_recipe_rollout_measures_it_too():
    """The third rollout a verdict is read off. A body that did not travel reports no skid rather than a share of
    nothing; one that did reports one per foot."""
    from virturoid.services.morphology_composer import compose_robot
    body = compose_robot("a six-legged hexapod robot", llm=None)
    r = MP.recipe_rollout_morph(body, None, steps=600)
    assert set(k for k in r if k.startswith("foot_skid")) in (set(), {"foot_skid", "foot_skid_max"})
    if "foot_skid" in r:
        assert len(r["foot_skid"]) == r["n_feet"]
        assert r["foot_skid_max"] == max(abs(s) for s in r["foot_skid"])
