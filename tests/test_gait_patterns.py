"""Leg timing as a parameter of the crawl (``crawl_gait_rollout(phase_lags=...)``).

The crawl's wave lifts one quadruped foot at a time, so under it a quadruped can leave the ground only by
bouncing: a run or a hop needs the legs timed differently. ``phase_lags`` replaces the wave's two lags, and these
tests pin that the default is untouched and that the named patterns put the right legs in step.
"""
from __future__ import annotations

import pytest

mujoco = pytest.importorskip("mujoco")

_GAIT = {"freq": 1.5, "hip_amp": 0.9, "knee_amp": 1.0, "kp": 32.0, "kd": 1.5}


@pytest.fixture(scope="module")
def quad():
    from virturoid.services import morph_policy as MP
    from virturoid.services.appendage_map import build_appendage_map
    from virturoid.services.morphology_composer import compose_robot
    gene = compose_robot("a four-legged walking robot", llm=None)
    legs = build_appendage_map(MP.compiled_model(MP.robot_mjcf(gene), solver_iterations=20)).legs
    assert len(legs) == 4
    return gene, legs


def _phases(gene, legs, lags):
    """Each leg's phase in the frozen plan, keyed by (fore-aft station, side)."""
    from virturoid.services import morph_policy as MP
    plan = MP.crawl_gait_rollout(gene, steps=60, return_control_plan=True, phase_lags=lags, **_GAIT)["control_plan"]
    xs = sorted({round(lg.tip_xy[0], 2) for lg in legs})
    out = {}
    for k, leg in enumerate(plan["legs"]):
        lg = legs[k]
        out[(xs.index(round(lg.tip_xy[0], 2)), "right" if lg.side < 0 else "left")] = leg["phase"]
    return out


def test_the_crawls_own_lags_reproduce_the_default_gait_exactly(quad):
    from virturoid.services import morph_policy as MP
    gene, _ = quad
    base = MP.crawl_gait_rollout(gene, steps=400, return_control_plan=True, **_GAIT)
    same = MP.crawl_gait_rollout(gene, steps=400, return_control_plan=True, phase_lags=(0.25, 0.5), **_GAIT)
    assert same == base


def test_a_trot_pairs_the_diagonal_legs_and_a_pronk_moves_all_four_together(quad):
    gene, legs = quad
    crawl = _phases(gene, legs, None)
    assert len({round(p, 6) for p in crawl.values()}) == 4          # one foot at a time
    trot = _phases(gene, legs, (0.5, 0.5))
    assert trot[(0, "left")] == trot[(1, "right")]
    assert trot[(0, "right")] == trot[(1, "left")]
    assert abs(trot[(0, "left")] - trot[(0, "right")]) == 0.5
    pace = _phases(gene, legs, (0.0, 0.5))
    assert pace[(0, "left")] == pace[(1, "left")] != pace[(0, "right")] == pace[(1, "right")]
    bound = _phases(gene, legs, (0.5, 0.0))
    assert bound[(0, "left")] == bound[(0, "right")] != bound[(1, "left")] == bound[(1, "right")]
    pronk = _phases(gene, legs, (0.0, 0.0))
    assert len(set(pronk.values())) == 1
