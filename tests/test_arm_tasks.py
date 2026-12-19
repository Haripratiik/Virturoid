"""Arm tasks (reach, wave, clap) judged from physics, on the two-armed station the shoulder roll makes possible.

Each verdict is pinned twice: its scripted program passes, and the near misses an optimiser would find instead
(hands held together, hands buzzing in place, hands driven through each other, an arm raised but still, a
target out of reach) do not.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from virturoid.services import arm_tasks as A
from virturoid.services.humanoid_anatomy import (
    build_anthropometric_humanoid,
)
from virturoid.services.morph_policy import compiled_model, robot_mjcf


@pytest.fixture(scope="module")
def station():
    return build_anthropometric_humanoid(upper_body=True, shoulder_dof=True)


def _closest_clean_touch(gene):
    """Smallest hand-to-hand gap over mirrored arm poses, and whether any pose touches with nothing else touching."""
    m = compiled_model(robot_mjcf(gene))
    d = mujoco.MjData(m)
    J = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): m.jnt_qposadr[j] for j in range(m.njnt)}
    hand = {s: [g for g in range(m.ngeom) if m.geom_bodyid[g] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                                                                   f"{s}_hand")
                and m.geom_contype[g]] for s in "lr"}
    roll = "l_shoulder_joint" in J
    best, clean, ft = 9.0, False, np.zeros(6)
    for p, r, e in itertools.product(np.arange(-3.0, 3.01, 0.4), np.arange(-1.6, 1.61, 0.2) if roll else [0.0],
                                     np.arange(-2.6, 0.01, 0.4)):
        d.qpos[:] = 0
        if roll:
            d.qpos[J["l_shoulder_joint"]] = d.qpos[J["r_shoulder_joint"]] = p
            d.qpos[J["l_uparm_joint"]], d.qpos[J["r_uparm_joint"]] = r, -r
        else:
            d.qpos[J["l_uparm_joint"]] = d.qpos[J["r_uparm_joint"]] = p
        d.qpos[J["l_forearm_joint"]] = d.qpos[J["r_forearm_joint"]] = e
        mujoco.mj_forward(m, d)
        gap = min(mujoco.mj_geomDistance(m, d, a, b, 1.0, ft) for a in hand["l"] for b in hand["r"])
        best = min(best, gap)
        if gap <= 0.0:
            bodies = {frozenset((int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])))
                      for c in d.contact[:d.ncon]}
            hands = frozenset(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_hand") for s in "lr")
            clean = clean or bodies <= {hands}
    return best, clean


def test_the_shoulder_roll_lets_the_hands_meet_and_the_default_arm_cannot(station):
    default_gap, _ = _closest_clean_touch(build_anthropometric_humanoid(upper_body=True))
    assert default_gap > 0.05
    gap, clean = _closest_clean_touch(station)
    assert gap <= 0.0 and clean


def test_the_new_arm_keeps_the_default_arms_rest_pose():
    def hands(g):
        m = compiled_model(robot_mjcf(g))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        return m, [d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_hand")].copy() for s in "lr"]
    m0, h0 = hands(build_anthropometric_humanoid())
    m1, h1 = hands(build_anthropometric_humanoid(shoulder_dof=True))
    assert (m0.nu, m1.nu) == (8, 10)
    assert np.allclose(h0, h1, atol=1e-9)
    m2, _ = hands(build_anthropometric_humanoid(upper_body=True, shoulder_dof=True))
    assert m2.nu == 6 and all(m2.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE for j in range(m2.njnt))


def test_a_clap_passes_and_its_near_misses_do_not(station):
    def clap(**kw):
        return A.judge_clap(A.arm_task_rollout(station, A.ClapProgram(**kw), seconds=6.0)["record"])
    ok = clap()
    assert ok["passed"] and ok["claps"] >= A.CLAP_MIN_COUNT
    short = clap(close=0.0)                                   # the hands never meet
    assert not short["passed"] and short["claps"] == 0
    held = clap(open=-0.36)                                   # pressed together and held
    assert not held["passed"] and held["claps"] <= 1
    violent = clap(open=0.5, close=-0.45, freq=1.5)           # 4.8 m/s: the hands sink 3 cm into each other
    assert not violent["passed"] and violent["refused"]["too_deep"] >= A.CLAP_MIN_COUNT


def test_hands_buzzing_against_each_other_are_one_clap_at_most():
    t = np.arange(0.0, 4.0, 0.002)
    gap = np.where(t < 1.2, 0.3 - 0.25 * t, -0.002)          # close once, then stay together ...
    force = np.where((t >= 1.2) & (np.sin(2 * np.pi * 20 * t) > 0), 5.0, 0.0)   # ... touching on and off at 20 Hz
    rec = {"t": t, "hand_gap": gap, "hand_force": force, "other_contacts": np.zeros(t.size, int),
           "hand_pos": np.zeros((t.size, 2, 3)), "shoulder_pos": np.zeros((t.size, 2, 3))}
    v = A.judge_clap(rec)
    assert v["claps"] <= 1 and not v["passed"] and v["refused"]["no_open"] > 10


def test_a_wave_passes_and_a_raised_still_arm_does_not(station):
    wave = A.judge_wave(A.arm_task_rollout(station, A.WaveProgram(), seconds=6.0)["record"])
    assert wave["passed"] and wave["side"] == "r" and wave["cycles"] >= A.WAVE_MIN_CYCLES
    still = A.judge_wave(A.arm_task_rollout(station, A.WaveProgram(amp=0.0), seconds=6.0)["record"])
    assert not still["passed"] and still["up_frac"] > 0.9 and still["sway_pp_m"] < A.WAVE_MIN_PP_M


def test_a_reach_holds_the_target_and_one_out_of_reach_fails(station):
    m = compiled_model(robot_mjcf(station))
    d = mujoco.MjData(m)
    J = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): m.jnt_qposadr[j] for j in range(m.njnt)}
    d.qpos[J["r_shoulder_joint"]], d.qpos[J["r_uparm_joint"]], d.qpos[J["r_forearm_joint"]] = 1.2, 0.3, -0.8
    mujoco.mj_forward(m, d)
    target = d.xipos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_hand")].copy()
    for tgt, reachable in ((target, True), (target + np.array([2.0, 0.0, 0.0]), False)):
        sol = A.solve_reach(station, tgt, "r")
        assert (sol["residual_m"] < 1e-3) == reachable
        v = A.judge_reach(A.arm_task_rollout(station, A.HoldProgram.of(sol["targets"]), seconds=3.0)["record"],
                          tgt, side="r")
        assert v["passed"] == reachable
    with pytest.raises(ValueError):
        A.judge({"t": np.zeros(2)}, "fold")
