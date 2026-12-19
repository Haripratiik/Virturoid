"""Folding a cloth in half on the two-armed gripper station, judged from the cloth's own vertices.

The verdict is pinned on made-up cloths first: a clean fold passes either way over, and a cloth still held,
still moving, dragged, folded short, folded under, off the table or never moved does not. Then in physics: the
station's fingers close until they meet, props keep their place and their own joint defaults, the scripted fold
keeps the arms apart and its approach above the table and turns each gripper half a turn as the mirror of the
other, and it passes while the same program with fingers that never close does not.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from virturoid.services import arm_tasks as A
from virturoid.services.humanoid_anatomy import build_anthropometric_humanoid
from virturoid.services.morph_policy import compiled_model, robot_mjcf

_MUJOCO = importlib.util.find_spec("mujoco") is not None
needs_mujoco = pytest.mark.skipif(not _MUJOCO, reason="the physics needs MuJoCo")

TOP, R, N, SIZE = A.FOLD_TABLE_TOP, 0.003, 11, A.FOLD_CLOTH_SIZE


def _flat(cx: float = A.FOLD_CLOTH_CENTER[0], cy: float = A.FOLD_CLOTH_CENTER[1]) -> np.ndarray:
    u = np.linspace(-SIZE / 2, SIZE / 2, N)
    x, y = np.meshgrid(cx + u, cy + u, indexing="ij")
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, TOP + R)], axis=1)


def _folded(start: np.ndarray, *, moved: str = "near", edge_short: float = 0.0, under: bool = False,
            drag: float = 0.0) -> np.ndarray:
    """``start`` folded about its centre line: the moved half mirrored onto the other, one cloth layer up."""
    cx = start[:, 0].mean()
    near, far = start[:, 0] < cx - 1e-9, start[:, 0] > cx + 1e-9
    mv, st = (near, far) if moved == "near" else (far, near)
    end = start.copy()
    end[mv, 0] = 2 * cx - start[mv, 0]
    edge = mv & np.isclose(np.abs(start[:, 0] - cx), SIZE / 2)
    end[edge, 0] -= np.sign(end[edge, 0] - cx) * edge_short      # the outer edge curled back toward the crease
    end[mv, 2], end[st, 2] = (TOP + R, TOP + 3 * R) if under else (TOP + 3 * R, TOP + R)
    end[st, 0] += drag
    return end


def _record(start: np.ndarray, end: np.ndarray, *, held: bool = False, moving: bool = False,
            dt: float = 0.02) -> dict:
    """Flat for 0.5 s, carried to ``end`` by 2 s with the fingers on it, then released and still for 1 s.
    ``held``: the fingers never let go. ``moving``: let go at 1.2 s, and the record ends at 2 s mid-slide."""
    t = np.arange(0.0, 2.0 if moving else 3.0, dt)
    span = t[-1] - 0.5 if moving else 1.5
    s = np.clip((t - 0.5) / span, 0.0, 1.0)[:, None, None]
    verts = start[None] + s * (end - start)[None]
    touch = np.zeros((t.size, 4), dtype=bool)
    touch[(t > 0.5) & (t < (1.2 if moving else 2.0))] = True
    if held:
        touch[t > 0.5] = True
    return {"t": t, "verts": verts, "touch": touch,
            "fingers": ["l_finger_a", "l_finger_b", "r_finger_a", "r_finger_b"]}


def _judge(rec: dict) -> dict:
    return A.judge({}, "fold", cloth=rec, table_top=TOP)


def test_a_clean_fold_passes_either_way_over():
    start = _flat()
    near = _judge(_record(start, _folded(start)))
    assert near["passed"] and near["moved_half"] == "near" and near["reason"] == "folded in half"
    assert near["mean_err_m"] < 1e-6 and near["layered_frac"] == 1.0 and near["drag_m"] < 1e-6
    far = _judge(_record(start, _folded(start, moved="far")))
    assert far["passed"] and far["moved_half"] == "far"


@pytest.mark.parametrize("make, reason", [
    (lambda s: _record(s, _folded(s), held=True), "still held at the end"),
    (lambda s: _record(s, _folded(s), moving=True), "still moving at the end"),
    (lambda s: _record(s, _folded(s) - np.array([0.0, 0.0, TOP])), "off the table"),
    (lambda s: _record(s, _folded(s, drag=0.03)), "the half that should stay was dragged"),
    (lambda s: _record(s, s), "the moved half does not lie on the other"),
    (lambda s: _record(s, _folded(s, edge_short=0.05)), "the moved edge did not reach the opposite edge"),
    (lambda s: _record(s, _folded(s, under=True)), "the moved half is not on top"),
], ids=["held", "moving", "on-the-floor", "dragged", "never-moved", "edge-curled", "under"])
def test_the_near_misses_of_a_fold_fail_for_their_own_reason(make, reason):
    v = _judge(make(_flat()))
    assert not v["passed"] and v["reason"] == reason


def test_a_curled_edge_fails_even_when_the_half_lies_close_on_average():
    v = _judge(_record(_flat(), _folded(_flat(), edge_short=0.05)))
    assert v["mean_err_m"] <= A.FOLD_TOL_M < v["edge_err_m"]


def test_a_cloth_set_down_half_a_millimetre_off_is_still_a_grid():
    """Settling moves a cloth a few hundredths of a millimetre; rounding the coordinates themselves to the
    millimetre split every grid line that falls on a half millimetre, and the fold went unjudged."""
    start = _flat(A.FOLD_CLOTH_CENTER[0] + 0.0005, 0.0005)
    settled = start + np.random.default_rng(0).uniform(-5e-5, 5e-5, start.shape) * np.array([1.0, 1.0, 0.0])
    v = _judge(_record(settled, _folded(start)))
    assert v["passed"], v


def test_the_fold_is_judged_on_a_flat_grid_and_a_known_crease():
    start = _flat()
    rec = _record(start, _folded(start))
    rec["verts"][0, 7, 0] += 0.0042                                 # the first frame is no longer a grid
    assert _judge(rec)["reason"] == "the first frame is not a flat grid"
    with pytest.raises(ValueError):
        A.judge_fold(_record(start, _folded(start)), crease="z")


# ------------------------------------------------------------------------------------------------ physics
@pytest.fixture(scope="module")
def station():
    return build_anthropometric_humanoid(upper_body=True, shoulder_dof=True, grippers=True)


def _pads(m) -> dict:
    """Each finger body's colliding geoms, by body name."""
    import mujoco
    out: dict = {}
    for g in range(m.ngeom):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        if "_finger_" in b and (m.geom_contype[g] or m.geom_conaffinity[g]):
            out.setdefault(b, []).append(g)
    return out


@needs_mujoco
def test_grippers_replace_the_hands_without_changing_the_default_body(station):
    plain = build_anthropometric_humanoid(upper_body=True, shoulder_dof=True)
    assert "source_contacts" not in plain.metadata and "_grippers" not in plain.id
    assert not any(s.joint_type == "prismatic" for s in plain.segments)
    m0, m1 = compiled_model(robot_mjcf(plain)), compiled_model(robot_mjcf(station))
    assert (m0.nu, m1.nu) == (6, 14)                    # + a wrist pitch, a wrist roll and two fingers per arm
    assert m1.body_mass.sum() == pytest.approx(m0.body_mass.sum(), abs=1e-9)
    pads = _pads(m1)
    assert sorted(pads) == [f"{s}_finger_{f}" for s in "lr" for f in "ab"]
    collide = [g for gs in pads.values() for g in gs]
    assert len(collide) == 4 and all(m1.geom_priority[g] == 1 and m1.geom_friction[g, 0] == pytest.approx(1.5)
                                     and m1.geom_solref[g, 0] == pytest.approx(0.004)
                                     and m1.geom_solimp[g, 0] >= 0.999 for g in collide)
    assert station.metadata["source_contacts"].keys() == {f"{s}_finger_{f}" for s in "lr" for f in "ab"}


def _finger_gap(m, d, side: str, closed: float) -> float:
    """The gap between one gripper's finger faces, along the hand's y, with both fingers ``closed`` of the way."""
    import mujoco
    hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hand")
    pads = _pads(m)
    d.qpos[:] = 0.0
    y = {}
    for f in "ab":
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_finger_{f}_joint")
        d.qpos[m.jnt_qposadr[j]] = closed * m.jnt_range[j, 1]
    mujoco.mj_forward(m, d)
    R = d.xmat[hand].reshape(3, 3)
    for f in "ab":
        g = pads[f"{side}_finger_{f}"][0]
        y[f] = (float((d.geom_xpos[g] - d.xpos[hand]) @ R[:, 1]), float(m.geom_size[g, 1]))
    return (y["a"][0] - y["a"][1]) - (y["b"][0] + y["b"][1])


@needs_mujoco
def test_the_fingers_open_58_mm_and_meet_on_the_centre_line(station):
    import mujoco
    m = compiled_model(robot_mjcf(station))
    d = mujoco.MjData(m)
    for side in "lr":
        assert _finger_gap(m, d, side, 0.0) == pytest.approx(0.28 * 0.205, abs=5e-4)
        assert _finger_gap(m, d, side, 1.0) == pytest.approx(0.0, abs=1e-6)


@needs_mujoco
def test_the_wrist_roll_keeps_the_fingers_square_to_the_cloth_without_losing_reach(station):
    tip = A.fingertip_point(station, "l")
    for x, z in ((0.19, 0.785), (0.27, 0.881), (0.35, 0.812)):           # a pinch, the top of the carry, the drop
        free = A.solve_reach(station, (x, 0.05, z), "l", point=tip, down=0.3)
        square = A.solve_reach(station, (x, 0.05, z), "l", point=tip, down=0.3, grip_axis=(0.0, 1.0, 0.0))
        assert square["twist_rad"] < 0.01 and square["residual_m"] <= free["residual_m"] + 1e-3
        assert square["tilt_rad"] <= free["tilt_rad"] + 1e-3


@needs_mujoco
def test_props_keep_their_place_and_their_own_joint_defaults(station):
    scene = A.fold_scene()
    m = compiled_model(A.with_props(robot_mjcf(station), scene), solver_iterations=100)
    robot = compiled_model(robot_mjcf(station))
    cloth = range(robot.nv, m.nv)
    assert len(cloth) == 3 * N * N
    assert not m.dof_damping[cloth].any() and not m.dof_armature[cloth].any() and not m.dof_frictionloss[cloth].any()
    assert (m.dof_damping[:robot.nv] == robot.dof_damping).all() and robot.dof_damping.max() > 0
    out = A.arm_task_rollout(station, A.HoldProgram.of({}), seconds=0.1, props=scene,
                             recorders={"cloth": A.ClothRecorder}, solver_iterations=100)
    first = out["cloth"]["verts"][0]
    assert not out["diverged"]
    assert np.allclose(first[:, :2].mean(axis=0), A.FOLD_CLOTH_CENTER, atol=1e-3)
    assert np.all(np.abs(first[:, 2] - (TOP + R)) < 0.002)


@pytest.fixture(scope="module")
def fold(station):
    return A.fold_program(station)


def _posed(m, d, targets: dict) -> None:
    """The station posed exactly at ``targets`` (no dynamics), the rest of the body at its rest pose."""
    import mujoco

    from virturoid.services.morph_policy import _reset_to_rest
    _reset_to_rest(m, d)
    for name, q in targets.items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]] = q
    mujoco.mj_forward(m, d)


@needs_mujoco
def test_the_fold_keeps_the_arms_apart_where_the_first_placement_did_not(station, fold):
    prog, _ = fold
    assert A.arm_clearance(station, prog, prog.keys[-1][0])["gap_m"] > 0.01
    near, _ = A.fold_program(station, center=(0.27, 0.0))          # the cloth where it first lay
    assert A.arm_clearance(station, near, near.keys[-1][0])["gap_m"] < 0.0


@needs_mujoco
def test_the_approach_comes_down_onto_the_cloth_without_passing_under_the_table(station, fold):
    """From rest the hands hang below the table top; a straight move to the hover would sweep the fingers 13 cm
    under the table's near edge. Every arm part over the table stays above its top until the press."""
    import mujoco
    prog, _ = fold
    m = compiled_model(robot_mjcf(station))
    d = mujoco.MjData(m)
    body = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or "" for b in m.geom_bodyid]
    arm = [g for g in range(m.ngeom) if m.geom_contype[g] and body[g][:2] in ("l_", "r_")]
    def extent(g: int, axis: int) -> float:
        """Half the part's extent along a world axis."""
        R, size = d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            return float(np.abs(R[axis, :]) @ size)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            return float(abs(R[axis, 2]) * size[1] + size[0])
        return float(m.geom_rbound[g])

    lowest = np.inf
    for t in np.arange(0.0, 2.2 + 1e-9, 0.02):                      # rest to the hover over the near edge
        _posed(m, d, prog(float(t)))
        for g in arm:
            if d.geom_xpos[g, 0] + extent(g, 0) > 0.15:               # over the table, past its near edge
                lowest = min(lowest, float(d.geom_xpos[g, 2]) - extent(g, 2))
    assert lowest > TOP


@needs_mujoco
def test_each_gripper_turns_half_a_turn_as_the_mirror_of_the_other(station, fold):
    """The finger holding the near edge ends on the far side of the pinch, and the two hands turn opposite ways
    round, so the half lands square rather than rotated."""
    import mujoco
    prog, _ = fold
    m = compiled_model(robot_mjcf(station))
    d = mujoco.MjData(m)
    for t, targets in prog.keys:
        if "l_hand_joint" in dict(targets):
            assert dict(targets)["l_hand_joint"] == pytest.approx(-dict(targets)["r_hand_joint"], abs=1e-3)
    where = {}
    for when in (3.4, 5.8):                                           # closed on the edge; laid over the far half
        _posed(m, d, prog(when))
        where[when] = {s: {f: float(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_finger_{f}"), 0])
                           for f in "ab"} for s in "lr"}
    for s in "lr":
        edge = min("ab", key=lambda f: where[3.4][s][f])              # the finger nearer the robot holds the edge
        other = "b" if edge == "a" else "a"
        assert where[5.8][s][edge] > where[5.8][s][other]


@needs_mujoco
def test_a_signed_grip_axis_sets_which_way_the_fingers_face(station):
    tip = A.fingertip_point(station, "l")
    for sign in (1.0, -1.0):
        r = A.solve_reach(station, (0.223, 0.08, 0.785), "l", point=tip, down=0.3, grip_axis=(sign, 0.0, 0.0),
                          either_way=False)
        assert r["twist_rad"] < 0.01 and r["finger_axis"][0] * sign > 0.99


@needs_mujoco
@pytest.mark.slow
def test_the_scripted_fold_passes_and_fingers_that_never_close_do_not(station, fold):
    """At the scene's own placement. The scripted fold is a baseline: moving the cloth a few millimetres changes
    which runs pass (see :func:`arm_tasks.fold_program`), so this pins the one placement, not a success rate."""
    prog, ik = fold
    assert ik["residual_m"] < 0.02 and ik["tilt_rad"] < 0.15

    def run(targets) -> dict:
        out = A.arm_task_rollout(station, targets, seconds=9.5, props=A.fold_scene(),
                                 recorders={"cloth": A.ClothRecorder}, solver_iterations=100)
        assert not out["diverged"]
        return A.judge(out["record"], "fold", cloth=out["cloth"], table_top=TOP)

    ok = run(prog)
    assert ok["passed"], ok
    open_hands = run(lambda t: {k: (0.0 if "_finger_" in k else q) for k, q in prog(t).items()})
    assert not open_hands["passed"]
