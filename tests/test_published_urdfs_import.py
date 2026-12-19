"""A walking robot's URDF must import as that robot: with its trunk, its weight, its freedom and a pose it can hold.

URDF cannot say that a base is free and has no keyframes. Measured on 2026-12-18 over the nine quadruped URDFs that
Unitree publishes, six were refused outright (a macro inside a comment, a licence header longer than 400 characters, a
lidar declared at 1e-15 kg) and three came in as robot arms bolted to a table, without the mass of their trunk: a Go2
declaring 16.1 kg weighed 9.0. Two humanoids were refused for carrying MuJoCo's settings block. The robots here are
written in the test, so nothing is downloaded and nothing is skipped for want of a corpus.
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("VIRTUROID_NO_LOCAL_ENV", "1")
pytest.importorskip("mujoco")

KNEE = (-2.7, -0.9)                                    # like a Go1's calf: straight legs are past its stops


def _link(name: str, mass: float, size: str, z: float) -> str:
    return (f'<link name="{name}"><inertial><origin xyz="0 0 {z}"/><mass value="{mass}"/>'
            f'<inertia ixx="{mass * 2e-3}" ixy="0" ixz="0" iyy="{mass * 2e-3}" iyz="0" izz="{mass * 2e-3}"/></inertial>'
            f'<collision><origin xyz="0 0 {z}"/><geometry><box size="{size}"/></geometry></collision></link>')


def _joint(name: str, parent: str, child: str, xyz: str, axis: str, limits: tuple[float, float]) -> str:
    return (f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
            f'<origin xyz="{xyz}"/><axis xyz="{axis}"/>'
            f'<limit lower="{limits[0]}" upper="{limits[1]}" effort="35" velocity="20"/></joint>')


def quadruped(*, before: str = "", inside: str = "", knee: tuple[float, float] = KNEE) -> str:
    parts = [_link("trunk", 6.0, "0.4 0.2 0.1", 0.0)]
    for leg, x, y in (("FL", 0.2, 0.1), ("FR", 0.2, -0.1), ("RL", -0.2, 0.1), ("RR", -0.2, -0.1)):
        parts += [_link(f"{leg}_hip", 0.6, "0.05 0.05 0.05", 0.0), _link(f"{leg}_thigh", 1.0, "0.03 0.03 0.2", -0.1),
                  _link(f"{leg}_calf", 0.2, "0.02 0.02 0.2", -0.1),
                  _joint(f"{leg}_hip_joint", "trunk", f"{leg}_hip", f"{x} {y} 0", "1 0 0", (-0.8, 0.8)),
                  _joint(f"{leg}_thigh_joint", f"{leg}_hip", f"{leg}_thigh", "0 0 0", "0 1 0", (-0.6, 4.0)),
                  _joint(f"{leg}_calf_joint", f"{leg}_thigh", f"{leg}_calf", "0 0 -0.2", "0 1 0", knee)]
    return f'<?xml version="1.0"?>\n{before}<robot name="dog">{inside}{"".join(parts)}</robot>'


DECLARED_KG = 6.0 + 4 * (0.6 + 1.0 + 0.2)


def _twin(urdf: str):
    import mujoco

    from virturoid.services.gene_compiler import compile_gene_to_mjcf
    from virturoid.services.robot_import import import_robot
    out = import_robot(urdf, robot_id="dog")
    assert out["gene"] is not None, out.get("warnings")
    return out, mujoco.MjModel.from_xml_string(compile_gene_to_mjcf(out["gene"]))


def test_a_robot_on_legs_keeps_its_trunk_and_is_free_to_move():
    out, m = _twin(quadruped())
    gene = out["gene"]
    assert (gene.robot_class, gene.base_mount, gene.root().name) == ("quadruped", "free", "trunk")
    assert float(m.body_mass.sum()) == pytest.approx(DECLARED_KG, rel=0.005)
    assert int(m.jnt_type[0]) == 0, "the trunk has no free joint, so this robot cannot go anywhere"
    assert any("free joint" in w for w in out["warnings"]), "the change to the customer's model was not reported"


def test_a_robot_with_no_rest_pose_is_stood_inside_its_own_joint_limits():
    """Zero is past this robot's knee stops. Each foot goes straight up from where the zero pose has it."""
    out, _ = _twin(quadruped())
    meta = out["gene"].metadata
    pose = meta["rest_pose"]
    assert meta["rest_pose_computed"] and any("standing pose was computed" in w for w in out["warnings"])
    for leg in ("FL", "FR", "RL", "RR"):
        thigh, calf = pose[f"{leg}_thigh_joint"], pose[f"{leg}_calf_joint"]
        assert KNEE[0] < calf < KNEE[1], (leg, calf)
        # Two links of equal length put the foot back under the hip exactly when the calf folds twice the thigh.
        # The foot here is a point halfway down the calf, so the thigh turns a little less than half of it.
        assert 0.0 < thigh < -calf / 2 + 0.02, (leg, thigh, calf)
        assert abs(pose.get(f"{leg}_hip_joint", 0.0)) < 0.02, "a straight-down leg was splayed for no reason"


def test_a_zero_pose_the_robot_can_hold_is_left_alone():
    out, _ = _twin(quadruped(knee=(-2.7, 0.5)))
    assert not (out["gene"].metadata or {}).get("rest_pose"), "a stance was invented for a robot that did not need one"


def test_an_arm_stays_bolted_to_its_table():
    arm = ('<robot name="arm">' + _link("base", 3.0, "0.1 0.1 0.1", 0.05) + _link("upper", 1.0, "0.04 0.04 0.3", 0.15)
           + _link("fore", 0.8, "0.04 0.04 0.3", 0.15)
           + _joint("shoulder", "base", "upper", "0 0 0.1", "0 1 0", (-2.0, 2.0))
           + _joint("elbow", "upper", "fore", "0 0 0.3", "0 1 0", (-2.0, 2.0)) + '</robot>')
    out, m = _twin(arm)
    assert (out["gene"].robot_class, out["gene"].base_mount) == ("manipulator", "table")
    assert 0 not in m.jnt_type.tolist()


@pytest.mark.parametrize("name,urdf", [
    ("a macro inside a comment", quadruped(inside='<!-- <xacro:property name="m" value="${x}"/> -->')),
    ("a long licence header over a mesh that did not come along",
     quadruped(before="<!-- " + "All rights reserved. " * 40 + "-->\n")
     .replace('<box size="0.4 0.2 0.1"/>', '<mesh filename="package://dog/meshes/trunk.dae"/>')),
    ("MuJoCo settings inside the robot", quadruped(inside='<mujoco><compiler discardvisual="false"/></mujoco>')),
])
def test_what_published_files_carry_does_not_get_them_refused(name, urdf):
    out, m = _twin(urdf)
    assert out["gene"].robot_class == "quadruped", name
    assert float(m.body_mass.sum()) == pytest.approx(DECLARED_KG, rel=0.005), name


def test_a_real_template_is_still_refused_with_the_command_that_expands_it():
    from virturoid.services.robot_import import import_robot
    out = import_robot(quadruped(inside='<xacro:include filename="leg.xacro"/>'))
    assert out["gene"] is None and any("xacro" in w for w in out["warnings"])


def test_a_part_nobody_weighed_does_not_sink_the_robot():
    """CAD exporters write 1e-15 kg. MuJoCo refuses the whole robot over it; the repair removes it and says so."""
    lidar = (_link("lidar", 4.19e-15, "0.05 0.05 0.05", 0.0)
             + '<joint name="lidar_joint" type="fixed"><parent link="trunk"/><child link="lidar"/></joint>')
    out, _ = _twin(quadruped(inside=lidar))
    assert out["gene"].robot_class == "quadruped"
    assert any("weightless_inertial" in w for w in out["warnings"]), out["warnings"]


def test_the_customers_controller_runs_at_its_own_numbers(monkeypatch):
    """A 3.45 Hz controller was clamped to the search's 3.2 Hz and reported as the customer's own (0.53 m, 'not a walk',
    against 1.01 m for the controller they brought)."""
    from virturoid.services import control_adopter, gait_search
    ran = []

    def rollout(gene, params, **kw):
        ran.append((dict(params), kw.get("clip", True)))
        return {"fitness": 0.0, "forward": 0.0, "height_ratio": 1.0, "survived": True, "credible": False, "verdict": "x"}

    class _Nothing:
        best_params = dict(gait_search._LO)

        def __getattr__(self, _):
            return 0

    warm = {}
    monkeypatch.setattr(gait_search, "evaluate_gait", rollout)
    monkeypatch.setattr(gait_search, "search_gait", lambda gene, **kw: (warm.update(kw["warm_start"]), _Nothing())[1])
    control_adopter.adopt_control_script(object(), {"freq": 3.45, "hip_amp": 0.3, "knee_amp": 0.5, "kp": 60, "kd": 2})
    assert ran[0][0]["freq"] == 3.45 and ran[0][1] is False
    assert warm["freq"] <= gait_search._HI["freq"], "the search must still start inside its own bounds"
