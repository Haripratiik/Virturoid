"""The navigation course's floor reaches the walls around it.

MEASURED 2026-10-11 while rendering the README's scene picture: the course's walls had been moved out to a
near-square room while its floor kept the old 0.8 m half-width, and a floor scene has no ground plane under it. On
the generated course the walls stood at +-1.53 m, leaving 0.7 m of void inside each long wall, and the navigator
takes its room from the walls, so a detour it planned there drove off the edge of the world.
"""
from __future__ import annotations

import pytest

mujoco = pytest.importorskip("mujoco")


@pytest.mark.parametrize("purpose", ["nominal", "variation", "edge_case"])
def test_there_is_floor_everywhere_inside_the_walls(purpose):
    from virturoid.services.gene_compiler import compile_gene_with_scene
    from virturoid.services.morphology_composer import compose_robot
    from virturoid.services.requirements_builder import build_requirements_from_prompt
    from virturoid.services.scene_generator import generate_scene_set
    from virturoid.services.task_builder import build_task_graph

    rover = compose_robot("a mobile robot base that navigates indoors", llm=None)
    task = build_task_graph(build_requirements_from_prompt("navigate around the obstacles to the goal"))
    assert task.task_type == "navigation"
    for scene in generate_scene_set(task, count=3, purpose=purpose, robot_radius=0.2).scenes:
        m = mujoco.MjModel.from_xml_string(compile_gene_with_scene(rover, scene.objects))
        geoms = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i): i for i in range(m.ngeom)}
        if "wall_top" not in geoms:
            continue
        f = geoms["arena_floor"]
        fx, fy = m.geom_pos[f][:2]
        hx, hy = m.geom_size[f][:2]
        inner = {"x": (m.geom_pos[geoms["wall_left"]][0], m.geom_pos[geoms["wall_right"]][0]),
                 "y": (m.geom_pos[geoms["wall_bottom"]][1], m.geom_pos[geoms["wall_top"]][1])}
        assert fx - hx <= inner["x"][0] and inner["x"][1] <= fx + hx, (scene.id, inner, fx, hx)
        assert fy - hy <= inner["y"][0] and inner["y"][1] <= fy + hy, (scene.id, inner, fy, hy)


def test_the_two_wheel_base_drives_in_a_room_with_a_floor_and_walls(tmp_path):
    """Its package has a scene writer of its own, which knew crates and zones and made a 4 cm ball of everything else.

    The room's floor became a ball at the room's centre, on the straight line to the goal, and the base drove up onto
    it and stuck there. The walls were four more balls. Both are the room's own size now, and the only things standing
    inside the walls are the crates.
    """
    import json

    import numpy as np

    from virturoid.mobile_base import build_mobile_base_project

    out = build_mobile_base_project("Build a mobile robot base that can drive and navigate indoors to deliver parts.",
                                    tmp_path)["output_dir"]
    index = json.loads((out / "simulation" / "mujoco" / "compiled_scene_index.json").read_text(encoding="utf-8"))
    assert index["scenes"]
    for entry in index["scenes"]:
        m = mujoco.MjModel.from_xml_path(str(out / entry["mujoco_xml"]))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        geoms = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i): i for i in range(m.ngeom)}

        def span(name):
            """The box's extent along the world's axes, however it is turned."""
            g = geoms[name]
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX, (name, int(m.geom_type[g]))
            half = np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g]
            return d.geom_xpos[g] - half, d.geom_xpos[g] + half

        left, right, bottom, top = (span(f"wall_{side}") for side in ("left", "right", "bottom", "top"))
        low, high = span("arena_floor")
        assert low[0] <= left[1][0] and right[0][0] <= high[0], "the floor stops short of a side wall"
        assert low[1] <= bottom[1][1] and top[0][1] <= high[1], "the floor stops short of an end wall"
        assert left[1][1] - left[0][1] > 2.0 and top[1][0] - top[0][0] > 2.0, "a wall is not as long as its room"
        assert not m.geom_contype[geoms["arena_floor"]] and not m.geom_conaffinity[geoms["arena_floor"]]
        standing = [n for n, g in geoms.items() if m.geom_bodyid[g] == 0 and m.geom_contype[g] and n != "floor"
                    and not n.startswith("wall_")]
        assert standing and all(n.startswith("obstacle_") for n in standing), standing
