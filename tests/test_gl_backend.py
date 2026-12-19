"""Asking for a picture must never end the process.

2026-12-18: on Linux with no display the first render raised and the second aborted Python, so an agent's session died
on its second ``edit_robot``. The product already chose a headless backend, but after MuJoCo had read MUJOCO_GL.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from virturoid.services import gl_backend


@pytest.fixture
def no_display(monkeypatch):
    monkeypatch.setattr(gl_backend.sys, "platform", "linux")
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "MUJOCO_GL"):
        monkeypatch.setenv(name, "")        # empty counts as unset, and what the code writes is undone afterwards


@pytest.mark.parametrize("libraries, chosen", [(("EGL", "OSMesa"), "egl"), (("OSMesa",), "osmesa"), ((), "disable")])
def test_without_a_display_it_picks_a_library_that_is_there(monkeypatch, no_display, libraries, chosen):
    monkeypatch.setattr(gl_backend.ctypes.util, "find_library", lambda name: name if name in libraries else None)
    assert gl_backend.select_gl_backend() == chosen
    assert os.environ["MUJOCO_GL"] == chosen


def test_a_backend_the_caller_set_wins(monkeypatch, no_display):
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    assert gl_backend.select_gl_backend() == "osmesa"


def test_a_machine_with_a_display_is_left_alone(monkeypatch, no_display):
    monkeypatch.setenv("DISPLAY", ":0")
    assert gl_backend.select_gl_backend() == "glfw"
    assert not os.environ["MUJOCO_GL"]


@pytest.mark.parametrize("first_import", ["virturoid", "mujoco"])
def test_two_pictures_in_a_row_never_end_the_process(first_import):
    """Run for real, without a display, in the order a user could import things."""
    pytest.importorskip("mujoco")
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "MUJOCO_GL")}
    script = (
        f"import {first_import}\n"
        "from virturoid.services.ai_native_tools import _render_gene_detail\n"
        "from virturoid.services.morphology_composer import compose_robot\n"
        "gene = compose_robot('a quadruped robot dog', llm=None)\n"
        "for tag in ('gl_probe_a', 'gl_probe_b'):\n"
        "    path, why = _render_gene_detail(gene, tag)\n"
        "    assert bool(path) != bool(why), (path, why)\n"
        "print('still here')\n")
    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and "still here" in done.stdout, done.stderr[-2000:]
