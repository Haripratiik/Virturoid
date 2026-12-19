"""Choose how MuJoCo draws, before MuJoCo is imported.

MuJoCo reads MUJOCO_GL once, when it is imported. On a Linux machine with no display it falls back to glfw, which
cannot draw there: the first picture raises, and the second one aborts the whole process. An agent's session ended on
its second edit that way. So the package makes the choice on import, and the render paths ask ``why_no_pictures`` first.
"""
from __future__ import annotations

import ctypes.util
import os
import sys

_INSTALL_GL = ("install an OpenGL library (on Debian or Ubuntu: apt-get install libegl1 libgles2 libgl1-mesa-dri) "
               "and start again")


def headless() -> bool:
    """Linux with nothing to open a window on. Windows and macOS can always draw."""
    return sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def select_gl_backend() -> str:
    """Record in MUJOCO_GL a backend that can draw here, and return it. A value that is already set always wins.

    A library is looked for before it is named, because ``import mujoco`` itself fails when MUJOCO_GL asks for one
    that is missing, and physics must keep working on a machine that cannot draw.
    """
    if not os.environ.get("MUJOCO_GL") and headless():
        found = [name for name, library in (("egl", "EGL"), ("osmesa", "OSMesa")) if ctypes.util.find_library(library)]
        os.environ["MUJOCO_GL"] = found[0] if found else "disable"
    return os.environ.get("MUJOCO_GL") or "glfw"


def why_no_pictures() -> str | None:
    """The reason MuJoCo cannot draw in this process, or ``None`` if it can. Ask before making a Renderer."""
    import mujoco

    context = getattr(mujoco, "GLContext", None)
    if context is None:
        return f"MuJoCo has no OpenGL on this machine, so it cannot draw; {_INSTALL_GL}"
    if headless() and context.__module__ == "mujoco.glfw":
        return ("MuJoCo was loaded with glfw, which needs a display, and there is none; start with MUJOCO_GL=egl, or "
                f"import virturoid before mujoco. If neither helps, {_INSTALL_GL}")
    return None
