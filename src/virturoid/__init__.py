"""Virturoid core package."""

from virturoid.services.gl_backend import select_gl_backend

select_gl_backend()     # MuJoCo reads the choice once, when it is imported, so it has to be made before that

__all__ = ["__version__"]

__version__ = "0.1.0"

