"""Offline visualization bridges for composable M42a-M44 spherical and planar solvers.

This facade re-exports the spherical 2D slice bridge (``_spherical_visuals``) and the
fringe-free 1D planar stack viewer/HTML renderer (``_planar_stack_visuals``) while
preserving full backwards compatibility for public and internal imports.
"""
from __future__ import annotations

from ._cylindrical_stack_visuals import (
    render_cylindrical_stack_html,
    sample_cylindrical_stack_view,
    write_cylindrical_stack_html,
)
from ._planar_stack_visuals import (
    render_planar_stack_html,
    sample_planar_stack_view,
    write_planar_stack_html,
)
from ._spherical_visuals import (
    _spherical_stack_face_density,
    sample_spherical_conductor_sweep,
    sample_spherical_stack_sweep,
)

__all__ = [
    "sample_spherical_conductor_sweep",
    "sample_spherical_stack_sweep",
    "sample_planar_stack_view",
    "render_planar_stack_html",
    "write_planar_stack_html",
    "sample_cylindrical_stack_view",
    "render_cylindrical_stack_html",
    "write_cylindrical_stack_html",
]
