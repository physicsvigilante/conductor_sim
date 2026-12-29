"""Offline visualization bridges for composable M42a-M44 spherical and planar solvers.

This module does not solve electrostatics beyond invoking the public solver on a
problem passed directly by the caller. Spherical 2D slices emit standard
``conductor_sim.visualization.v1`` bundles compatible with ``render_html`` and
``write_visualization``. Fringe-free 1D planar stacks emit an honest 1D
``conductor_sim.planar_stack_view.v1`` record and JS-off-complete HTML+SVG page
rather than fabricating a 2D fringing field.
"""
from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from html import escape
from itertools import islice, zip_longest
import json
from math import cos, fsum, hypot, isfinite, pi, sin, sqrt
import os
from pathlib import Path
import tempfile
from typing import Iterable

from .geometry import SphereBoundary
from .model import EPSILON_0, ORIGIN, Vector3, _position
from .observables import force_energy
from .planar_stack import PlanarStackProblem, PlanarStackSolution, solve_planar_stack
from .potential_display import (
    potential_colour_scale,
    potential_interpolation,
    potential_refinements,
)
from .solver import OutsideDomain, SingularField, UnsupportedProblem
from .spherical_conductor import (
    SphericalConductorProblem,
    SphericalConductorSolution,
    solve_spherical_conductor,
)
from .spherical_stack import (
    SphericalStackProblem,
    SphericalStackSolution,
    solve_spherical_stack,
)
from .stack_switching import QuasistaticTransitionResult, StackSwitchResult
from .visual_seeds import _progressive, distinct_pool
from .visualization import (
    SliceSpec,
    SourceMask,
    _finite,
    contour_segments,
    dot,
    sub,
    trace_field_line,
    unit,
)

__all__ = [
    "sample_spherical_conductor_sweep",
    "sample_spherical_stack_sweep",
    "sample_planar_stack_view",
    "render_planar_stack_html",
    "write_planar_stack_html",
]

_NEAR_GUARD_MESSAGES = (
    "unresolved near-wall position",
    "unresolved near-source position",
)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_sweep_args(plane, resolution, line_steps, seeds, profile_samples):
    if plane is not None and not isinstance(plane, SliceSpec):
        raise TypeError("plane must be a SliceSpec or None")
    if not _is_int(resolution) or not 9 <= resolution <= 201:
        raise ValueError("resolution must be an integer in [9, 201]")
    if not _is_int(line_steps) or not 1 <= line_steps <= 5000:
        raise ValueError("line_steps must be an integer in [1, 5000]")
    if not _is_int(profile_samples) or not 9 <= profile_samples <= 361:
        raise ValueError("profile_samples must be an integer in [9, 361]")
    if seeds is not None:
        seed_list = tuple(islice(iter(seeds), 97))
        if len(seed_list) > 96:
            raise ValueError("at most 96 seed traces per frame")
        return seed_list
    return None


def _coalesced_sites(sources) -> list[tuple[Vector3, float]]:
    grouped: dict[Vector3, Fraction] = {}
    for source in sources:
        p = source.position_m
        grouped[p] = grouped.get(p, Fraction()) + Fraction(source.charge_c)
    return [(p, float(q)) for p, q in sorted(grouped.items()) if q != 0]


def _cross(a: Vector3, b: Vector3) -> Vector3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _choose_slice_axes(primary_vectors: list[Vector3], secondary_vectors: list[Vector3]) -> tuple[Vector3, Vector3]:
    """Choose orthonormal (u, v) containing the dominant primary and transverse features."""
    v_cand = max(primary_vectors, key=lambda vec: hypot(*vec), default=ORIGIN)
    v = unit(v_cand) if hypot(*v_cand) > 0 else (0.0, 0.0, 1.0)
    best_u: Vector3 | None = None
    best_sin = 0.0
    for vec in secondary_vectors:
        norm_vec = hypot(*vec)
        if norm_vec == 0.0:
            continue
        normal = _cross(v, vec)
        sin_norm = hypot(*normal)
        if sin_norm > 1e-12 * norm_vec and sin_norm > best_sin:
            best_sin = sin_norm
            best_u = _cross(normal, v)
    if best_u is not None and hypot(*best_u) > 0.0:
        u = unit(best_u)
        u_orth = tuple(u[i] - dot(u, v) * v[i] for i in range(3))
        if hypot(*u_orth) > 0.5:
            u = unit(u_orth)
            if abs(dot(u, v)) <= 1e-12:
                return u, v
    ref = (1.0, 0.0, 0.0) if abs(v[0]) < 0.9 else (0.0, 1.0, 0.0)
    u = unit(_cross(_cross(v, ref), v))
    u = unit(tuple(u[i] - dot(u, v) * v[i] for i in range(3)))
    return u, v


def _slice_plane_tol(plane: SliceSpec) -> float:
    span = min(plane.x_range_m[1] - plane.x_range_m[0], plane.y_range_m[1] - plane.y_range_m[0])
    return min(1e-10, 1e-9 * span)


def _source_masks_for_spheres(
    sites: list[tuple[Vector3, float]],
    surfaces: list[tuple[Vector3, float]],
    ref_radius_m: float,
) -> tuple[SourceMask, ...]:
    masks = []
    for point, _ in sites:
        clearances = [abs(hypot(*sub(point, center)) - radius) for center, radius in surfaces if radius > 0]
        neighbours = [hypot(*sub(point, other)) for other, _ in sites if other != point]
        min_clear = min(clearances, default=float("inf"))
        min_neigh = min(neighbours, default=float("inf"))
        size = min(ref_radius_m * 0.015, min_clear / 4.0, min_neigh / 4.0)
        if not isfinite(size) or size <= 0.0:
            size = max(ref_radius_m * 1e-4, 1e-12)
        masks.append(SourceMask(point, size, "display-exclusion"))
    return tuple(masks)


class _VisualNearWallAdapter:
    """Wrap a solver so M42a's 8-ULP unresolved-wall precision guard maps to SingularField."""

    def __init__(self, solution):
        self._solution = solution

    def potential_at(self, point_m: Vector3) -> float:
        try:
            return self._solution.potential_at(point_m)
        except UnsupportedProblem as exc:
            if str(exc) in _NEAR_GUARD_MESSAGES:
                raise SingularField(str(exc)) from exc
            raise

    def electric_field_at(self, point_m: Vector3) -> Vector3:
        try:
            return self._solution.electric_field_at(point_m)
        except UnsupportedProblem as exc:
            if str(exc) in _NEAR_GUARD_MESSAGES:
                raise SingularField(str(exc)) from exc
            raise


class _ComposableContext:
    """Duck-typed SamplingContext for composable spherical solvers."""

    def __init__(
        self,
        *,
        solution,
        raw_solution,
        backend: str,
        masks: tuple[SourceMask, ...],
        barrier_list: tuple[SphereBoundary, ...],
        region_fn,
        domain_center_m: Vector3,
        notes: tuple[str, ...],
        density_method: str,
        conductor_results_method: str,
    ):
        self.solution = solution
        self.raw_solution = raw_solution
        self.backend = backend
        self.masks = masks
        self._barriers = barrier_list
        self._region_fn = region_fn
        self.domain_center_m = domain_center_m
        self.domain_radius_m = None
        self.domain_cylinder = None
        self.notes = notes
        self.density_method = density_method
        self.conductor_results_method = conductor_results_method

    def region(self, point: Vector3) -> str:
        if any(hypot(*sub(point, m.center_m)) <= m.radius_m for m in self.masks):
            return "source-mask"
        return self._region_fn(point)

    def barriers(self):
        yield from self._barriers
        for mask in self.masks:
            yield SphereBoundary(mask.center_m, mask.radius_m, "source-mask")

    def first_hit(self, a: Vector3, b: Vector3):
        best = None
        for barrier in self.barriers():
            t = barrier.first_hit(a, b)
            if t is not None and (best is None or t < best[0]):
                best = (t, barrier.kind)
        return best


def _away_from_face(context: _ComposableContext, plane: SliceSpec, xy: tuple[float, float], normal_xy: tuple[float, float]):
    if not plane.contains(xy) or context.region(plane.world(xy)) != "vacuum":
        return None
    try:
        vector = _position(context.solution.electric_field_at(plane.world(xy)), "surface seed field")
    except (SingularField, OutsideDomain):
        return None
    magnitude = hypot(*vector)
    if magnitude <= 1e-8 or abs(dot(vector, plane.normal)) > 1e-7 * magnitude:
        return None
    component = dot(vector, plane.u) * normal_xy[0] + dot(vector, plane.v) * normal_xy[1]
    return 1 if component >= 0 else -1


def _spherical_seed_pool(
    context: _ComposableContext,
    plane: SliceSpec,
    sites: list[tuple[Vector3, float]],
    circle_faces: list[tuple[str, tuple[float, float], float, int]],
    *,
    background_e0: Vector3 | None = None,
    limit: int = 96,
):
    """Progressive interleaved seed pool for spherical charges, walls, and optional uniform E0."""
    span = min(plane.x_range_m[1] - plane.x_range_m[0], plane.y_range_m[1] - plane.y_range_m[0])
    families: list[list[tuple[tuple[float, float], int, str]]] = []

    def valid(xy: tuple[float, float]) -> bool:
        return plane.contains(xy) and context.region(plane.world(xy)) == "vacuum"

    plane_tol = _slice_plane_tol(plane)
    for index, (position, charge) in enumerate(sites):
        x, y, h = plane.project(position)
        if abs(h) > plane_tol:
            continue
        if h != 0.0 and context.region(plane.world((x, y))) == "metal":
            continue
        radius = max((m.radius_m for m in context.masks if m.center_m == position), default=span * 0.002) * 1.4
        group = []
        for fraction in _progressive():
            angle = 2.0 * pi * (fraction + 0.03125)
            xy = (x + radius * cos(angle), y + radius * sin(angle))
            if valid(xy):
                group.append((xy, 1 if charge > 0 else -1, f"charge:{index}"))
        families.append(group)

    for face_label, (cx, cy), radius, sign in circle_faces:
        if radius <= 0.0:
            continue
        offset = min(span * 0.002, radius * 0.01)
        group = []
        for fraction in _progressive():
            angle = 2.0 * pi * (fraction + 0.03125)
            normal = (sign * cos(angle), sign * sin(angle))
            xy = (cx + (radius + sign * offset) * cos(angle), cy + (radius + sign * offset) * sin(angle))
            direction = _away_from_face(context, plane, xy, normal)
            if direction is not None:
                group.append((xy, direction, f"face:{face_label}"))
        families.append(group)

    if background_e0 is not None:
        eu = dot(background_e0, plane.u)
        ev = dot(background_e0, plane.v)
        en = dot(background_e0, plane.normal)
        e_in = hypot(eu, ev)
        if e_in > 1e-12 and abs(en) <= 1e-7 * hypot(e_in, en):
            xlo, xhi = plane.x_range_m
            ylo, yhi = plane.y_range_m
            eps_x = 1e-3 * (xhi - xlo)
            eps_y = 1e-3 * (yhi - ylo)
            inflow_group = []
            # Seed along the dominant upstream perimeter edge of the uniform field.
            if abs(ev) >= abs(eu):
                y_edge = (ylo + eps_y) if ev > 0 else (yhi - eps_y)
                for fraction in _progressive(24):
                    x_pt = xlo + (xhi - xlo) * (0.04 + 0.92 * fraction)
                    xy = (x_pt, y_edge)
                    if valid(xy):
                        inflow_group.append((xy, 1, "background:inflow"))
            else:
                x_edge = (xlo + eps_x) if eu > 0 else (xhi - eps_x)
                for fraction in _progressive(24):
                    y_pt = ylo + (yhi - ylo) * (0.04 + 0.92 * fraction)
                    xy = (x_edge, y_pt)
                    if valid(xy):
                        inflow_group.append((xy, 1, "background:inflow"))
            if inflow_group:
                families.append(inflow_group)

    out = []
    for row in zip_longest(*families):
        for item in row:
            if item is not None:
                out.append(item)
                if len(out) == limit:
                    return out
    return out


def _sample_composable_frame(
    context: _ComposableContext,
    plane: SliceSpec,
    *,
    label: str,
    geometry: list[dict],
    sites: list[tuple[Vector3, float]],
    conductor_results: list[dict],
    profiles: list[dict],
    circle_faces: list[tuple[str, tuple[float, float], float, int]],
    background_e0: Vector3 | None = None,
    seeds=None,
    line_steps: int = 400,
) -> dict:
    """Build one standard conductor_sim.visualization.v1 frame for a composable solver."""
    n = plane.resolution
    xs = [plane.x_range_m[0] + i * (plane.x_range_m[1] - plane.x_range_m[0]) / (n - 1) for i in range(n)]
    ys = [plane.y_range_m[0] + i * (plane.y_range_m[1] - plane.y_range_m[0]) / (n - 1) for i in range(n)]
    grid = {"x_m": xs, "y_m": ys, "potential_v": [], "electric_field_v_per_m": [], "region": []}
    for y in ys:
        vv, ee, rr = [], [], []
        for x in xs:
            point = plane.world((x, y))
            region = context.region(point)
            if region in ("outside-domain", "source-mask"):
                vv.append(None)
                ee.append(None)
            else:
                try:
                    potential = _finite(context.solution.potential_at(point), "potential")
                except OutsideDomain:
                    vv.append(None)
                    ee.append(None)
                    region = "outside-domain"
                except SingularField:
                    vv.append(None)
                    ee.append(None)
                    region = "surface"
                else:
                    vv.append(potential)
                    try:
                        vector = _position(context.solution.electric_field_at(point), "solver field")
                        ee.append(vector)
                    except SingularField:
                        ee.append(None)
                        region = "surface"
                    except OutsideDomain:
                        ee.append(None)
            rr.append(region)
        grid["potential_v"].append(vv)
        grid["electric_field_v_per_m"].append(ee)
        grid["region"].append(rr)

    observed = sorted(abs(v) for row in grid["potential_v"] for v in row if v is not None)
    clip = observed[int(0.95 * (len(observed) - 1))] if observed else 1.0
    clip = clip if clip > 1e-12 else 1.0
    low = max(-clip, min((v for row in grid["potential_v"] for v in row if v is not None), default=0.0))
    high = min(clip, max((v for row in grid["potential_v"] for v in row if v is not None), default=0.0))
    levels = [low + (min(high, clip) - low) * i / 11.0 for i in range(1, 11)] if high - low > 1e-10 else []

    lines = []
    terminations: dict[str, int] = {}
    step = min(xs[1] - xs[0], ys[1] - ys[0]) * 0.2
    automatic = seeds is None
    if automatic:
        pool = _spherical_seed_pool(
            context, plane, sites, circle_faces, background_e0=background_e0, limit=96
        )
        seed_list = [(xy, direction) for xy, direction, _ in pool]
    else:
        pool = []
        seed_list = list(seeds)

    for seed_index, (xy, direction) in enumerate(seed_list):
        line = trace_field_line(
            context, plane, xy, direction=direction, step_m=step, max_steps=line_steps
        )
        terminations[line["termination"]] = terminations.get(line["termination"], 0) + 1
        if len(line["points_m"]) > 1:
            if automatic:
                line["seed_family"] = pool[seed_index][2]
            lines.append(line)
    if automatic:
        lines = distinct_pool(lines, plane)

    charges = [
        {"charge_c": q, "position_m": list(p), "slice_position_m": plane.project(p)}
        for p, q in sites
    ]
    frame = {
        "label": label,
        "backend": context.backend,
        "plane": {
            "origin_m": plane.origin_m,
            "u": plane.u,
            "v": plane.v,
            "x_range_m": plane.x_range_m,
            "y_range_m": plane.y_range_m,
            "resolution": plane.resolution,
        },
        "grid": grid,
        "contours": contour_segments(grid, levels, context, plane),
        "field_lines": lines,
        "line_termination_counts": terminations,
        "profiles": profiles,
        "geometry": geometry,
        "charges": charges,
        "conductor_results": conductor_results,
        "source_masks": [asdict(m) for m in context.masks],
        "domain_radius_m": context.domain_radius_m,
        "domain_cylinder": None,
        "display_clip_v": clip,
        "notes": list(context.notes) + [
            "Colours interpolate stored potential; asinh scale is shared across states without percentile clipping.",
            "Density changes reveal a nested precomputed trace pool; their count is not electric flux.",
        ],
        "density_method": context.density_method,
        "conductor_results_method": context.conductor_results_method,
        "field_line_pool": {
            "kind": "progressive-families" if automatic else "authored",
            "available": len(lines),
            "seed_budget": 96,
        },
        "domain_center_m": context.domain_center_m,
    }
    frame["potential_interpolation"] = potential_interpolation(frame)
    frame["potential_refinements"] = potential_refinements(context, plane, grid, context.masks)
    for patch in frame["potential_refinements"]:
        patch["potential_interpolation"] = potential_interpolation(dict(frame, grid=patch["grid"]))
    return frame


def _finalize_v1_bundle(frames: list[dict]) -> dict:
    bundle = {
        "schema": "conductor_sim.visualization.v1",
        "units": {"length": "m", "potential": "V", "field": "V/m", "density": "C/m^2"},
        "playback": "precomputed states; not browser-time numerical solving",
        "color_limit_v": max(f["display_clip_v"] for f in frames),
        "frames": frames,
    }
    bundle["potential_colour_scale"] = potential_colour_scale(frames)
    json.dumps(bundle, allow_nan=False)
    return bundle


# ---------------------------------------------------------------------------
# 1. M42a / M44 SphericalConductorSolution sweep
# ---------------------------------------------------------------------------


def _default_plane_for_spherical_conductor(
    solutions: list[SphericalConductorSolution], resolution: int
) -> SliceSpec:
    first = solutions[0].problem
    origin = first.center_m
    primary: list[Vector3] = []
    secondary: list[Vector3] = []
    if first.background_field is not None and hypot(*first.background_field.electric_field_v_per_m) > 0:
        primary.append(first.background_field.electric_field_v_per_m)
    for sol in solutions:
        prob = sol.problem
        for cav in prob.cavities:
            vec = sub(cav.center_m, origin)
            secondary.append(vec)
            if not primary:
                primary.append(vec)
        for pos, _ in _coalesced_sites(prob.sources):
            vec = sub(pos, origin)
            secondary.append(vec)
            if not primary:
                primary.append(vec)
    u, v = _choose_slice_axes(primary, secondary)
    reaches = [0.01]
    for sol in solutions:
        prob = sol.problem
        reaches.append(hypot(*sub(prob.center_m, origin)) + prob.outer_radius_m)
        for cav in prob.cavities:
            reaches.append(hypot(*sub(cav.center_m, origin)) + cav.radius_m)
        for pos, _ in _coalesced_sites(prob.sources):
            reaches.append(hypot(*sub(pos, origin)))
    extent = 1.55 * max(reaches)
    return SliceSpec(origin, u, v, (-extent, extent), (-extent, extent), resolution)


def sample_spherical_conductor_sweep(
    cases: Iterable[tuple[str, SphericalConductorProblem | SphericalConductorSolution]],
    *,
    plane: SliceSpec | None = None,
    resolution: int = 41,
    line_steps: int = 400,
    seeds=None,
    profile_samples: int = 91,
) -> dict:
    """Sample 1..24 M42a/M44 spherical-conductor states into a ``visualization.v1`` bundle."""
    seed_list = _validate_sweep_args(plane, resolution, line_steps, seeds, profile_samples)
    raw_cases = list(islice(iter(cases), 25))
    if not 1 <= len(raw_cases) <= 24:
        raise ValueError("a sweep needs 1 to 24 cases")

    resolved: list[tuple[str, SphericalConductorSolution]] = []
    for entry in raw_cases:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("each case must be a (label, problem_or_solution) tuple")
        label, item = entry
        if not isinstance(label, str) or not label.strip():
            raise ValueError("frame label must be nonempty text")
        if isinstance(item, SphericalConductorProblem):
            sol = solve_spherical_conductor(item)
        elif isinstance(item, SphericalConductorSolution):
            sol = item
        else:
            raise TypeError("expected SphericalConductorProblem or SphericalConductorSolution")
        resolved.append((label, sol))

    active_plane = plane if plane is not None else _default_plane_for_spherical_conductor(
        [sol for _, sol in resolved], resolution
    )

    frames = []
    for label, sol in resolved:
        prob = sol.problem
        sites = _coalesced_sites(prob.sources)
        surfaces = [(prob.center_m, prob.outer_radius_m)] + [
            (cav.center_m, cav.radius_m) for cav in prob.cavities
        ]
        ref_r = min(r for _, r in surfaces)
        masks = _source_masks_for_spheres(sites, surfaces, ref_r)
        barriers = tuple(SphereBoundary(c, r, "surface") for c, r in surfaces)

        def _region_fn(point: Vector3, _sol=sol) -> str:
            try:
                reg = _sol.region_at(point)
            except UnsupportedProblem as exc:
                if str(exc) in _NEAR_GUARD_MESSAGES:
                    return "surface"
                raise
            if reg.kind in ("metal", "outer_wall", "cavity_wall"):
                return "metal"
            return "vacuum"

        bg = prob.background_field
        bg_e0 = bg.electric_field_v_per_m if bg is not None else None
        method = (
            "exact analytical Kelvin image + uniform-field conductor surface density"
            if bg is not None
            else "exact analytical Kelvin image multicavity surface density"
        )
        notes = [
            "Analytical reference samples from SphericalConductorSolution (not FEMM output).",
            "Field lines are geometry traces, not charge trajectories; line count is not flux.",
            "Profiles follow great circles on sphere/cavity walls whose centers lie in the slice plane.",
            "Small display-exclusion discs avoid ideal point singularities; they are not physical source radii.",
        ]
        if bg is not None:
            ref_pt = bg.reference_point_m if bg.reference_point_m is not None else prob.center_m
            notes.append(
                f"Uniform background field E0 = {list(bg.electric_field_v_per_m)} V/m "
                f"with affine gauge V_bg(x) = -E0·(x - {list(ref_pt)})."
            )
            notes.append("Point-charge force_energy is intentionally unsupported when a uniform background field is active.")
        elif sites:
            fe = force_energy(sol)
            notes.append(
                f"Interaction energy U_total = {fe.energy.total_j:.6g} J "
                f"(direct {fe.energy.direct_j:.6g} J, induced {fe.energy.induced_j:.6g} J, "
                f"background {fe.energy.background_j:.6g} J)."
            )
        if prob.cavities:
            cav_summary = ", ".join(
                f"{cid}: {sol.inner_surface_charge_c[cid] * 1e9:.4g} nC"
                for cid in (c.cavity_id for c in prob.cavities)
            )
            notes.append(f"Sealed cavity inner-wall charges (Faraday shielded): {cav_summary}.")

        context = _ComposableContext(
            solution=_VisualNearWallAdapter(sol),
            raw_solution=sol,
            backend="SphericalConductorSolution",
            masks=masks,
            barrier_list=barriers,
            region_fn=_region_fn,
            domain_center_m=prob.center_m,
            notes=tuple(notes),
            density_method=method,
            conductor_results_method="Exact analytical SphericalConductorSolution conductor totals.",
        )

        # Geometry and seed faces in slice coordinates
        ox, oy, oh = active_plane.project(prob.center_m)
        outer_vis = abs(oh) < prob.outer_radius_m
        outer_r = sqrt(max(0.0, prob.outer_radius_m**2 - oh * oh)) if outer_vis else 0.0
        circle_faces: list[tuple[str, tuple[float, float], float, int]] = []
        if outer_vis and outer_r > 0.0:
            circle_faces.append((f"{prob.conductor_id}:outer", (ox, oy), outer_r, 1))

        if prob.cavities:
            cav_shapes = []
            for cav in prob.cavities:
                cx, cy, ch = active_plane.project(cav.center_m)
                cvis = outer_vis and abs(ch) < cav.radius_m
                cr = sqrt(max(0.0, cav.radius_m**2 - ch * ch)) if cvis else 0.0
                cav_shapes.append({
                    "cavity_id": cav.cavity_id,
                    "center_m": (cx, cy),
                    "radius_m": cr,
                    "visible": cvis,
                })
                if cvis and cr > 0.0:
                    circle_faces.append((f"{prob.conductor_id}:cavity:{cav.cavity_id}", (cx, cy), cr, -1))
            geometry = [{
                "kind": "multicavity_sphere",
                "name": prob.conductor_id,
                "center_m": (ox, oy),
                "outer_radius_m": outer_r,
                "visible": outer_vis,
                "cavities": cav_shapes,
            }]
        else:
            geometry = [{
                "kind": "sphere",
                "name": prob.conductor_id,
                "center_m": (ox, oy),
                "inner_radius_m": 0.0,
                "outer_radius_m": outer_r,
                "visible": outer_vis,
            }]

        # Great-circle density profiles for walls whose center lies in the slice plane
        angles = [pi * i / (profile_samples - 1) for i in range(profile_samples)]
        profiles = []
        if outer_vis and abs(oh) <= min(1e-10, 1e-9 * prob.outer_radius_m):
            outer_vals = []
            for theta in angles:
                direction = tuple(
                    cos(theta) * active_plane.v[i] + sin(theta) * active_plane.u[i] for i in range(3)
                )
                try:
                    outer_vals.append(_finite(sol._outer_surface_density_direction(direction), "outer density"))
                except SingularField:
                    outer_vals.append(None)
            profiles.append({
                "conductor": prob.conductor_id,
                "surface": "outer",
                "theta_rad": angles,
                "sigma_c_per_m2": outer_vals,
                "method": method,
            })
        for cav in prob.cavities:
            _, _, ch = active_plane.project(cav.center_m)
            if outer_vis and abs(ch) < cav.radius_m and abs(ch) <= min(1e-10, 1e-9 * cav.radius_m):
                cav_vals = []
                for theta in angles:
                    direction = tuple(
                        cos(theta) * active_plane.v[i] + sin(theta) * active_plane.u[i] for i in range(3)
                    )
                    try:
                        cav_vals.append(
                            _finite(sol._cavity_surface_density_direction(cav.cavity_id, direction), "cavity density")
                        )
                    except SingularField:
                        cav_vals.append(None)
                profiles.append({
                    "conductor": prob.conductor_id,
                    "surface": f"cavity:{cav.cavity_id}",
                    "theta_rad": angles,
                    "sigma_c_per_m2": cav_vals,
                    "method": method,
                })

        conductor_results = [asdict(c) for c in sol.conductor_results]

        frames.append(_sample_composable_frame(
            context,
            active_plane,
            label=label,
            geometry=geometry,
            sites=sites,
            conductor_results=conductor_results,
            profiles=profiles,
            circle_faces=circle_faces,
            background_e0=bg_e0,
            seeds=seed_list,
            line_steps=line_steps,
        ))

    return _finalize_v1_bundle(frames)


# ---------------------------------------------------------------------------
# 2. M42b / M43 SphericalStackSolution sweep & transition visual
# ---------------------------------------------------------------------------


def _default_plane_for_spherical_stack(
    solutions: list[SphericalStackSolution], resolution: int
) -> SliceSpec:
    first = solutions[0].problem
    origin = first.center_m
    primary: list[Vector3] = []
    secondary: list[Vector3] = []
    for sol in solutions:
        for pos, _ in _coalesced_sites(sol.problem.sources):
            vec = sub(pos, origin)
            secondary.append(vec)
            if not primary:
                primary.append(vec)
    u, v = _choose_slice_axes(primary, secondary)
    reaches = [0.01]
    for sol in solutions:
        prob = sol.problem
        offset = hypot(*sub(prob.center_m, origin))
        reaches.append(offset + prob.conductors[-1].outer_radius_m)
        if sol._exterior_sublayers:
            reaches.append(offset + float(sol._exterior_sublayers[-1][1]))
        for pos, _ in _coalesced_sites(prob.sources):
            reaches.append(hypot(*sub(pos, origin)))
    extent = 1.55 * max(reaches)
    return SliceSpec(origin, u, v, (-extent, extent), (-extent, extent), resolution)


def _spherical_stack_face_density(
    sol: SphericalStackSolution, conductor_index: int, face: str, direction: Vector3
) -> float:
    """Exact free surface charge density along unit direction on a spherical stack face."""
    prob = sol.problem
    cond = prob.conductors[conductor_index]
    cr = sol.conductor_results[conductor_index]
    if face == "inner":
        r = cond.inner_radius_m
        if conductor_index == 0 and sol._cavity is not None and sol._cavity.sites:
            r_frac = Fraction(r)
            r_sq = r_frac * r_frac
            four_pi_a = 4.0 * pi * r
            terms = []
            for site in sol._cavity.sites:
                radial_ex = tuple(
                    Fraction(site.position_m[i]) - Fraction(prob.center_m[i]) for i in range(3)
                )
                sep = hypot(*(float(r_frac * Fraction(direction[i]) - radial_ex[i]) for i in range(3)))
                if sep == 0.0:
                    raise SingularField("surface density is singular at a wall source")
                a2_minus_d2 = float(r_sq - sum((x * x for x in radial_ex), Fraction()))
                terms.append(-site.charge_c * a2_minus_d2 / (four_pi_a * sep**3))
            return fsum(terms)
        return cr.inner_surface_charge_c / (4.0 * pi * r * r)

    r = cond.outer_radius_m
    if (
        conductor_index == len(prob.conductors) - 1
        and not sol._exterior_sublayers
        and sol._exterior.sites
    ):
        r_frac = Fraction(r)
        r_sq = r_frac * r_frac
        four_pi_r = 4.0 * pi * r
        terms = [prob.permittivity_f_per_m * cr.potential_v / r]
        for site in sol._exterior.sites:
            radial_ex = tuple(
                Fraction(site.position_m[i]) - Fraction(prob.center_m[i]) for i in range(3)
            )
            sep = hypot(*(float(r_frac * Fraction(direction[i]) - radial_ex[i]) for i in range(3)))
            if sep == 0.0:
                raise SingularField("surface density is singular at a wall source")
            d2_minus_r2 = float(sum((x * x for x in radial_ex), Fraction()) - r_sq)
            terms.append(-site.charge_c * d2_minus_r2 / (four_pi_r * sep**3))
        return fsum(terms)
    return cr.outer_surface_charge_c / (4.0 * pi * r * r)


def _transition_notes(transition: StackSwitchResult | QuasistaticTransitionResult) -> list[str]:
    kind = "Quasi-static reversible transition" if isinstance(transition, QuasistaticTransitionResult) else "Ideal switch transition"
    dq = ", ".join(f"{name}: {val * 1e9:+.4g} nC" for name, val in transition.delta_q_c.items())
    notes = [
        f"{kind} ledger: ΔQ = [{dq}].",
        (
            f"Terminal transfers: Q_ground = {transition.charge_delivered_to_ground_c * 1e9:.4g} nC, "
            f"Q_supplies = {transition.charge_delivered_to_fixed_potential_supplies_c * 1e9:.4g} nC."
        ),
        (
            f"Field energy: U_initial = {transition.initial_field_energy_j:.6g} J, "
            f"U_final = {transition.final_field_energy_j:.6g} J, "
            f"ΔU = {transition.delta_field_energy_j:.6g} J; "
            f"W_supply = {transition.supply_work_j:.6g} J, "
            f"W_external = {transition.external_work_j:.6g} J, "
            f"residual = {transition.energy_residual_j:.6g} J."
        ),
    ]
    if isinstance(transition, QuasistaticTransitionResult):
        notes.append(
            f"Electrostatic work on agent = {transition.electrostatic_work_on_agent_j:.6g} J "
            f"({transition.idealization})."
        )
    return notes


def sample_spherical_stack_sweep(
    cases_or_transition: (
        StackSwitchResult
        | QuasistaticTransitionResult
        | Iterable[tuple[str, SphericalStackProblem | SphericalStackSolution]]
    ),
    *,
    plane: SliceSpec | None = None,
    resolution: int = 41,
    line_steps: int = 400,
    seeds=None,
    profile_samples: int = 91,
) -> dict:
    """Sample 1..24 M42b/M43 spherical-stack states (or a spherical transition) into ``visualization.v1``."""
    seed_list = _validate_sweep_args(plane, resolution, line_steps, seeds, profile_samples)
    transition_notes: list[str] = []

    if isinstance(cases_or_transition, (StackSwitchResult, QuasistaticTransitionResult)):
        if not isinstance(cases_or_transition.before, SphericalStackSolution) or not isinstance(
            cases_or_transition.after, SphericalStackSolution
        ):
            raise UnsupportedProblem(
                "sample_spherical_stack_sweep requires a spherical transition; "
                "use sample_planar_stack_view for planar transitions"
            )
        resolved = [("Before", cases_or_transition.before), ("After", cases_or_transition.after)]
        transition_notes = _transition_notes(cases_or_transition)
    else:
        raw_cases = list(islice(iter(cases_or_transition), 25))
        if not 1 <= len(raw_cases) <= 24:
            raise ValueError("a sweep needs 1 to 24 cases")
        resolved = []
        for entry in raw_cases:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("each case must be a (label, problem_or_solution) tuple")
            label, item = entry
            if not isinstance(label, str) or not label.strip():
                raise ValueError("frame label must be nonempty text")
            if isinstance(item, SphericalStackProblem):
                sol = solve_spherical_stack(item)
            elif isinstance(item, SphericalStackSolution):
                sol = item
            else:
                raise TypeError("expected SphericalStackProblem or SphericalStackSolution")
            resolved.append((label, sol))

    for label, sol in resolved:
        if any(sol._annulus_sites):
            raise UnsupportedProblem(
                f"state {label!r} contains active point charges inside an annulus; "
                "local field sampling in a charged annulus is unsupported"
            )

    active_plane = plane if plane is not None else _default_plane_for_spherical_stack(
        [sol for _, sol in resolved], resolution
    )

    frames = []
    for label, sol in resolved:
        prob = sol.problem
        sites = _coalesced_sites(prob.sources)
        radii: list[float] = []
        for cond in prob.conductors:
            if cond.inner_radius_m > 0.0:
                radii.append(cond.inner_radius_m)
            if cond.outer_radius_m != cond.inner_radius_m:
                radii.append(cond.outer_radius_m)
        surfaces = [(prob.center_m, r) for r in radii]
        ref_r = min(radii)
        masks = _source_masks_for_spheres(sites, surfaces, ref_r)
        barriers = tuple(SphereBoundary(prob.center_m, r, "surface") for r in radii)

        def _region_fn(point: Vector3, _sol=sol) -> str:
            reg = _sol.region_at(point)
            if reg.kind in ("metal", "inner_wall", "outer_wall", "thin_wall"):
                return "metal"
            return "vacuum"

        notes = [
            "Analytical reference samples from SphericalStackSolution (not FEMM output).",
            "Field lines are geometry traces, not charge trajectories; line count is not flux.",
            "Dashed teal circles mark concentric dielectric permittivity interfaces (V continuous; E jumps by kappa ratio).",
            "Small display-exclusion discs avoid ideal point singularities; they are not physical source radii.",
        ]
        if sol.field_energy_j is not None:
            notes.append(f"Source-free electrostatic field energy U = {sol.field_energy_j:.6g} J.")
        if sol.dielectric_interfaces:
            jump_ifaces = [d for d in sol.dielectric_interfaces if d.kind == "dielectric_interface"]
            if jump_ifaces:
                iface_summary = "; ".join(
                    f"r={d.coordinate_m:g} m (κ:{d.left_kappa:g}→{d.right_kappa:g}, "
                    f"σ_b={d.sigma_bound_c_per_m2 * 1e9:.4g} nC/m², Q_b={d.total_bound_charge_c * 1e9:.4g} nC)"
                    for d in jump_ifaces
                )
                notes.append(f"Dielectric interfaces: {iface_summary}.")
            bound_cond = [d for d in sol.dielectric_interfaces if d.kind != "dielectric_interface"]
            if bound_cond:
                notes.append(
                    f"Bound dielectric charges on conductor walls recorded ({len(bound_cond)} interfaces); "
                    "conductor table reports free charges."
                )
        notes.extend(transition_notes)

        density_method = "exact analytical spherical-stack free surface density (Kelvin or uniform radial)"
        context = _ComposableContext(
            solution=sol,
            raw_solution=sol,
            backend="SphericalStackSolution",
            masks=masks,
            barrier_list=barriers,
            region_fn=_region_fn,
            domain_center_m=prob.center_m,
            notes=tuple(notes),
            density_method=density_method,
            conductor_results_method="Exact analytical SphericalStackSolution free conductor totals.",
        )

        cx, cy, ch = active_plane.project(prob.center_m)
        geometry: list[dict] = []
        circle_faces: list[tuple[str, tuple[float, float], float, int]] = []
        for cond in prob.conductors:
            if cond.inner_radius_m == cond.outer_radius_m:
                vis = abs(ch) < cond.outer_radius_m
                r_sl = sqrt(max(0.0, cond.outer_radius_m**2 - ch * ch)) if vis else 0.0
                geometry.append({
                    "kind": "thin_sphere",
                    "name": cond.conductor_id,
                    "center_m": (cx, cy),
                    "radius_m": r_sl,
                    "visible": vis,
                })
                if vis and r_sl > 0.0:
                    circle_faces.append((f"{cond.conductor_id}:inner", (cx, cy), r_sl, -1))
                    circle_faces.append((f"{cond.conductor_id}:outer", (cx, cy), r_sl, 1))
            else:
                vis = abs(ch) < cond.outer_radius_m
                r_out = sqrt(max(0.0, cond.outer_radius_m**2 - ch * ch)) if vis else 0.0
                r_in = (
                    sqrt(max(0.0, cond.inner_radius_m**2 - ch * ch))
                    if (cond.inner_radius_m > 0.0 and abs(ch) < cond.inner_radius_m)
                    else 0.0
                )
                geometry.append({
                    "kind": "sphere",
                    "name": cond.conductor_id,
                    "center_m": (cx, cy),
                    "inner_radius_m": r_in,
                    "outer_radius_m": r_out,
                    "visible": vis,
                })
                if vis and r_in > 0.0:
                    circle_faces.append((f"{cond.conductor_id}:inner", (cx, cy), r_in, -1))
                if vis and r_out > 0.0:
                    circle_faces.append((f"{cond.conductor_id}:outer", (cx, cy), r_out, 1))

        for iface in sol.dielectric_interfaces:
            if iface.kind != "dielectric_interface" or iface.left_kappa == iface.right_kappa:
                continue
            r_if = iface.coordinate_m
            vis = abs(ch) < r_if
            r_sl = sqrt(max(0.0, r_if * r_if - ch * ch)) if vis else 0.0
            geometry.append({
                "kind": "dielectric_interface",
                "name": f"{iface.region}:{iface.gap_index if iface.gap_index is not None else 'ext'}:r={r_if:g}",
                "center_m": (cx, cy),
                "radius_m": r_sl,
                "left_kappa": iface.left_kappa,
                "right_kappa": iface.right_kappa,
                "visible": vis,
            })

        angles = [pi * i / (profile_samples - 1) for i in range(profile_samples)]
        profiles = []
        for idx, cond in enumerate(prob.conductors):
            faces = ("outer",) if cond.inner_radius_m == 0.0 else ("inner", "outer")
            for face in faces:
                face_r = cond.inner_radius_m if face == "inner" else cond.outer_radius_m
                if not (abs(ch) < face_r and abs(ch) <= min(1e-10, 1e-9 * face_r)):
                    continue
                vals = []
                for theta in angles:
                    direction = tuple(
                        cos(theta) * active_plane.v[i] + sin(theta) * active_plane.u[i]
                        for i in range(3)
                    )
                    try:
                        vals.append(
                            _finite(_spherical_stack_face_density(sol, idx, face, direction), "surface density")
                        )
                    except SingularField:
                        vals.append(None)
                profiles.append({
                    "conductor": cond.conductor_id,
                    "surface": face,
                    "theta_rad": angles,
                    "sigma_c_per_m2": vals,
                    "method": density_method,
                })

        conductor_results = [asdict(c) for c in sol.conductor_results]
        frames.append(_sample_composable_frame(
            context,
            active_plane,
            label=label,
            geometry=geometry,
            sites=sites,
            conductor_results=conductor_results,
            profiles=profiles,
            circle_faces=circle_faces,
            seeds=seed_list,
            line_steps=line_steps,
        ))

    return _finalize_v1_bundle(frames)


# ---------------------------------------------------------------------------
# 3. M42b / M43 PlanarStackSolution honest 1D view & JS-off HTML+SVG renderer
# ---------------------------------------------------------------------------


def _sample_planar_state(label: str, sol: PlanarStackSolution, samples_per_layer: int) -> dict:
    prob = sol.problem
    positions = prob.plate_positions_m
    pos_fracs = tuple(Fraction(p) for p in positions)
    x_origin_f = pos_fracs[0]
    x_origin_m = positions[0]
    span_f = pos_fracs[-1] - pos_fracs[0]
    margin_f = span_f * Fraction(3, 20)

    x_out: list[float] = []
    x_local_out: list[float] = []
    v_out: list[float] = []
    e_out: list[float | None] = []
    discontinuities: list[dict] = []

    def append_uniform_segment(x0_f: Fraction, x1_f: Fraction, n_pts: int, v_val: float, e_val: float):
        v_clean = _finite(v_val, "planar potential")
        e_clean = _finite(e_val, "planar electric field")
        u0 = float(x0_f - x_origin_f)
        u1 = float(x1_f - x_origin_f)
        prev_u = None
        for k in range(n_pts):
            xf = x0_f + (x1_f - x0_f) * Fraction(k, n_pts - 1)
            u = u0 if k == 0 else (u1 if k == n_pts - 1 else float(xf - x_origin_f))
            if prev_u is not None and u <= prev_u:
                continue
            prev_u = u
            x_out.append(_finite(float(xf), "planar x"))
            x_local_out.append(_finite(u, "planar local x"))
            v_out.append(v_clean)
            e_out.append(e_clean)

    def append_break(bx_f: Fraction, bv_f: Fraction, kind: str, text: str):
        bx = _finite(float(bx_f), "planar boundary x")
        bu = _finite(float(bx_f - x_origin_f), "planar boundary local x")
        bv = _finite(float(bv_f), "planar boundary potential")
        x_out.append(bx)
        x_local_out.append(bu)
        v_out.append(bv)
        e_out.append(None)
        discontinuities.append({"x_m": bx, "x_local_m": bu, "kind": kind, "label": text})

    # Left exterior (zero D, zero E)
    append_uniform_segment(
        pos_fracs[0] - margin_f, pos_fracs[0], max(3, samples_per_layer // 2 + 1),
        sol.plate_results[0].potential_v, 0.0,
    )
    append_break(pos_fracs[0], sol._state.voltages[0], "plate", prob.plate_ids[0])

    gaps_summary = []
    for g in range(len(positions) - 1):
        sublayers = sol._gap_sublayers[g]
        d_gap = sol.gap_displacements_c_per_m2[g]
        layer_rows = []
        v_cursor = sol._state.voltages[g]
        for idx, (lo_f, hi_f, kappa_f, e_f) in enumerate(sublayers):
            lo, hi = _finite(float(lo_f), "layer start"), _finite(float(hi_f), "layer end")
            u_lo = _finite(float(lo_f - x_origin_f), "layer local start")
            u_hi = _finite(float(hi_f - x_origin_f), "layer local end")
            kappa = _finite(float(kappa_f), "relative permittivity")
            e_val = _finite(float(e_f), "planar electric field")
            eps_layer = prob.permittivity_f_per_m if prob.gap_layers is None else EPSILON_0 * kappa
            p_val = (1.0 - EPSILON_0 / eps_layer) * d_gap
            layer_rows.append({
                "layer_index": idx,
                "x_start_m": lo,
                "x_end_m": hi,
                "x_local_start_m": u_lo,
                "x_local_end_m": u_hi,
                "relative_permittivity": kappa,
                "displacement_c_per_m2": d_gap,
                "electric_field_v_per_m": e_val,
                "polarization_c_per_m2": p_val,
            })
            # Sample exact rational sublayer coordinates in local x - x0 so translated
            # sub-ULP dielectric layers retain full separation and slope kink fidelity.
            prev_u = None
            for k in range(samples_per_layer):
                xf = lo_f if k == 0 else (hi_f if k == samples_per_layer - 1 else lo_f + (hi_f - lo_f) * Fraction(k, samples_per_layer - 1))
                u = u_lo if k == 0 else (u_hi if k == samples_per_layer - 1 else float(xf - x_origin_f))
                if prev_u is not None and u <= prev_u:
                    continue
                prev_u = u
                vf = v_cursor - (xf - lo_f) * e_f
                x_out.append(_finite(float(xf), "planar x"))
                x_local_out.append(_finite(u, "planar local x"))
                v_out.append(_finite(float(vf), "planar potential"))
                e_out.append(e_val)
            v_cursor -= (hi_f - lo_f) * e_f

            if idx + 1 < len(sublayers):
                next_kappa = float(sublayers[idx + 1][2])
                if kappa != next_kappa:
                    append_break(hi_f, v_cursor, "dielectric_interface", f"κ:{kappa:g}→{next_kappa:g}")

        gaps_summary.append({
            "gap_index": g,
            "x_start_m": positions[g],
            "x_end_m": positions[g + 1],
            "x_local_start_m": _finite(float(pos_fracs[g] - x_origin_f), "gap local start"),
            "x_local_end_m": _finite(float(pos_fracs[g + 1] - x_origin_f), "gap local end"),
            "displacement_c_per_m2": d_gap,
            "uniform_field_v_per_m": sol.gap_fields_v_per_m[g],
            "layers": layer_rows,
        })
        append_break(pos_fracs[g + 1], sol._state.voltages[g + 1], "plate", prob.plate_ids[g + 1])

    # Right exterior (zero D, zero E)
    append_uniform_segment(
        pos_fracs[-1], pos_fracs[-1] + margin_f, max(3, samples_per_layer // 2 + 1),
        sol.plate_results[-1].potential_v, 0.0,
    )

    plates = []
    for pos, pf, pr in zip(positions, pos_fracs, sol.plate_results):
        row = asdict(pr)
        row["x_m"] = pos
        row["x_local_m"] = _finite(float(pf - x_origin_f), "plate local x")
        plates.append(row)

    notes = [
        "Fringe-free 1D electrostatic model normal to +x with zero exterior displacement (D_left = D_right = 0).",
        "No 2D fringing field is fabricated; V(x) is continuous and E_x(x) is piecewise constant.",
        "Null breaks in E_x(x) mark exact jump discontinuities at conducting plates and dielectric kappa interfaces.",
    ]
    if prob.gap_layers is not None:
        notes.append("Layered linear isotropic dielectrics: D is uniform per gap; E_x = D/(ε0 κ) jumps across κ boundaries.")

    iface_local_coords: list[float] = []
    for g in range(len(positions) - 1):
        sublayers = sol._gap_sublayers[g]
        if prob.gap_layers is not None:
            iface_local_coords.append(_finite(float(sublayers[0][0] - x_origin_f), "interface local x"))
            for idx in range(len(sublayers) - 1):
                iface_local_coords.append(_finite(float(sublayers[idx][1] - x_origin_f), "interface local x"))
            iface_local_coords.append(_finite(float(sublayers[-1][1] - x_origin_f), "interface local x"))

    dielectric_interfaces = []
    for i, d in enumerate(sol.dielectric_interfaces):
        row = asdict(d)
        if i < len(iface_local_coords):
            row["x_local_m"] = iface_local_coords[i]
        else:
            row["x_local_m"] = _finite(float(Fraction(d.coordinate_m) - x_origin_f), "interface local x")
        dielectric_interfaces.append(row)

    return {
        "label": label,
        "area_m2": prob.area_m2,
        "permittivity_f_per_m": prob.permittivity_f_per_m,
        "field_energy_j": sol.field_energy_j,
        "d_left_c_per_m2": prob.d_left_c_per_m2,
        "d_right_c_per_m2": prob.d_right_c_per_m2,
        "x_origin_m": x_origin_m,
        "plates": plates,
        "gaps": gaps_summary,
        "dielectric_interfaces": dielectric_interfaces,
        "profile": {
            "x_m": x_out,
            "x_local_m": x_local_out,
            "potential_v": v_out,
            "electric_field_v_per_m": e_out,
            "discontinuities": discontinuities,
        },
        "notes": notes,
    }


def _transition_record(item: StackSwitchResult | QuasistaticTransitionResult) -> dict:
    is_qs = isinstance(item, QuasistaticTransitionResult)
    rec = {
        "kind": "quasistatic" if is_qs else "switch",
        "delta_q_c": dict(item.delta_q_c),
        "terminal_transfers": [
            {
                "members": list(t.members),
                "constraint": type(t.constraint).__name__,
                "potential_v": (0.0 if type(t.constraint).__name__ == "Grounded" else t.constraint.potential_v),
                "charge_delivered_c": t.charge_delivered_c,
            }
            for t in item.terminal_transfers
        ],
        "charge_delivered_to_ground_c": item.charge_delivered_to_ground_c,
        "charge_delivered_to_fixed_potential_supplies_c": item.charge_delivered_to_fixed_potential_supplies_c,
        "initial_field_energy_j": item.initial_field_energy_j,
        "final_field_energy_j": item.final_field_energy_j,
        "delta_field_energy_j": item.delta_field_energy_j,
        "supply_work_j": item.supply_work_j,
        "external_work_j": item.external_work_j,
        "energy_residual_j": item.energy_residual_j,
    }
    if is_qs:
        rec["electrostatic_work_on_agent_j"] = item.electrostatic_work_on_agent_j
        rec["idealization"] = item.idealization
    return rec


def sample_planar_stack_view(
    item: (
        PlanarStackProblem
        | PlanarStackSolution
        | StackSwitchResult
        | QuasistaticTransitionResult
        | Iterable[tuple[str, PlanarStackProblem | PlanarStackSolution]]
    ),
    *,
    samples_per_layer: int = 21,
) -> dict:
    """Build a serializable 1D ``conductor_sim.planar_stack_view.v1`` record."""
    if not _is_int(samples_per_layer) or not 2 <= samples_per_layer <= 201:
        raise ValueError("samples_per_layer must be an integer in [2, 201]")

    transition = None
    if isinstance(item, PlanarStackProblem):
        resolved = [("State 1", solve_planar_stack(item))]
    elif isinstance(item, PlanarStackSolution):
        resolved = [("State 1", item)]
    elif isinstance(item, (StackSwitchResult, QuasistaticTransitionResult)):
        if not isinstance(item.before, PlanarStackSolution) or not isinstance(item.after, PlanarStackSolution):
            raise UnsupportedProblem(
                "sample_planar_stack_view requires a planar transition; "
                "use sample_spherical_stack_sweep for spherical transitions"
            )
        resolved = [("Before", item.before), ("After", item.after)]
        transition = _transition_record(item)
    else:
        raw_cases = list(islice(iter(item), 25))
        if not 1 <= len(raw_cases) <= 24:
            raise ValueError("planar stack view needs 1 to 24 states")
        resolved = []
        for entry in raw_cases:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("each state must be a (label, problem_or_solution) tuple")
            label, obj = entry
            if not isinstance(label, str) or not label.strip():
                raise ValueError("state label must be nonempty text")
            if isinstance(obj, PlanarStackProblem):
                resolved.append((label, solve_planar_stack(obj)))
            elif isinstance(obj, PlanarStackSolution):
                resolved.append((label, obj))
            else:
                raise TypeError("expected PlanarStackProblem or PlanarStackSolution")

    states = [_sample_planar_state(label, sol, samples_per_layer) for label, sol in resolved]
    record = {
        "schema": "conductor_sim.planar_stack_view.v1",
        "dimension": "1D fringe-free (+x normal)",
        "units": {
            "length": "m",
            "area": "m^2",
            "potential": "V",
            "field": "V/m",
            "displacement": "C/m^2",
            "charge": "C",
            "energy": "J",
        },
        "states": states,
        "transition": transition,
    }
    json.dumps(record, allow_nan=False)
    return record


def _fmt(val: float | None, *, scale: float = 1.0) -> str:
    if val is None:
        return "n/a"
    if type(val) not in (int, float) or not isfinite(val):
        raise ValueError(f"expected finite numeric value, got {val!r}")
    v = float(val) * scale
    if not isfinite(v):
        raise ValueError(f"scaled numeric value is nonfinite: {v!r}")
    if abs(v) < 1e-300:
        return "0"
    return f"{v:.4g}"


def _escape_json_for_script(payload: dict) -> str:
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _layer_fill(kappa: float) -> str:
    if abs(kappa - 1.0) <= 1e-12:
        return "#f5f8fb"
    palette = ["#d9efe8", "#e8f0d8", "#f7ecd2", "#e3e8f6", "#f2e2ea"]
    idx = int(round(kappa * 3.0)) % len(palette)
    return palette[idx]


def _fmt_exact(val: float) -> str:
    if type(val) not in (int, float) or not isfinite(val):
        raise ValueError(f"expected finite numeric value, got {val!r}")
    return repr(float(val))


def _resolve_planar_coords(state: dict) -> dict:
    """Resolve one consistent coordinate frame for SVG schematic, guides, and HTML tables."""
    prof = state["profile"]
    raw_origin = state.get("x_origin_m", 0.0)
    if type(raw_origin) not in (int, float) or not isfinite(raw_origin):
        raise ValueError(f"expected finite numeric x_origin_m, got {raw_origin!r}")
    x_origin = float(raw_origin)
    use_local = "x_local_m" in prof
    shifted = use_local and x_origin != 0.0

    def _to_coord(val: float) -> float:
        if type(val) not in (int, float) or not isfinite(val):
            raise ValueError(f"expected finite numeric coordinate, got {val!r}")
        return float(Fraction(val) - Fraction(x_origin)) if use_local else float(val)

    def _opt_num(mapping: dict, key: str) -> float | None:
        if not use_local or key not in mapping or mapping[key] is None:
            return None
        val = mapping[key]
        if type(val) not in (int, float) or not isfinite(val):
            raise ValueError(f"expected finite numeric {key}, got {val!r}")
        return float(val)

    # Profile break coordinates from exact x_local_m at every electric_field_v_per_m == None
    discs = prof["discontinuities"]
    break_locals: list[float] = []
    if use_local:
        px = prof["x_local_m"]
        pe = prof["electric_field_v_per_m"]
        break_locals = [float(px[i]) for i, e in enumerate(pe) if e is None]
    disc_coords: list[float] = []
    for k, d in enumerate(discs):
        val = _opt_num(d, "x_local_m")
        if val is None and use_local and len(break_locals) == len(discs):
            val = break_locals[k]
        if val is None:
            val = _to_coord(d["x_m"])
        disc_coords.append(val)

    # Align discontinuity guides to gap interior kappa jumps and plates
    plate_disc_coords = [c for d, c in zip(discs, disc_coords) if d.get("kind") == "plate"]
    jump_disc_coords = [c for d, c in zip(discs, disc_coords) if d.get("kind") == "dielectric_interface"]

    plates = state["plates"]
    gaps = state["gaps"]
    ifaces = state["dielectric_interfaces"]

    # Check if dielectric_interfaces maps 1-to-1 to all gap boundaries (left + interior + right per gap)
    total_gap_bounds = sum(len(g["layers"]) + 1 for g in gaps if g["layers"])
    align_ifaces = len(ifaces) == total_gap_bounds

    # Also track per-gap kappa jumps to align jump_disc_coords when possible
    total_kappa_jumps = sum(
        1
        for g in gaps
        for l0, l1 in zip(g["layers"], g["layers"][1:])
        if l0["relative_permittivity"] != l1["relative_permittivity"]
    )
    align_jumps = len(jump_disc_coords) == total_kappa_jumps

    # Resolve each gap's boundary array (len(layers) + 1) using all redundant local sources
    gap_bounds: list[list[float]] = []
    iface_cursor = 0
    jump_cursor = 0
    for g_idx, g in enumerate(gaps):
        layers = g["layers"]
        if not layers:
            gap_bounds.append([])
            continue
        bounds: list[float] = []
        n_layers = len(layers)
        for j in range(n_layers + 1):
            val = None
            if j > 0:
                val = _opt_num(layers[j - 1], "x_local_end_m")
            if val is None and j < n_layers:
                val = _opt_num(layers[j], "x_local_start_m")
            if val is None and j == 0:
                val = _opt_num(g, "x_local_start_m")
                if val is None and g_idx < len(plates):
                    val = _opt_num(plates[g_idx], "x_local_m")
                if val is None and len(plate_disc_coords) == len(plates) and g_idx < len(plate_disc_coords):
                    val = plate_disc_coords[g_idx]
            if val is None and j == n_layers:
                val = _opt_num(g, "x_local_end_m")
                if val is None and g_idx + 1 < len(plates):
                    val = _opt_num(plates[g_idx + 1], "x_local_m")
                if val is None and len(plate_disc_coords) == len(plates) and g_idx + 1 < len(plate_disc_coords):
                    val = plate_disc_coords[g_idx + 1]
            if val is None and align_ifaces:
                val = _opt_num(ifaces[iface_cursor + j], "x_local_m")
            is_jump = (
                0 < j < n_layers
                and layers[j - 1]["relative_permittivity"] != layers[j]["relative_permittivity"]
            )
            if is_jump:
                if val is None and align_jumps:
                    val = jump_disc_coords[jump_cursor]
                jump_cursor += 1
            if val is None:
                global_x = layers[j - 1]["x_end_m"] if j > 0 else layers[0]["x_start_m"]
                val = _to_coord(global_x)
            bounds.append(val)
        iface_cursor += n_layers + 1
        gap_bounds.append(bounds)

    # Resolve plate coordinates using plate x_local_m, adjacent gap_bounds, plate_disc_coords, then fallback
    plate_coords: list[float] = []
    for p_idx, p in enumerate(plates):
        val = _opt_num(p, "x_local_m")
        if val is None and p_idx < len(gap_bounds) and gap_bounds[p_idx]:
            val = gap_bounds[p_idx][0]
        if val is None and p_idx > 0 and p_idx - 1 < len(gap_bounds) and gap_bounds[p_idx - 1]:
            val = gap_bounds[p_idx - 1][-1]
        if val is None and len(plate_disc_coords) == len(plates):
            val = plate_disc_coords[p_idx]
        if val is None:
            val = _to_coord(p["x_m"])
        plate_coords.append(val)

    # Resolve dielectric interface coordinates from aligned gap_bounds, else own x_local_m / fallback
    flat_bounds = [b for row in gap_bounds for b in row]
    iface_coords: list[float] = []
    for idx, d in enumerate(ifaces):
        val = _opt_num(d, "x_local_m")
        if val is None and align_ifaces:
            val = flat_bounds[idx]
        if val is None:
            val = _to_coord(d["coordinate_m"])
        iface_coords.append(val)

    # Keep discontinuity guide coordinates aligned with resolved plates & interior kappa jumps
    if len(plate_disc_coords) == len(plate_coords) or align_jumps:
        p_cur = 0
        j_cur = 0
        jump_resolved = [
            gap_bounds[g_idx][j]
            for g_idx, g in enumerate(gaps)
            for j in range(1, len(g["layers"]))
            if g["layers"][j - 1]["relative_permittivity"] != g["layers"][j]["relative_permittivity"]
        ]
        for k, d in enumerate(discs):
            if d.get("kind") == "plate" and p_cur < len(plate_coords):
                disc_coords[k] = plate_coords[p_cur]
                p_cur += 1
            elif d.get("kind") == "dielectric_interface" and align_jumps and j_cur < len(jump_resolved):
                disc_coords[k] = jump_resolved[j_cur]
                j_cur += 1

    return {
        "x_origin": x_origin,
        "use_local": use_local,
        "shifted": shifted,
        "plate_coords": plate_coords,
        "gap_bounds": gap_bounds,
        "iface_coords": iface_coords,
        "disc_coords": disc_coords,
    }


def _render_planar_state_svg(state: dict, coords: dict | None = None) -> str:
    prof = state["profile"]
    resolved = coords if coords is not None else _resolve_planar_coords(state)
    x_origin = resolved["x_origin"]
    use_local = resolved["use_local"]
    xs = prof["x_local_m"] if use_local else prof["x_m"]
    vs = prof["potential_v"]
    es = prof["electric_field_v_per_m"]
    x_lo, x_hi = min(xs), max(xs)
    x_span = x_hi - x_lo or 1.0
    axis_label = f"x − x₀ (m)  [x₀ = {_fmt_exact(x_origin)} m]" if (use_local and x_origin != 0.0) else "x (m)"

    W = 760
    left, right = 78, W - 28

    def sx(x: float) -> float:
        return left + (x - x_lo) / x_span * (right - left)

    plate_coords = resolved["plate_coords"]
    gap_bounds = resolved["gap_bounds"]
    disc_coords = resolved["disc_coords"]

    # 1. Cross-section schematic SVG (height 125)
    schem_parts = [
        f'<svg viewBox="0 0 {W} 125" class="chart" role="img" aria-label="1D planar conductor and dielectric schematic">',
        f'<rect x="{left}" y="22" width="{right - left}" height="74" fill="#fbfcfe" stroke="#cbd6e2"/>',
        f'<text x="{(left + sx(plate_coords[0])) / 2:.1f}" y="63" text-anchor="middle" class="muted">D=0</text>',
        f'<text x="{(sx(plate_coords[-1]) + right) / 2:.1f}" y="63" text-anchor="middle" class="muted">D=0</text>',
    ]
    for g_idx, gap in enumerate(state["gaps"]):
        bounds = gap_bounds[g_idx]
        for l_idx, layer in enumerate(gap["layers"]):
            lx0, lx1 = bounds[l_idx], bounds[l_idx + 1]
            x0, x1 = sx(lx0), sx(lx1)
            fill = _layer_fill(layer["relative_permittivity"])
            schem_parts.append(
                f'<rect x="{x0:.2f}" y="22" width="{max(1.0, x1 - x0):.2f}" height="74" '
                f'fill="{fill}" stroke="#7ea69f" stroke-dasharray="4,3"/>'
            )
            if x1 - x0 > 34:
                schem_parts.append(
                    f'<text x="{(x0 + x1) / 2:.1f}" y="63" text-anchor="middle" class="lbl">'
                    f'κ={_fmt(layer["relative_permittivity"])}</text>'
                )
    for p_idx, plate in enumerate(state["plates"]):
        px = sx(plate_coords[p_idx])
        schem_parts.append(f'<line x1="{px:.2f}" y1="16" x2="{px:.2f}" y2="102" stroke="#2c4459" stroke-width="4"/>')
        schem_parts.append(
            f'<text x="{px:.1f}" y="13" text-anchor="middle" class="plate-lbl">{escape(str(plate["plate_id"]))}</text>'
        )
        schem_parts.append(
            f'<text x="{px:.1f}" y="116" text-anchor="middle" class="muted">V={_fmt(plate["potential_v"])}V</text>'
        )
    schem_parts.append("</svg>")

    # Helper for V(x) and E_x(x) SVG plots
    def line_plot(values: list[float | None], y_label: str, color: str, *, segmented: bool) -> str:
        H = 190
        top, bottom = 22, H - 36
        finite_vals = [v for v in values if v is not None]
        lo = min(finite_vals + [0.0]) if finite_vals else -1.0
        hi = max(finite_vals + [0.0]) if finite_vals else 1.0
        pad = max((hi - lo) * 0.12, max(abs(lo), abs(hi)) * 1e-6, 1e-12)
        lo -= pad
        hi += pad

        def sy(val: float) -> float:
            return bottom - (val - lo) / (hi - lo) * (bottom - top)

        parts = [
            f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{escape(y_label)} versus x">',
            f'<rect x="{left}" y="{top}" width="{right - left}" height="{bottom - top}" fill="#fbfcfe" stroke="#cbd6e2"/>',
        ]
        # Horizontal grid + y ticks
        for k in range(5):
            yv = lo + (hi - lo) * k / 4.0
            py = sy(yv)
            parts.append(f'<line x1="{left}" y1="{py:.2f}" x2="{right}" y2="{py:.2f}" stroke="#e3eaf1"/>')
            parts.append(f'<text x="{left - 7}" y="{py + 4:.2f}" text-anchor="end" class="muted">{_fmt(yv)}</text>')
        # Vertical guides at plates and dielectric interfaces
        for disc, dc in zip(prof["discontinuities"], disc_coords):
            px = sx(dc)
            stroke = "#4d6478" if disc["kind"] == "plate" else "#0d7c75"
            dash = "3,3" if disc["kind"] == "plate" else "5,3"
            parts.append(
                f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{bottom}" '
                f'stroke="{stroke}" stroke-dasharray="{dash}" opacity="0.65"/>'
            )
        # X ticks
        for k in range(5):
            xv = x_lo + x_span * k / 4.0
            px = sx(xv)
            parts.append(f'<text x="{px:.2f}" y="{H - 18}" text-anchor="middle" class="muted">{_fmt(xv)}</text>')
        parts.append(f'<text x="{(left + right) / 2:.1f}" y="{H - 3}" text-anchor="middle" class="lbl">{escape(axis_label)}</text>')
        parts.append(f'<text x="{left + 4}" y="15" class="lbl">{escape(y_label)}</text>')

        if not segmented:
            pts = " ".join(f"{sx(x):.2f},{sy(v):.2f}" for x, v in zip(xs, values) if v is not None)
            if pts:
                parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{pts}"/>')
        else:
            seg: list[str] = []
            for x, v in zip(xs, values):
                if v is None:
                    if len(seg) >= 2:
                        parts.append(
                            f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(seg)}"/>'
                        )
                    seg = []
                else:
                    seg.append(f"{sx(x):.2f},{sy(v):.2f}")
            if len(seg) >= 2:
                parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(seg)}"/>')
        parts.append("</svg>")
        return "\n".join(parts)

    v_svg = line_plot(vs, "Potential V(x) [V] — continuous", "#13758a", segmented=False)
    e_svg = line_plot(es, "Electric field E_x(x) [V/m] — piecewise constant (gaps at discontinuities)", "#b34424", segmented=True)
    return "\n".join([schem_parts_str := "\n".join(schem_parts), v_svg, e_svg])


def render_planar_stack_html(record: dict, *, title: str = "Planar Conductor Stack (1D)") -> str:
    """Render a self-contained, JS-off-complete offline HTML+SVG report for a 1D planar stack."""
    if not isinstance(record, dict) or record.get("schema") != "conductor_sim.planar_stack_view.v1":
        raise ValueError("expected a conductor_sim.planar_stack_view.v1 record")
    escaped_json = _escape_json_for_script(record)

    sections = []
    if record.get("transition") is not None:
        tr = record["transition"]
        dq_rows = "".join(
            f"<tr><td>{escape(pid)}</td><td>{_fmt(val, scale=1e9)} nC</td></tr>"
            for pid, val in tr["delta_q_c"].items()
        )
        qs_extra = (
            f"<tr><td>Electrostatic work on agent</td><td>{_fmt(tr['electrostatic_work_on_agent_j'])} J</td></tr>"
            f"<tr><td>Idealization</td><td>{escape(tr['idealization'])}</td></tr>"
            if tr["kind"] == "quasistatic"
            else ""
        )
        sections.append(f"""
<section class="card">
  <h2>Transition Ledger ({escape(tr['kind'])})</h2>
  <div class="grid2">
    <table>
      <thead><tr><th>Quantity</th><th>Value</th></tr></thead>
      <tbody>
        <tr><td>Initial field energy U_i</td><td>{_fmt(tr['initial_field_energy_j'])} J</td></tr>
        <tr><td>Final field energy U_f</td><td>{_fmt(tr['final_field_energy_j'])} J</td></tr>
        <tr><td>ΔU = U_f − U_i</td><td>{_fmt(tr['delta_field_energy_j'])} J</td></tr>
        <tr><td>Supply work W_supply</td><td>{_fmt(tr['supply_work_j'])} J</td></tr>
        <tr><td>External work W_external</td><td>{_fmt(tr['external_work_j'])} J</td></tr>
        <tr><td>Energy residual</td><td>{_fmt(tr['energy_residual_j'])} J</td></tr>
        <tr><td>Charge to ground</td><td>{_fmt(tr['charge_delivered_to_ground_c'], scale=1e9)} nC</td></tr>
        <tr><td>Charge to fixed supplies</td><td>{_fmt(tr['charge_delivered_to_fixed_potential_supplies_c'], scale=1e9)} nC</td></tr>
        {qs_extra}
      </tbody>
    </table>
    <table>
      <thead><tr><th>Plate</th><th>ΔQ (After − Before)</th></tr></thead>
      <tbody>{dq_rows}</tbody>
    </table>
  </div>
</section>""")

    for state in record["states"]:
        coords = _resolve_planar_coords(state)
        svgs = _render_planar_state_svg(state, coords=coords)
        x_origin = coords["x_origin"]
        shifted = coords["shifted"]
        coord_col = "x − x₀ (m)" if shifted else "x (m)"
        span_col = "Span x − x₀ (m)" if shifted else "Span (m)"
        origin_meta = f" · Origin x₀ = {_fmt_exact(x_origin)} m" if shifted else ""

        plate_rows = "".join(
            f"<tr><td>{escape(str(p['plate_id']))}</td>"
            f"<td>{_fmt(px)}</td>"
            f"<td>{_fmt(p['potential_v'])}</td><td>{_fmt(p['net_charge_c'], scale=1e9)}</td>"
            f"<td>{_fmt(p['left_sigma_c_per_m2'], scale=1e9)}</td>"
            f"<td>{_fmt(p['right_sigma_c_per_m2'], scale=1e9)}</td></tr>"
            for p, px in zip(state["plates"], coords["plate_coords"])
        )
        layer_rows_list = []
        for g_idx, g in enumerate(state["gaps"]):
            if not _is_int(g["gap_index"]):
                raise ValueError("gap_index must be an integer")
            bounds = coords["gap_bounds"][g_idx]
            for l_idx, l in enumerate(g["layers"]):
                if not _is_int(l["layer_index"]):
                    raise ValueError("layer_index must be an integer")
                s0, s1 = bounds[l_idx], bounds[l_idx + 1]
                layer_rows_list.append(
                    f"<tr><td>{escape(str(g['gap_index']))}</td><td>{escape(str(l['layer_index']))}</td>"
                    f"<td>[{_fmt(s0)}, {_fmt(s1)}]</td>"
                    f"<td>{_fmt(l['relative_permittivity'])}</td>"
                    f"<td>{_fmt(l['displacement_c_per_m2'], scale=1e9)}</td>"
                    f"<td>{_fmt(l['electric_field_v_per_m'])}</td>"
                    f"<td>{_fmt(l['polarization_c_per_m2'], scale=1e9)}</td></tr>"
                )
        layer_rows = "".join(layer_rows_list)
        iface_section = ""
        if state["dielectric_interfaces"]:
            iface_rows = "".join(
                f"<tr><td>{escape(str(d['kind']))}</td>"
                f"<td>{_fmt(ic)}</td>"
                f"<td>{_fmt(d['left_kappa'])} → {_fmt(d['right_kappa'])}</td>"
                f"<td>{_fmt(d['sigma_bound_c_per_m2'], scale=1e9)}</td>"
                f"<td>{_fmt(d['total_bound_charge_c'], scale=1e9)}</td></tr>"
                for d, ic in zip(state["dielectric_interfaces"], coords["iface_coords"])
            )
            iface_section = f"""
  <h3>Bound Dielectric Interface Charges</h3>
  <table>
    <thead><tr><th>Boundary</th><th>{coord_col}</th><th>κ_L → κ_R</th><th>σ_b (nC/m²)</th><th>Q_b (nC)</th></tr></thead>
    <tbody>{iface_rows}</tbody>
  </table>"""
        notes_html = "".join(f"<li>{escape(str(n))}</li>" for n in state["notes"])
        sections.append(f"""
<section class="card">
  <h2>{escape(str(state['label']))}</h2>
  <p class="meta">Area A = {_fmt(state['area_m2'])} m² · Field energy U = {_fmt(state['field_energy_j'])} J · Exterior D = 0 C/m²{origin_meta}</p>
  {svgs}
  <h3>Plates (Free Charges)</h3>
  <table>
    <thead><tr><th>Plate</th><th>{coord_col}</th><th>V (V)</th><th>Q_net (nC)</th><th>σ_left (nC/m²)</th><th>σ_right (nC/m²)</th></tr></thead>
    <tbody>{plate_rows}</tbody>
  </table>
  <h3>Gap &amp; Dielectric Sub-Layers</h3>
  <table>
    <thead><tr><th>Gap</th><th>Layer</th><th>{span_col}</th><th>κ</th><th>D (nC/m²)</th><th>E_x (V/m)</th><th>P (nC/m²)</th></tr></thead>
    <tbody>{layer_rows}</tbody>
  </table>
  {iface_section}
  <ul class="notes">{notes_html}</ul>
</section>""")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title>
<style>
  body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;padding:24px;background:#f3f6fa;color:#172a3a}}
  main{{max-width:960px;margin:0 auto}}
  header{{margin-bottom:18px}}
  .kicker{{font-size:12px;font-weight:700;letter-spacing:.08em;color:#2b6777;text-transform:uppercase}}
  h1{{margin:4px 0 6px;font-size:24px}}
  h2{{margin:0 0 8px;font-size:19px}}
  h3{{margin:16px 0 6px;font-size:14px;color:#355066}}
  .sub,.meta{{margin:0 0 12px;color:#4d6478;font-size:13px}}
  .card{{background:#fff;border:1px solid #d5dfe8;border-radius:10px;padding:18px 20px;margin-bottom:18px;box-shadow:0 1px 3px rgba(16,39,58,.05)}}
  .chart{{width:100%;height:auto;display:block;margin:10px 0}}
  .lbl{{font-size:11px;fill:#223a4d;font-weight:600}}
  .plate-lbl{{font-size:11px;fill:#132b3e;font-weight:700}}
  .muted{{font-size:10px;fill:#566c80}}
  table{{width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:10px}}
  th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid #e4ebf2}}
  th{{background:#f5f8fb;color:#2c4459;font-weight:600}}
  .grid2{{display:grid;grid-template-columns:1.2fr 1fr;gap:16px}}
  .notes{{margin:10px 0 0;padding-left:18px;color:#4c6274;font-size:12px}}
  @media(max-width:720px){{.grid2{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<main>
  <header>
    <div class="kicker">conductor_sim / 1D fringe-free planar stack</div>
    <h1>{escape(title)}</h1>
    <p class="sub">Self-contained offline 1D electrostatic view. Continuous V(x) and piecewise-constant E_x(x) with explicit discontinuity breaks at plates and dielectric interfaces. Complete without JavaScript.</p>
  </header>
  {''.join(sections)}
</main>
<script id="planar-stack-data" type="application/json">{escaped_json}</script>
</body>
</html>
"""


def write_planar_stack_html(
    record: dict, path: str | Path, *, title: str = "Planar Conductor Stack (1D)"
) -> Path:
    """Write a self-contained offline 1D planar-stack HTML+SVG file atomically."""
    dest = Path(path)
    text = render_planar_stack_html(record, title=title)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=dest.name + ".", suffix=".tmp", dir=dest.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest
