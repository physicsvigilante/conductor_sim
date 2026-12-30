"""Honest 1D view and standalone JS-off HTML+SVG renderer for M42b/M43 planar stacks.

Internal module re-exported by ``conductor_sim.composable_visuals``.
"""
from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from html import escape
from itertools import islice
import json
from math import isfinite
import os
from pathlib import Path
from typing import Iterable

from ._html_report import (
    escape_json_for_script as _escape_json_for_script,
    fmt_exact as _fmt_exact,
    fmt_num as _fmt,
    write_html_atomic,
)
from .model import EPSILON_0
from .planar_stack import PlanarStackProblem, PlanarStackSolution, solve_planar_stack
from .solver import UnsupportedProblem
from .stack_switching import QuasistaticTransitionResult, StackSwitchResult
from .visualization import _finite

__all__ = [
    "sample_planar_stack_view",
    "render_planar_stack_html",
    "write_planar_stack_html",
]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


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


def _layer_fill(kappa: float) -> str:
    if abs(kappa - 1.0) <= 1e-12:
        return "#f5f8fb"
    palette = ["#d9efe8", "#e8f0d8", "#f7ecd2", "#e3e8f6", "#f2e2ea"]
    idx = int(round(kappa * 3.0)) % len(palette)
    return palette[idx]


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
    record: dict, path: str | os.PathLike[str], *, title: str = "Planar Conductor Stack (1D)"
) -> Path:
    """Write a self-contained offline 1D planar-stack HTML+SVG file atomically."""
    if not isinstance(path, (str, os.PathLike)) or not isinstance(os.fspath(path), str):
        raise TypeError("path must be a str or os.PathLike[str]")
    text = render_planar_stack_html(record, title=title)
    return write_html_atomic(path, text)
