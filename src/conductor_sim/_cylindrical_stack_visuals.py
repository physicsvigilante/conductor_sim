"""Honest radial view and standalone JS-off HTML+SVG renderer for M50 coaxial cylindrical stacks.

Internal module re-exported by ``conductor_sim.composable_visuals``.
"""
from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from html import escape
from itertools import islice
import json
from math import isfinite, ulp
import os
from pathlib import Path
import sys
from typing import Iterable

from ._html_report import (
    escape_json_for_script as _escape_json_for_script,
    fmt_exact as _fmt_exact,
    fmt_num as _fmt,
    write_html_atomic,
)
from .cylindrical_stack import (
    CylindricalStackProblem,
    CylindricalStackSolution,
    _ln_ratio_fraction,
    solve_cylindrical_stack,
)
from .solver import UnsupportedProblem
from .stack_switching import QuasistaticTransitionResult, StackSwitchResult
from .visualization import _finite

__all__ = [
    "sample_cylindrical_stack_view",
    "render_cylindrical_stack_html",
    "write_cylindrical_stack_html",
]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _frac_to_float(value: Fraction, label: str) -> float:
    try:
        out = float(value)
    except OverflowError as exc:
        raise UnsupportedProblem(f"{label} outside the binary64 range") from exc
    return _finite(out, label)


def _sample_cylindrical_state(
    label: str, sol: CylindricalStackSolution, samples_per_layer: int
) -> dict:
    prob = sol.problem
    conductors = prob.conductors
    r_max_cond = Fraction(conductors[-1].outer_radius_m)
    r_plot_max = min(r_max_cond * Fraction(23, 20), Fraction(sys.float_info.max))

    r_out: list[float] = []
    v_out: list[float] = []
    e_out: list[float | None] = []
    discontinuities: list[dict] = []

    def append_point(r_val: float, v_val: float, e_val: float | None) -> None:
        r_clean = _finite(r_val, "cylindrical radius")
        v_clean = _finite(v_val, "cylindrical potential")
        e_clean = None if e_val is None else _finite(e_val, "cylindrical electric field")
        r_out.append(r_clean)
        v_out.append(v_clean)
        e_out.append(e_clean)

    def append_break(br_f: Fraction, bv_f: Fraction, kind: str, text: str) -> None:
        br = _frac_to_float(br_f, "cylindrical boundary radius")
        bv = _frac_to_float(bv_f, "cylindrical boundary potential")
        append_point(br, bv, None)
        discontinuities.append({"r_m": br, "kind": kind, "label": text})

    def append_constant_segment(r0_f: Fraction, r1_f: Fraction, n_pts: int, v_val: float) -> None:
        prev_r = None
        for k in range(n_pts):
            rf = r0_f if k == 0 else (r1_f if k == n_pts - 1 else r0_f + (r1_f - r0_f) * Fraction(k, n_pts - 1))
            rv = _frac_to_float(rf, "cylindrical radius")
            if prev_r is not None and rv <= prev_r:
                continue
            prev_r = rv
            append_point(rv, v_val, 0.0)

    # Innermost cavity (if hollow)
    c0 = conductors[0]
    r0_in = Fraction(c0.inner_radius_m)
    if r0_in > 0:
        if sol.has_axial_line_charge:
            r_cut = max(r0_in * Fraction(1, 20), Fraction(ulp(0.0)))
            discontinuities.append({"r_m": 0.0, "kind": "axial_line_charge", "label": "λ₀"})
            # Only sample strictly positive binary64 cavity radii r in [r_cut, r0_in]; if r0_in == ulp(0.0),
            # no strictly positive binary64 float lies below r0_in, so never fabricate a finite sample at r = 0.
            if r_cut < r0_in:
                prev_r = None
                for k in range(samples_per_layer):
                    rf = r_cut if k == 0 else (r0_in if k == samples_per_layer - 1 else r_cut + (r0_in - r_cut) * Fraction(k, samples_per_layer - 1))
                    rv = _frac_to_float(rf, "cylindrical cavity radius")
                    if rv <= 0.0 or (prev_r is not None and rv <= prev_r):
                        continue
                    prev_r = rv
                    r_eval = Fraction(rv)
                    if r_eval >= r0_in:
                        r_eval = r0_in
                        vf = sol._state.voltages[0]
                    else:
                        vf = sol._state.voltages[0] + (sol._lambda_axis_exact * _ln_ratio_fraction(r_eval, r0_in)) / sol._two_pi_eps_bg
                    ef = sol._lambda_axis_exact / (sol._two_pi_eps_bg * r_eval)
                    append_point(rv, _frac_to_float(vf, "cylindrical cavity potential"), _frac_to_float(ef, "cylindrical cavity electric field"))
        else:
            append_constant_segment(Fraction(0), r0_in, max(3, samples_per_layer // 2 + 1), sol.conductor_results[0].potential_v)

    for i, cond in enumerate(conductors):
        r_in_f = Fraction(cond.inner_radius_m)
        r_out_f = Fraction(cond.outer_radius_m)
        v_f = sol._state.voltages[i]
        v_val = sol.conductor_results[i].potential_v

        if r_in_f > 0 and r_in_f == r_out_f:
            append_break(r_in_f, v_f, "thin_wall", cond.conductor_id)
        else:
            if r_in_f > 0:
                append_break(r_in_f, v_f, "inner_wall", f"{cond.conductor_id} (in)")
            append_constant_segment(r_in_f, r_out_f, max(3, samples_per_layer // 3 + 1), v_val)
            append_break(r_out_f, v_f, "outer_wall", f"{cond.conductor_id} (out)")

        # Annular gap i between conductor i and conductor i+1
        if i < len(conductors) - 1:
            sublayers = sol._gap_sublayers[i]
            q_enc = sol._state.right_faces[i]
            v_outer = sol._state.voltages[i + 1]
            for idx, (lo_f, hi_f, kappa_f, _ln_full, _s_full, _ebd) in enumerate(sublayers):
                tail_elastance = sum((row[4] for row in sublayers[idx + 1:]), Fraction())
                prev_r = None
                for k in range(samples_per_layer):
                    rf = lo_f if k == 0 else (hi_f if k == samples_per_layer - 1 else lo_f + (hi_f - lo_f) * Fraction(k, samples_per_layer - 1))
                    rv = _frac_to_float(rf, "cylindrical gap radius")
                    if prev_r is not None and rv <= prev_r:
                        continue
                    prev_r = rv
                    r_eval = lo_f if k == 0 else (hi_f if k == samples_per_layer - 1 else Fraction(rv))
                    elast = tail_elastance
                    if r_eval < hi_f:
                        elast += _ln_ratio_fraction(r_eval, hi_f) / (sol._two_pi_eps0_l * kappa_f)
                    vf = v_outer + q_enc * elast
                    ef = q_enc / (sol._two_pi_eps0_l * kappa_f * r_eval)
                    append_point(rv, _frac_to_float(vf, "cylindrical gap potential"), _frac_to_float(ef, "cylindrical gap electric field"))
                if idx + 1 < len(sublayers):
                    next_kappa = sublayers[idx + 1][2]
                    if kappa_f != next_kappa:
                        v_if = v_outer + q_enc * tail_elastance
                        append_break(
                            hi_f,
                            v_if,
                            "dielectric_interface",
                            f"κ:{float(kappa_f):g}→{float(next_kappa):g}",
                        )

    # Zero-field exterior outside outermost conductor
    append_constant_segment(r_max_cond, r_plot_max, max(3, samples_per_layer // 2 + 1), sol.conductor_results[-1].potential_v)

    conductor_rows = []
    for cond, cr in zip(conductors, sol.conductor_results):
        row = asdict(cr)
        row["inner_radius_m"] = cond.inner_radius_m
        row["outer_radius_m"] = cond.outer_radius_m
        conductor_rows.append(row)

    layer_rows = [asdict(lf) for lf in sol.gap_layer_fields]
    iface_rows = [asdict(di) for di in sol.dielectric_interfaces]

    notes = [
        f"Fringe-free coaxial cylindrical model of axial length L = {_fmt_exact(prob.length_m)} m with zero exterior displacement (D_outer = 0).",
        "Radial V(r) is continuous and logarithmic in each annular layer; E_r(r) decays as 1/r with peak |E_r| at each layer's inner radius.",
        "Null breaks in E_r(r) mark exact jump discontinuities at conductor walls and dielectric κ interfaces.",
    ]
    if sol.has_axial_line_charge:
        notes.append(
            f"Active axial line charge λ₀ = {_fmt(prob.axial_line_charge_c_per_m)} C/m at r = 0; "
            "cavity field diverges at r = 0 (plot truncated at 5% of inner cavity radius) and total field energy is undefined."
        )
    if sol.breakdown_violations:
        notes.append(
            f"DIELECTRIC BREAKDOWN EXCEEDED at: {', '.join(sol.breakdown_violations)}."
        )

    return {
        "label": label,
        "length_m": prob.length_m,
        "permittivity_f_per_m": prob.permittivity_f_per_m,
        "d_outer_c_per_m2": prob.d_outer_c_per_m2,
        "axial_line_charge_c_per_m": prob.axial_line_charge_c_per_m,
        "field_energy_j": sol.field_energy_j,
        "field_energy_per_length_j_per_m": sol.field_energy_per_length_j_per_m,
        "breakdown_violations": list(sol.breakdown_violations),
        "conductors": conductor_rows,
        "gap_layers": layer_rows,
        "dielectric_interfaces": iface_rows,
        "profile": {
            "r_m": r_out,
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


def sample_cylindrical_stack_view(
    item: (
        CylindricalStackProblem
        | CylindricalStackSolution
        | StackSwitchResult
        | QuasistaticTransitionResult
        | Iterable[tuple[str, CylindricalStackProblem | CylindricalStackSolution]]
    ),
    *,
    samples_per_layer: int = 21,
) -> dict:
    """Build a serializable ``conductor_sim.cylindrical_stack_view.v1`` record."""
    if not _is_int(samples_per_layer) or not 2 <= samples_per_layer <= 201:
        raise ValueError("samples_per_layer must be an integer in [2, 201]")

    transition = None
    if isinstance(item, CylindricalStackProblem):
        resolved = [("State 1", solve_cylindrical_stack(item))]
    elif isinstance(item, CylindricalStackSolution):
        resolved = [("State 1", item)]
    elif isinstance(item, (StackSwitchResult, QuasistaticTransitionResult)):
        if not (isinstance(item.before, CylindricalStackSolution) and isinstance(item.after, CylindricalStackSolution)):
            raise UnsupportedProblem("sample_cylindrical_stack_view requires a cylindrical stack transition")
        resolved = [("Before", item.before), ("After", item.after)]
        transition = _transition_record(item)
    elif isinstance(item, Iterable) and not isinstance(item, (str, bytes, dict)):
        raw_items = list(islice(item, 65))
        if not raw_items:
            raise ValueError("expected at least one (label, cylindrical stack) entry")
        if len(raw_items) > 64:
            raise ValueError("at most 64 states may be sampled in one cylindrical stack view")
        resolved = []
        for entry in raw_items:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("each entry must be a (label, CylindricalStackProblem | CylindricalStackSolution) pair")
            lbl, obj = entry
            if not isinstance(lbl, str) or not lbl.strip():
                raise ValueError("each state label must be a non-empty string")
            if isinstance(obj, CylindricalStackProblem):
                resolved.append((lbl, solve_cylindrical_stack(obj)))
            elif isinstance(obj, CylindricalStackSolution):
                resolved.append((lbl, obj))
            else:
                raise UnsupportedProblem("sequence entries must be CylindricalStackProblem or CylindricalStackSolution")
    else:
        raise UnsupportedProblem(
            "expected CylindricalStackProblem, CylindricalStackSolution, cylindrical transition, or sequence of pairs"
        )

    states = [_sample_cylindrical_state(lbl, sol, samples_per_layer) for lbl, sol in resolved]
    return {
        "schema": "conductor_sim.cylindrical_stack_view.v1",
        "units": "SI",
        "states": states,
        "transition": transition,
    }


def _svg_coaxial_cross_section(state: dict) -> str:
    size = 340
    cx = cy = 170.0
    max_px = 136.0
    if "axial_line_charge_c_per_m" in state:
        _require_finite_num(state["axial_line_charge_c_per_m"], "state.axial_line_charge_c_per_m")
    conductors = state.get("conductors") or []
    if not conductors:
        raise ValueError("cylindrical stack state must contain at least one conductor")
    layers = state.get("gap_layers") or []
    r_outer_max = max(float(c["outer_radius_m"]) for c in conductors)
    if r_outer_max <= 0 or not isfinite(r_outer_max):
        r_outer_max = 1.0

    def to_px(r: float) -> float:
        return (r / r_outer_max) * max_px

    parts = [
        f'<svg viewBox="0 0 {size} {size}" width="100%" style="max-width:340px" role="img" '
        f'aria-label="Coaxial cylindrical cross-section">',
        f'<rect x="0" y="0" width="{size}" height="{size}" fill="#ffffff" rx="8" stroke="#e2e8f0"/>',
    ]

    # Build annular fills from outermost to innermost so inner circles paint over outer ones
    items: list[tuple[float, str]] = []
    for idx, lf in enumerate(layers):
        r_hi = to_px(float(lf["r_outer_m"]))
        viol = bool(lf.get("exceeds_breakdown", False))
        kappa = float(lf["relative_permittivity"])
        fill = "#fee2e2" if viol else ("#e0f2fe" if kappa > 1.0 else "#f8fafc")
        stroke = "#dc2626" if viol else "#94a3b8"
        items.append(
            (
                r_hi,
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(r_hi, 1.5):.2f}" fill="{fill}" '
                f'stroke="{stroke}" stroke-width="0.9" stroke-dasharray="3,2"/>',
            )
        )
    for cond in conductors:
        r_in = to_px(float(cond["inner_radius_m"]))
        r_out = to_px(float(cond["outer_radius_m"]))
        v = float(cond["potential_v"])
        color = "#1d4ed8" if v > 0 else ("#b91c1c" if v < 0 else "#334155")
        if r_in == 0.0:
            items.append(
                (
                    r_out,
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(r_out, 2.5):.2f}" fill="{color}" fill-opacity="0.85" '
                    f'stroke="#0f172a" stroke-width="1.2"/>',
                )
            )
        elif abs(r_out - r_in) < 2.0:
            items.append(
                (
                    r_out,
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(r_out, 2.5):.2f}" fill="none" '
                    f'stroke="{color}" stroke-width="2.4"/>',
                )
            )
        else:
            r_mid = 0.5 * (r_in + r_out)
            sw = max(2.2, r_out - r_in)
            items.append(
                (
                    r_out,
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_mid:.2f}" fill="none" '
                    f'stroke="{color}" stroke-opacity="0.85" stroke-width="{sw:.2f}"/>'
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_out:.2f}" fill="none" stroke="#0f172a" stroke-width="0.8"/>'
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_in:.2f}" fill="none" stroke="#0f172a" stroke-width="0.8"/>',
                )
            )
    # Paint hollow cavity white if innermost shell is hollow
    r0_in_px = to_px(float(conductors[0]["inner_radius_m"]))
    if r0_in_px > 0:
        items.append(
            (
                r0_in_px - 0.1,
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(r0_in_px - 1.0, 0.5):.2f}" fill="#ffffff"/>',
            )
        )

    items.sort(key=lambda pair: pair[0], reverse=True)
    for _, elem in items:
        parts.append(elem)

    if float(state.get("axial_line_charge_c_per_m", 0.0)) != 0.0:
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="#dc2626"/>')

    # Radial axis arrow and legend text
    parts.append(
        f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + max_px + 12:.1f}" y2="{cy:.1f}" '
        f'stroke="#475569" stroke-width="1" stroke-dasharray="3,2"/>'
    )
    parts.append(f'<text x="{cx + max_px + 15:.1f}" y="{cy + 4:.1f}" font-size="11" fill="#475569">r</text>')
    parts.append(
        f'<text x="12" y="20" font-size="11" font-weight="600" fill="#0f172a">'
        f'Cross-section (R_max = {escape(_fmt(r_outer_max))} m)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_radial_plot(
    r_vals: list[float],
    y_vals: list[float | None],
    discontinuities: list[dict],
    y_label: str,
    color: str,
) -> str:
    w, h = 760, 230
    ml, mr, mt, mb = 78, 22, 24, 38
    pw, ph = w - ml - mr, h - mt - mb
    max_f = Fraction(sys.float_info.max)

    r_candidates = list(r_vals) + [float(d["r_m"]) for d in discontinuities]
    r_min_f = Fraction(min(r_candidates)) if r_candidates else Fraction(0)
    r_max_f = Fraction(max(r_candidates)) if r_candidates else Fraction(1)
    if r_max_f <= r_min_f:
        r_max_f = min(r_min_f + 1, max_f)
        if r_max_f <= r_min_f:
            r_min_f = r_max_f - 1
    r_span_f = r_max_f - r_min_f

    finite_y = [float(y) for y in y_vals if y is not None and isfinite(float(y))]
    flat_extreme = False
    if not finite_y:
        y_lo_f, y_hi_f = Fraction(-1), Fraction(1)
    else:
        y_min_f = Fraction(min(finite_y))
        y_max_f = Fraction(max(finite_y))
        if y_min_f == y_max_f:
            pad_f = max(abs(y_min_f) * Fraction(3, 20), Fraction(1))
            if y_min_f - pad_f >= -max_f and y_max_f + pad_f <= max_f:
                y_lo_f, y_hi_f = y_min_f - pad_f, y_max_f + pad_f
            else:
                flat_extreme = True
                y_lo_f, y_hi_f = y_min_f, y_max_f
        else:
            pad_f = (y_max_f - y_min_f) * Fraction(1, 10)
            y_lo_f = max(y_min_f - pad_f, -max_f)
            y_hi_f = min(y_max_f + pad_f, max_f)
    y_span_f = y_hi_f - y_lo_f

    def sx(rv: float) -> float:
        return ml + float((Fraction(rv) - r_min_f) / r_span_f) * pw

    def sy(yv: float) -> float:
        if flat_extreme or y_span_f == 0:
            return mt + 0.5 * ph
        return mt + (1.0 - float((Fraction(yv) - y_lo_f) / y_span_f)) * ph

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{escape(y_label, quote=True)}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="6" stroke="#e2e8f0"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    # Horizontal grid & y-axis ticks (exact Fraction interpolation prevents binary64 overflow)
    if flat_extreme or y_span_f == 0:
        py = mt + 0.5 * ph
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(
            f'<text x="{ml - 8}" y="{py + 4:.1f}" font-size="10" text-anchor="end" fill="#475569">'
            f'{escape(_fmt(float(y_lo_f)))}</text>'
        )
    else:
        for k in range(5):
            yv_f = y_lo_f + y_span_f * Fraction(k, 4)
            py = sy(float(yv_f))
            parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(
                f'<text x="{ml - 8}" y="{py + 4:.1f}" font-size="10" text-anchor="end" fill="#475569">'
                f'{escape(_fmt(float(yv_f)))}</text>'
            )

    if not flat_extreme and y_lo_f < 0 < y_hi_f:
        y0 = sy(0.0)
        parts.append(f'<line x1="{ml}" y1="{y0:.1f}" x2="{ml + pw}" y2="{y0:.1f}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,3"/>')

    # Vertical discontinuity guides
    for disc in discontinuities:
        rx = sx(float(disc["r_m"]))
        is_if = disc.get("kind") == "dielectric_interface"
        gcol = "#0284c7" if is_if else "#64748b"
        parts.append(
            f'<line x1="{rx:.1f}" y1="{mt}" x2="{rx:.1f}" y2="{mt + ph}" '
            f'stroke="{gcol}" stroke-width="1" stroke-dasharray="3,3" stroke-opacity="0.7"/>'
        )

    # Disjoint segments split on None breaks
    seg: list[str] = []
    for rv, yv in zip(r_vals, y_vals):
        if yv is None or not isfinite(float(yv)):
            if len(seg) >= 2:
                parts.append(
                    f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(seg)}"/>'
                )
            elif len(seg) == 1:
                px, py = seg[0].split(",")
                parts.append(f'<circle cx="{px}" cy="{py}" r="2.5" fill="{color}"/>')
            seg = []
        else:
            seg.append(f"{sx(float(rv)):.2f},{sy(float(yv)):.2f}")
    if len(seg) >= 2:
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(seg)}"/>')
    elif len(seg) == 1:
        px, py = seg[0].split(",")
        parts.append(f'<circle cx="{px}" cy="{py}" r="2.5" fill="{color}"/>')

    # X-axis ticks
    for k in range(5):
        rv_f = r_min_f + r_span_f * Fraction(k, 4)
        rv_val = float(rv_f)
        px = sx(rv_val)
        parts.append(
            f'<text x="{px:.1f}" y="{mt + ph + 16}" font-size="10" text-anchor="middle" fill="#475569">'
            f'{escape(_fmt(rv_val))}</text>'
        )
    parts.append(
        f'<text x="{ml + pw / 2:.1f}" y="{h - 6}" font-size="11" text-anchor="middle" fill="#0f172a">Radius r (m)</text>'
    )
    parts.append(
        f'<text x="{ml + 6}" y="{mt - 7}" font-size="11" font-weight="600" fill="#0f172a">{escape(y_label)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _require_finite_num(value: object, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite real number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} outside binary64 range") from exc
    if not isfinite(out) or (positive and out <= 0.0):
        raise ValueError(f"{label} must be {'positive and finite' if positive else 'finite'}")
    return out


def _validate_cylindrical_state_record(state: object) -> None:
    if not isinstance(state, dict):
        raise ValueError("each cylindrical stack state must be a dict")
    _require_finite_num(state.get("length_m"), "state.length_m", positive=True)
    if "axial_line_charge_c_per_m" in state:
        _require_finite_num(state["axial_line_charge_c_per_m"], "state.axial_line_charge_c_per_m")
    conductors = state.get("conductors")
    if not isinstance(conductors, list) or not conductors:
        raise ValueError("cylindrical stack state must contain a non-empty conductors list")
    for c in conductors:
        if not isinstance(c, dict):
            raise ValueError("each conductor entry must be a dict")
        _require_finite_num(c.get("inner_radius_m"), "conductor.inner_radius_m")
        _require_finite_num(c.get("outer_radius_m"), "conductor.outer_radius_m", positive=True)
        _require_finite_num(c.get("potential_v"), "conductor.potential_v")

    gap_layers = state.get("gap_layers")
    if not isinstance(gap_layers, list):
        raise ValueError("cylindrical stack state.gap_layers must be a list")
    expected_violations: list[str] = []
    for lf in gap_layers:
        if not isinstance(lf, dict):
            raise ValueError("each gap_layer entry must be a dict")
        g_idx = lf.get("gap_index")
        l_idx = lf.get("layer_index")
        if not _is_int(g_idx) or g_idx < 0 or not _is_int(l_idx) or l_idx < 0:
            raise ValueError("gap_layer gap_index and layer_index must be non-negative integers")
        _require_finite_num(lf.get("r_inner_m"), "gap_layer.r_inner_m")
        _require_finite_num(lf.get("r_outer_m"), "gap_layer.r_outer_m", positive=True)
        _require_finite_num(lf.get("relative_permittivity"), "gap_layer.relative_permittivity", positive=True)
        max_field = _require_finite_num(lf.get("max_field_magnitude_v_per_m"), "gap_layer.max_field_magnitude_v_per_m")
        if max_field < 0.0:
            raise ValueError("gap_layer.max_field_magnitude_v_per_m must be >= 0")
        if "exceeds_breakdown" not in lf or not isinstance(lf["exceeds_breakdown"], bool):
            raise ValueError("gap_layer.exceeds_breakdown must be an explicit bool")
        exceeds = lf["exceeds_breakdown"]
        bd_field = lf.get("breakdown_field_v_per_m")
        bd_margin = lf.get("breakdown_margin_v_per_m")
        if bd_field is None:
            if bd_margin is not None or exceeds:
                raise ValueError("unrated gap_layer cannot have a breakdown margin or exceeds_breakdown=True")
        else:
            bd_val = _require_finite_num(bd_field, "gap_layer.breakdown_field_v_per_m", positive=True)
            margin_val = _require_finite_num(bd_margin, "gap_layer.breakdown_margin_v_per_m")
            if (margin_val < 0.0) != exceeds:
                raise ValueError("gap_layer.exceeds_breakdown is inconsistent with breakdown_margin_v_per_m")
            if max_field > bd_val and not exceeds:
                raise ValueError("gap_layer.max_field_magnitude_v_per_m exceeds breakdown_field_v_per_m while exceeds_breakdown is False")
            if max_field < bd_val and exceeds:
                raise ValueError("gap_layer.max_field_magnitude_v_per_m is below breakdown_field_v_per_m while exceeds_breakdown is True")
            margin_tol = 2 * max(
                Fraction(ulp(max_field)),
                Fraction(ulp(bd_val)),
                Fraction(ulp(abs(margin_val))),
                Fraction(ulp(0.0)),
            )
            if abs(Fraction(margin_val) - (Fraction(bd_val) - Fraction(max_field))) > margin_tol:
                raise ValueError("gap_layer.breakdown_margin_v_per_m is inconsistent with breakdown_field_v_per_m - max_field_magnitude_v_per_m")
        if exceeds:
            expected_violations.append(f"gap{g_idx}:layer{l_idx}")
    if "breakdown_violations" in state:
        bvs = state["breakdown_violations"]
        if not isinstance(bvs, list) or not all(isinstance(v, str) for v in bvs):
            raise ValueError("state.breakdown_violations must be a list of strings")
        if bvs != expected_violations:
            raise ValueError("state.breakdown_violations is inconsistent with per-layer exceeds_breakdown flags")

    prof = state.get("profile")
    if not isinstance(prof, dict):
        raise ValueError("cylindrical stack state.profile must be a dict")
    r_m = prof.get("r_m")
    pot = prof.get("potential_v")
    efield = prof.get("electric_field_v_per_m")
    discs = prof.get("discontinuities")
    if not (isinstance(r_m, list) and isinstance(pot, list) and isinstance(efield, list) and isinstance(discs, list)):
        raise ValueError("profile r_m, potential_v, electric_field_v_per_m, and discontinuities must be lists")
    if not (len(r_m) == len(pot) == len(efield)):
        raise ValueError("profile r_m, potential_v, and electric_field_v_per_m must have equal length")
    r_clean = [_require_finite_num(rv, "profile.r_m") for rv in r_m]
    if any(rv < 0.0 for rv in r_clean):
        raise ValueError("profile.r_m entries must be >= 0")
    for vv in pot:
        _require_finite_num(vv, "profile.potential_v")
    for ev in efield:
        if ev is not None:
            _require_finite_num(ev, "profile.electric_field_v_per_m")
    r_hi_limit = max(r_clean) if r_clean else None
    for d in discs:
        if not isinstance(d, dict):
            raise ValueError("profile discontinuity entry must be a dict")
        d_r = _require_finite_num(d.get("r_m"), "discontinuity.r_m")
        if d_r < 0.0 or (r_hi_limit is not None and d_r > r_hi_limit):
            raise ValueError("discontinuity.r_m lies outside plotted radial range")


def render_cylindrical_stack_html(record: dict, *, title: str | None = None) -> str:
    """Render a standalone JS-off HTML+SVG report from a ``conductor_sim.cylindrical_stack_view.v1`` record."""
    if not isinstance(record, dict) or record.get("schema") != "conductor_sim.cylindrical_stack_view.v1":
        raise UnsupportedProblem("expected a conductor_sim.cylindrical_stack_view.v1 record")
    states = record.get("states")
    if not isinstance(states, list) or not states:
        raise ValueError("cylindrical stack view record must contain at least one state")
    for st in states:
        _validate_cylindrical_state_record(st)
    if title is not None and (not isinstance(title, str) or not title.strip()):
        raise ValueError("title must be a non-empty string or None")

    page_title = title or "Coaxial Cylindrical Conductor Stack (Fringe-Free)"
    sections: list[str] = []

    for state in states:
        lbl = str(state["label"])
        energy_j = state.get("field_energy_j")
        energy_per_l = state.get("field_energy_per_length_j_per_m")
        u_text = "undefined (active axial line charge)" if energy_j is None else f"{_fmt(energy_j)} J ({_fmt(energy_per_l)} J/m)"

        # Use full binary64 precision for radii whenever compact 4-digit formatting would
        # collapse distinct conductor or dielectric boundary radii onto the same text label.
        distinct_radii: set[float] = set()
        for c in state.get("conductors", []):
            distinct_radii.add(float(c["inner_radius_m"]))
            distinct_radii.add(float(c["outer_radius_m"]))
        for lf in state.get("gap_layers", []):
            distinct_radii.add(float(lf["r_inner_m"]))
            distinct_radii.add(float(lf["r_outer_m"]))
        for di in state.get("dielectric_interfaces", []):
            distinct_radii.add(float(di["coordinate_m"]))
        full_r_prec = len({_fmt(rv) for rv in distinct_radii}) < len(distinct_radii)

        def fmt_r(val: float) -> str:
            return _fmt_exact(val) if full_r_prec else _fmt(val)

        cond_rows = []
        for c in state["conductors"]:
            sig_in = "—" if c["inner_sigma_c_per_m2"] is None else _fmt(c["inner_sigma_c_per_m2"])
            cond_rows.append(
                "<tr>"
                f"<td><strong>{escape(str(c['conductor_id']))}</strong></td>"
                f"<td>{escape(fmt_r(c['inner_radius_m']))}</td>"
                f"<td>{escape(fmt_r(c['outer_radius_m']))}</td>"
                f"<td>{escape(_fmt(c['potential_v']))}</td>"
                f"<td>{escape(_fmt(c['net_charge_c']))}</td>"
                f"<td>{escape(_fmt(c['linear_charge_density_c_per_m']))}</td>"
                f"<td>{escape(_fmt(c['inner_face_charge_c']))}</td>"
                f"<td>{escape(_fmt(c['outer_face_charge_c']))}</td>"
                f"<td>{escape(sig_in)}</td>"
                f"<td>{escape(_fmt(c['outer_sigma_c_per_m2']))}</td>"
                "</tr>"
            )

        layer_rows = []
        for lf in state["gap_layers"]:
            bd = "—" if lf.get("breakdown_field_v_per_m") is None else _fmt(lf["breakdown_field_v_per_m"])
            margin = "—" if lf.get("breakdown_margin_v_per_m") is None else _fmt(lf["breakdown_margin_v_per_m"])
            status = "EXCEEDED" if lf.get("exceeds_breakdown") else ("OK" if lf.get("breakdown_field_v_per_m") is not None else "unrated")
            row_style = ' style="background:#fef2f2;color:#991b1b"' if lf.get("exceeds_breakdown") else ""
            layer_rows.append(
                f"<tr{row_style}>"
                f"<td>{int(lf['gap_index'])}</td>"
                f"<td>{int(lf['layer_index'])}</td>"
                f"<td>{escape(fmt_r(lf['r_inner_m']))}</td>"
                f"<td>{escape(fmt_r(lf['r_outer_m']))}</td>"
                f"<td>{escape(_fmt(lf['relative_permittivity']))}</td>"
                f"<td>{escape(_fmt(lf['inner_electric_field_v_per_m']))}</td>"
                f"<td>{escape(_fmt(lf['outer_electric_field_v_per_m']))}</td>"
                f"<td>{escape(_fmt(lf['max_field_magnitude_v_per_m']))}</td>"
                f"<td>{escape(bd)}</td>"
                f"<td>{escape(margin)}</td>"
                f"<td>{escape(status)}</td>"
                "</tr>"
            )

        iface_html = ""
        if state.get("dielectric_interfaces"):
            iface_rows = []
            for di in state["dielectric_interfaces"]:
                kl = "metal" if di["left_kappa"] is None else _fmt(di["left_kappa"])
                kr = "metal" if di["right_kappa"] is None else _fmt(di["right_kappa"])
                iface_rows.append(
                    "<tr>"
                    f"<td>{escape(str(di['gap_index']))}</td>"
                    f"<td>{escape(fmt_r(di['coordinate_m']))}</td>"
                    f"<td>{escape(str(di['kind']))}</td>"
                    f"<td>{escape(kl)} → {escape(kr)}</td>"
                    f"<td>{escape(_fmt(di['sigma_bound_c_per_m2']))}</td>"
                    f"<td>{escape(_fmt(di['total_bound_charge_c']))}</td>"
                    "</tr>"
                )
            iface_html = (
                "<h3>Bound Surface Charge Ledger</h3>"
                "<table><thead><tr><th>Gap</th><th>r (m)</th><th>Interface</th><th>κ_in → κ_out</th>"
                "<th>σ_bound (C/m²)</th><th>Q_bound (C)</th></tr></thead><tbody>"
                + "".join(iface_rows)
                + "</tbody></table>"
            )

        prof = state["profile"]
        notes_html = "".join(f"<li>{escape(str(n))}</li>" for n in state.get("notes", []))

        sections.append(
            f'<section class="card">'
            f"<h2>{escape(lbl)}</h2>"
            f'<p class="meta">Length L = {escape(_fmt_exact(state["length_m"]))} m · '
            f'Field Energy U = {escape(u_text)}</p>'
            f'<div class="grid-top">'
            f'<div>{_svg_coaxial_cross_section(state)}</div>'
            f'<div class="plots">'
            f'{_svg_radial_plot(prof["r_m"], prof["potential_v"], prof["discontinuities"], "Potential V(r) [V]", "#2563eb")}'
            f'{_svg_radial_plot(prof["r_m"], prof["electric_field_v_per_m"], prof["discontinuities"], "Radial Electric Field E_r(r) [V/m]", "#dc2626")}'
            f"</div></div>"
            f"<h3>Coaxial Conductors</h3>"
            f"<table><thead><tr><th>ID</th><th>r_in (m)</th><th>r_out (m)</th><th>V (V)</th><th>Q (C)</th>"
            f"<th>λ (C/m)</th><th>Q_in (C)</th><th>Q_out (C)</th><th>σ_in (C/m²)</th><th>σ_out (C/m²)</th>"
            f"</tr></thead><tbody>{''.join(cond_rows)}</tbody></table>"
            f"<h3>Radial Dielectric Layers &amp; Inner-Wall Peak Field</h3>"
            f"<table><thead><tr><th>Gap</th><th>Layer</th><th>r_in (m)</th><th>r_out (m)</th><th>κ</th>"
            f"<th>E_r(r_in) (V/m)</th><th>E_r(r_out) (V/m)</th><th>|E_max| (V/m)</th><th>E_bd (V/m)</th>"
            f"<th>Margin (V/m)</th><th>Status</th></tr></thead><tbody>{''.join(layer_rows)}</tbody></table>"
            f"{iface_html}"
            f'<ul class="notes">{notes_html}</ul>'
            f"</section>"
        )

    tr = record.get("transition")
    if tr is not None:
        is_qs = tr.get("kind") == "quasistatic"
        tr_title = "Quasi-Static Transition Ledger" if is_qs else "Ideal Switching Ledger"
        extra = (
            f"<tr><td>External work W_ext</td><td>{escape(_fmt(tr['external_work_j']))} J</td></tr>"
            f"<tr><td>Electrostatic work on agent</td><td>{escape(_fmt(tr['electrostatic_work_on_agent_j']))} J</td></tr>"
            f"<tr><td>Energy residual</td><td>{escape(_fmt(tr['energy_residual_j']))} J</td></tr>"
            if is_qs
            else f"<tr><td>Energy dissipated (heat)</td><td>{escape(_fmt(tr['energy_residual_j']))} J</td></tr>"
        )
        sections.append(
            f'<section class="card"><h2>{escape(tr_title)}</h2>'
            f"<table><thead><tr><th>Quantity</th><th>Value (SI)</th></tr></thead><tbody>"
            f"<tr><td>Initial field energy U_i</td><td>{escape(_fmt(tr['initial_field_energy_j']))} J</td></tr>"
            f"<tr><td>Final field energy U_f</td><td>{escape(_fmt(tr['final_field_energy_j']))} J</td></tr>"
            f"<tr><td>ΔU_field</td><td>{escape(_fmt(tr['delta_field_energy_j']))} J</td></tr>"
            f"<tr><td>Supply work W_supply</td><td>{escape(_fmt(tr['supply_work_j']))} J</td></tr>"
            f"<tr><td>Charge delivered to ground</td><td>{escape(_fmt(tr['charge_delivered_to_ground_c']))} C</td></tr>"
            f"{extra}</tbody></table></section>"
        )

    json_payload = _escape_json_for_script(record)
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<title>{escape(page_title)}</title>\n"
        "<style>"
        "body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:20px;background:#f1f5f9;color:#0f172a;}"
        ".card{background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:18px;margin-bottom:20px;}"
        ".meta{color:#475569;font-size:0.95rem;}"
        ".grid-top{display:grid;grid-template-columns:340px 1fr;gap:16px;align-items:start;}"
        ".plots{display:flex;flex-direction:column;gap:12px;}"
        "table{border-collapse:collapse;width:100%;font-size:0.86rem;margin:10px 0 16px;}"
        "th,td{border:1px solid #e2e8f0;padding:6px 8px;text-align:right;}"
        "th:first-child,td:first-child{text-align:left;}"
        "th{background:#f8fafc;}"
        ".notes{font-size:0.86rem;color:#334155;padding-left:18px;}"
        "@media(max-width:960px){.grid-top{grid-template-columns:1fr;}}"
        "</style>\n</head>\n<body>\n"
        f"<h1>{escape(page_title)}</h1>\n"
        + "\n".join(sections)
        + f'\n<script id="cylindrical-stack-data" type="application/json">{json_payload}</script>\n'
        "</body>\n</html>\n"
    )


def write_cylindrical_stack_html(
    record: dict,
    path: str | os.PathLike[str],
    *,
    title: str | None = None,
) -> Path:
    """Atomically write a standalone JS-off HTML+SVG coaxial cylindrical stack report."""
    html = render_cylindrical_stack_html(record, title=title)
    return write_html_atomic(path, html)
