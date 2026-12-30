"""Unit and edge-case tests for M49 certified 1D parameter sweep, roots, extrema, and SVG reports."""

from __future__ import annotations

import json
from math import isclose, pi, sin, sqrt
from pathlib import Path

import pytest

from conductor_sim import (
    OutsideDomain,
    ParameterSweepResult,
    SingularField,
    SliceSpec,
    UnsupportedProblem,
    export_html_report,
    find_capabilities,
    render_html_report,
    render_parameter_sweep_html,
    summarize_result,
    sweep_parameter,
    write_parameter_sweep_html,
)


def test_sweep_parameter_roots_and_extrema_exact():
    # f(x) = sin(x) on [0, 2*pi + 0.2]: max at pi/2, min at 3*pi/2, roots at 0, pi, 2*pi
    res = sweep_parameter(
        sin,
        (0.0, 2.0 * pi + 0.2),
        num_samples=65,
        target=0.0,
        parameter_name="theta",
        parameter_unit="rad",
        observable_name="sin(theta)",
    )
    assert res.admitted_count == 65
    assert res.refused_count == 0
    assert res.maximum is not None and res.maximum.interior is True
    assert isclose(res.maximum.parameter, 0.5 * pi, abs_tol=1e-7)
    assert isclose(res.maximum.value, 1.0, abs_tol=1e-12)
    assert res.minimum is not None and res.minimum.interior is True
    assert isclose(res.minimum.parameter, 1.5 * pi, abs_tol=1e-7)
    assert isclose(res.minimum.value, -1.0, abs_tol=1e-12)
    assert len(res.roots) == 3
    assert isclose(res.roots[0].parameter, 0.0, abs_tol=1e-12)
    assert isclose(res.roots[1].parameter, pi, abs_tol=1e-12)
    assert isclose(res.roots[2].parameter, 2.0 * pi, abs_tol=1e-12)


def test_sweep_never_bridges_singularity_or_refusal():
    # 1 / x changes sign across x = 0, but x = 0 is a SingularField pole, NOT a root!
    def pole_fn(x: float) -> float:
        if abs(x) < 1e-12:
            raise SingularField("pole at x=0")
        return 1.0 / x

    # Even when the coarse grid misses x = 0 exactly (even-ish count or offset bounds),
    # refinement encounters the pole inside the bracket or refuses cleanly!
    res_hit = sweep_parameter(pole_fn, (-1.0, 1.0), num_samples=21, target=0.0)
    assert res_hit.refused_count == 1
    assert res_hit.roots == ()

    # Hidden singularity strictly between grid samples (no grid sample hits x=0.13)
    def hidden_pole(x: float) -> float:
        if x == 0.13:
            raise SingularField("hidden pole")
        return 1.0 / (x - 0.13)

    res_hidden = sweep_parameter(hidden_pole, (0.0, 1.0), num_samples=11, target=0.0)
    assert res_hidden.roots == ()

    # Step jump discontinuity (e.g., charged infinite sheet sign flip) is NOT a continuous root,
    # even at tiny SI scales (1e-12)
    res_jump = sweep_parameter(lambda x: -1.0 if x < 0.37 else 1.0, (0.0, 1.0), num_samples=21, target=0.0)
    assert res_jump.roots == ()
    res_tiny_jump = sweep_parameter(
        lambda x: -1e-12 if x < 0.37e-12 else 1e-12, (0.0, 1e-12), num_samples=21, target=0.0
    )
    assert res_tiny_jump.roots == ()

    # Genuine root at tiny SI scale refines accurately (no 1.0 ULP floor)
    res_tiny_root = sweep_parameter(
        lambda x: x - 0.37e-12, (0.0, 1e-12), num_samples=11, target=0.0
    )
    assert len(res_tiny_root.roots) == 1
    assert isclose(res_tiny_root.roots[0].parameter, 0.37e-12, rel_tol=1e-13)

    # Huge binary64 span (-1e308, +1e308) plots cleanly without SVG overflow
    res_huge = sweep_parameter(lambda x: x, (-1e308, 1e308), num_samples=5, target=0.0)
    assert len(res_huge.roots) == 1 and res_huge.roots[0].parameter == 0.0
    html_huge = render_parameter_sweep_html(res_huge)
    assert "<svg" in html_huge and "nan" not in html_huge.lower()

    # OutsideDomain and UnsupportedProblem are recorded per sample without crashing
    def guarded_fn(x: float) -> float:
        if x < 0.25:
            raise OutsideDomain("left of domain")
        if x > 0.75:
            raise UnsupportedProblem("right of domain")
        return (x - 0.5) ** 2 - 0.01

    res_g = sweep_parameter(guarded_fn, (0.0, 1.0), num_samples=41, target=0.0)
    assert res_g.refused_count > 0
    assert res_g.admitted_count > 0
    assert len(res_g.roots) == 2
    assert isclose(res_g.roots[0].parameter, 0.4, abs_tol=1e-12)
    assert isclose(res_g.roots[1].parameter, 0.6, abs_tol=1e-12)
    assert res_g.minimum is not None
    assert isclose(res_g.minimum.parameter, 0.5, abs_tol=1e-7)

    # Programming errors (TypeError / ZeroDivisionError) must NOT be swallowed as physics refusals
    with pytest.raises(TypeError):
        sweep_parameter(lambda x: "bad", (0.0, 1.0), num_samples=5)  # type: ignore[arg-type,return-value]
    with pytest.raises(ZeroDivisionError):
        sweep_parameter(lambda x: 1.0 / 0.0, (0.0, 1.0), num_samples=5)


def test_sweep_edge_cases_all_refused_flat_and_translated(tmp_path: Path):
    # All-refused sweep stays valid, JSON-safe, and renders honest empty-plot HTML
    res_none = sweep_parameter(
        lambda x: (_ for _ in ()).throw(UnsupportedProblem("always refused")),
        (0.0, 1.0),
        num_samples=5,
        target=0.0,
    )
    assert res_none.admitted_count == 0
    assert res_none.refused_count == 5
    assert res_none.maximum is None and res_none.minimum is None and res_none.roots == ()
    s_none = summarize_result(res_none)
    json.dumps(s_none, allow_nan=False)
    html_none = render_html_report(res_none)
    assert "No admitted samples" in html_none

    # Flat constant observable renders without divide-by-zero
    res_flat = sweep_parameter(lambda x: 42.0, (0.0, 1.0), num_samples=7)
    assert res_flat.maximum is not None and res_flat.maximum.value == 42.0
    assert "<svg" in render_parameter_sweep_html(res_flat)

    # Translated micron window at x0 = 0.123456789 m uses local coordinates + full-precision p0
    x0 = 0.123456789
    res_shift = sweep_parameter(
        lambda x: (x - (x0 + 5e-7)) ** 2,
        (x0, x0 + 1e-6),
        num_samples=21,
        parameter_name="x",
        parameter_unit="m",
        observable_name="U <test>",
        observable_unit="J",
    )
    html_shift = render_html_report(res_shift, title="Sweep <script>alert(1)</script>")
    assert "0.123456789" in html_shift
    assert "<script>alert(1)</script>" not in html_shift
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_shift
    assert "U &lt;test&gt;" in html_shift

    out = export_html_report(res_shift, tmp_path / "sweep.html")
    assert out.exists()
    out2 = write_parameter_sweep_html(res_shift, tmp_path / "sweep2.html")
    assert out2.exists()

    # Unused report options are explicitly refused
    with pytest.raises(UnsupportedProblem, match="2D slice options"):
        render_html_report(res_shift, plane=SliceSpec(x_range_m=(-1.0, 1.0), y_range_m=(-1.0, 1.0)))
    with pytest.raises(UnsupportedProblem, match="samples_per_layer"):
        render_html_report(res_shift, samples_per_layer=5)

    # Discoverable via find_capabilities
    hits = find_capabilities("parameter sweep extremum root")
    assert hits and hits[0]["family_id"] == "parameter_sweep"


def test_sweep_validation_errors():
    with pytest.raises(TypeError):
        sweep_parameter("not_callable", (0.0, 1.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sweep_parameter(lambda x: x, (1.0, 1.0))
    with pytest.raises(ValueError):
        sweep_parameter(lambda x: x, (2.0, 1.0))
    with pytest.raises(ValueError):
        sweep_parameter(lambda x: x, (0.0, 1.0), num_samples=2)
    with pytest.raises(ValueError):
        sweep_parameter(lambda x: x, (0.0, 1.0), num_samples=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sweep_parameter(lambda x: x, (0.0, 1.0), find_extrema=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sweep_parameter(lambda x: x, (0.0, 1.0), target=float("nan"))
    with pytest.raises(UnsupportedProblem):
        render_parameter_sweep_html("not_a_sweep")  # type: ignore[arg-type]


def test_m49_sol_v1_reproducers():
    from math import ulp
    import re
    from conductor_sim.observables import EnergyBreakdown, ForceEnergyResult

    # P2 #1: asymmetric jumps must NOT produce false roots at any scale
    res_asym1 = sweep_parameter(lambda x: -1e-8 if x < 0.37 else 1.0, (0.0, 1.0), num_samples=3, target=0.0)
    assert res_asym1.roots == ()
    res_asym2 = sweep_parameter(
        lambda x: -1e-30 if x < 0.37e-12 else 1e-12, (0.0, 1e-12), num_samples=3, target=0.0
    )
    assert res_asym2.roots == ()

    # P2 #2a: bisection converges across full binary64 range (-1e308, +1e308)
    res_wide = sweep_parameter(lambda x: x - 1.0, (-1e308, 1e308), num_samples=3, target=0.0)
    assert len(res_wide.roots) == 1
    assert res_wide.roots[0].parameter == 1.0
    assert res_wide.roots[0].residual == 0.0

    # P2 #2b: subnormal ULP exact representable root 3*u on (0, 4*u)
    u = ulp(0.0)
    res_sub = sweep_parameter(lambda x: x - 3.0 * u, (0.0, 4.0 * u), num_samples=3, target=0.0)
    assert len(res_sub.roots) == 1
    assert res_sub.roots[0].parameter == 3.0 * u
    assert res_sub.roots[0].residual == 0.0

    # P2 #3: refusals discovered during root/extremum refinement are retained and break SVG polylines
    def hole_root(x: float) -> float:
        if x == 0.25:
            raise OutsideDomain("hole")
        return x - 0.2

    res_hole = sweep_parameter(hole_root, (0.0, 1.0), num_samples=3, target=0.0)
    assert res_hole.roots == ()
    assert res_hole.refused_count >= 1
    assert any(s.parameter == 0.25 and s.status == "refused" for s in res_hole.samples)
    html_hole = render_parameter_sweep_html(res_hole)
    # Must NOT draw one unbroken polyline connecting x=0 across the x=0.25 hole to x=1
    polylines = re.findall(r'<polyline [^>]*points="([^"]+)"', html_hole)
    assert all(len(pts.split()) <= 2 for pts in polylines)

    # P2 #4: smooth interior peak hidden inside the first grid cell [0, 0.25] is found
    res_edge_peak = sweep_parameter(lambda x: -((x - 0.01) ** 2), (0.0, 1.0), num_samples=5)
    assert res_edge_peak.maximum is not None
    assert res_edge_peak.maximum.interior is True
    assert isclose(res_edge_peak.maximum.parameter, 0.01, abs_tol=1e-7)
    assert isclose(res_edge_peak.maximum.value, 0.0, abs_tol=1e-12)

    # P2 #5: SVG tick labels at ±1.79e308 use valid scientific notation (no double 'e+208e100')
    from decimal import Decimal

    res_huge = sweep_parameter(lambda x: x, (-1.79e308, 1.79e308), num_samples=3)
    html_huge = render_parameter_sweep_html(res_huge)
    y_ticks = re.findall(r'<text x="68\.0"[^>]*>([^<]+)</text>', html_huge)
    assert len(y_ticks) == 5
    for tick in y_ticks:
        val = Decimal(tick)
        assert val.is_finite()

    # P2 #6: ForceEnergyResult summary handles fsum intermediate overflow without raising
    fe_huge = ForceEnergyResult((), EnergyBreakdown(1e308, 1e308, -1e308, "reference"), "custom")
    sum_fe_huge = summarize_result(fe_huge)
    assert sum_fe_huge["observables"]["energy"]["total_j"] == 1e308
    json.dumps(sum_fe_huge, allow_nan=False)

    # P2 #7: custom method name 'custom template' must NOT misclassify as 'parallel_plates'
    fe_tmpl = ForceEnergyResult((), EnergyBreakdown(0.0, 0.0, 0.0, "reference"), "custom template")
    assert summarize_result(fe_tmpl)["family"] == "force_energy"


def test_m49_sol_v2_reproducers():
    from math import tanh, ulp
    from conductor_sim import (
        ElectrostaticProblem,
        FixedNetCharge,
        PointCharge,
        SolidSphere,
        force_energy,
        solve_model,
    )

    # P2 #1: facade preserves native force totals (no cancellation from recomputing rounded parts)
    prob_ext = ElectrostaticProblem(
        charges=(PointCharge(1e-9, (2.0, 0.0, 0.0)),),
        conductors=(SolidSphere(1.0, FixedNetCharge(1e-9 * 7.0 / 18.0), (0.0, 0.0, 0.0), "s"),),
    )
    fe_ext = force_energy(solve_model(prob_ext))
    sum_ext = summarize_result(fe_ext)
    assert sum_ext["observables"]["charges"][0]["total_force_n"][0] == fe_ext.charges[0].total_force_n[0]
    assert sum_ext["observables"]["charges"][0]["conductor_force_n"][0] == fe_ext.charges[0].conductor_force_n[0]
    assert sum_ext["observables"]["charges"][0]["total_force_n"][0] > 0.0

    # P2 #2: sloped jumps & subnormal-to-max jumps rejected; smooth ultra-steep tanh crossing accepted
    res_sloped_jump = sweep_parameter(
        lambda x: -1.0 if x < 0.37 else 1.0 + 100.0 * (x - 0.37), (0.0, 1.0), num_samples=3, target=0.0
    )
    assert res_sloped_jump.roots == ()

    res_asym_sloped_jump = sweep_parameter(
        lambda x: -1e-8 if x < 0.37 else 1.0 + 1e10 * (x - 0.37), (0.0, 1.0), num_samples=3, target=0.0
    )
    assert res_asym_sloped_jump.roots == ()

    u0 = ulp(0.0)
    res_sub_jump = sweep_parameter(
        lambda x: -u0 if x < 2.0 * u0 else 1.79e308, (0.0, 4.0 * u0), num_samples=3, target=0.0
    )
    assert res_sub_jump.roots == ()

    u1 = ulp(1.0)
    # Sub-ULP transition (saturates to +1.0 in a single binary64 step) is reported honestly
    # as an unresolved 1-ULP sign change rather than falsely certified or silently dropped.
    res_tanh_subulp = sweep_parameter(
        lambda x: tanh(10.0 * ((x - 1.0) / u1 - 1e-9)), (1.0, 2.0), num_samples=3, target=0.0
    )
    assert res_tanh_subulp.roots == ()
    assert len(res_tanh_subulp.unresolved_sign_changes) == 1
    assert res_tanh_subulp.unresolved_sign_changes[0].bracket == (1.0, 1.0 + u1)

    # A genuinely binary64-resolved steep tanh crossing (residual <= root_rtol) IS in roots;
    # a 10-ULP tanh (5% residual) stays unresolved at default root_rtol=1e-6 and promotes at root_rtol=0.1.
    res_tanh_resolved = sweep_parameter(
        lambda x: tanh(1e-7 * ((x - 1.5) / u1 - 0.5)), (1.0, 2.0), num_samples=3, target=0.0
    )
    assert len(res_tanh_resolved.roots) == 1
    assert res_tanh_resolved.unresolved_sign_changes == ()
    assert res_tanh_resolved.roots[0].bracket == (1.5, 1.5 + u1)

    res_tanh_10ulp_default = sweep_parameter(
        lambda x: tanh(0.1 * ((x - 1.5) / u1 - 0.5)), (1.0, 2.0), num_samples=3, target=0.0
    )
    assert res_tanh_10ulp_default.roots == ()
    assert len(res_tanh_10ulp_default.unresolved_sign_changes) == 1
    res_tanh_10ulp_relaxed = sweep_parameter(
        lambda x: tanh(0.1 * ((x - 1.5) / u1 - 0.5)), (1.0, 2.0), num_samples=3, target=0.0, root_rtol=0.1
    )
    assert len(res_tanh_10ulp_relaxed.roots) == 1
    assert res_tanh_10ulp_relaxed.unresolved_sign_changes == ()

    # P2 #3: returned root bracket never spans a known refusal
    hole_p = 0.19098300562505255
    res_root_hole = sweep_parameter(
        lambda x: (_ for _ in ()).throw(OutsideDomain("hole")) if x == hole_p else x - 0.25,
        (0.0, 1.0),
        num_samples=3,
        target=0.0,
    )
    assert len(res_root_hole.roots) == 1
    assert res_root_hole.roots[0].parameter == 0.25
    b_lo, b_hi = res_root_hole.roots[0].bracket
    assert not (b_lo < hole_p < b_hi)

    # P2 #4: edge refinement finds representable maximum at 1 + ulp(1.0) on (1, 1 + 4*ulp(1.0))
    res_ulp_peak = sweep_parameter(
        lambda x: -(((x - 1.0) / u1 - 1.0) ** 2), (1.0, 1.0 + 4.0 * u1), num_samples=3
    )
    assert res_ulp_peak.maximum is not None
    assert res_ulp_peak.maximum.parameter == 1.0 + u1
    assert res_ulp_peak.maximum.value == 0.0
    assert res_ulp_peak.maximum.interior is True

    # P2 #5: golden probe refusal (on either probe) does not discard the other probe's valid maximum
    c1 = 0.19098300562505255
    d1 = 0.30901699437494745
    res_second_ref = sweep_parameter(
        lambda x: (_ for _ in ()).throw(OutsideDomain("hole")) if x == d1 else -((x - c1) ** 2),
        (0.0, 1.0),
        num_samples=3,
    )
    assert res_second_ref.maximum is not None
    assert isclose(res_second_ref.maximum.parameter, c1, abs_tol=1e-15)
    assert res_second_ref.maximum.value == 0.0
    assert res_second_ref.maximum.interior is True
    assert res_second_ref.refused_count >= 1

    res_first_ref = sweep_parameter(
        lambda x: (_ for _ in ()).throw(OutsideDomain("hole")) if x == c1 else -((x - d1) ** 2),
        (0.0, 1.0),
        num_samples=3,
    )
    assert res_first_ref.maximum is not None
    assert isclose(res_first_ref.maximum.parameter, d1, abs_tol=1e-15)
    assert res_first_ref.maximum.value == 0.0
    assert res_first_ref.maximum.interior is True
    assert res_first_ref.refused_count >= 1


def test_m49_sol_v3_reproducers():
    from math import tanh, ulp

    # P2 #1: jump with a 1-ULP ramp on only one side is NOT a certified root;
    # it is recorded honestly in unresolved_sign_changes.
    u375 = ulp(0.375)
    res_one_sided_ramp = sweep_parameter(
        lambda x: -1.0 if x < 0.375 else 1.0 + min(1.0, (x - 0.375) / u375),
        (0.0, 1.0),
        num_samples=3,
        target=0.0,
    )
    assert res_one_sided_ramp.roots == ()
    assert len(res_one_sided_ramp.unresolved_sign_changes) == 1

    # P2 #2: sub-ULP tanh crossing bit-for-bit identical on float64 to a sloped jump is NOT
    # falsely certified as a resolved root and NOT silently dropped: its exact 1-ULP bracket
    # is preserved in unresolved_sign_changes, summary JSON, and HTML report.
    u1 = ulp(1.0)
    res_subulp = sweep_parameter(
        lambda x: tanh(100.0 * ((x - 1.0) / u1 - 0.25)) + 100.0 * (x - 1.0),
        (1.0, 2.0),
        num_samples=3,
        target=0.0,
    )
    assert res_subulp.roots == ()
    assert len(res_subulp.unresolved_sign_changes) == 1
    assert res_subulp.unresolved_sign_changes[0].bracket == (1.0, 1.0 + u1)
    s_subulp = summarize_result(res_subulp)
    assert s_subulp["invariants"]["unresolved_sign_change_count"] == 1
    json.dumps(s_subulp, allow_nan=False)
    html_subulp = render_parameter_sweep_html(res_subulp)
    assert "Unresolved Sign Changes" in html_subulp

    # P2 #3: tiny-interval scan runs before initial golden refusal so k=1 max is found when k=2 refuses
    def _tiny_hole_k2(x: float) -> float:
        k = round((x - 1.0) / u1)
        if k == 2:
            raise OutsideDomain("hole at k=2")
        return -float((k - 1) ** 2)

    res_k2 = sweep_parameter(_tiny_hole_k2, (1.0, 1.0 + 10.0 * u1), num_samples=3)
    assert res_k2.maximum is not None
    assert res_k2.maximum.parameter == 1.0 + u1
    assert res_k2.maximum.value == 0.0
    assert res_k2.maximum.interior is False
    assert res_k2.refused_count >= 1

    # P2 #4: extremum isolated by adjacent refusals at k=1 and k=3 is NOT marked interior
    def _isolated_k2(x: float) -> float:
        k = round((x - 1.0) / u1)
        if k in (1, 3):
            raise OutsideDomain(f"hole at k={k}")
        return -float((k - 2) ** 2)

    res_iso = sweep_parameter(_isolated_k2, (1.0, 1.0 + 12.0 * u1), num_samples=3)
    assert res_iso.maximum is not None
    assert res_iso.maximum.parameter == 1.0 + 2.0 * u1
    assert res_iso.maximum.value == 0.0
    assert res_iso.maximum.interior is False
    assert res_iso.refused_count >= 2


def test_m49_sol_v4_reproducers():
    from math import ulp

    # P2 #1: sloped discontinuity jumping across zero fails secant-slope continuity
    p = 0.375
    up = ulp(p)
    res_sloped_disc = sweep_parameter(
        lambda x: (x - p) / up + (-1.0 if x < p else 1.0),
        (0.0, 1.0),
        num_samples=3,
        target=0.0,
        find_extrema=False,
    )
    assert res_sloped_disc.roots == ()
    assert len(res_sloped_disc.unresolved_sign_changes) == 1

    # P2 #2: denser grid behaves identically on tiny-domain linear crossing using segment neighbors
    u1 = ulp(1.0)
    lin_fn = lambda x: (x - 1.0) / u1 - 1.5
    for ns in (3, 5):
        # At default root_rtol=1e-6, residuals are 0.5 (20% of segment scale 2.5) -> consistently unresolved
        res_lin_strict = sweep_parameter(lin_fn, (1.0, 1.0 + 4.0 * u1), num_samples=ns, target=0.0, find_extrema=False)
        assert res_lin_strict.roots == ()
        assert len(res_lin_strict.unresolved_sign_changes) == 1
        assert res_lin_strict.unresolved_sign_changes[0].bracket == (1.0 + u1, 1.0 + 2.0 * u1)
        # With explicit root_rtol=0.5, both coarse and dense grids consistently promote the bracket
        res_lin = sweep_parameter(
            lin_fn, (1.0, 1.0 + 4.0 * u1), num_samples=ns, target=0.0, root_rtol=0.5, find_extrema=False
        )
        assert len(res_lin.roots) == 1
        assert res_lin.roots[0].bracket == (1.0 + u1, 1.0 + 2.0 * u1)
        assert res_lin.unresolved_sign_changes == ()

    # P2 #3: refusal inside a bracket that just shrunk to <=16 ULP does not abort tiny-interval scan
    def _shrink_hole_k4(x: float) -> float:
        k = round((x - 1.0) / u1)
        if k == 4:
            raise OutsideDomain("hole at k=4")
        return -float((k - 1) ** 2)

    res_shrink = sweep_parameter(_shrink_hole_k4, (1.0, 1.0 + 34.0 * u1), num_samples=3)
    assert res_shrink.maximum is not None
    assert res_shrink.maximum.parameter == 1.0 + u1
    assert res_shrink.maximum.value == 0.0
    assert res_shrink.maximum.interior is True
    assert res_shrink.refused_count >= 1


def test_m49_sol_v5_reproducers():
    from math import ulp

    # P2 #1: small-jump discontinuity on tiny 4-ULP domain has 24% relative residual -> unresolved
    u1 = ulp(1.0)

    def _small_jump(x: float) -> float:
        t = (x - 1.0) / u1 - 1.5
        return t + (-0.125 if t < 0 else 0.125)

    res_sj = sweep_parameter(_small_jump, (1.0, 1.0 + 4.0 * u1), num_samples=5, target=0.0, find_extrema=False)
    assert res_sj.roots == ()
    assert len(res_sj.unresolved_sign_changes) == 1
    assert res_sj.unresolved_sign_changes[0].bracket == (1.0 + u1, 1.0 + 2.0 * u1)

    # P2 #2: smooth quadratic x^2 - 2 = 0 (binary64 rounding produces 2x secant ratio) IS promoted to roots
    for ns in (3, 5, 65):
        res_sqrt2 = sweep_parameter(lambda x: x * x - 2.0, (1.0, 2.0), num_samples=ns, target=0.0, find_extrema=False)
        assert len(res_sqrt2.roots) == 1
        assert res_sqrt2.unresolved_sign_changes == ()
        assert isclose(res_sqrt2.roots[0].parameter, sqrt(2.0), rel_tol=1e-15)

    # Validation for root_rtol
    with pytest.raises(ValueError):
        sweep_parameter(lambda x: x, (0.0, 1.0), root_rtol=-0.1)
    with pytest.raises(ValueError):
        sweep_parameter(lambda x: x, (0.0, 1.0), root_rtol=1.5)


def test_m49_sol_v6_reproducers():
    from math import ulp
    import re

    u1 = ulp(1.0)

    def _run(n: int, *, jump: bool):
        def f(x: float) -> float:
            i = (x - 1.0) / u1
            if i == 3:
                raise ValueError("guard")
            if jump and i >= 4:
                return 1e9
            t = i - 1.5
            if jump:
                return t + (-0.375 if t < 0 else 0.375)
            return t

        return sweep_parameter(f, (1.0, 1.0 + 8.0 * u1), num_samples=n, target=0.0, find_extrema=False)

    # P2 #1: refusal at 1+3*u splits the component so 1e9 across the guard never inflates root tolerance
    for n in (3, 9):
        res_j = _run(n, jump=True)
        assert res_j.roots == ()
        assert len(res_j.unresolved_sign_changes) == 1
        assert res_j.unresolved_sign_changes[0].bracket == (1.0 + u1, 1.0 + 2.0 * u1)
        assert res_j.refused_count >= 1
        assert any(s.parameter == 1.0 + 3.0 * u1 and s.status == "refused" for s in res_j.samples)

    # P2 #2: neighbor guard at 1+3*u is still probed/recorded even when bracket is unresolved,
    # splitting the plotted SVG curve rather than bridging across the guard.
    res_nj = _run(3, jump=False)
    assert res_nj.roots == ()
    assert len(res_nj.unresolved_sign_changes) == 1
    assert res_nj.refused_count == 1
    assert any(s.parameter == 1.0 + 3.0 * u1 and s.status == "refused" for s in res_nj.samples)
    html_nj = render_parameter_sweep_html(res_nj)
    polylines = re.findall(r'<polyline [^>]*points="([^"]+)"', html_nj)
    assert all(len(pts.split()) <= 2 for pts in polylines)


def test_m49_sol_v7_reproducers():
    from math import ulp
    import re
    import time

    u1 = ulp(1.0)

    # P2 #1: exact bisection hit (and exact grid hit) still probes adjacent 1-ULP guards
    def _exact_with_guard(x: float) -> float:
        i = round((x - 1.0) / u1)
        if i == 3:
            raise ValueError("guard at i=3")
        return float(i - 2)

    for ns in (3, 5):
        res_ex = sweep_parameter(
            _exact_with_guard, (1.0, 1.0 + 8.0 * u1), num_samples=ns, target=0.0, find_extrema=False
        )
        assert len(res_ex.roots) == 1
        assert res_ex.roots[0].parameter == 1.0 + 2.0 * u1
        assert res_ex.roots[0].residual == 0.0
        assert res_ex.refused_count == 1
        assert any(s.parameter == 1.0 + 3.0 * u1 and s.status == "refused" for s in res_ex.samples)
        html_ex = render_parameter_sweep_html(res_ex)
        polylines = re.findall(r'<polyline [^>]*points="([^"]+)"', html_ex)
        assert len(polylines) == (1 if ns == 3 else 2)
        assert 'stroke="#ef4444"' in html_ex

    # P2 #2: distant 1e9 grid value cannot defeat the local coarse-bracket divergence check
    vals = (-1.0, -20.0, -10.0, 10.0, 20.0, 1.0, 1.0)

    def _local_div(x: float) -> float:
        i = round((x - 1.0) / u1)
        return vals[i] if i <= 6 else 1e9

    res_div = sweep_parameter(_local_div, (1.0, 1.0 + 12.0 * u1), num_samples=3, target=0.0, find_extrema=False)
    assert res_div.roots == ()
    assert len(res_div.unresolved_sign_changes) == 1
    assert "divergent" in res_div.unresolved_sign_changes[0].reason

    # P2 #3: 1,025-sample alternating sweep runs in linear time (not quadratic)
    t0 = time.perf_counter()
    res_osc = sweep_parameter(
        lambda x: (-1.0, 1.0)[round((x - 1.0) / u1) % 2],
        (1.0, 1.0 + 1024.0 * u1),
        num_samples=1025,
        target=0.0,
        find_extrema=False,
    )
    elapsed = time.perf_counter() - t0
    assert res_osc.roots == ()
    assert len(res_osc.unresolved_sign_changes) == 1024
    assert elapsed < 1.0


def test_m49_sol_v8_and_v9_reproducers():
    # v8: Smooth crossing whose coarse grid endpoints sit near other zeros (residuals ~1e-30)
    # converges from its interior bisection peak (~1e-2) and must NOT be misclassified as a pole.
    for fn in (
        lambda x: (x * x - 0.5) * ((x * (1.0 - x)) ** 2 + 1e-30),
        lambda x: (x * x - 0.5) * ((x * (1.0 - x) * (x - 2.0)) ** 2 + 1e-30),
    ):
        for ns in (3, 5):
            res = sweep_parameter(fn, (0.0, 2.0), num_samples=ns, target=0.0, find_extrema=False)
            assert len(res.roots) == 1
            assert res.unresolved_sign_changes == ()
            assert isclose(res.roots[0].parameter, sqrt(0.5), rel_tol=1e-15)

    # v9: Pole with tiny residue (1e-33) near sqrt(0.5) produces a >2x secant-slope jump (2.25x)
    # and is reported in unresolved_sign_changes rather than promoted to roots (for both 3 and 5 samples).
    def _tiny_pole(x: float) -> float:
        t = x * x - 0.5
        return (t + 1e-33 / t) * ((x * (1.0 - x)) ** 2 + 1e-30)

    for ns in (3, 5):
        res_pole = sweep_parameter(_tiny_pole, (0.0, 2.0), num_samples=ns, target=0.0, find_extrema=False)
        assert res_pole.roots == ()
        assert len(res_pole.unresolved_sign_changes) == 1
