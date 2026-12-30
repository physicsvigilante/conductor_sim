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
