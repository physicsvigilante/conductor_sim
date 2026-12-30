"""Unit and structural regression tests for shared internal _vec, _html_report, and facade splits."""

from __future__ import annotations

from dataclasses import fields
from decimal import Decimal
from fractions import Fraction
import json
from math import isclose
from pathlib import Path

import pytest

import conductor_sim
from conductor_sim import (
    TestChargeEvent,
    TestChargeMotionResult,
    TestChargeMotionSpec,
    TestChargeSample,
)
from conductor_sim import _html_report, _planar_stack_visuals, _spherical_visuals, _vec
from conductor_sim import capacitive_network_viewer, composable_visuals, parameter_sweep

ROOT = Path(__file__).resolve().parents[1]


def test_vec_primitives_identities_and_guards():
    a = (1.0, 2.0, 3.0)
    b = (4.0, -5.0, 6.0)
    assert _vec.add(a, b) == (5.0, -3.0, 9.0)
    assert _vec.sub(a, b) == (-3.0, 7.0, -3.0)
    assert _vec.scale(a, 2.5) == (2.5, 5.0, 7.5)
    assert _vec.dot(a, b) == 12.0
    assert _vec.norm((3.0, 4.0, 12.0)) == 13.0

    c = _vec.cross(a, b)
    assert c == (27.0, 6.0, -13.0)
    assert _vec.cross(b, a) == (-27.0, -6.0, 13.0)
    assert isclose(_vec.dot(c, a), 0.0, abs_tol=1e-12)
    assert isclose(_vec.dot(c, b), 0.0, abs_tol=1e-12)

    u = _vec.unit((0.0, 3.0, 4.0))
    assert u == pytest.approx((0.0, 0.6, 0.8))

    # dot_exact_sum avoids catastrophic cancellation when terms cancel across large scales
    assert _vec.dot_exact_sum((1e16, 1.0, -1e16), (1.0, 1.0, 1.0)) == 1.0

    # Subnormal and near-max finite vectors normalize accurately without underflow/overflow
    u_sub = _vec.unit((5e-324, 5e-324, 0.0))
    assert u_sub == pytest.approx((2.0 ** -0.5, 2.0 ** -0.5, 0.0), rel=1e-15)
    u_huge = _vec.unit((1.5e308, 1.5e308, 1.5e308))
    assert u_huge == pytest.approx((3.0 ** -0.5, 3.0 ** -0.5, 3.0 ** -0.5), rel=1e-15)

    with pytest.raises(ValueError):
        _vec.unit((0.0, 0.0, 0.0), "axis")
    with pytest.raises(ValueError):
        _vec.unit((float("inf"), 0.0, 0.0), "inf")
    with pytest.raises(ValueError):
        _vec.unit((float("nan"), 1.0, 0.0), "bad")


def test_html_report_formatting_escaping_and_atomic_write(tmp_path: Path):
    assert _html_report.fmt_num(None) == "n/a"
    assert _html_report.fmt_num(1e-310) == "0"
    assert _html_report.fmt_num(1.23456e-6, scale=1e6) == "1.235"
    assert _html_report.fmt_compact(12.3456789) == "12.3457"
    assert _html_report.fmt_exact(0.123456789) == repr(0.123456789)

    for bad in (True, "1.0", float("nan"), float("inf"), 10**400):
        with pytest.raises(ValueError):
            _html_report.fmt_num(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            _html_report.fmt_compact(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            _html_report.fmt_exact(bad)  # type: ignore[arg-type]

    huge_text = _html_report.fmt_fraction(Fraction(10**400))
    assert Decimal(huge_text).is_finite()
    assert Decimal(_html_report.fmt_fraction(Fraction(-(10**400)))).is_finite()
    # Beyond Python's 4300-digit int-to-str conversion limit (uses bit_length)
    ultra_text = _html_report.fmt_fraction(Fraction(10**5000))
    assert ultra_text == "1e+5000"
    with pytest.raises(TypeError):
        _html_report.fmt_fraction(1.0)  # type: ignore[arg-type]

    payload = {"text": "</script>&<img src=x>\u2028\u2029", "value": 1.5}
    escaped = _html_report.escape_json_for_script(payload, compact=True)
    assert "</script>" not in escaped
    assert "&" not in escaped and "<" not in escaped and ">" not in escaped
    assert "\u2028" not in escaped and "\u2029" not in escaped
    assert json.loads(escaped) == payload
    with pytest.raises(ValueError):
        _html_report.escape_json_for_script({"bad": float("nan")})

    target = tmp_path / "nested" / "dir" / "report.html"
    written = _html_report.write_html_atomic(target, "<!doctype html>ok")
    assert written == target
    assert target.read_text(encoding="utf-8") == "<!doctype html>ok"
    assert list(target.parent.glob("*.tmp")) == []

    # Invalid types rejected before creating directories
    missing_dir = tmp_path / "should_not_exist"
    with pytest.raises(TypeError):
        _html_report.write_html_atomic(123, "html")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _html_report.write_html_atomic(missing_dir / "x.html", 123)  # type: ignore[arg-type]
    assert not missing_dir.exists()


def test_composable_visuals_facade_preserves_exports_and_stays_modular():
    expected_public = [
        "sample_spherical_conductor_sweep",
        "sample_spherical_stack_sweep",
        "sample_planar_stack_view",
        "render_planar_stack_html",
        "write_planar_stack_html",
        "sample_cylindrical_stack_view",
        "render_cylindrical_stack_html",
        "write_cylindrical_stack_html",
    ]
    assert composable_visuals.__all__ == expected_public
    for name in expected_public:
        assert getattr(composable_visuals, name) is getattr(conductor_sim, name)
    assert composable_visuals._spherical_stack_face_density is _spherical_visuals._spherical_stack_face_density
    assert composable_visuals.render_planar_stack_html is _planar_stack_visuals.render_planar_stack_html

    # Guard against monolith regression
    facade_loc = len((ROOT / "src" / "conductor_sim" / "composable_visuals.py").read_text(encoding="utf-8").splitlines())
    assert facade_loc < 100

    # Shared HTML helpers are wired into all three standalone report modules
    assert _planar_stack_visuals._fmt is _html_report.fmt_num
    assert capacitive_network_viewer._fmt is _html_report.fmt_num
    assert parameter_sweep._fmt_fraction is _html_report.fmt_fraction


def test_test_charge_dataclasses_suppress_pytest_collection_without_mutating_fields():
    for cls in (TestChargeMotionSpec, TestChargeSample, TestChargeEvent, TestChargeMotionResult):
        assert cls.__test__ is False
        assert "__test__" not in {f.name for f in fields(cls)}


def test_sol_v1_dedup_reproducers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import os
    from conductor_sim import (
        CapacitiveNetworkProblem,
        CapacitorBranch,
        ConductorGroup,
        FixedPotential,
        Grounded,
        PlanarStackProblem,
        VoltageSource,
        sample_capacitive_network_view,
        sample_planar_stack_view,
        sweep_parameter,
        write_capacitive_network_html,
        write_parameter_sweep_html,
        write_planar_stack_html,
    )
    from conductor_sim.geometry import SphereBoundary

    # P2 #1 & v2 regressions: _vec.dot preserves exact built-in sum() parity (no Python 3.10/3.12
    # divergence from baseline geometry._dot, and no OverflowError on finite large segments).
    import sys

    assert _vec.dot((1e154, 1e154, 0.0), (1e154, 1e154, 0.0)) == float("inf")
    assert SphereBoundary((0.0, 0.0, 0.0), 1.0).first_hit((2.0, 0.0, 0.0), (1e154, 1e154, 0.0)) is None
    if sys.version_info >= (3, 12):
        hit312 = SphereBoundary((0.0, 0.0, 0.0), 1.0).first_hit((0.02, 2.0, 0.1), (0.0, 1.0, 0.0))
        assert hit312 is not None and isclose(hit312, 1.0, rel_tol=1e-12)
    else:
        hit310 = SphereBoundary((0.0, 0.0, 0.0), 1.0).first_hit((0.1, 1.3, 0.9), (0.0, 0.9999999999999999, 0.0))
        assert hit310 is not None and isclose(hit310, 1.0, rel_tol=1e-12)

    # P2 #2: custom os.PathLike[str] accepted by planar, network, and sweep writers
    class _CustomPath:
        def __init__(self, target: Path):
            self._target = str(target)

        def __fspath__(self) -> str:
            return self._target

    planar_prob = PlanarStackProblem(
        ("A", "B"),
        (0.0, 0.01),
        0.02,
        (ConductorGroup(("A",), Grounded()), ConductorGroup(("B",), FixedPotential(10.0))),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
    )
    p_out = write_planar_stack_html(sample_planar_stack_view(planar_prob), _CustomPath(tmp_path / "pl.html"))
    assert p_out.exists()

    net_prob = CapacitiveNetworkProblem(
        capacitors=(CapacitorBranch("C1", "a", "gnd", 1e-6),),
        sources=(VoltageSource("V1", "a", "gnd", 5.0),),
        ground_nodes=("gnd",),
    )
    n_out = write_capacitive_network_html(sample_capacitive_network_view(net_prob), _CustomPath(tmp_path / "net.html"))
    assert n_out.exists()

    sw = sweep_parameter(lambda x: x, (0.0, 1.0), num_samples=5)
    s_out = write_parameter_sweep_html(sw, _CustomPath(tmp_path / "sw.html"))
    assert s_out.exists()

    # P2 #3: long valid filename (249 chars) succeeds because temp file uses short fixed prefix
    long_dir = tmp_path / "long"
    long_dir.mkdir()
    long_name = "x" * 244 + ".html"
    long_target = Path(f"\\\\?\\{long_dir.resolve()}\\{long_name}") if os.name == "nt" else (long_dir / long_name)
    out_long = write_parameter_sweep_html(sw, long_target)
    assert out_long.exists()
    assert list(long_dir.glob("*.tmp")) == []

    # P2 #4: os.fdopen failure closes leaked fd and removes temp file without masking OSError
    fail_dir = tmp_path / "fdopen_fail"
    fail_dir.mkdir()

    def _boom(*_args, **_kwargs):
        raise OSError("simulated fdopen failure")

    monkeypatch.setattr(os, "fdopen", _boom)
    with pytest.raises(OSError, match="simulated fdopen failure"):
        _html_report.write_html_atomic(fail_dir / "report.html", "<!doctype html>")
    assert list(fail_dir.glob("*.tmp")) == []
    assert not (fail_dir / "report.html").exists()
