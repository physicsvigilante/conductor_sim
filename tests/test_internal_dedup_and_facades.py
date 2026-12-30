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

    with pytest.raises(ValueError):
        _vec.unit((0.0, 0.0, 0.0), "axis")
    with pytest.raises(ValueError):
        _vec.unit((1.5e308, 1.5e308, 1.5e308), "huge")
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
