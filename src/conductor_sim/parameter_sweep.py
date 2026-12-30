"""Certified 1D parameter sweeps, root/threshold finding, extrema, and JS-off HTML+SVG reports.

Evaluates any user-authored scalar physics observable ``f(p)`` across a finite interval
``[lo, hi]`` while preserving explicit domain/physics refusals (``SingularField``,
``OutsideDomain``, ``UnsupportedProblem``, ``ValueError``) per sample. Never bridges
roots, extrema, or plotted polylines across refused or singular points.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from html import escape
import json
from math import isfinite, nextafter, sqrt, ulp
from pathlib import Path
from typing import Any, Literal

from .solver import OutsideDomain, SingularField, UnsupportedProblem

__all__ = [
    "ParameterSweepSample",
    "ParameterRoot",
    "ParameterSignChange",
    "ParameterExtremum",
    "ParameterSweepResult",
    "sweep_parameter",
    "render_parameter_sweep_html",
    "write_parameter_sweep_html",
]

_INV_PHI = (sqrt(5.0) - 1.0) / 2.0
_REFUSAL_ERRORS = (UnsupportedProblem, OutsideDomain, SingularField, ValueError)


@dataclass(frozen=True, slots=True)
class ParameterSweepSample:
    """One evaluated parameter sample, preserving explicit physics/domain refusals."""

    parameter: float
    value: float | None
    status: Literal["ok", "refused"]
    refusal_type: str | None = None
    refusal_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ParameterRoot:
    """One refined crossing ``f(parameter) == target`` inside an admitted segment.

    Either an exact hit (``residual == 0.0``, point bracket ``(p, p)``) or a 1-ULP
    adjacent binary64 sign-change bracket whose endpoint residuals both satisfy
    ``max(|f(lo)-target|, |f(hi)-target|) <= root_rtol * segment_scale`` and whose
    adjacent 1-ULP secants within the segment agree in sign with ``|s_mid| <= 2.1 * |s_neighbor|``.
    Note: black-box float64 sampling cannot distinguish a sub-ULP discontinuity or
    sub-ULP-residue pole whose effect on float64 samples stays below ``root_rtol * segment_scale``
    and within 2.1x of the local 1-ULP secant from a smooth crossing.
    """

    parameter: float
    value: float
    residual: float
    bracket: tuple[float, float]


@dataclass(frozen=True, slots=True)
class ParameterSignChange:
    """One 1-ULP sign change across ``target`` not meeting the root convergence/secant criteria.

    Occurs at step discontinuities (e.g., field jumps across surface charge), unguarded
    poles, sub-ULP transitions, or tiny-domain brackets where residuals remain above
    ``root_rtol * segment_scale``.
    """

    bracket: tuple[float, float]
    values: tuple[float, float]
    reason: str


@dataclass(frozen=True, slots=True)
class ParameterExtremum:
    """Global maximum or minimum over all admitted sweep samples and refined interior segments."""

    kind: Literal["maximum", "minimum"]
    parameter: float
    value: float
    interior: bool


@dataclass(frozen=True, slots=True)
class ParameterSweepResult:
    """Immutable 1D parameter sweep with guard-preserving roots, unresolved crossings, and extrema."""

    parameter_name: str
    parameter_unit: str
    observable_name: str
    observable_unit: str
    bounds: tuple[float, float]
    samples: tuple[ParameterSweepSample, ...]
    target: float | None
    roots: tuple[ParameterRoot, ...]
    maximum: ParameterExtremum | None
    minimum: ParameterExtremum | None
    admitted_count: int
    refused_count: int
    unresolved_sign_changes: tuple[ParameterSignChange, ...] = ()


def _finite_real(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite real number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} outside binary64 range") from exc
    if not isfinite(out):
        raise ValueError(f"{label} must be finite")
    return out


def _lerp(lo: float, hi: float, frac: float) -> float:
    """Overflow-safe convex combination (1 - frac) * lo + frac * hi for frac in [0, 1]."""
    return (1.0 - frac) * lo + frac * hi


def _midpoint(a: float, b: float) -> float:
    """Exact rounded binary64 midpoint of [a, b] without overflow or subnormal underflow."""
    return float((Fraction(a) + Fraction(b)) / 2)


def _eval_sample(evaluator: Callable[[float], float], param: float) -> ParameterSweepSample:
    try:
        raw = evaluator(param)
    except _REFUSAL_ERRORS as exc:
        return ParameterSweepSample(
            parameter=param,
            value=None,
            status="refused",
            refusal_type=type(exc).__name__,
            refusal_reason=str(exc),
        )
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"evaluator must return a real number, got {type(raw).__name__!r}")
    try:
        val = float(raw)
    except OverflowError:
        return ParameterSweepSample(
            parameter=param,
            value=None,
            status="refused",
            refusal_type="UnsupportedProblem",
            refusal_reason="observable outside binary64 range",
        )
    if not isfinite(val):
        return ParameterSweepSample(
            parameter=param,
            value=None,
            status="refused",
            refusal_type="UnsupportedProblem",
            refusal_reason="non-finite observable value",
        )
    return ParameterSweepSample(parameter=param, value=val, status="ok")


def _sign_exact(val: float, target_f: Fraction) -> int:
    diff = Fraction(val) - target_f
    if diff > 0:
        return 1
    if diff < 0:
        return -1
    return 0


@dataclass(frozen=True, slots=True)
class _BracketCandidate:
    """Converged 1-ULP sign-change bracket awaiting post-refusal classification."""

    seg_index: int
    a: float
    ra0: Fraction
    b: float
    rb0: Fraction
    lo: float
    ylo: float
    hi: float
    yhi: float
    rlo: Fraction
    rhi: Fraction
    s_mid: Fraction
    s_left: Fraction | None
    s_right: Fraction | None
    y_left: float | None
    y_right: float | None
    mid_probes: tuple[tuple[float, Fraction], ...]


def _probe_adjacent_guards(
    evaluator: Callable[[float], float],
    p: float,
    seg_lo: float,
    seg_hi: float,
    seg_values: dict[float, float],
    discovered_refusals: list[ParameterSweepSample],
) -> None:
    """Probe immediate 1-ULP neighbors of an exact hit inside [seg_lo, seg_hi] to capture adjacent guards."""
    for p_adj in (nextafter(p, float("-inf")), nextafter(p, float("inf"))):
        if seg_lo <= p_adj <= seg_hi and p_adj != p and p_adj not in seg_values:
            probe = _eval_sample(evaluator, p_adj)
            if probe.status != "ok" or probe.value is None:
                discovered_refusals.append(probe)


def _refine_root(
    evaluator: Callable[[float], float],
    seg_index: int,
    a: float,
    ya: float,
    b: float,
    yb: float,
    seg_lo: float,
    seg_hi: float,
    seg_values: dict[float, float],
    target_f: Fraction,
    discovered_refusals: list[ParameterSweepSample],
) -> tuple[ParameterRoot | None, _BracketCandidate | None]:
    """Refine a bracketed sign change via bisection and probe immediate 1-ULP neighbors.

    Returns ``(ParameterRoot, None)`` for an exact hit, ``(None, _BracketCandidate)`` for a
    converged 1-ULP opposite-sign bracket to be classified once all refusals are known, and
    ``(None, None)`` if an interior refusal aborts the bracket.
    """
    lo, hi = a, b
    ylo, yhi = ya, yb
    slo = _sign_exact(ylo, target_f)
    shi = _sign_exact(yhi, target_f)
    if slo == 0:
        _probe_adjacent_guards(evaluator, lo, seg_lo, seg_hi, seg_values, discovered_refusals)
        return ParameterRoot(lo, ylo, 0.0, (lo, lo)), None
    if shi == 0:
        _probe_adjacent_guards(evaluator, hi, seg_lo, seg_hi, seg_values, discovered_refusals)
        return ParameterRoot(hi, yhi, 0.0, (hi, hi)), None
    if slo == shi:
        return None, None

    mid_probes: list[tuple[float, Fraction]] = []
    for _ in range(2200):
        mid = _midpoint(lo, hi)
        if not (lo < mid < hi):
            break
        probe = _eval_sample(evaluator, mid)
        if probe.status != "ok" or probe.value is None:
            # Hidden singularity or domain boundary inside bracket: record refusal and abort root.
            discovered_refusals.append(probe)
            return None, None
        ymid = probe.value
        smid = _sign_exact(ymid, target_f)
        if smid == 0:
            _probe_adjacent_guards(evaluator, mid, seg_lo, seg_hi, seg_values, discovered_refusals)
            return ParameterRoot(mid, ymid, 0.0, (mid, mid)), None
        mid_probes.append((mid, abs(Fraction(ymid) - target_f)))
        if smid == slo:
            lo, ylo, slo = mid, ymid, smid
        else:
            hi, yhi, shi = mid, ymid, smid

    ra0 = abs(Fraction(ya) - target_f)
    rb0 = abs(Fraction(yb) - target_f)
    rlo = abs(Fraction(ylo) - target_f)
    rhi = abs(Fraction(yhi) - target_f)
    s_mid = (Fraction(yhi) - Fraction(ylo)) / (Fraction(hi) - Fraction(lo))

    # Always probe immediate 1-ULP neighbors inside [seg_lo, seg_hi] so any guard adjacent
    # to [lo, hi] is discovered and recorded in samples/SVG even if the bracket is unresolved.
    s_left: Fraction | None = None
    y_left: float | None = None
    lo_prev = nextafter(lo, float("-inf"))
    if seg_lo <= lo_prev < lo:
        if lo_prev in seg_values:
            y_left = seg_values[lo_prev]
        else:
            p_left = _eval_sample(evaluator, lo_prev)
            if p_left.status == "ok" and p_left.value is not None:
                y_left = p_left.value
            else:
                discovered_refusals.append(p_left)
        if y_left is not None:
            s_left = (Fraction(ylo) - Fraction(y_left)) / (Fraction(lo) - Fraction(lo_prev))

    s_right: Fraction | None = None
    y_right: float | None = None
    hi_next = nextafter(hi, float("inf"))
    if hi < hi_next <= seg_hi:
        if hi_next in seg_values:
            y_right = seg_values[hi_next]
        else:
            p_right = _eval_sample(evaluator, hi_next)
            if p_right.status == "ok" and p_right.value is not None:
                y_right = p_right.value
            else:
                discovered_refusals.append(p_right)
        if y_right is not None:
            s_right = (Fraction(y_right) - Fraction(yhi)) / (Fraction(hi_next) - Fraction(hi))

    return None, _BracketCandidate(
        seg_index=seg_index,
        a=a,
        ra0=ra0,
        b=b,
        rb0=rb0,
        lo=lo,
        ylo=ylo,
        hi=hi,
        yhi=yhi,
        rlo=rlo,
        rhi=rhi,
        s_mid=s_mid,
        s_left=s_left,
        s_right=s_right,
        y_left=y_left,
        y_right=y_right,
        mid_probes=tuple(mid_probes),
    )


def _classify_bracket_candidate(
    cand: _BracketCandidate,
    seg: list[ParameterSweepSample],
    seg_params: list[float],
    refused_params: list[float],
    comp_scale_cache: dict[tuple[int, int, int], Fraction | None],
    target_f: Fraction,
    root_rtol_f: Fraction,
) -> tuple[ParameterRoot | None, ParameterSignChange | None]:
    """Classify a converged 1-ULP bracket using only admitted samples in its refusal-free component."""
    idx_l = bisect_left(refused_params, cand.lo) - 1
    prev_refusal = refused_params[idx_l] if idx_l >= 0 else float("-inf")
    idx_r = bisect_right(refused_params, cand.hi)
    next_refusal = refused_params[idx_r] if idx_r < len(refused_params) else float("inf")

    min_final = min(cand.rlo, cand.rhi)
    max_final = max(cand.rlo, cand.rhi)
    bracket_peak_res = max(
        (res for p, res in cand.mid_probes if prev_refusal < p < next_refusal),
        default=None,
    )
    converged_from_interior = (
        bracket_peak_res is not None and max_final <= root_rtol_f * bracket_peak_res
    )

    # 1. Local pole / divergence check against coarse bracket endpoints in this refusal-free component.
    # If the coarse endpoints happened to sit near other zeros, convergence by <= root_rtol from a
    # larger interior bisection probe distinguishes a smooth root from pole-like residual growth.
    local_cell_res: list[Fraction] = []
    if prev_refusal < cand.a < next_refusal and cand.ra0 > 0:
        local_cell_res.append(cand.ra0)
    if prev_refusal < cand.b < next_refusal and cand.rb0 > 0:
        local_cell_res.append(cand.rb0)
    if local_cell_res and min_final > max(local_cell_res) and not converged_from_interior:
        return None, ParameterSignChange(
            (cand.lo, cand.hi),
            (cand.ylo, cand.yhi),
            "divergent sign change (pole-like residual growth)",
        )

    # Compute (and cache per disjoint refusal-free run) the component scale in O(1) amortized time.
    cache_key = (cand.seg_index, idx_l, idx_r)
    if cache_key not in comp_scale_cache:
        lo_i = bisect_right(seg_params, prev_refusal)
        hi_i = bisect_left(seg_params, next_refusal)
        best_res: Fraction | None = None
        for s in seg[lo_i:hi_i]:
            if s.value is not None:
                res_s = abs(Fraction(s.value) - target_f)
                if res_s > 0 and (best_res is None or res_s > best_res):
                    best_res = res_s
        comp_scale_cache[cache_key] = best_res
    cached_grid_scale = comp_scale_cache[cache_key]

    if converged_from_interior:
        assert bracket_peak_res is not None
        comp_scale = max(cached_grid_scale, bracket_peak_res) if cached_grid_scale is not None else bracket_peak_res
    elif cached_grid_scale is not None:
        comp_scale = cached_grid_scale
        if min_final > comp_scale:
            return None, ParameterSignChange(
                (cand.lo, cand.hi),
                (cand.ylo, cand.yhi),
                "divergent sign change (pole-like residual growth)",
            )
    else:
        local_res = [cand.rlo, cand.rhi]
        if cand.y_left is not None:
            local_res.append(abs(Fraction(cand.y_left) - target_f))
        if cand.y_right is not None:
            local_res.append(abs(Fraction(cand.y_right) - target_f))
        comp_scale = max(local_res)

    # 2. Explicit residual-convergence requirement relative to the refusal-free component scale.
    if max_final > root_rtol_f * comp_scale:
        return None, ParameterSignChange(
            (cand.lo, cand.hi),
            (cand.ylo, cand.yhi),
            "unresolved 1-ULP sign change (endpoint residual exceeds root_rtol * segment_scale)",
        )

    # 3. Two-sided 1-ULP secant-slope consistency (allows up to 2.1x ratio for binary64
    # quantization up to 2x plus float-multiplication rounding).
    def _slope_consistent(s_neighbor: Fraction) -> bool:
        return (s_neighbor * cand.s_mid > 0) and (10 * abs(cand.s_mid) <= 21 * abs(s_neighbor))

    if cand.s_left is not None and cand.s_right is not None:
        certified = _slope_consistent(cand.s_left) and _slope_consistent(cand.s_right)
    elif cand.s_left is not None:
        certified = _slope_consistent(cand.s_left)
    elif cand.s_right is not None:
        certified = _slope_consistent(cand.s_right)
    else:
        certified = False
    if not certified:
        return None, ParameterSignChange(
            (cand.lo, cand.hi),
            (cand.ylo, cand.yhi),
            "unresolved 1-ULP sign change (secant-slope discontinuity or sub-ULP transition)",
        )

    if cand.rlo <= cand.rhi:
        best_p, best_y = cand.lo, cand.ylo
        res_exact = Fraction(cand.ylo) - target_f
    else:
        best_p, best_y = cand.hi, cand.yhi
        res_exact = Fraction(cand.yhi) - target_f
    try:
        res_f = float(res_exact)
    except OverflowError:
        return None, ParameterSignChange(
            (cand.lo, cand.hi), (cand.ylo, cand.yhi), "root residual outside binary64 range"
        )
    if not isfinite(res_f):
        return None, ParameterSignChange((cand.lo, cand.hi), (cand.ylo, cand.yhi), "non-finite root residual")
    return ParameterRoot(best_p, best_y, res_f, (cand.lo, cand.hi)), None


def _is_tiny_interval(lo: float, hi: float) -> bool:
    return (Fraction(hi) - Fraction(lo)) <= 16 * Fraction(ulp(max(abs(lo), abs(hi))))


def _refine_extremum(
    evaluator: Callable[[float], float],
    a: float,
    p0: float,
    y0: float,
    b: float,
    *,
    maximize: bool,
    discovered_refusals: list[ParameterSweepSample],
) -> tuple[float, float]:
    """Golden-section refinement inside [a, b], preserving every valid probe and any refusal."""
    lo, hi = a, b
    best_p, best_y = p0, y0

    def _better(y_new: float, y_old: float) -> bool:
        return (y_new > y_old) if maximize else (y_new < y_old)

    def _probe_tiny_interval(x_lo: float, x_hi: float) -> None:
        nonlocal best_p, best_y
        cur = nextafter(x_lo, float("inf"))
        for _ in range(64):
            if not (x_lo < cur < x_hi):
                break
            s = _eval_sample(evaluator, cur)
            if s.status == "ok" and s.value is not None:
                if _better(s.value, best_y):
                    best_p, best_y = cur, s.value
            else:
                discovered_refusals.append(s)
            cur = nextafter(cur, float("inf"))

    if _is_tiny_interval(lo, hi):
        _probe_tiny_interval(lo, hi)
        return best_p, best_y

    c = _lerp(hi, lo, _INV_PHI)
    d = _lerp(lo, hi, _INV_PHI)
    if not (lo < c < d < hi):
        _probe_tiny_interval(lo, hi)
        return best_p, best_y

    sc = _eval_sample(evaluator, c)
    if sc.status == "ok" and sc.value is not None:
        if _better(sc.value, best_y):
            best_p, best_y = c, sc.value
    else:
        discovered_refusals.append(sc)

    sd = _eval_sample(evaluator, d)
    if sd.status == "ok" and sd.value is not None:
        if _better(sd.value, best_y):
            best_p, best_y = d, sd.value
    else:
        discovered_refusals.append(sd)

    if sc.status != "ok" or sc.value is None or sd.status != "ok" or sd.value is None:
        return best_p, best_y

    fc, fd = sc.value, sd.value

    for _ in range(128):
        if not (lo < c < d < hi) or _is_tiny_interval(lo, hi):
            _probe_tiny_interval(lo, hi)
            break
        if (fc >= fd) if maximize else (fc <= fd):
            hi = d
            if _is_tiny_interval(lo, hi):
                _probe_tiny_interval(lo, hi)
                break
            d, fd = c, fc
            c = _lerp(hi, lo, _INV_PHI)
            if not (lo < c < d):
                _probe_tiny_interval(lo, hi)
                break
            sc = _eval_sample(evaluator, c)
            if sc.status != "ok" or sc.value is None:
                discovered_refusals.append(sc)
                break
            fc = sc.value
            if _better(fc, best_y):
                best_p, best_y = c, fc
        else:
            lo = c
            if _is_tiny_interval(lo, hi):
                _probe_tiny_interval(lo, hi)
                break
            c, fc = d, fd
            d = _lerp(lo, hi, _INV_PHI)
            if not (c < d < hi):
                _probe_tiny_interval(lo, hi)
                break
            sd = _eval_sample(evaluator, d)
            if sd.status != "ok" or sd.value is None:
                discovered_refusals.append(sd)
                break
            fd = sd.value
            if _better(fd, best_y):
                best_p, best_y = d, fd
    return best_p, best_y


def sweep_parameter(
    evaluator: Callable[[float], float],
    bounds: tuple[float, float],
    *,
    num_samples: int = 65,
    target: float | None = None,
    root_rtol: float = 1e-6,
    find_extrema: bool = True,
    parameter_name: str = "x",
    parameter_unit: str = "",
    observable_name: str = "y",
    observable_unit: str = "",
) -> ParameterSweepResult:
    """Evaluate ``evaluator(p)`` over ``bounds=(lo, hi)`` with guard-preserving roots and extrema."""
    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("bounds must be a 2-tuple (lo, hi)")
    lo = _finite_real(bounds[0], "bounds[0]")
    hi = _finite_real(bounds[1], "bounds[1]")
    if not lo < hi:
        raise ValueError("bounds must satisfy lo < hi")
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or not 3 <= num_samples <= 4097:
        raise ValueError("num_samples must be an integer between 3 and 4097")
    root_rtol_val = _finite_real(root_rtol, "root_rtol")
    if not 0.0 <= root_rtol_val <= 1.0:
        raise ValueError("root_rtol must satisfy 0.0 <= root_rtol <= 1.0")
    root_rtol_f = Fraction(root_rtol_val)
    target_f: Fraction | None = None
    target_val: float | None = None
    if target is not None:
        target_val = _finite_real(target, "target")
        target_f = Fraction(target_val)
    if type(find_extrema) is not bool:
        raise TypeError("find_extrema must be a bool")
    if not isinstance(parameter_name, str) or not parameter_name.strip():
        raise ValueError("parameter_name must be a non-empty string")
    if not isinstance(observable_name, str) or not observable_name.strip():
        raise ValueError("observable_name must be a non-empty string")
    if not isinstance(parameter_unit, str) or not isinstance(observable_unit, str):
        raise TypeError("parameter_unit and observable_unit must be strings")

    lo_f, hi_f = Fraction(lo), Fraction(hi)
    span_f = hi_f - lo_f
    grid: list[float] = []
    for i in range(num_samples):
        if i == 0:
            p = lo
        elif i == num_samples - 1:
            p = hi
        else:
            p = float(lo_f + span_f * Fraction(i, num_samples - 1))
        if not grid or p > grid[-1]:
            grid.append(p)

    samples = tuple(_eval_sample(evaluator, p) for p in grid)
    admitted_count = sum(1 for s in samples if s.status == "ok")
    refused_count = len(samples) - admitted_count

    # Partition into maximal contiguous admitted segments (never bridge across refusals)
    segments: list[list[ParameterSweepSample]] = []
    cur: list[ParameterSweepSample] = []
    for s in samples:
        if s.status == "ok":
            cur.append(s)
        else:
            if cur:
                segments.append(cur)
                cur = []
    if cur:
        segments.append(cur)

    discovered_refusals: list[ParameterSweepSample] = []

    # 1. Refine sign changes within contiguous admitted segments (exact hits recorded now;
    # 1-ULP brackets classified after all refusals from root & extremum refinement are known).
    roots_out: list[ParameterRoot] = []
    unresolved_out: list[ParameterSignChange] = []
    bracket_candidates: list[_BracketCandidate] = []
    seen_params: set[float] = set()
    if target_f is not None:
        for seg_idx, seg in enumerate(segments):
            seg_lo = seg[0].parameter
            seg_hi = seg[-1].parameter
            seg_values = {s.parameter: s.value for s in seg if s.value is not None}
            for idx, s in enumerate(seg):
                assert s.value is not None
                if _sign_exact(s.value, target_f) == 0:
                    if s.parameter not in seen_params:
                        seen_params.add(s.parameter)
                        _probe_adjacent_guards(
                            evaluator, s.parameter, seg_lo, seg_hi, seg_values, discovered_refusals
                        )
                        roots_out.append(ParameterRoot(s.parameter, s.value, 0.0, (s.parameter, s.parameter)))
                if idx + 1 < len(seg):
                    s_next = seg[idx + 1]
                    assert s_next.value is not None
                    s0 = _sign_exact(s.value, target_f)
                    s1 = _sign_exact(s_next.value, target_f)
                    if s0 != 0 and s1 != 0 and s0 != s1:
                        exact_root, cand = _refine_root(
                            evaluator,
                            seg_idx,
                            s.parameter,
                            s.value,
                            s_next.parameter,
                            s_next.value,
                            seg_lo,
                            seg_hi,
                            seg_values,
                            target_f,
                            discovered_refusals,
                        )
                        if exact_root is not None and exact_root.parameter not in seen_params:
                            seen_params.add(exact_root.parameter)
                            roots_out.append(exact_root)
                        elif cand is not None:
                            bracket_candidates.append(cand)

    # 2. Global maximum and minimum (refining interior peaks/troughs AND edge cells of each segment)
    maximum: ParameterExtremum | None = None
    minimum: ParameterExtremum | None = None
    if find_extrema and admitted_count > 0:
        max_cands: list[tuple[float, float, bool]] = []
        min_cands: list[tuple[float, float, bool]] = []
        for seg in segments:
            seg_lo_p = seg[0].parameter
            seg_hi_p = seg[-1].parameter
            for idx, s in enumerate(seg):
                assert s.value is not None
                is_int = 0 < idx < len(seg) - 1
                max_cands.append((s.parameter, s.value, is_int))
                min_cands.append((s.parameter, s.value, is_int))
                if is_int:
                    prev_s = seg[idx - 1]
                    next_s = seg[idx + 1]
                    assert prev_s.value is not None and next_s.value is not None
                    if prev_s.value <= s.value >= next_s.value and (
                        s.value > prev_s.value or s.value > next_s.value
                    ):
                        rp, ry = _refine_extremum(
                            evaluator,
                            prev_s.parameter,
                            s.parameter,
                            s.value,
                            next_s.parameter,
                            maximize=True,
                            discovered_refusals=discovered_refusals,
                        )
                        max_cands.append((rp, ry, seg_lo_p < rp < seg_hi_p))
                    if prev_s.value >= s.value <= next_s.value and (
                        s.value < prev_s.value or s.value < next_s.value
                    ):
                        rp, ry = _refine_extremum(
                            evaluator,
                            prev_s.parameter,
                            s.parameter,
                            s.value,
                            next_s.parameter,
                            maximize=False,
                            discovered_refusals=discovered_refusals,
                        )
                        min_cands.append((rp, ry, seg_lo_p < rp < seg_hi_p))
            # Also search the first and last cells of each segment so smooth interior extrema
            # near a segment boundary (e.g., inside [seg[0], seg[1]]) are not missed.
            if len(seg) >= 2:
                s0, s1 = seg[0], seg[1]
                assert s0.value is not None and s1.value is not None
                if s0.value >= s1.value:
                    rp, ry = _refine_extremum(
                        evaluator, s0.parameter, s0.parameter, s0.value, s1.parameter,
                        maximize=True, discovered_refusals=discovered_refusals,
                    )
                    max_cands.append((rp, ry, seg_lo_p < rp < seg_hi_p))
                if s0.value <= s1.value:
                    rp, ry = _refine_extremum(
                        evaluator, s0.parameter, s0.parameter, s0.value, s1.parameter,
                        maximize=False, discovered_refusals=discovered_refusals,
                    )
                    min_cands.append((rp, ry, seg_lo_p < rp < seg_hi_p))

                sm2, sm1 = seg[-2], seg[-1]
                assert sm2.value is not None and sm1.value is not None
                if sm1.value >= sm2.value:
                    rp, ry = _refine_extremum(
                        evaluator, sm2.parameter, sm1.parameter, sm1.value, sm1.parameter,
                        maximize=True, discovered_refusals=discovered_refusals,
                    )
                    max_cands.append((rp, ry, seg_lo_p < rp < seg_hi_p))
                if sm1.value <= sm2.value:
                    rp, ry = _refine_extremum(
                        evaluator, sm2.parameter, sm1.parameter, sm1.value, sm1.parameter,
                        maximize=False, discovered_refusals=discovered_refusals,
                    )
                    min_cands.append((rp, ry, seg_lo_p < rp < seg_hi_p))

        best_max = max(max_cands, key=lambda item: item[1])
        best_min = min(min_cands, key=lambda item: item[1])
    else:
        best_max = None
        best_min = None

    # Merge any refusals discovered during root/extremum refinement before classifying
    # whether an extremum sits strictly inside an admitted neighborhood or against a refusal.
    by_param: dict[float, ParameterSweepSample] = {s.parameter: s for s in samples}
    for ref in discovered_refusals:
        by_param.setdefault(ref.parameter, ref)

    def _is_interior_extremum(p: float, in_orig_seg: bool) -> bool:
        if not in_orig_seg or not (lo < p < hi):
            return False
        sorted_p = sorted(by_param)
        idx_l = bisect_left(sorted_p, p) - 1
        idx_r = bisect_right(sorted_p, p)
        if idx_l < 0 or idx_r >= len(sorted_p):
            return False
        left_s = by_param[sorted_p[idx_l]]
        if left_s.status != "ok":
            p_prev = nextafter(p, float("-inf"))
            if p_prev <= left_s.parameter:
                return False
            s_prev = _eval_sample(evaluator, p_prev)
            if s_prev.status != "ok":
                by_param.setdefault(s_prev.parameter, s_prev)
                return False
        right_s = by_param[sorted_p[idx_r]]
        if right_s.status != "ok":
            p_next = nextafter(p, float("inf"))
            if p_next >= right_s.parameter:
                return False
            s_next = _eval_sample(evaluator, p_next)
            if s_next.status != "ok":
                by_param.setdefault(s_next.parameter, s_next)
                return False
        return True

    if best_max is not None and best_min is not None:
        maximum = ParameterExtremum(
            "maximum", best_max[0], best_max[1], _is_interior_extremum(best_max[0], best_max[2])
        )
        minimum = ParameterExtremum(
            "minimum", best_min[0], best_min[1], _is_interior_extremum(best_min[0], best_min[2])
        )

    if len(by_param) != len(samples):
        samples = tuple(by_param[p] for p in sorted(by_param))
        admitted_count = sum(1 for s in samples if s.status == "ok")
        refused_count = len(samples) - admitted_count

    # 3. Classify converged 1-ULP sign-change brackets using only admitted samples in each
    # bracket's refusal-free component (never borrowing scale from across a discovered guard).
    if target_f is not None:
        refused_params = sorted(p for p, s in by_param.items() if s.status != "ok")
        seg_params_list = [[s.parameter for s in seg] for seg in segments]
        comp_scale_cache: dict[tuple[int, int, int], Fraction | None] = {}
        seen_unresolved: set[tuple[float, float]] = set()
        for cand in bracket_candidates:
            refined, unresolved = _classify_bracket_candidate(
                cand,
                segments[cand.seg_index],
                seg_params_list[cand.seg_index],
                refused_params,
                comp_scale_cache,
                target_f,
                root_rtol_f,
            )
            if refined is not None and refined.parameter not in seen_params:
                seen_params.add(refined.parameter)
                roots_out.append(refined)
            elif unresolved is not None and unresolved.bracket not in seen_unresolved:
                seen_unresolved.add(unresolved.bracket)
                unresolved_out.append(unresolved)
        roots_out.sort(key=lambda r: r.parameter)
        unresolved_out.sort(key=lambda u: u.bracket[0])

    return ParameterSweepResult(
        parameter_name=parameter_name,
        parameter_unit=parameter_unit,
        observable_name=observable_name,
        observable_unit=observable_unit,
        bounds=(lo, hi),
        samples=samples,
        target=target_val,
        roots=tuple(roots_out),
        maximum=maximum,
        minimum=minimum,
        admitted_count=admitted_count,
        refused_count=refused_count,
        unresolved_sign_changes=tuple(unresolved_out),
    )


def _fmt_num(val: float) -> str:
    return f"{val:.6g}"


def _fmt_fraction(val: Fraction) -> str:
    """Format any exact Fraction as valid scientific/decimal text without OverflowError."""
    try:
        return _fmt_num(float(val))
    except OverflowError:
        sign = "-" if val < 0 else ""
        a = abs(val)
        exp10 = len(str(a.numerator)) - len(str(a.denominator))
        scaled = a / (Fraction(10) ** exp10) if exp10 >= 0 else a * (Fraction(10) ** (-exp10))
        while scaled >= 10:
            scaled /= 10
            exp10 += 1
        while scaled < 1:
            scaled *= 10
            exp10 -= 1
        return f"{sign}{float(scaled):.5g}e{exp10:+d}"


def _safe_json_script(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, allow_nan=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_parameter_sweep_html(
    result: ParameterSweepResult,
    *,
    title: str | None = None,
) -> str:
    """Render a standalone JS-off HTML+SVG report for a ParameterSweepResult."""
    if type(result) is not ParameterSweepResult:
        raise UnsupportedProblem("render_parameter_sweep_html requires a ParameterSweepResult")
    if title is not None:
        if not isinstance(title, str):
            raise TypeError("title must be a string or None")
        if not title.strip():
            raise ValueError("title must be a non-empty string")
    doc_title = title or f"Parameter Sweep: {result.observable_name} vs {result.parameter_name}"

    lo, hi = result.bounds
    lo_f, hi_f = Fraction(lo), Fraction(hi)
    span_f = hi_f - lo_f
    use_local = span_f < Fraction(1, 1000) * max(abs(lo_f), abs(hi_f), Fraction(1))

    def _x_coord(p: float) -> float:
        return float(Fraction(p) - lo_f) if use_local else p

    x_lo = 0.0 if use_local else lo
    x_hi = float(span_f) if use_local else hi

    w, h = 760.0, 320.0
    ml, mr, mt, mb = 76.0, 28.0, 24.0, 52.0
    pw, ph = w - ml - mr, h - mt - mb

    admitted_vals = [s.value for s in result.samples if s.status == "ok" and s.value is not None]
    if result.maximum is not None:
        admitted_vals.append(result.maximum.value)
    if result.minimum is not None:
        admitted_vals.append(result.minimum.value)

    def _sx(p: float) -> float:
        if span_f <= 0:
            return ml + 0.5 * pw
        frac = float((Fraction(p) - lo_f) / span_f)
        return ml + frac * pw

    svg_parts: list[str] = [
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" width="100%" role="img" '
        f'aria-label="{escape(doc_title, quote=True)}" '
        'style="background:#0f172a;border-radius:10px;border:1px solid #334155">',
        f'<rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
        'fill="#111827" stroke="#334155" stroke-width="1"/>',
    ]

    if result.admitted_count == 0 or not admitted_vals:
        svg_parts.append(
            f'<text x="{ml + pw/2:.1f}" y="{mt + ph/2:.1f}" fill="#f87171" '
            'font-size="14" text-anchor="middle">No admitted samples in requested bounds</text>'
        )
    else:
        plot_vals = list(admitted_vals)
        if result.target is not None:
            plot_vals.append(result.target)
        y_min_f = Fraction(min(plot_vals))
        y_max_f = Fraction(max(plot_vals))
        y_span_f = y_max_f - y_min_f
        if y_span_f == 0:
            y_lo_f, y_hi_f = y_min_f - Fraction(1), y_max_f + Fraction(1)
        else:
            pad_f = y_span_f * Fraction(2, 25)
            y_lo_f, y_hi_f = y_min_f - pad_f, y_max_f + pad_f
        y_range_f = y_hi_f - y_lo_f

        def _sy(y: float) -> float:
            frac = float((Fraction(y) - y_lo_f) / y_range_f)
            return mt + ph - frac * ph

        # Horizontal reference grid lines
        for num in (0, 1, 2, 3, 4):
            yv_f = y_lo_f + y_range_f * Fraction(num, 4)
            yp = mt + ph - (num / 4.0) * ph
            yv_label = _fmt_fraction(yv_f)
            svg_parts.append(
                f'<line x1="{ml:.1f}" y1="{yp:.1f}" x2="{ml+pw:.1f}" y2="{yp:.1f}" '
                'stroke="#1e293b" stroke-width="1"/>'
            )
            svg_parts.append(
                f'<text x="{ml-8:.1f}" y="{yp+4:.1f}" fill="#94a3b8" font-size="11" '
                f'text-anchor="end">{escape(yv_label)}</text>'
            )

        if result.target is not None:
            yt = _sy(result.target)
            svg_parts.append(
                f'<line x1="{ml:.1f}" y1="{yt:.1f}" x2="{ml+pw:.1f}" y2="{yt:.1f}" '
                'stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="6,4"/>'
            )

        # Draw separate polylines per contiguous admitted segment (never bridging refusals!)
        seg_pts: list[str] = []
        for s in result.samples:
            if s.status == "ok" and s.value is not None:
                seg_pts.append(f"{_sx(s.parameter):.2f},{_sy(s.value):.2f}")
            else:
                if len(seg_pts) >= 2:
                    svg_parts.append(
                        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" '
                        f'points="{" ".join(seg_pts)}"/>'
                    )
                elif len(seg_pts) == 1:
                    cx, cy = seg_pts[0].split(",")
                    svg_parts.append(f'<circle cx="{cx}" cy="{cy}" r="3" fill="#38bdf8"/>')
                seg_pts = []
                # Mark refused point at top margin
                rx = _sx(s.parameter)
                svg_parts.append(
                    f'<line x1="{rx:.1f}" y1="{mt:.1f}" x2="{rx:.1f}" y2="{mt+ph:.1f}" '
                    'stroke="#ef4444" stroke-opacity="0.35" stroke-dasharray="2,3"/>'
                )
        if len(seg_pts) >= 2:
            svg_parts.append(
                f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" '
                f'points="{" ".join(seg_pts)}"/>'
            )
        elif len(seg_pts) == 1:
            cx, cy = seg_pts[0].split(",")
            svg_parts.append(f'<circle cx="{cx}" cy="{cy}" r="3" fill="#38bdf8"/>')

        for r in result.roots:
            svg_parts.append(
                f'<circle cx="{_sx(r.parameter):.2f}" cy="{_sy(r.value):.2f}" r="4.5" '
                'fill="#f59e0b" stroke="#0f172a" stroke-width="1.2"/>'
            )
        if result.maximum is not None:
            svg_parts.append(
                f'<circle cx="{_sx(result.maximum.parameter):.2f}" cy="{_sy(result.maximum.value):.2f}" '
                'r="4.5" fill="#22c55e" stroke="#0f172a" stroke-width="1.2"/>'
            )
        if result.minimum is not None:
            svg_parts.append(
                f'<circle cx="{_sx(result.minimum.parameter):.2f}" cy="{_sy(result.minimum.value):.2f}" '
                'r="4.5" fill="#a855f7" stroke="#0f172a" stroke-width="1.2"/>'
            )

    p_unit_sfx = f" ({result.parameter_unit})" if result.parameter_unit else ""
    o_unit_sfx = f" ({result.observable_unit})" if result.observable_unit else ""
    x_label = (
        f"{result.parameter_name} - p0{p_unit_sfx}, p0 = {repr(lo)}"
        if use_local
        else f"{result.parameter_name}{p_unit_sfx}"
    )
    svg_parts.append(
        f'<text x="{ml:.1f}" y="{mt+ph+18:.1f}" fill="#94a3b8" font-size="11">{escape(_fmt_num(x_lo))}</text>'
    )
    svg_parts.append(
        f'<text x="{ml+pw:.1f}" y="{mt+ph+18:.1f}" fill="#94a3b8" font-size="11" '
        f'text-anchor="end">{escape(_fmt_num(x_hi))}</text>'
    )
    svg_parts.append(
        f'<text x="{ml+pw/2:.1f}" y="{h-10:.1f}" fill="#cbd5e1" font-size="12" '
        f'text-anchor="middle">{escape(x_label)}</text>'
    )
    svg_parts.append("</svg>")

    # Summary cards
    cards = [
        f"<div><strong>Admitted / Refused:</strong> {result.admitted_count} / {result.refused_count}</div>",
        f"<div><strong>Observable:</strong> {escape(result.observable_name + o_unit_sfx)}</div>",
    ]
    if result.maximum is not None:
        cards.append(
            f"<div><strong>Maximum:</strong> {_fmt_num(result.maximum.value)} at "
            f"{escape(result.parameter_name)} = {_fmt_num(result.maximum.parameter)} "
            f"({'interior' if result.maximum.interior else 'boundary'})</div>"
        )
    if result.minimum is not None:
        cards.append(
            f"<div><strong>Minimum:</strong> {_fmt_num(result.minimum.value)} at "
            f"{escape(result.parameter_name)} = {_fmt_num(result.minimum.parameter)} "
            f"({'interior' if result.minimum.interior else 'boundary'})</div>"
        )
    if result.target is not None:
        unres_note = (
            f", {len(result.unresolved_sign_changes)} unresolved sign change(s)"
            if result.unresolved_sign_changes
            else ""
        )
        cards.append(
            f"<div><strong>Target:</strong> {_fmt_num(result.target)} "
            f"({len(result.roots)} root(s){unres_note})</div>"
        )

    roots_html = ""
    if result.roots:
        r_rows = "".join(
            f"<tr><td>{escape(repr(r.parameter))}</td><td>{escape(_fmt_num(r.value))}</td>"
            f"<td>{escape(_fmt_num(r.residual))}</td></tr>"
            for r in result.roots
        )
        roots_html = (
            "<h2>Refined Roots / Crossings</h2>"
            f"<table><thead><tr><th>{escape(result.parameter_name + p_unit_sfx)}</th>"
            f"<th>{escape(result.observable_name + o_unit_sfx)}</th><th>Residual</th></tr></thead>"
            f"<tbody>{r_rows}</tbody></table>"
        )

    unresolved_html = ""
    if result.unresolved_sign_changes:
        u_rows = "".join(
            f"<tr><td>[{escape(repr(u.bracket[0]))}, {escape(repr(u.bracket[1]))}]</td>"
            f"<td>[{escape(_fmt_num(u.values[0]))}, {escape(_fmt_num(u.values[1]))}]</td>"
            f"<td>{escape(u.reason)}</td></tr>"
            for u in result.unresolved_sign_changes
        )
        unresolved_html = (
            "<h2>Unresolved Sign Changes</h2>"
            f"<table><thead><tr><th>1-ULP Bracket ({escape(result.parameter_name + p_unit_sfx)})</th>"
            f"<th>Endpoint Values ({escape(result.observable_name + o_unit_sfx)})</th>"
            f"<th>Reason</th></tr></thead><tbody>{u_rows}</tbody></table>"
        )

    s_rows = "".join(
        f"<tr><td>{escape(_fmt_num(_x_coord(s.parameter)))}</td>"
        f"<td>{escape(_fmt_num(s.value)) if s.value is not None else '—'}</td>"
        f"<td>{escape(s.status)}</td>"
        f"<td>{escape((s.refusal_type + ': ' + (s.refusal_reason or '')) if s.refusal_type else '')}</td></tr>"
        for s in result.samples
    )

    payload = {
        "schema": "conductor_sim.parameter_sweep.v1",
        "parameter_name": result.parameter_name,
        "parameter_unit": result.parameter_unit,
        "observable_name": result.observable_name,
        "observable_unit": result.observable_unit,
        "bounds": [lo, hi],
        "target": result.target,
        "admitted_count": result.admitted_count,
        "refused_count": result.refused_count,
        "maximum": None if result.maximum is None else {
            "parameter": result.maximum.parameter,
            "value": result.maximum.value,
            "interior": result.maximum.interior,
        },
        "minimum": None if result.minimum is None else {
            "parameter": result.minimum.parameter,
            "value": result.minimum.value,
            "interior": result.minimum.interior,
        },
        "roots": [
            {"parameter": r.parameter, "value": r.value, "residual": r.residual, "bracket": list(r.bracket)}
            for r in result.roots
        ],
        "unresolved_sign_changes": [
            {"bracket": list(u.bracket), "values": list(u.values), "reason": u.reason}
            for u in result.unresolved_sign_changes
        ],
    }

    return (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{escape(doc_title)}</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#0b1220;color:#e2e8f0;max-width:860px;margin:24px auto;padding:0 16px}"
        "h1{font-size:1.3rem;margin-bottom:8px}h2{font-size:1.05rem;margin-top:20px}"
        ".cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin:14px 0}"
        ".cards div{background:#111827;border:1px solid #334155;border-radius:8px;padding:10px;font-size:.9rem}"
        "table{width:100%;border-collapse:collapse;font-size:.86rem;margin-top:8px}"
        "th,td{border:1px solid #334155;padding:6px 8px;text-align:left}th{background:#1e293b}"
        "</style></head><body>"
        f"<h1>{escape(doc_title)}</h1>"
        f"<div class=\"cards\">{''.join(cards)}</div>"
        f"{''.join(svg_parts)}"
        f"{roots_html}"
        f"{unresolved_html}"
        f"<h2>Samples ({len(result.samples)})</h2>"
        f"<table><thead><tr><th>{escape(x_label)}</th><th>{escape(result.observable_name + o_unit_sfx)}</th>"
        "<th>Status</th><th>Note</th></tr></thead>"
        f"<tbody>{s_rows}</tbody></table>"
        f"<script type=\"application/json\" id=\"parameter-sweep-data\">{_safe_json_script(payload)}</script>"
        "</body></html>\n"
    )


def write_parameter_sweep_html(
    result: ParameterSweepResult,
    path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Render and write a standalone JS-off HTML+SVG parameter sweep report."""
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a str or Path")
    html = render_parameter_sweep_html(result, title=title)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
