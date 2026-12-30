"""Fringe-free coaxial cylindrical conductor stacks with layered dielectrics and breakdown checks (SI).

Models 2-N concentric coaxial cylindrical conductors of ideal axial length ``length_m``
(neglecting end fringing) with zero exterior displacement outside the outermost cylinder.
Supports solid inner cores, thin/thick coaxial shells, arbitrary wire groups, piecewise-homogeneous
concentric radial dielectric layers, optional axial line charge inside a hollow innermost shell,
dielectric breakdown checks at every layer's inner radius, ideal switching, reversible quasi-static
transitions, and live embedding in ``CapacitiveNetworkProblem`` via ``CoupledStackBlock``.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from decimal import Decimal, localcontext
from fractions import Fraction
from math import isfinite, nextafter, ulp
import sys
from typing import Literal

from .dielectric_layers import (
    DielectricInterfaceCharge,
    DielectricLayer,
    _validated_gap_layers,
)
from .model import EPSILON_0
from .solver import SingularField, UnsupportedProblem
from .spherical_conductor import _finite_si, _representable
from .spherical_stack import ConcentricConductor
from .stack_coupling import (
    ConductorGroup,
    CylindricalVoltageReference,
    _Coupling,
    _Gap,
    _State,
    _solve_coupling,
)

__all__ = [
    "CylindricalConductorResult",
    "CylindricalLayerField",
    "CylindricalStackRegion",
    "CylindricalStackProblem",
    "CylindricalStackSolution",
    "solve_cylindrical_stack",
    "max_safe_coaxial_voltage_v",
]

_ZERO = Fraction()

# 2*pi to 42 significant decimal digits (~140 bits > 2.5x binary64 precision)
_TWO_PI_DEC = Decimal("6.28318530717958647692528676655900576839434")
_TWO_PI_FRAC = Fraction(_TWO_PI_DEC)


def _ln_ratio_fraction(lo: Fraction, hi: Fraction) -> Fraction:
    """Compute ln(hi / lo) > 0 to 42 significant digits as an exact Fraction for 0 < lo < hi."""
    if lo <= _ZERO or hi <= lo:
        raise ValueError("expected 0 < lo < hi for cylindrical logarithm")
    with localcontext() as ctx:
        ctx.prec = 64
        d_lo = Decimal(lo.numerator) / Decimal(lo.denominator)
        d_hi = Decimal(hi.numerator) / Decimal(hi.denominator)
        diff = hi - lo
        d_diff = Decimal(diff.numerator) / Decimal(diff.denominator)
        x = d_diff / d_lo
        if x < Decimal("1e-4"):
            # atanh series: ln(1 + x) = 2 * sum_{k=0..} y^(2k+1)/(2k+1), y = x / (2 + x).
            # For x < 1e-4, y < 5e-5 so 10 terms give > 80 digits with zero cancellation even at 1 ULP.
            y = x / (Decimal(2) + x)
            y2 = y * y
            term = y
            total = y
            for denom in range(3, 21, 2):
                term *= y2
                total += term / denom
            val = Decimal(2) * total
        else:
            val = (d_hi / d_lo).ln()
        ctx.prec = 42
        val = +val
    out = Fraction(val)
    if out <= _ZERO:
        raise UnsupportedProblem("cylindrical logarithmic ratio underflowed")
    return out


def _safe_breakdown_margin(limit_exact: Fraction, peak_exact: Fraction, label: str) -> tuple[float, bool]:
    """Return (margin_float, exceeds) with exact rational comparison and negative-underflow guard."""
    margin = limit_exact - peak_exact
    exceeds = peak_exact > limit_exact
    try:
        margin_f = float(margin)
    except OverflowError as exc:
        raise UnsupportedProblem(f"{label} outside the binary64 range") from exc
    if margin < _ZERO and margin_f == 0.0:
        margin_f = -ulp(0.0)
    return margin_f, exceeds


def _validate_breakdown_field(value: object, label: str) -> float:
    _finite_si(value, label, positive=True)
    return float(value)


@dataclass(frozen=True, slots=True)
class CylindricalConductorResult:
    """Solved potential, net/linear charge, face charges, and surface densities on one coaxial cylinder."""

    conductor_id: str
    potential_v: float
    net_charge_c: float
    linear_charge_density_c_per_m: float
    inner_face_charge_c: float
    outer_face_charge_c: float
    inner_sigma_c_per_m2: float | None
    outer_sigma_c_per_m2: float


@dataclass(frozen=True, slots=True)
class CylindricalLayerField:
    """Radial displacement, electric field, peak inner-wall field, polarization, and breakdown status."""

    gap_index: int
    layer_index: int
    r_inner_m: float
    r_outer_m: float
    relative_permittivity: float
    inner_displacement_c_per_m2: float
    outer_displacement_c_per_m2: float
    inner_electric_field_v_per_m: float
    outer_electric_field_v_per_m: float
    max_field_magnitude_v_per_m: float
    inner_polarization_c_per_m2: float
    outer_polarization_c_per_m2: float
    breakdown_field_v_per_m: float | None = None
    breakdown_margin_v_per_m: float | None = None
    exceeds_breakdown: bool = False


@dataclass(frozen=True, slots=True)
class CylindricalStackRegion:
    """Radial point classification for r >= 0; gap_index counts outward from zero."""

    kind: Literal["cavity", "annulus", "exterior", "metal", "inner_wall", "outer_wall", "thin_wall"]
    conductor_id: str | None = None
    gap_index: int | None = None


@dataclass(frozen=True, slots=True)
class CylindricalStackProblem:
    """2-N concentric coaxial cylindrical conductors of ideal length ``length_m`` (fringe-free).

    Exterior displacement outside the outermost cylinder must be zero (``d_outer_c_per_m2 == 0.0``).
    Each conductor belongs to exactly one ``ConductorGroup``. When all groups are charge-constrained,
    specify ``voltage_reference`` (a ``CylindricalVoltageReference`` gauge that exchanges no charge).
    Optionally supply ``gap_layers`` (concentric radial ``DielectricLayer`` tuples relative to
    vacuum ``EPSILON_0``), ``breakdown_field_v_per_m`` or ``layer_breakdown_fields_v_per_m`` for
    dielectric strength checks at each layer's inner radius, and ``axial_line_charge_c_per_m``
    inside a hollow innermost shell (``conductors[0].inner_radius_m > 0``).
    """

    conductors: tuple[ConcentricConductor, ...]
    length_m: float
    groups: tuple[ConductorGroup, ...]
    _: KW_ONLY
    d_outer_c_per_m2: float = 0.0
    permittivity_f_per_m: float = EPSILON_0
    voltage_reference: CylindricalVoltageReference | None = None
    gap_layers: tuple[tuple[DielectricLayer, ...], ...] | None = None
    breakdown_field_v_per_m: float | None = None
    layer_breakdown_fields_v_per_m: tuple[tuple[float | None, ...], ...] | None = None
    axial_line_charge_c_per_m: float = 0.0

    def __post_init__(self) -> None:
        _finite_si(self.length_m, "axial length", positive=True)
        object.__setattr__(self, "length_m", float(self.length_m))
        _finite_si(self.permittivity_f_per_m, "permittivity", positive=True)
        object.__setattr__(self, "permittivity_f_per_m", float(self.permittivity_f_per_m))
        _finite_si(self.d_outer_c_per_m2, "exterior displacement")
        if self.d_outer_c_per_m2 != 0.0:
            raise UnsupportedProblem(
                "coaxial cylindrical stack requires zero exterior displacement; "
                "nonzero exterior line charge diverges logarithmically at infinity"
            )
        object.__setattr__(self, "d_outer_c_per_m2", 0.0)
        _finite_si(self.axial_line_charge_c_per_m, "axial line charge density")
        object.__setattr__(self, "axial_line_charge_c_per_m", float(self.axial_line_charge_c_per_m))

        if isinstance(self.conductors, (str, bytes)):
            raise UnsupportedProblem("conductors must be a sequence of ConcentricConductor objects")
        conductors = tuple(self.conductors)
        if len(conductors) < 2 or any(type(c) is not ConcentricConductor for c in conductors):
            raise UnsupportedProblem(
                "a coaxial cylindrical stack requires at least two ConcentricConductor objects"
            )
        ids = tuple(c.conductor_id for c in conductors)
        if len(set(ids)) != len(ids):
            raise ValueError("conductor IDs must be unique")
        for left, right in zip(conductors, conductors[1:]):
            if left.outer_radius_m >= right.inner_radius_m:
                raise UnsupportedProblem("coaxial conductors must be ordered and strictly separated")
        if self.axial_line_charge_c_per_m != 0.0 and conductors[0].inner_radius_m == 0.0:
            raise UnsupportedProblem(
                "axial_line_charge_c_per_m requires a hollow innermost cylindrical shell (inner_radius_m > 0)"
            )
        if self.voltage_reference is not None and type(self.voltage_reference) is not CylindricalVoltageReference:
            raise UnsupportedProblem("expected a CylindricalVoltageReference")

        spans = tuple(
            (Fraction(left.outer_radius_m), Fraction(right.inner_radius_m))
            for left, right in zip(conductors, conductors[1:])
        )
        normalized_layers = None
        if self.gap_layers is not None:
            if self.permittivity_f_per_m != EPSILON_0:
                raise UnsupportedProblem(
                    "cylindrical gap_layers are defined relative to vacuum EPSILON_0; "
                    "omit non-vacuum permittivity_f_per_m when specifying gap_layers"
                )
            if not isinstance(self.gap_layers, (tuple, list)):
                raise UnsupportedProblem("gap_layers must be a sequence of per-gap DielectricLayer tuples")
            normalized_layers = tuple(
                tuple(row) if isinstance(row, (tuple, list)) else row for row in self.gap_layers
            )
            validated_layers = _validated_gap_layers(normalized_layers, spans, "cylindrical stack")
            for g, sublayers in enumerate(validated_layers):
                for lo, hi, _kappa in sublayers:
                    if float(lo) >= float(hi):
                        raise UnsupportedProblem(
                            f"cylindrical stack gap {g} has dielectric layer boundaries indistinguishable in binary64"
                        )

        if self.breakdown_field_v_per_m is not None and self.layer_breakdown_fields_v_per_m is not None:
            raise UnsupportedProblem(
                "specify either breakdown_field_v_per_m or layer_breakdown_fields_v_per_m, not both"
            )
        if self.breakdown_field_v_per_m is not None:
            object.__setattr__(
                self,
                "breakdown_field_v_per_m",
                _validate_breakdown_field(self.breakdown_field_v_per_m, "breakdown field"),
            )
        if self.layer_breakdown_fields_v_per_m is not None:
            if not isinstance(self.layer_breakdown_fields_v_per_m, (tuple, list)):
                raise UnsupportedProblem(
                    "layer_breakdown_fields_v_per_m must be a sequence of per-gap sequences"
                )
            expected_counts = (
                tuple(len(row) for row in normalized_layers)
                if normalized_layers is not None
                else (1,) * len(spans)
            )
            if len(self.layer_breakdown_fields_v_per_m) != len(expected_counts):
                raise UnsupportedProblem(
                    f"layer_breakdown_fields_v_per_m expects {len(expected_counts)} gap entries"
                )
            norm_bd: list[tuple[float | None, ...]] = []
            for g, (raw_row, n_layers) in enumerate(zip(self.layer_breakdown_fields_v_per_m, expected_counts)):
                if not isinstance(raw_row, (tuple, list)) or len(raw_row) != n_layers:
                    raise UnsupportedProblem(
                        f"layer_breakdown_fields_v_per_m gap {g} expects {n_layers} layer entries"
                    )
                norm_bd.append(
                    tuple(
                        None if val is None else _validate_breakdown_field(val, f"gap {g} layer breakdown field")
                        for val in raw_row
                    )
                )
            object.__setattr__(self, "layer_breakdown_fields_v_per_m", tuple(norm_bd))

        object.__setattr__(self, "conductors", conductors)
        object.__setattr__(self, "groups", tuple(self.groups))
        if normalized_layers is not None:
            object.__setattr__(self, "gap_layers", normalized_layers)

    @property
    def conductor_ids(self) -> tuple[str, ...]:
        return tuple(c.conductor_id for c in self.conductors)


def _sample_cylindrical_region(problem: CylindricalStackProblem, r_m: float) -> tuple[CylindricalStackRegion, int]:
    _finite_si(r_m, "sample radius")
    if r_m < 0.0:
        raise ValueError("sample radius must be >= 0")
    for i, c in enumerate(problem.conductors):
        inner, outer = c.inner_radius_m, c.outer_radius_m
        if inner > 0.0:
            if r_m == inner:
                kind = "thin_wall" if inner == outer else "inner_wall"
                return CylindricalStackRegion(kind, c.conductor_id), i
            if r_m < inner:
                if i == 0:
                    return CylindricalStackRegion("cavity", c.conductor_id), -1
                return CylindricalStackRegion("annulus", gap_index=i - 1), i - 1
        if r_m == outer:
            return CylindricalStackRegion("outer_wall", c.conductor_id), i
        if r_m < outer:
            return CylindricalStackRegion("metal", c.conductor_id), i
    return CylindricalStackRegion("exterior"), len(problem.conductors) - 1


@dataclass(frozen=True, slots=True)
class CylindricalStackSolution:
    """Solved coaxial cylindrical stack state with exact rational/high-precision backing."""

    problem: CylindricalStackProblem
    conductor_results: tuple[CylindricalConductorResult, ...]
    gap_enclosed_charges_c: tuple[float, ...]
    gap_linear_charge_densities_c_per_m: tuple[float, ...]
    gap_layer_fields: tuple[CylindricalLayerField, ...]
    dielectric_interfaces: tuple[DielectricInterfaceCharge, ...]
    breakdown_violations: tuple[str, ...]
    _state: _State = field(repr=False)
    _length_exact: Fraction = field(repr=False)
    _two_pi_eps0_l: Fraction = field(repr=False)
    _two_pi_eps_bg: Fraction = field(repr=False)
    _lambda_axis_exact: Fraction = field(repr=False)
    # Per gap: tuple of (lo, hi, kappa, ln_hi_over_lo, layer_elastance, e_bd_or_none)
    _gap_sublayers: tuple[tuple[tuple[Fraction, Fraction, Fraction, Fraction, Fraction, Fraction | None], ...], ...] = field(repr=False)

    @property
    def has_axial_line_charge(self) -> bool:
        return self._lambda_axis_exact != _ZERO

    @property
    def capacitance_matrix_f(self) -> tuple[tuple[float, ...], ...]:
        """Maxwell capacitance matrix in conductor order for the authored length ``length_m``."""
        return self._state.coupling.capacitance_matrix_f

    @property
    def capacitance_per_length_matrix_f_per_m(self) -> tuple[tuple[float, ...], ...]:
        """Per-unit-length Maxwell capacitance matrix in F/m."""
        n = len(self.problem.conductors)
        mat = [[_ZERO] * n for _ in range(n)]
        for i, j, cap in self._state.coupling.edges():
            c_per_l = cap / self._length_exact
            mat[i][i] += c_per_l
            if j is not None:
                mat[j][j] += c_per_l
                mat[i][j] -= c_per_l
                mat[j][i] -= c_per_l
        return tuple(tuple(_representable(c, "capacitance per length") for c in row) for row in mat)

    @property
    def field_energy_j(self) -> float | None:
        """Total electrostatic field energy in J; None when an active axial line charge is present."""
        if self.has_axial_line_charge:
            return None
        return _representable(self._state.energy, "field energy")

    @property
    def field_energy_per_length_j_per_m(self) -> float | None:
        """Electrostatic field energy per unit axial length in J/m; None with active axial line charge."""
        if self.has_axial_line_charge:
            return None
        return _representable(self._state.energy / self._length_exact, "field energy per length")

    def conductor_result(self, conductor_id: str) -> CylindricalConductorResult:
        for res in self.conductor_results:
            if res.conductor_id == conductor_id:
                return res
        raise KeyError(f"unknown conductor {conductor_id!r}")

    def region_at(self, r_m: float) -> CylindricalStackRegion:
        return _sample_cylindrical_region(self.problem, r_m)[0]

    def potential_at(self, r_m: float) -> float:
        """Electrostatic potential V(r) in V, continuous across all walls and dielectric interfaces."""
        region, i = _sample_cylindrical_region(self.problem, r_m)
        if region.kind == "exterior":
            return self.conductor_results[-1].potential_v
        if region.kind in ("metal", "inner_wall", "outer_wall", "thin_wall"):
            return self.conductor_results[i].potential_v
        if region.kind == "cavity":
            if self._lambda_axis_exact == _ZERO:
                return self.conductor_results[0].potential_v
            if r_m == 0.0:
                raise SingularField("potential diverges logarithmically on an active axial line charge at r = 0")
            r_in = Fraction(self.problem.conductors[0].inner_radius_m)
            r_f = Fraction(r_m)
            # V(r) = V_0 + (lambda_0 / (2*pi*eps)) * ln(r_in / r)
            dv = (self._lambda_axis_exact * _ln_ratio_fraction(r_f, r_in)) / self._two_pi_eps_bg
            return _representable(self._state.voltages[0] + dv, "cylindrical cavity potential")

        # Annulus gap i
        r_f = Fraction(r_m)
        q_enc = self._state.right_faces[i]
        v_outer = self._state.voltages[i + 1]
        layers = self._gap_sublayers[i]
        for idx, (lo, hi, kappa, _ln_full, _s_full, _ebd) in enumerate(layers):
            if r_f <= hi:
                elastance_out = sum((row[4] for row in layers[idx + 1:]), _ZERO)
                if r_f < hi:
                    elastance_out += _ln_ratio_fraction(r_f, hi) / (self._two_pi_eps0_l * kappa)
                return _representable(v_outer + q_enc * elastance_out, "cylindrical gap potential")
        return _representable(v_outer, "cylindrical gap potential")

    def displacement_at(self, r_m: float) -> float:
        """Signed radial electric displacement D_r(r) in C/m^2; continuous across dielectric interfaces."""
        region, i = _sample_cylindrical_region(self.problem, r_m)
        if region.kind.endswith("wall"):
            raise SingularField("displacement requires a side at a conductor wall")
        if region.kind in ("metal", "exterior"):
            return 0.0
        if region.kind == "cavity":
            if self._lambda_axis_exact == _ZERO:
                return 0.0
            if r_m == 0.0:
                raise SingularField("displacement diverges on an active axial line charge at r = 0")
            return _representable(
                self._lambda_axis_exact / (_TWO_PI_FRAC * Fraction(r_m)),
                "cylindrical cavity displacement",
            )
        q_enc = self._state.right_faces[i]
        return _representable(
            q_enc / (_TWO_PI_FRAC * self._length_exact * Fraction(r_m)),
            "cylindrical gap displacement",
        )

    def electric_field_at(self, r_m: float) -> float:
        """Signed radial electric field E_r(r) in V/m; conductor walls and kappa jumps raise SingularField."""
        region, i = _sample_cylindrical_region(self.problem, r_m)
        if region.kind.endswith("wall"):
            raise SingularField("electric field requires a side at a conductor wall")
        if region.kind in ("metal", "exterior"):
            return 0.0
        if region.kind == "cavity":
            if self._lambda_axis_exact == _ZERO:
                return 0.0
            if r_m == 0.0:
                raise SingularField("electric field diverges on an active axial line charge at r = 0")
            return _representable(
                self._lambda_axis_exact / (self._two_pi_eps_bg * Fraction(r_m)),
                "cylindrical cavity electric field",
            )

        r_f = Fraction(r_m)
        q_enc = self._state.right_faces[i]
        layers = self._gap_sublayers[i]
        for idx, (_lo, hi, kappa, _ln_full, _s_full, _ebd) in enumerate(layers):
            if r_f < hi:
                return _representable(
                    q_enc / (self._two_pi_eps0_l * kappa * r_f),
                    "cylindrical gap electric field",
                )
            if r_f == hi and idx + 1 < len(layers):
                next_kappa = layers[idx + 1][2]
                if kappa != next_kappa:
                    raise SingularField("electric field has a jump discontinuity at a dielectric interface")
                return _representable(
                    q_enc / (self._two_pi_eps0_l * kappa * r_f),
                    "cylindrical gap electric field",
                )
        kappa = layers[-1][2]
        return _representable(
            q_enc / (self._two_pi_eps0_l * kappa * r_f),
            "cylindrical gap electric field",
        )


def _build_cylindrical_coupling(
    problem: CylindricalStackProblem,
) -> tuple[
    _Coupling,
    tuple[tuple[tuple[Fraction, Fraction, Fraction, Fraction, Fraction, Fraction | None], ...], ...],
    Fraction,
    Fraction,
    Fraction,
    Fraction,
    Fraction,
]:
    """Assemble exact rational _Coupling and per-gap dielectric sublayers without binary64 rounding."""
    conductors = problem.conductors
    length_f = Fraction(problem.length_m)
    eps0 = Fraction(EPSILON_0)
    eps_bg = Fraction(problem.permittivity_f_per_m)
    two_pi_eps0_l = _TWO_PI_FRAC * eps0 * length_f
    two_pi_eps_bg = _TWO_PI_FRAC * eps_bg
    two_pi_l = _TWO_PI_FRAC * length_f

    spans = tuple(
        (Fraction(left.outer_radius_m), Fraction(right.inner_radius_m))
        for left, right in zip(conductors, conductors[1:])
    )
    if problem.gap_layers is None:
        kappa_uniform = eps_bg / eps0
        validated_gaps = tuple(((lo, hi, kappa_uniform),) for lo, hi in spans)
    else:
        validated_gaps = _validated_gap_layers(problem.gap_layers, spans, "cylindrical stack")

    gap_sublayers_list: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction, Fraction, Fraction | None], ...]] = []
    gap_elastances: list[Fraction] = []
    for g, layers in enumerate(validated_gaps):
        sub = []
        s_gap = _ZERO
        for idx, (lo, hi, kappa) in enumerate(layers):
            if float(lo) >= float(hi):
                raise UnsupportedProblem(
                    f"cylindrical stack gap {g} has dielectric layer boundaries indistinguishable in binary64"
                )
            ln_r = _ln_ratio_fraction(lo, hi)
            s_layer = ln_r / (two_pi_eps0_l * kappa)
            s_gap += s_layer
            if problem.layer_breakdown_fields_v_per_m is not None:
                bd_val = problem.layer_breakdown_fields_v_per_m[g][idx]
            else:
                bd_val = problem.breakdown_field_v_per_m
            bd_exact = None if bd_val is None else Fraction(bd_val)
            sub.append((lo, hi, kappa, ln_r, s_layer, bd_exact))
        gap_sublayers_list.append(tuple(sub))
        gap_elastances.append(s_gap)

    lambda_axis = Fraction(problem.axial_line_charge_c_per_m)
    q_axis = lambda_axis * length_f
    coupling = _Coupling(
        tuple(_Gap(elastance) for elastance in gap_elastances),
        exterior=None,
        first_left_induced_c=-q_axis,
    )
    return (
        coupling,
        tuple(gap_sublayers_list),
        length_f,
        two_pi_eps0_l,
        two_pi_eps_bg,
        two_pi_l,
        lambda_axis,
    )


def _solve_cylindrical_stack(
    problem: CylindricalStackProblem,
    initial_charges: tuple[Fraction, ...] | None = None,
    *,
    fixed_voltages: tuple[Fraction, ...] | None = None,
    conserved_fixed_groups: frozenset[int] = frozenset(),
) -> CylindricalStackSolution:
    conductors = problem.conductors
    eps0 = Fraction(EPSILON_0)
    (
        coupling,
        gap_sublayers,
        length_f,
        two_pi_eps0_l,
        two_pi_eps_bg,
        two_pi_l,
        lambda_axis,
    ) = _build_cylindrical_coupling(problem)

    q_axis_dec = Fraction(str(problem.axial_line_charge_c_per_m)) * Fraction(str(problem.length_m))

    def _assemble_solution(state: _State) -> CylindricalStackSolution:
        results = []
        for cond, v, q, q_in, q_out in zip(
            conductors, state.voltages, state.charges, state.left_faces, state.right_faces
        ):
            r_in_f = Fraction(cond.inner_radius_m)
            r_out_f = Fraction(cond.outer_radius_m)
            sigma_in = (
                None
                if r_in_f == _ZERO
                else _representable(q_in / (two_pi_l * r_in_f), "inner surface density")
            )
            sigma_out = _representable(q_out / (two_pi_l * r_out_f), "outer surface density")
            results.append(
                CylindricalConductorResult(
                    conductor_id=cond.conductor_id,
                    potential_v=_representable(v, "conductor potential"),
                    net_charge_c=_representable(q, "conductor charge"),
                    linear_charge_density_c_per_m=_representable(q / length_f, "linear charge density"),
                    inner_face_charge_c=_representable(q_in, "inner-face charge"),
                    outer_face_charge_c=_representable(q_out, "outer-face charge"),
                    inner_sigma_c_per_m2=sigma_in,
                    outer_sigma_c_per_m2=sigma_out,
                )
            )

        gap_q_exact = state.right_faces[:-1]
        gap_enclosed = tuple(_representable(q, "gap enclosed charge") for q in gap_q_exact)
        gap_lambdas = tuple(_representable(q / length_f, "gap linear charge density") for q in gap_q_exact)

        layer_fields: list[CylindricalLayerField] = []
        interfaces: list[DielectricInterfaceCharge] = []
        violations: list[str] = []

        for g, (q_enc, sublayers) in enumerate(zip(gap_q_exact, gap_sublayers)):
            for idx, (lo, hi, kappa, _ln_r, _s_layer, bd_exact) in enumerate(sublayers):
                d_in = q_enc / (two_pi_l * lo)
                d_out = q_enc / (two_pi_l * hi)
                eps_layer = eps0 * kappa
                e_in = q_enc / (two_pi_eps0_l * kappa * lo)
                e_out = q_enc / (two_pi_eps0_l * kappa * hi)
                e_max = abs(e_in)
                pol_factor = 1 - eps0 / eps_layer
                p_in = pol_factor * d_in
                p_out = pol_factor * d_out

                if bd_exact is not None:
                    margin_f, exceeds = _safe_breakdown_margin(bd_exact, e_max, "breakdown field margin")
                    if exceeds:
                        violations.append(f"gap{g}:layer{idx}")
                    bd_f: float | None = float(bd_exact)
                else:
                    bd_f = None
                    margin_f = None
                    exceeds = False

                layer_fields.append(
                    CylindricalLayerField(
                        gap_index=g,
                        layer_index=idx,
                        r_inner_m=_representable(lo, "layer inner radius"),
                        r_outer_m=_representable(hi, "layer outer radius"),
                        relative_permittivity=_representable(kappa, "relative permittivity"),
                        inner_displacement_c_per_m2=_representable(d_in, "inner displacement"),
                        outer_displacement_c_per_m2=_representable(d_out, "outer displacement"),
                        inner_electric_field_v_per_m=_representable(e_in, "inner electric field"),
                        outer_electric_field_v_per_m=_representable(e_out, "outer electric field"),
                        max_field_magnitude_v_per_m=_representable(e_max, "peak layer electric field"),
                        inner_polarization_c_per_m2=_representable(p_in, "inner polarization"),
                        outer_polarization_c_per_m2=_representable(p_out, "outer polarization"),
                        breakdown_field_v_per_m=bd_f,
                        breakdown_margin_v_per_m=margin_f,
                        exceeds_breakdown=exceeds,
                    )
                )

            if problem.gap_layers is not None:
                r0, _, k0, *_ = sublayers[0]
                q_b0 = -(1 - 1 / k0) * q_enc
                interfaces.append(
                    DielectricInterfaceCharge(
                        "gap",
                        g,
                        _representable(r0, "interface radius"),
                        "conductor_outer",
                        None,
                        float(k0),
                        _representable(q_b0 / (two_pi_l * r0), "bound surface density"),
                        _representable(q_b0, "bound face charge"),
                    )
                )
                for idx in range(len(sublayers) - 1):
                    _, r_if, k1, *_ = sublayers[idx]
                    k2 = sublayers[idx + 1][2]
                    q_bif = (1 / k2 - 1 / k1) * q_enc
                    interfaces.append(
                        DielectricInterfaceCharge(
                            "gap",
                            g,
                            _representable(r_if, "interface radius"),
                            "dielectric_interface",
                            float(k1),
                            float(k2),
                            _representable(q_bif / (two_pi_l * r_if), "bound surface density"),
                            _representable(q_bif, "bound interface charge"),
                        )
                    )
                _, r_end, kl, *_ = sublayers[-1]
                q_bl = (1 - 1 / kl) * q_enc
                interfaces.append(
                    DielectricInterfaceCharge(
                        "gap",
                        g,
                        _representable(r_end, "interface radius"),
                        "conductor_inner",
                        float(kl),
                        None,
                        _representable(q_bl / (two_pi_l * r_end), "bound surface density"),
                        _representable(q_bl, "bound face charge"),
                    )
                )

        return CylindricalStackSolution(
            problem=problem,
            conductor_results=tuple(results),
            gap_enclosed_charges_c=gap_enclosed,
            gap_linear_charge_densities_c_per_m=gap_lambdas,
            gap_layer_fields=tuple(layer_fields),
            dielectric_interfaces=tuple(interfaces),
            breakdown_violations=tuple(violations),
            _state=state,
            _length_exact=length_f,
            _two_pi_eps0_l=two_pi_eps0_l,
            _two_pi_eps_bg=two_pi_eps_bg,
            _lambda_axis_exact=lambda_axis,
            _gap_sublayers=gap_sublayers,
        )

    if fixed_voltages is not None:
        left_f, right_f = coupling.face_charges(fixed_voltages)
        state = _State(
            coupling,
            fixed_voltages,
            left_f,
            right_f,
            tuple(a + b for a, b in zip(left_f, right_f)),
        )
        return _assemble_solution(state)

    group_abs_bounds: dict[int, tuple[Fraction, Fraction]] | None = None
    gap_abs_bounds: tuple[tuple[Fraction, Fraction], ...] | None = None
    if initial_charges is None and lambda_axis != _ZERO:
        half_u = Fraction(ulp(0.0)) / 2
        max_f64_edge = Fraction(sys.float_info.max) + Fraction(ulp(sys.float_info.max)) / 2
        zero_ref_idx: int | None = None
        if problem.voltage_reference is not None and problem.voltage_reference.potential_v == 0.0:
            zero_ref_idx = problem.conductor_ids.index(problem.voltage_reference.conductor_id)

        def _gap_charge_bounds(g: int) -> tuple[Fraction, Fraction]:
            min_g = half_u
            max_g = max_f64_edge

            def _add_coeff(c: Fraction) -> None:
                nonlocal min_g, max_g
                if c > _ZERO:
                    min_g = max(min_g, half_u / c)
                    max_g = min(max_g, max_f64_edge / c)

            _add_coeff(1 / length_f)
            r_left_out = Fraction(conductors[g].outer_radius_m)
            r_right_in = Fraction(conductors[g + 1].inner_radius_m)
            _add_coeff(1 / (two_pi_l * r_left_out))
            if r_right_in > _ZERO:
                _add_coeff(1 / (two_pi_l * r_right_in))
            sub = gap_sublayers[g]
            s_gap = _ZERO
            for lo, hi, kappa, _ln_r, s_layer, _bd in sub:
                s_gap += s_layer
                _add_coeff(1 / (two_pi_l * lo))
                _add_coeff(1 / (two_pi_l * hi))
                _add_coeff(1 / (two_pi_eps0_l * kappa * lo))
                _add_coeff(1 / (two_pi_eps0_l * kappa * hi))
                pol_factor = abs(1 - 1 / kappa)
                if pol_factor > _ZERO:
                    _add_coeff(pol_factor / (two_pi_l * lo))
                    _add_coeff(pol_factor / (two_pi_l * hi))
            if zero_ref_idx is not None and zero_ref_idx in (g, g + 1):
                _add_coeff(s_gap)
            if problem.gap_layers is not None:
                r0, _, k0, *_ = sub[0]
                f0 = abs(1 - 1 / k0)
                if f0 > _ZERO:
                    _add_coeff(f0)
                    _add_coeff(f0 / (two_pi_l * r0))
                _, r_end, kl, *_ = sub[-1]
                fl = abs(1 - 1 / kl)
                if fl > _ZERO:
                    _add_coeff(fl)
                    _add_coeff(fl / (two_pi_l * r_end))
                for idx_l in range(len(sub) - 1):
                    _, r_if, k1, *_ = sub[idx_l]
                    k2 = sub[idx_l + 1][2]
                    dk = abs(1 / k2 - 1 / k1)
                    if dk > _ZERO:
                        _add_coeff(dk)
                        _add_coeff(dk / (two_pi_l * r_if))
            return (min_g, max_g)

        gap_abs_bounds = tuple(_gap_charge_bounds(g) for g in range(len(conductors) - 1))
        outer_id = conductors[-1].conductor_id
        group_abs_bounds = {}
        for g_idx, grp in enumerate(problem.groups):
            if len(grp.members) == 1:
                min_q = max(half_u, half_u * length_f)
                max_q = min(max_f64_edge, max_f64_edge * length_f)
                if grp.members[0] == outer_id:
                    min_q = max(min_q, gap_abs_bounds[-1][0])
                    max_q = min(max_q, gap_abs_bounds[-1][1])
                group_abs_bounds[g_idx] = (min_q, max_q)

    state = _solve_coupling(
        coupling,
        problem.conductor_ids,
        problem.groups,
        reference=problem.voltage_reference,
        initial_charges=initial_charges,
        reference_type=CylindricalVoltageReference,
        stack_label="cylindrical",
        decimal_required_total=-q_axis_dec,
        conserved_fixed_groups=conserved_fixed_groups,
        group_abs_charge_bounds=group_abs_bounds,
        gap_abs_charge_bounds=gap_abs_bounds,
    )
    return _assemble_solution(state)


def solve_cylindrical_stack(problem: CylindricalStackProblem) -> CylindricalStackSolution:
    """Solve a fringe-free coaxial cylindrical conductor stack in SI units."""
    if type(problem) is not CylindricalStackProblem:
        raise UnsupportedProblem("expected a CylindricalStackProblem")
    return _solve_cylindrical_stack(problem)


def max_safe_coaxial_voltage_v(
    problem: CylindricalStackProblem,
    conductor_a: str,
    conductor_b: str,
) -> float:
    """Compute exact maximum safe DC voltage between ``conductor_a`` and ``conductor_b``.

    Evaluates a passive unit-1V excitation across ``(conductor_a, conductor_b)`` with all
    other conductors floating (zero net charge) and no axial line charge, then returns the
    largest binary64 float ``<=`` the exact dielectric breakdown voltage across all rated
    layers so solving at the returned voltage never triggers a breakdown violation.
    """
    if type(problem) is not CylindricalStackProblem:
        raise UnsupportedProblem("expected a CylindricalStackProblem")
    if problem.axial_line_charge_c_per_m != 0.0:
        raise UnsupportedProblem(
            "max_safe_coaxial_voltage_v requires a source-free coaxial stack without an axial line charge"
        )
    ids = problem.conductor_ids
    if conductor_a not in ids:
        raise ValueError(f"unknown conductor {conductor_a!r}")
    if conductor_b not in ids:
        raise ValueError(f"unknown conductor {conductor_b!r}")
    if conductor_a == conductor_b:
        raise ValueError("conductor_a and conductor_b must be distinct")

    from .model import FixedNetCharge, FixedPotential, Grounded

    # Solve the unit-1V passive excitation purely in exact Fraction arithmetic so extreme
    # geometries never overflow binary64 during the intermediate 1V probe.
    coupling, gap_sublayers, _len_f, two_pi_eps0_l, *_ = _build_cylindrical_coupling(problem)
    unit_groups = tuple(
        ConductorGroup(
            (cid,),
            FixedPotential(1.0) if cid == conductor_a else (Grounded() if cid == conductor_b else FixedNetCharge(0.0)),
        )
        for cid in ids
    )
    unit_state = _solve_coupling(
        coupling,
        ids,
        unit_groups,
        reference_type=CylindricalVoltageReference,
        stack_label="cylindrical",
    )

    limits: list[Fraction] = []
    for g, sublayers in enumerate(gap_sublayers):
        q_enc = abs(unit_state.right_faces[g])
        if q_enc == _ZERO:
            continue
        for lo, _hi, kappa, _ln_r, _s_layer, bd_exact in sublayers:
            if bd_exact is None:
                continue
            e_unit = q_enc / (two_pi_eps0_l * kappa * lo)
            if e_unit > _ZERO:
                limits.append(bd_exact / e_unit)

    if not limits:
        raise UnsupportedProblem(
            "no voltage-stressed coaxial dielectric layer specifies a breakdown field"
        )
    v_exact = min(limits)
    if v_exact > Fraction(sys.float_info.max):
        v_float = sys.float_info.max
    else:
        v_float = float(v_exact)
        if Fraction(v_float) > v_exact:
            v_float = nextafter(v_float, 0.0)
        if v_float == 0.0 and v_exact > _ZERO:
            raise UnsupportedProblem("maximum safe coaxial voltage outside the binary64 range")

    # Verify the returned safe voltage actually solves cleanly within binary64 without violation.
    verify_groups = tuple(
        ConductorGroup(
            (cid,),
            FixedPotential(v_float) if cid == conductor_a else (Grounded() if cid == conductor_b else FixedNetCharge(0.0)),
        )
        for cid in ids
    )
    verify_prob = CylindricalStackProblem(
        conductors=problem.conductors,
        length_m=problem.length_m,
        groups=verify_groups,
        d_outer_c_per_m2=0.0,
        permittivity_f_per_m=problem.permittivity_f_per_m,
        gap_layers=problem.gap_layers,
        breakdown_field_v_per_m=problem.breakdown_field_v_per_m,
        layer_breakdown_fields_v_per_m=problem.layer_breakdown_fields_v_per_m,
    )
    verify_sol = _solve_cylindrical_stack(verify_prob)
    _ = verify_sol.field_energy_j
    _ = verify_sol.field_energy_per_length_j_per_m
    if verify_sol.breakdown_violations:
        raise UnsupportedProblem("maximum safe coaxial voltage could not be certified without breakdown")
    return v_float
