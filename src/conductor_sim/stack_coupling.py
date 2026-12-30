"""Electrostatic coupling for a chain of conductors and an optional exterior."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, nextafter, ulp
import sys

from .model import FixedNetCharge, FixedPotential, Grounded
from .nested_shells import _solve_linear
from .solver import UnsupportedProblem
from .spherical_conductor import _finite_si, _identity, _representable

__all__ = ["ConductorGroup", "Floating", "PlanarVoltageReference", "CylindricalVoltageReference"]

_ZERO = Fraction()


@dataclass(frozen=True, slots=True)
class Floating:
    """In a switch, conserve the total initial charge of this group's members."""


@dataclass(frozen=True, slots=True)
class ConductorGroup:
    """An equipotential singleton or wire group with one electrical constraint.

    FixedNetCharge sets the whole group's charge in a static solve. Use
    Floating in a switch to obtain that total from the initial equilibrium.
    """

    members: tuple[str, ...]
    constraint: Grounded | FixedPotential | FixedNetCharge | Floating

    def __post_init__(self) -> None:
        if not isinstance(self.members, (tuple, list)) or not self.members:
            raise ValueError("a conductor group needs a sequence of member IDs")
        members = tuple(self.members)
        for member in members:
            _identity(member, "conductor ID")
        if len(set(members)) != len(members):
            raise ValueError("conductor group member IDs must be distinct")
        object.__setattr__(self, "members", members)
        constraint = self.constraint
        if type(constraint) is FixedNetCharge:
            _finite_si(constraint.charge_c, "group net charge")
        elif type(constraint) is FixedPotential:
            _finite_si(constraint.potential_v, "group potential")
        elif type(constraint) not in (Grounded, Floating):
            raise UnsupportedProblem("unsupported conductor group constraint")


@dataclass(frozen=True, slots=True)
class PlanarVoltageReference:
    """Gauge for a charge-constrained neutral planar stack, without a supply."""

    plate_id: str
    potential_v: float = 0.0

    def __post_init__(self) -> None:
        _identity(self.plate_id, "reference plate ID")
        _finite_si(self.potential_v, "reference potential")


@dataclass(frozen=True, slots=True)
class CylindricalVoltageReference:
    """Gauge for a charge-constrained coaxial cylindrical stack, without a supply."""

    conductor_id: str
    potential_v: float = 0.0

    def __post_init__(self) -> None:
        _identity(self.conductor_id, "reference conductor ID")
        _finite_si(self.potential_v, "reference potential")


@dataclass(frozen=True, slots=True)
class _Gap:
    """Source-free elastance and the two zero-potential face-charge offsets."""

    elastance: Fraction
    left_induced_c: Fraction = _ZERO
    right_induced_c: Fraction = _ZERO


@dataclass(frozen=True, slots=True)
class _Coupling:
    gaps: tuple[_Gap, ...]
    exterior: _Gap | None = None
    first_left_induced_c: Fraction = _ZERO

    def edges(self):
        """Yield (left, right, capacitance), using None for infinity."""
        for i, gap in enumerate(self.gaps):
            yield i, i + 1, 1 / gap.elastance
        if self.exterior is not None:
            yield len(self.gaps), None, 1 / self.exterior.elastance

    def face_charges(self, voltages: tuple[Fraction, ...]):
        left = [self.first_left_induced_c]
        right = []
        for i, gap in enumerate(self.gaps):
            charge = (voltages[i] - voltages[i + 1]) / gap.elastance
            right.append(charge + gap.left_induced_c)
            left.append(-charge + gap.right_induced_c)
        exterior = self.exterior
        last = (_ZERO if exterior is None else
                voltages[-1] / exterior.elastance + exterior.left_induced_c)
        return tuple(left), (*right, last)

    @property
    def capacitance_matrix_f(self) -> tuple[tuple[float, ...], ...]:
        n = len(self.gaps) + 1
        matrix = [[_ZERO] * n for _ in range(n)]
        for i, j, capacitance in self.edges():
            _add_capacitance(matrix, i, j, capacitance)
        return tuple(tuple(_representable(c, "capacitance") for c in row) for row in matrix)


def _add_capacitance(matrix, i, j, capacitance):
    matrix[i][i] += capacitance
    if j is not None:
        matrix[j][j] += capacitance
        matrix[i][j] -= capacitance
        matrix[j][i] -= capacitance


@dataclass(frozen=True, slots=True)
class _State:
    coupling: _Coupling
    voltages: tuple[Fraction, ...]
    left_faces: tuple[Fraction, ...]
    right_faces: tuple[Fraction, ...]
    charges: tuple[Fraction, ...]

    @property
    def energy(self) -> Fraction:
        """Source-free field energy from the gap and exterior voltage drops."""
        return sum(((self.voltages[i] - (self.voltages[j] if j is not None else 0)) ** 2 * c
                    for i, j, c in self.coupling.edges()), _ZERO) / 2


def _group_layout(ids, groups):
    indices = {name: i for i, name in enumerate(ids)}
    assigned = {}
    members = []
    for group_index, group in enumerate(groups):
        if type(group) is not ConductorGroup:
            raise UnsupportedProblem("expected ConductorGroup entries for electrical constraints")
        for name in group.members:
            if name not in indices:
                raise UnsupportedProblem(f"unknown conductor ID {name!r} in group")
            if name in assigned:
                raise UnsupportedProblem(f"overlapping groups at conductor {name!r}")
            assigned[name] = group_index
        members.append(tuple(indices[name] for name in group.members))
    if len(assigned) != len(ids):
        raise UnsupportedProblem("every conductor must belong to one electrical group")
    return tuple(assigned[name] for name in ids), tuple(members)


def _solve_coupling(
    coupling: _Coupling, ids: tuple[str, ...], groups: tuple[ConductorGroup, ...], *,
    reference: PlanarVoltageReference | CylindricalVoltageReference | None = None,
    initial_charges: tuple[Fraction, ...] | None = None,
    reference_type: type[PlanarVoltageReference] | type[CylindricalVoltageReference] = PlanarVoltageReference,
    stack_label: str = "planar",
    decimal_required_total: Fraction | None = None,
    conserved_fixed_groups: frozenset[int] = frozenset(),
    group_abs_charge_bounds: dict[int, tuple[Fraction, Fraction]] | None = None,
    gap_abs_charge_bounds: tuple[tuple[Fraction, Fraction], ...] | None = None,
) -> _State:
    """Collapse wired vertices and solve the charge equations on free groups."""
    group_at, members = _group_layout(ids, groups)
    prescribed = {}
    targets = {}
    for i, (group, indices) in enumerate(zip(groups, members)):
        constraint = group.constraint
        if type(constraint) is Grounded:
            prescribed[i] = _ZERO
        elif type(constraint) is FixedPotential:
            prescribed[i] = Fraction(constraint.potential_v)
        elif initial_charges is None:
            if type(constraint) is Floating:
                raise UnsupportedProblem("static floating groups require FixedNetCharge")
            targets[i] = Fraction(constraint.charge_c)
        else:
            targets[i] = sum((initial_charges[j] for j in indices), _ZERO)
            if (type(constraint) is FixedNetCharge
                    and i not in conserved_fixed_groups
                    and constraint.charge_c != float(targets[i])):
                raise UnsupportedProblem("a switch must conserve each final floating group's charge")

    if coupling.exterior is None:
        if prescribed:
            if reference is not None:
                raise UnsupportedProblem(f"a prescribed terminal already sets the {stack_label} voltage reference")
        else:
            required_total = coupling.first_left_induced_c + sum(
                (gap.left_induced_c + gap.right_induced_c for gap in coupling.gaps),
                _ZERO,
            )
            total = sum(targets.values(), _ZERO)
            if total != required_total:
                # Also accept neutral charge sets whose authored decimal spelling
                # sums to the required total (for example 1e-9, 2e-9, -3e-9) or whose
                # binary64 SI products sum to the required total within input rounding.
                decimal_targets = (
                    {i: Fraction(str(groups[i].constraint.charge_c)) for i in targets}
                    if initial_charges is None else None
                )
                req_dec = required_total if decimal_required_total is None else decimal_required_total
                if decimal_targets is not None and sum(decimal_targets.values(), _ZERO) == req_dec:
                    targets = decimal_targets
                else:
                    try:
                        max_abs = max(
                            (abs(float(q)) for q in (*targets.values(), required_total)),
                            default=0.0,
                        )
                    except OverflowError:
                        max_abs = float("inf")
                    residual = total - required_total
                    abs_res = abs(residual)
                    within_ulp_tol = (
                        initial_charges is None
                        and max_abs > 0.0
                        and isfinite(max_abs)
                        and abs_res <= Fraction((len(targets) + 1) * ulp(max_abs))
                        and abs_res <= Fraction(max_abs) * Fraction(len(targets) + 1, 1 << 51)
                    )
                    # Also accept when authored conductor charges sum identically to the nearest
                    # representable binary64 float of a non-zero exact cavity balance (including
                    # subnormal axial-charge products such as 7*ulp(0) * 1.125 -> 8*ulp(0)).
                    try:
                        req_f = float(required_total)
                        exact_rounded_cavity_balance = (
                            initial_charges is None
                            and required_total != _ZERO
                            and isfinite(req_f)
                            and req_f != 0.0
                            and total == Fraction(req_f)
                        )
                    except OverflowError:
                        exact_rounded_cavity_balance = False

                    def _is_finite_f64(val: Fraction) -> bool:
                        try:
                            f = float(val)
                            return isfinite(f) and (f != 0.0 or val == _ZERO)
                        except OverflowError:
                            return False

                    def _is_exact_f64(val: Fraction) -> bool:
                        try:
                            return Fraction(float(val)) == val
                        except OverflowError:
                            return False

                    if within_ulp_tol:
                        large_groups = sorted(
                            (idx for idx, q in targets.items() if abs(q) > abs_res * (1 << 40)),
                            key=lambda idx: abs(targets[idx]),
                            reverse=True,
                        )
                        if not large_groups:
                            if required_total == _ZERO:
                                raise UnsupportedProblem(
                                    f"zero {stack_label} exterior displacement requires neutral total charge"
                                )
                            raise UnsupportedProblem(
                                f"zero {stack_label} exterior displacement requires conductor charges "
                                "to balance enclosed cavity charge"
                            )
                        # Absorb the tiny rounding residual only into a group whose magnitude is
                        # overwhelmingly larger than the residual (never polluting zero-charge or
                        # tiny-charge conductors), preferring the largest finite exact-binary64 candidate
                        # so binary64 face-charge sums also balance to 0.0.
                        finite_picks = [idx for idx in large_groups if _is_finite_f64(targets[idx] - residual)]
                        pool = finite_picks if finite_picks else large_groups
                        pick = next(
                            (idx for idx in pool if _is_exact_f64(targets[idx] - residual)),
                            pool[0],
                        )
                        targets[pick] -= residual
                    elif exact_rounded_cavity_balance:
                        # Exact, padding-free, order-invariant feasibility projection over each
                        # group's binary64 rounding cell [L_i, U_i] with open/closed endpoint flags,
                        # tightened by conductor representability lower bounds (and, for singleton
                        # concentric chains, exact forward-backward interval DP across all gaps).
                        max_f64 = Fraction(sys.float_info.max)
                        max_f64_edge = max_f64 + Fraction(ulp(sys.float_info.max)) / 2
                        # Interval representation: (lo, hi, lo_open, hi_open)
                        _Iv = tuple[Fraction, Fraction, bool, bool]

                        def _iv_valid(iv: _Iv) -> bool:
                            lo, hi, lo_o, hi_o = iv
                            return lo < hi or (lo == hi and not lo_o and not hi_o)

                        def _iv_add(a: _Iv, b: _Iv) -> _Iv:
                            return (a[0] + b[0], a[1] + b[1], a[2] or b[2], a[3] or b[3])

                        def _iv_neg(a: _Iv) -> _Iv:
                            return (-a[1], -a[0], a[3], a[2])

                        def _iv_shift(c: Fraction, a: _Iv) -> _Iv:
                            return (c + a[0], c + a[1], a[2], a[3])

                        def _iv_scale(c: Fraction, a: _Iv) -> _Iv:
                            return (c * a[0], c * a[1], a[2], a[3])

                        def _iv_inter(a: _Iv, b: _Iv) -> _Iv | None:
                            if a[0] > b[0]:
                                lo, lo_o = a[0], a[2]
                            elif b[0] > a[0]:
                                lo, lo_o = b[0], b[2]
                            else:
                                lo, lo_o = a[0], a[2] or b[2]
                            if a[1] < b[1]:
                                hi, hi_o = a[1], a[3]
                            elif b[1] < a[1]:
                                hi, hi_o = b[1], b[3]
                            else:
                                hi, hi_o = a[1], a[3] or b[3]
                            out = (lo, hi, lo_o, hi_o)
                            return out if _iv_valid(out) else None

                        def _iv_merge(ivs: list[_Iv]) -> list[_Iv]:
                            valid = [iv for iv in ivs if _iv_valid(iv)]
                            if len(valid) <= 1:
                                return valid
                            valid.sort(key=lambda iv: (iv[0], iv[2]))
                            merged = [valid[0]]
                            for cur in valid[1:]:
                                prev = merged[-1]
                                if cur[0] < prev[1] or (cur[0] == prev[1] and not (cur[2] and prev[3])):
                                    if cur[1] > prev[1]:
                                        hi, hi_o = cur[1], cur[3]
                                    elif prev[1] > cur[1]:
                                        hi, hi_o = prev[1], prev[3]
                                    else:
                                        hi, hi_o = prev[1], prev[3] and cur[3]
                                    merged[-1] = (prev[0], hi, prev[2], hi_o)
                                else:
                                    merged.append(cur)
                            return merged

                        cell_ivs: dict[int, _Iv] = {}
                        for idx, q in targets.items():
                            if q == _ZERO:
                                cell_ivs[idx] = (_ZERO, _ZERO, False, False)
                                continue
                            qf = float(q)
                            prev_f = nextafter(qf, float("-inf"))
                            next_f = nextafter(qf, float("inf"))
                            cell_lo = -max_f64 if not isfinite(prev_f) else (q + Fraction(prev_f)) / 2
                            cell_hi = max_f64 if not isfinite(next_f) else (q + Fraction(next_f)) / 2
                            l_open = (not _is_finite_f64(cell_lo)) or (float(cell_lo) != qf)
                            h_open = (not _is_finite_f64(cell_hi)) or (float(cell_hi) != qf)
                            if group_abs_charge_bounds is not None and idx in group_abs_charge_bounds:
                                min_mag, max_mag = group_abs_charge_bounds[idx]
                            else:
                                min_mag, max_mag = _ZERO, max_f64_edge
                            iv: _Iv = (cell_lo, cell_hi, l_open, h_open)
                            if q > _ZERO:
                                hit = _iv_inter(iv, (min_mag, max_mag, min_mag > _ZERO, True))
                            else:
                                hit = _iv_inter(iv, (-max_mag, -min_mag, True, min_mag > _ZERO))
                            if hit is None:
                                raise UnsupportedProblem(
                                    f"zero {stack_label} exterior displacement cannot satisfy charge "
                                    "and representability bounds simultaneously"
                                )
                            cell_ivs[idx] = hit

                        is_singleton_chain = (
                            gap_abs_charge_bounds is not None
                            and len(groups) == len(ids)
                            and all(len(m) == 1 for m in members)
                            and len(gap_abs_charge_bounds) == len(ids) - 1
                        )
                        if is_singleton_chain:
                            assert gap_abs_charge_bounds is not None
                            n_shells = len(ids)
                            # Map radial shell index s -> group index
                            shell_group = group_at
                            q_axis_exact = -required_total
                            # Forward pass: reachable gap charge intervals R[g] for G_g = q_axis + sum_{k<=g} Q_k
                            reach: list[list[_Iv]] = []
                            cur_ivs: list[_Iv] = [(q_axis_exact, q_axis_exact, False, False)]
                            for g in range(n_shells - 1):
                                shell_iv = cell_ivs[shell_group[g]]
                                raw = [_iv_add(r, shell_iv) for r in cur_ivs]
                                mg_lo, mg_hi = gap_abs_charge_bounds[g]
                                allowed: list[_Iv] = [
                                    (-mg_hi, -mg_lo, True, True),
                                    (_ZERO, _ZERO, False, False),
                                    (mg_lo, mg_hi, True, True),
                                ]
                                nxt = []
                                for r in raw:
                                    for al in allowed:
                                        hit = _iv_inter(r, al)
                                        if hit is not None:
                                            nxt.append(hit)
                                cur_ivs = _iv_merge(nxt)
                                if not cur_ivs:
                                    raise UnsupportedProblem(
                                        f"zero {stack_label} exterior displacement cannot satisfy gap "
                                        "and charge representability bounds simultaneously"
                                    )
                                reach.append(cur_ivs)

                            last_iv = cell_ivs[shell_group[n_shells - 1]]
                            zero_iv: _Iv = (_ZERO, _ZERO, False, False)
                            if not any(_iv_inter(_iv_add(r, last_iv), zero_iv) is not None for r in cur_ivs):
                                raise UnsupportedProblem(
                                    f"zero {stack_label} exterior displacement requires conductor charges "
                                    "to balance enclosed cavity charge"
                                )

                            # Backward reachability B[g]: exact subset of R[g] able to reach G_{n-1} = 0
                            back_reach: list[list[_Iv]] = [[] for _ in range(n_shells - 1)]
                            neg_last = _iv_neg(last_iv)
                            back_reach[n_shells - 2] = _iv_merge(
                                [hit for r in reach[n_shells - 2] if (hit := _iv_inter(r, neg_last)) is not None]
                            )
                            for g in range(n_shells - 3, -1, -1):
                                neg_next = _iv_neg(cell_ivs[shell_group[g + 1]])
                                raw_b = [_iv_add(b, neg_next) for b in back_reach[g + 1]]
                                back_reach[g] = _iv_merge(
                                    [
                                        hit
                                        for r in reach[g]
                                        for b in raw_b
                                        if (hit := _iv_inter(r, b)) is not None
                                    ]
                                )

                            # Deterministic potential-aware point selection starting from the voltage reference
                            ref_id_opt = (
                                reference.plate_id if type(reference) is PlanarVoltageReference
                                else (
                                    reference.conductor_id
                                    if type(reference) is CylindricalVoltageReference
                                    else None
                                )
                            )
                            ref_idx = ids.index(ref_id_opt) if (ref_id_opt is not None and ref_id_opt in ids) else None
                            half_u = Fraction(ulp(0.0)) / 2
                            allowed_v: list[_Iv] = [
                                (-max_f64_edge, -half_u, True, True),
                                (_ZERO, _ZERO, False, False),
                                (half_u, max_f64_edge, True, True),
                            ]

                            def _pick_gap(g_idx: int, feas_ivs: list[_Iv]) -> Fraction:
                                zero_hit = next((iv for iv in feas_ivs if iv[0] == _ZERO and iv[1] == _ZERO), None)
                                if zero_hit is not None:
                                    chosen = zero_hit
                                else:
                                    nom_g = q_axis_exact + sum(
                                        (targets[shell_group[k]] for k in range(g_idx + 1)), _ZERO
                                    )
                                    chosen = max(
                                        feas_ivs,
                                        key=lambda iv: (
                                            iv[1] - iv[0],
                                            1 if ((iv[0] + iv[1]) * nom_g >= _ZERO) else 0,
                                            iv[0] + iv[1],
                                        ),
                                    )
                                return (chosen[0] + chosen[1]) / 2

                            def _filter_v(feas_ivs: list[_Iv], v_ivs: list[_Iv]) -> list[_Iv]:
                                filtered = _iv_merge(
                                    [
                                        hit
                                        for f_iv in feas_ivs
                                        for v_iv in v_ivs
                                        if (hit := _iv_inter(f_iv, v_iv)) is not None
                                    ]
                                )
                                return filtered if filtered else feas_ivs

                            gap_vals: list[Fraction] = [_ZERO] * (n_shells - 1)
                            start_idx = n_shells - 1 if ref_idx is None else ref_idx
                            v_vals: list[Fraction] = [_ZERO] * n_shells
                            if ref_idx is not None and reference is not None:
                                v_vals[ref_idx] = Fraction(reference.potential_v)

                            # Outward from start_idx: G_g = (V[g] - V[g+1]) / elastance_g
                            for g in range(start_idx, n_shells - 1):
                                if g == start_idx:
                                    feas = back_reach[g]
                                else:
                                    fwd_iv = _iv_shift(gap_vals[g - 1], cell_ivs[shell_group[g]])
                                    feas = _iv_merge(
                                        [hit for b in back_reach[g] if (hit := _iv_inter(b, fwd_iv)) is not None]
                                    )
                                if ref_idx is not None:
                                    inv_s = 1 / coupling.gaps[g].elastance
                                    v_cur = v_vals[g]
                                    g_for_v = [_iv_scale(inv_s, _iv_shift(v_cur, _iv_neg(av))) for av in allowed_v]
                                    feas = _filter_v(feas, g_for_v)
                                g_val = _pick_gap(g, feas)
                                gap_vals[g] = g_val
                                if ref_idx is not None:
                                    v_vals[g + 1] = v_vals[g] - g_val * coupling.gaps[g].elastance

                            # Inward from start_idx - 1 down to 0: V[g] = V[g+1] + G_g * elastance_g
                            for g in range(start_idx - 1, -1, -1):
                                g_next = _ZERO if g == n_shells - 2 else gap_vals[g + 1]
                                back_iv = _iv_shift(g_next, _iv_neg(cell_ivs[shell_group[g + 1]]))
                                feas = _iv_merge(
                                    [hit for r in reach[g] if (hit := _iv_inter(r, back_iv)) is not None]
                                )
                                if ref_idx is not None:
                                    inv_s = 1 / coupling.gaps[g].elastance
                                    v_cur = v_vals[g + 1]
                                    g_for_v = [_iv_scale(inv_s, _iv_shift(-v_cur, av)) for av in allowed_v]
                                    feas = _filter_v(feas, g_for_v)
                                g_val = _pick_gap(g, feas)
                                gap_vals[g] = g_val
                                if ref_idx is not None:
                                    v_vals[g] = v_vals[g + 1] + g_val * coupling.gaps[g].elastance

                            targets[shell_group[0]] = gap_vals[0] - q_axis_exact
                            for g in range(1, n_shells - 1):
                                targets[shell_group[g]] = gap_vals[g] - gap_vals[g - 1]
                            targets[shell_group[n_shells - 1]] = -gap_vals[n_shells - 2]
                        else:
                            sum_lo = sum((iv[0] for iv in cell_ivs.values()), _ZERO)
                            sum_hi = sum((iv[1] for iv in cell_ivs.values()), _ZERO)
                            any_lo_open = any(iv[2] for iv in cell_ivs.values())
                            any_hi_open = any(iv[3] for iv in cell_ivs.values())
                            lo_ok = required_total > sum_lo if any_lo_open else required_total >= sum_lo
                            hi_ok = required_total < sum_hi if any_hi_open else required_total <= sum_hi
                            if not (lo_ok and hi_ok):
                                raise UnsupportedProblem(
                                    f"zero {stack_label} exterior displacement requires conductor charges "
                                    "to balance enclosed cavity charge"
                                )
                            span = sum_hi - sum_lo
                            t = _ZERO if span == _ZERO else (required_total - sum_lo) / span
                            for idx, iv in cell_ivs.items():
                                targets[idx] = iv[0] + t * (iv[1] - iv[0])
                    else:
                        if required_total == _ZERO:
                            raise UnsupportedProblem(
                                f"zero {stack_label} exterior displacement requires neutral total charge"
                            )
                        raise UnsupportedProblem(
                            f"zero {stack_label} exterior displacement requires conductor charges "
                            "to balance enclosed cavity charge"
                        )
            ref_id = (
                reference.plate_id if type(reference) is PlanarVoltageReference
                else (reference.conductor_id if type(reference) is CylindricalVoltageReference else None)
            )
            if type(reference) is not reference_type or ref_id not in ids:
                member_word = "plate" if reference_type is PlanarVoltageReference else "conductor"
                raise UnsupportedProblem(
                    f"a charge-constrained {stack_label} stack requires a voltage reference on a {member_word}"
                )
            gauge = group_at[ids.index(ref_id)]
            prescribed[gauge] = Fraction(reference.potential_v)
            del targets[gauge]  # Its charge equation follows from neutrality.

    induced_left, induced_right = coupling.face_charges((_ZERO,) * len(ids))
    free = {group: i for i, group in enumerate(targets)}
    matrix = [[_ZERO] * len(free) for _ in free]
    rhs = [targets[group] - sum(induced_left[i] + induced_right[i] for i in members[group])
           for group in free]
    for i, j, capacitance in coupling.edges():
        left = group_at[i]
        right = group_at[j] if j is not None else None
        if left == right:
            # A short removes the voltage drop, while its induced offsets
            # still contribute to the group's free charge equation.
            continue
        if left in free and right in free:
            _add_capacitance(matrix, free[left], free[right], capacitance)
        else:
            for a, b in ((left, right), (right, left)):
                if a in free:
                    row = free[a]
                    matrix[row][row] += capacitance
                    rhs[row] += capacitance * prescribed.get(b, _ZERO)

    solved = dict(zip(free, _solve_linear(matrix, rhs, exact=True)))
    solved.update(prescribed)
    voltages = tuple(solved[group] for group in group_at)
    left, right = coupling.face_charges(voltages)
    return _State(coupling, voltages, left, right, tuple(a + b for a, b in zip(left, right)))
