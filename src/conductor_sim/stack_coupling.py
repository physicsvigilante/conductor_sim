"""Electrostatic coupling for a chain of conductors and an optional exterior."""

from __future__ import annotations

from collections.abc import Callable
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


def _simplex_solve(
    n_vars: int,
    eqs: list[tuple[list[Fraction], Fraction]],
    leqs: list[tuple[list[Fraction], Fraction]],
    stricts: list[tuple[list[Fraction], Fraction]],
) -> list[Fraction] | None:
    """Exact two-phase rational simplex (Bland's rule) for y >= 0 with eq, <=, and < constraints."""
    active_stricts: list[tuple[list[Fraction], Fraction]] = []
    for a, b in stricts:
        if all(c == _ZERO for c in a):
            if b <= _ZERO:
                return None
            continue
        sc = max(sum((abs(c) for c in a), _ZERO), abs(b))
        active_stricts.append(([c / sc for c in a], b / sc))

    has_t = bool(active_stricts)
    t_col = n_vars if has_t else -1
    n_dec = n_vars + (1 if has_t else 0)

    all_eqs: list[tuple[list[Fraction], Fraction]] = []
    for a, b in eqs:
        if all(c == _ZERO for c in a):
            if b != _ZERO:
                return None
            continue
        all_eqs.append((a + ([_ZERO] if has_t else []), b))

    all_leqs: list[tuple[list[Fraction], Fraction]] = []
    for a, b in leqs:
        if all(c == _ZERO for c in a):
            if b < _ZERO:
                return None
            continue
        all_leqs.append((a + ([_ZERO] if has_t else []), b))

    if has_t:
        for a, b in active_stricts:
            all_leqs.append((a + [Fraction(1)], b))
        all_leqs.append(([_ZERO] * n_vars + [Fraction(1)], Fraction(1)))

    n_eq = len(all_eqs)
    n_leq = len(all_leqs)
    n_rows = n_eq + n_leq
    if n_rows == 0:
        return [_ZERO] * n_vars

    # Standardize rows: A x = rhs >= 0 with slack vars for <= rows and artificial vars where needed.
    rows_a: list[list[Fraction]] = []
    rhs: list[Fraction] = []
    row_slack: list[int | None] = []
    row_neg_slack: list[bool] = []

    for a, b in all_eqs:
        if b < _ZERO:
            rows_a.append([-c for c in a])
            rhs.append(-b)
        else:
            rows_a.append(list(a))
            rhs.append(b)
        row_slack.append(None)
        row_neg_slack.append(False)

    next_slack = n_dec
    for a, b in all_leqs:
        if b < _ZERO:
            rows_a.append([-c for c in a])
            rhs.append(-b)
            row_slack.append(next_slack)
            row_neg_slack.append(True)
        else:
            rows_a.append(list(a))
            rhs.append(b)
            row_slack.append(next_slack)
            row_neg_slack.append(False)
        next_slack += 1

    n_slacks = next_slack - n_dec
    art_rows = [r for r in range(n_rows) if row_slack[r] is None or row_neg_slack[r]]
    n_art = len(art_rows)
    art_start = n_dec + n_slacks
    n_cols = art_start + n_art

    tableau: list[list[Fraction]] = []
    basis: list[int] = [-1] * n_rows
    art_cursor = art_start
    for r in range(n_rows):
        row = rows_a[r] + [_ZERO] * (n_cols - n_dec)
        sl = row_slack[r]
        if sl is not None:
            row[sl] = Fraction(-1) if row_neg_slack[r] else Fraction(1)
        if sl is None or row_neg_slack[r]:
            row[art_cursor] = Fraction(1)
            basis[r] = art_cursor
            art_cursor += 1
        else:
            basis[r] = sl
        tableau.append(row)

    def _pivot(piv_r: int, piv_c: int, obj: list[Fraction]) -> None:
        piv_val = tableau[piv_r][piv_c]
        inv_p = 1 / piv_val
        prow = tableau[piv_r]
        for j in range(len(prow)):
            prow[j] *= inv_p
        rhs[piv_r] *= inv_p
        for r in range(len(tableau)):
            if r == piv_r:
                continue
            factor = tableau[r][piv_c]
            if factor != _ZERO:
                rrow = tableau[r]
                for j in range(len(prow)):
                    rrow[j] -= factor * prow[j]
                rhs[r] -= factor * rhs[piv_r]
        ofac = obj[piv_c]
        if ofac != _ZERO:
            for j in range(len(prow)):
                obj[j] -= ofac * prow[j]
        basis[piv_r] = piv_c

    def _run_bland(obj: list[Fraction], limit_cols: int) -> None:
        while True:
            enter = -1
            for j in range(limit_cols):
                if obj[j] < _ZERO:
                    enter = j
                    break
            if enter < 0:
                return
            leave = -1
            best_ratio: Fraction | None = None
            best_basic = -1
            for r in range(len(tableau)):
                col_val = tableau[r][enter]
                if col_val > _ZERO:
                    ratio = rhs[r] / col_val
                    if best_ratio is None or ratio < best_ratio or (ratio == best_ratio and basis[r] < best_basic):
                        best_ratio = ratio
                        best_basic = basis[r]
                        leave = r
            if leave < 0:
                return
            _pivot(leave, enter, obj)

    # Phase I: minimize sum of artificial variables
    if n_art > 0:
        obj1 = [_ZERO] * n_cols
        for j in range(art_start, n_cols):
            obj1[j] = Fraction(1)
        for r in range(n_rows):
            if basis[r] >= art_start:
                row = tableau[r]
                for j in range(n_cols):
                    obj1[j] -= row[j]
        _run_bland(obj1, n_cols)
        art_sum = sum((rhs[r] for r in range(len(tableau)) if basis[r] >= art_start), _ZERO)
        if art_sum > _ZERO:
            return None
        # Pivot out any zero-valued artificial variables remaining in the basis, or drop redundant 0=0 rows
        dummy_obj = [_ZERO] * n_cols
        keep_rows: list[int] = []
        for r in range(len(tableau)):
            if basis[r] >= art_start:
                pivot_c = next((j for j in range(art_start) if tableau[r][j] != _ZERO), -1)
                if pivot_c >= 0:
                    _pivot(r, pivot_c, dummy_obj)
                    keep_rows.append(r)
            else:
                keep_rows.append(r)
        tableau = [tableau[r][:art_start] for r in keep_rows]
        rhs = [rhs[r] for r in keep_rows]
        basis = [basis[r] for r in keep_rows]
        n_cols = art_start

    # Phase II: maximize t (minimize -t) so all strict inequalities hold strictly
    if has_t:
        obj2 = [_ZERO] * n_cols
        obj2[t_col] = Fraction(-1)
        for r in range(len(tableau)):
            if basis[r] == t_col:
                row = tableau[r]
                for j in range(n_cols):
                    obj2[j] += row[j]
                break
        _run_bland(obj2, n_cols)
        t_val = _ZERO
        for r in range(len(tableau)):
            if basis[r] == t_col:
                t_val = rhs[r]
                break
        if t_val <= _ZERO:
            return None

    y = [_ZERO] * n_vars
    for r in range(len(tableau)):
        if basis[r] < n_vars:
            y[basis[r]] = rhs[r]
    return y


def _solve_coupling(
    coupling: _Coupling, ids: tuple[str, ...], groups: tuple[ConductorGroup, ...], *,
    reference: PlanarVoltageReference | CylindricalVoltageReference | None = None,
    initial_charges: tuple[Fraction, ...] | None = None,
    reference_type: type[PlanarVoltageReference] | type[CylindricalVoltageReference] = PlanarVoltageReference,
    stack_label: str = "planar",
    conserved_fixed_groups: frozenset[int] = frozenset(),
    representability_bounds: (
        Callable[[], tuple[tuple[tuple[Fraction, Fraction], ...], tuple[tuple[Fraction, Fraction], ...]]]
        | None
    ) = None,
    force_rounding_cell_lp: bool = False,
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
            if force_rounding_cell_lp:
                raise UnsupportedProblem("rounding-cell LP retry requires charge-constrained groups")
            if reference is not None:
                raise UnsupportedProblem(f"a prescribed terminal already sets the {stack_label} voltage reference")
        else:
            required_total = coupling.first_left_induced_c + sum(
                (gap.left_induced_c + gap.right_induced_c for gap in coupling.gaps),
                _ZERO,
            )
            total = sum(targets.values(), _ZERO)
            if total != required_total or (force_rounding_cell_lp and initial_charges is None):
                # Also accept neutral charge sets whose authored decimal spelling
                # sums to the required total (for example 1e-9, 2e-9, -3e-9) or whose
                # binary64 SI products sum to the required total within input rounding.
                decimal_targets = (
                    {i: Fraction(str(groups[i].constraint.charge_c)) for i in targets}
                    if (initial_charges is None and not force_rounding_cell_lp and total != required_total)
                    else None
                )
                if decimal_targets is not None and sum(decimal_targets.values(), _ZERO) == required_total:
                    targets = decimal_targets
                else:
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
                        and not force_rounding_cell_lp
                        and max_abs > 0.0
                        and isfinite(max_abs)
                        and abs_res <= Fraction((len(targets) + 1) * ulp(max_abs))
                        and abs_res <= Fraction(max_abs) * Fraction(len(targets) + 1, 1 << 51)
                    )

                    max_f64 = Fraction(sys.float_info.max)
                    max_f64_edge = max_f64 + Fraction(ulp(sys.float_info.max)) / 2
                    half_u = Fraction(ulp(0.0)) / 2

                    # Canonical group order by smallest radial conductor index (100% group-order-invariant)
                    canon_groups = sorted(targets.keys(), key=lambda g_idx: min(members[g_idx]))
                    cell_ivs: dict[int, tuple[Fraction, Fraction, bool, bool]] = {}
                    for idx in canon_groups:
                        q = targets[idx]
                        if q == _ZERO:
                            cell_ivs[idx] = (_ZERO, _ZERO, False, False)
                            continue
                        qf = float(q)
                        qf_frac = Fraction(qf)
                        prev_f = nextafter(qf, float("-inf"))
                        next_f = nextafter(qf, float("inf"))
                        cell_lo = -max_f64_edge if not isfinite(prev_f) else (qf_frac + Fraction(prev_f)) / 2
                        cell_hi = max_f64_edge if not isfinite(next_f) else (qf_frac + Fraction(next_f)) / 2
                        l_open = (not _is_finite_f64(cell_lo)) or (float(cell_lo) != qf)
                        h_open = (not _is_finite_f64(cell_hi)) or (float(cell_hi) != qf)
                        cell_ivs[idx] = (cell_lo, cell_hi, l_open, h_open)

                    sum_lo_cells = sum((cell_ivs[idx][0] for idx in canon_groups), _ZERO)
                    sum_hi_cells = sum((cell_ivs[idx][1] for idx in canon_groups), _ZERO)
                    any_lo_open_cells = any(cell_ivs[idx][2] for idx in canon_groups)
                    any_hi_open_cells = any(cell_ivs[idx][3] for idx in canon_groups)
                    in_rounding_cells = (
                        (required_total > sum_lo_cells if any_lo_open_cells else required_total >= sum_lo_cells)
                        and (required_total < sum_hi_cells if any_hi_open_cells else required_total <= sum_hi_cells)
                    )
                    # Accept any exact nonzero cavity balance (or exact-total representability
                    # retry) that lies inside the sum of authored binary64 rounding cells.
                    exact_rounded_cavity_balance = (
                        initial_charges is None
                        and in_rounding_cells
                        and (required_total != _ZERO or force_rounding_cell_lp)
                    )

                    ref_id_opt = (
                        reference.plate_id if type(reference) is PlanarVoltageReference
                        else (
                            reference.conductor_id
                            if type(reference) is CylindricalVoltageReference
                            else None
                        )
                    )
                    valid_ref = type(reference) is reference_type and ref_id_opt in ids

                    if within_ulp_tol or exact_rounded_cavity_balance:
                        if not valid_ref:
                            member_word = "plate" if reference_type is PlanarVoltageReference else "conductor"
                            raise UnsupportedProblem(
                                f"a charge-constrained {stack_label} stack requires a voltage reference on a {member_word}"
                            )
                        assert ref_id_opt is not None and reference is not None

                        # Build exact affine map from group charges (excluding gauge group) to (V_s, G_g, Q_s)
                        gauge_grp = group_at[ids.index(ref_id_opt)]
                        v_ref_exact = Fraction(reference.potential_v)
                        ind_l, ind_r = coupling.face_charges((_ZERO,) * len(ids))
                        free_grps = [g_idx for g_idx in canon_groups if g_idx != gauge_grp]
                        free_pos = {g_idx: p for p, g_idx in enumerate(free_grps)}
                        n_free = len(free_grps)
                        c_mat = [[_ZERO] * n_free for _ in range(n_free)]
                        base_rhs = [-sum((ind_l[i] + ind_r[i] for i in members[g_idx]), _ZERO) for g_idx in free_grps]
                        for i_e, j_e, cap_e in coupling.edges():
                            lg = group_at[i_e]
                            rg = group_at[j_e] if j_e is not None else None
                            if lg == rg:
                                continue
                            if lg in free_pos and rg in free_pos:
                                _add_capacitance(c_mat, free_pos[lg], free_pos[rg], cap_e)
                            else:
                                for a_g, b_g in ((lg, rg), (rg, lg)):
                                    if a_g in free_pos:
                                        row_i = free_pos[a_g]
                                        c_mat[row_i][row_i] += cap_e
                                        if b_g == gauge_grp:
                                            base_rhs[row_i] += cap_e * v_ref_exact

                        def _eval_state_for_free(rhs_vec: list[Fraction], include_induced: bool) -> tuple[
                            tuple[Fraction, ...], tuple[Fraction, ...], tuple[Fraction, ...]
                        ]:
                            if n_free > 0:
                                sol_v = _solve_linear(c_mat, rhs_vec, exact=True)
                            else:
                                sol_v = []
                            v_map = {free_grps[p]: sol_v[p] for p in range(n_free)}
                            v_map[gauge_grp] = v_ref_exact if include_induced else _ZERO
                            v_s = tuple(v_map[g] for g in group_at)
                            if include_induced:
                                lf, rf = coupling.face_charges(v_s)
                            else:
                                lf_l = [_ZERO]
                                rf_l = []
                                for g_e, gap in enumerate(coupling.gaps):
                                    chg = (v_s[g_e] - v_s[g_e + 1]) / gap.elastance
                                    rf_l.append(chg)
                                    lf_l.append(-chg)
                                rf_l.append(_ZERO)
                                lf, rf = tuple(lf_l), tuple(rf_l)
                            q_s = tuple(a + b for a, b in zip(lf, rf))
                            return v_s, rf[:-1], q_s

                        v0_s, g0_e, q0_s = _eval_state_for_free(base_rhs, True)
                        dv_map: dict[int, tuple[Fraction, ...]] = {}
                        dg_map: dict[int, tuple[Fraction, ...]] = {}
                        dq_map: dict[int, tuple[Fraction, ...]] = {}
                        for p, g_idx in enumerate(free_grps):
                            unit = [_ZERO] * n_free
                            unit[p] = Fraction(1)
                            dv_map[g_idx], dg_map[g_idx], dq_map[g_idx] = _eval_state_for_free(unit, False)
                        zeros_s = (_ZERO,) * len(ids)
                        zeros_g = (_ZERO,) * len(coupling.gaps)
                        dv_map[gauge_grp] = zeros_s
                        dg_map[gauge_grp] = zeros_g
                        dq_map[gauge_grp] = zeros_s

                        shell_bounds, gap_bounds = (
                            representability_bounds()
                            if representability_bounds is not None
                            else (None, None)
                        )

                        def _state_representable(cand_targets: dict[int, Fraction]) -> bool:
                            v_s = [
                                v0_s[s] + sum((dv_map[g][s] * cand_targets[g] for g in free_grps), _ZERO)
                                for s in range(len(ids))
                            ]
                            g_e = [
                                g0_e[e] + sum((dg_map[g][e] * cand_targets[g] for g in free_grps), _ZERO)
                                for e in range(len(coupling.gaps))
                            ]
                            q_s = [
                                q0_s[s] + sum((dq_map[g][s] * cand_targets[g] for g in free_grps), _ZERO)
                                for s in range(len(ids))
                            ]
                            for v in v_s:
                                if v != _ZERO and not (half_u < abs(v) < max_f64_edge):
                                    return False
                            if gap_bounds is not None:
                                for e, val in enumerate(g_e):
                                    lo_b, hi_b = gap_bounds[e]
                                    if val != _ZERO and not (lo_b < abs(val) < hi_b):
                                        return False
                            if shell_bounds is not None:
                                for s, val in enumerate(q_s):
                                    lo_b, hi_b = shell_bounds[s]
                                    if val != _ZERO and not (lo_b < abs(val) < hi_b):
                                        return False
                            return True

                        def _try_rounding_cell_lp() -> dict[int, Fraction] | None:
                            sum_lo = sum((cell_ivs[idx][0] for idx in canon_groups), _ZERO)
                            sum_hi = sum((cell_ivs[idx][1] for idx in canon_groups), _ZERO)
                            any_lo_open = any(cell_ivs[idx][2] for idx in canon_groups)
                            any_hi_open = any(cell_ivs[idx][3] for idx in canon_groups)
                            lo_ok = required_total > sum_lo if any_lo_open else required_total >= sum_lo
                            hi_ok = required_total < sum_hi if any_hi_open else required_total <= sum_hi
                            if not (lo_ok and hi_ok):
                                return None

                            var_grps = [idx for idx in canon_groups if cell_ivs[idx][0] < cell_ivs[idx][1]]
                            k = len(var_grps)
                            lo_vec = [cell_ivs[idx][0] for idx in var_grps]
                            w_vec = [cell_ivs[idx][1] - cell_ivs[idx][0] for idx in var_grps]
                            y_nom = [(targets[idx] - lo_vec[j]) / w_vec[j] for j, idx in enumerate(var_grps)]

                            base_eqs: list[tuple[list[Fraction], Fraction]] = []
                            base_leqs: list[tuple[list[Fraction], Fraction]] = []
                            base_stricts: list[tuple[list[Fraction], Fraction]] = []

                            # Neutrality equality: sum w_j * y_j = required_total - sum_all lo_i
                            base_eqs.append((list(w_vec), required_total - sum_lo))
                            for j, idx in enumerate(var_grps):
                                _, _, l_o, h_o = cell_ivs[idx]
                                e_j = [_ZERO] * k
                                e_j[j] = Fraction(1)
                                neg_ej = [_ZERO] * k
                                neg_ej[j] = Fraction(-1)
                                if l_o:
                                    base_stricts.append((neg_ej, _ZERO))
                                if h_o:
                                    base_stricts.append((e_j, Fraction(1)))
                                else:
                                    base_leqs.append((e_j, Fraction(1)))

                            # Collect 3-piece affine representability constraints in canonical order:
                            # gaps 0..N-2, shells 0..N-1 (charges), shells 0..N-1 (potentials).
                            # Each tuple: (c0, coeffs, lo_abs, hi_abs)
                            three_piece: list[tuple[Fraction, list[Fraction], Fraction, Fraction]] = []

                            def _add_affine_3p(
                                base_val: Fraction,
                                slope_by_grp: dict[int, tuple[Fraction, ...]],
                                elem_idx: int,
                                lo_abs: Fraction,
                                hi_abs: Fraction,
                            ) -> None:
                                c0 = base_val + sum(
                                    (slope_by_grp[idx][elem_idx] * cell_ivs[idx][0] for idx in canon_groups),
                                    _ZERO,
                                )
                                coeffs = [slope_by_grp[idx][elem_idx] * w_vec[j] for j, idx in enumerate(var_grps)]
                                three_piece.append((c0, coeffs, lo_abs, hi_abs))

                            if gap_bounds is not None:
                                for e in range(len(coupling.gaps)):
                                    lo_b, hi_b = gap_bounds[e]
                                    _add_affine_3p(g0_e[e], dg_map, e, lo_b, hi_b)
                            if shell_bounds is not None:
                                for s in range(len(ids)):
                                    lo_b, hi_b = shell_bounds[s]
                                    _add_affine_3p(q0_s[s], dq_map, s, lo_b, hi_b)
                            for s in range(len(ids)):
                                if group_at[s] != gauge_grp:
                                    _add_affine_3p(v0_s[s], dv_map, s, half_u, max_f64_edge)

                            branch_list: list[tuple[Fraction, list[Fraction], Fraction, Fraction, tuple[str, ...]]] = []
                            for c0, coeffs, lo_abs, hi_abs in three_piece:
                                f_lo = c0 + sum((c for c in coeffs if c < _ZERO), _ZERO)
                                f_hi = c0 + sum((c for c in coeffs if c > _ZERO), _ZERO)
                                if f_lo == _ZERO and f_hi == _ZERO:
                                    continue
                                valid_band = lo_abs < hi_abs
                                if valid_band and f_lo > lo_abs and f_hi < hi_abs:
                                    continue
                                if valid_band and f_hi < -lo_abs and f_lo > -hi_abs:
                                    continue
                                can_zero = f_lo <= _ZERO <= f_hi
                                can_pos = valid_band and f_hi > lo_abs and f_lo < hi_abs
                                can_neg = valid_band and f_lo < -lo_abs and f_hi > -hi_abs
                                nom_val = c0 + sum((coeffs[j] * y_nom[j] for j in range(k)), _ZERO)
                                pieces: list[str] = []
                                if can_zero:
                                    pieces.append("zero")
                                if nom_val >= _ZERO:
                                    if can_pos:
                                        pieces.append("pos")
                                    if can_neg:
                                        pieces.append("neg")
                                else:
                                    if can_neg:
                                        pieces.append("neg")
                                    if can_pos:
                                        pieces.append("pos")
                                if not pieces:
                                    return None
                                if len(pieces) == 1:
                                    p0 = pieces[0]
                                    if p0 == "zero":
                                        base_eqs.append((coeffs, -c0))
                                    elif p0 == "pos":
                                        base_stricts.append(([-c for c in coeffs], c0 - lo_abs))
                                        base_stricts.append((coeffs, hi_abs - c0))
                                    else:
                                        base_stricts.append((coeffs, -lo_abs - c0))
                                        base_stricts.append(([-c for c in coeffs], hi_abs + c0))
                                else:
                                    branch_list.append((c0, coeffs, lo_abs, hi_abs, tuple(pieces)))

                            nodes = [0]

                            def _dfs(
                                eqs: list[tuple[list[Fraction], Fraction]],
                                leqs: list[tuple[list[Fraction], Fraction]],
                                stricts: list[tuple[list[Fraction], Fraction]],
                                decided: set[int],
                            ) -> list[Fraction] | None:
                                if nodes[0] >= 256:
                                    return None
                                nodes[0] += 1
                                y_sol = _simplex_solve(k, eqs, leqs, stricts)
                                if y_sol is None:
                                    return None
                                violated = -1
                                for b_i, (c0, coeffs, lo_abs, hi_abs, _pieces) in enumerate(branch_list):
                                    if b_i in decided:
                                        continue
                                    val = c0 + sum((coeffs[j] * y_sol[j] for j in range(k)), _ZERO)
                                    if val != _ZERO and not (lo_abs < abs(val) < hi_abs):
                                        violated = b_i
                                        break
                                if violated < 0:
                                    return y_sol
                                c0, coeffs, lo_abs, hi_abs, pieces = branch_list[violated]
                                next_decided = decided | {violated}
                                for piece in pieces:
                                    if piece == "zero":
                                        res = _dfs(eqs + [(coeffs, -c0)], leqs, stricts, next_decided)
                                    elif piece == "pos":
                                        res = _dfs(
                                            eqs,
                                            leqs,
                                            stricts + [([-c for c in coeffs], c0 - lo_abs), (coeffs, hi_abs - c0)],
                                            next_decided,
                                        )
                                    else:
                                        res = _dfs(
                                            eqs,
                                            leqs,
                                            stricts + [(coeffs, -lo_abs - c0), ([-c for c in coeffs], hi_abs + c0)],
                                            next_decided,
                                        )
                                    if res is not None:
                                        return res
                                return None

                            y_best = _dfs(base_eqs, base_leqs, base_stricts, set())
                            if y_best is None:
                                return None
                            sol_t = {idx: cell_ivs[idx][0] for idx in canon_groups}
                            for j, idx in enumerate(var_grps):
                                sol_t[idx] = lo_vec[j] + w_vec[j] * y_best[j]
                            return sol_t

                        def _try_large_group_absorb() -> dict[int, Fraction] | None:
                            large_groups = sorted(
                                (idx for idx, q in targets.items() if abs(q) > abs_res * (1 << 40)),
                                key=lambda idx: (abs(targets[idx]), -min(members[idx])),
                                reverse=True,
                            )
                            if not large_groups:
                                return None
                            finite_picks = [idx for idx in large_groups if _is_finite_f64(targets[idx] - residual)]
                            if not finite_picks:
                                return None
                            rep_picks = [
                                idx for idx in finite_picks
                                if _state_representable({**targets, idx: targets[idx] - residual})
                            ]
                            if not rep_picks:
                                return None
                            pick = next(
                                (idx for idx in rep_picks if _is_exact_f64(targets[idx] - residual)),
                                rep_picks[0],
                            )
                            return {**targets, pick: targets[pick] - residual}

                        if required_total == _ZERO and within_ulp_tol:
                            # For zero-total neutrality, prefer exact binary64 absorption so
                            # reported float charges sum to exact 0.0 (e.g. 1*NC, 2*NC, -3*NC).
                            picked = _try_large_group_absorb()
                            if picked is None:
                                picked = _try_rounding_cell_lp()
                            if picked is not None:
                                targets = picked
                            else:
                                raise UnsupportedProblem(
                                    f"zero {stack_label} exterior displacement requires neutral total charge"
                                )
                        else:
                            lp_targets = _try_rounding_cell_lp()
                            if lp_targets is not None:
                                targets = lp_targets
                            elif within_ulp_tol:
                                picked = _try_large_group_absorb()
                                if picked is not None:
                                    targets = picked
                                else:
                                    raise UnsupportedProblem(
                                        f"zero {stack_label} exterior displacement requires conductor charges "
                                        "to balance enclosed cavity charge"
                                    )
                            else:
                                raise UnsupportedProblem(
                                    f"zero {stack_label} exterior displacement requires conductor charges "
                                    "to balance enclosed cavity charge"
                                )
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
