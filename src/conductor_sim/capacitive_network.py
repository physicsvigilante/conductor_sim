"""Exact rational capacitive networks with floating batteries, switches, and physical stack blocks (SI).

Solves static equilibria, passive equivalent capacitance, dielectric breakdown limits,
multi-stage ideal switching (with floating-island charge conservation and exact heat
dissipation), and reversible quasi-static capacitance/dielectric transitions using
exact ``Fraction`` Modified Nodal Analysis (MNA).
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field, replace
from fractions import Fraction
from math import isfinite, nextafter, ulp
import sys
from types import MappingProxyType

from .cylindrical_stack import (
    CylindricalStackProblem,
    CylindricalStackSolution,
    _build_cylindrical_coupling,
    _solve_cylindrical_stack,
)
from .model import FixedNetCharge, FixedPotential, Grounded
from .nested_shells import _solve_linear
from .planar_stack import PlanarStackProblem, PlanarStackSolution, _solve_planar_stack
from .solver import UnsupportedProblem
from .spherical_conductor import _finite_si, _identity, _representable
from .spherical_stack import SphericalStackProblem, SphericalStackSolution, _solve_spherical_stack
from .stack_coupling import (
    ConductorGroup,
    CylindricalVoltageReference,
    Floating,
    PlanarVoltageReference,
    _Coupling,
    _solve_coupling,
)

__all__ = [
    "CapacitorBranch",
    "CoupledStackBlock",
    "VoltageSource",
    "IdealSwitch",
    "CapacitiveNetworkProblem",
    "CapacitorBranchResult",
    "VoltageSourceResult",
    "CapacitiveNetworkSolution",
    "NetworkSwitchResult",
    "NetworkQuasistaticResult",
    "solve_capacitive_network",
    "equivalent_capacitance_f",
    "max_safe_terminal_voltage_v",
    "switch_capacitive_network",
    "quasistatic_network_transition",
]

_ZERO = Fraction()
_ONE = Fraction(1)
_UNSET = object()


def _validate_node_name(value: str, label: str) -> str:
    _identity(value, label)
    return value


@dataclass(frozen=True, slots=True)
class CapacitorBranch:
    """Ideal two-terminal capacitor between distinct nodes ``node_a`` and ``node_b``.

    Sign convention: ``voltage_v = V(node_a) - V(node_b)`` and
    ``charge_c = capacitance_f * voltage_v`` is the signed charge on the ``node_a`` plate
    (``-charge_c`` is on ``node_b``). ``initial_charge_c`` sets the pre-existing charge on
    the ``node_a`` plate before this network state is connected (``-initial_charge_c`` on
    ``node_b``). Optional ``breakdown_voltage_v`` enforces ``|voltage_v| <= breakdown_voltage_v``.
    """

    branch_id: str
    node_a: str
    node_b: str
    capacitance_f: float
    _: KW_ONLY
    breakdown_voltage_v: float | None = None
    initial_charge_c: float = 0.0

    def __post_init__(self) -> None:
        _identity(self.branch_id, "capacitor branch ID")
        _validate_node_name(self.node_a, "capacitor node_a")
        _validate_node_name(self.node_b, "capacitor node_b")
        if self.node_a == self.node_b:
            raise ValueError("capacitor terminals must be distinct nodes")
        _finite_si(self.capacitance_f, "capacitance", positive=True)
        object.__setattr__(self, "capacitance_f", float(self.capacitance_f))
        if self.breakdown_voltage_v is not None:
            _finite_si(self.breakdown_voltage_v, "breakdown voltage", positive=True)
            object.__setattr__(self, "breakdown_voltage_v", float(self.breakdown_voltage_v))
        _finite_si(self.initial_charge_c, "initial capacitor charge")
        object.__setattr__(self, "initial_charge_c", float(self.initial_charge_c))


@dataclass(frozen=True, slots=True)
class CoupledStackBlock:
    """Embed a source-free PlanarStackProblem, CylindricalStackProblem, or SphericalStackProblem.

    ``terminal_nodes`` maps every plate/conductor ID of ``stack`` to a network node name.
    The stack's own ``groups`` constraints are ignored when embedded; the network supplies
    all wires, switches, batteries, and ground references. For ``SphericalStackProblem``,
    supply ``infinity_node`` (typically ``"ground"``) representing the exterior zero-at-infinity
    reference; for fringe-free ``PlanarStackProblem`` and ``CylindricalStackProblem`` (zero
    exterior D), omit ``infinity_node``.
    """

    block_id: str
    stack: PlanarStackProblem | SphericalStackProblem | CylindricalStackProblem
    terminal_nodes: Mapping[str, str]
    _: KW_ONLY
    infinity_node: str | None = None
    initial_charges_c: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        _identity(self.block_id, "coupled stack block ID")
        if type(self.stack) not in (PlanarStackProblem, SphericalStackProblem, CylindricalStackProblem):
            raise UnsupportedProblem(
                "CoupledStackBlock requires a PlanarStackProblem, SphericalStackProblem, or CylindricalStackProblem"
            )
        if isinstance(self.stack, SphericalStackProblem):
            if self.stack.sources:
                raise UnsupportedProblem(
                    "CoupledStackBlock requires a source-free SphericalStackProblem without point charges"
                )
            if self.infinity_node is None:
                raise UnsupportedProblem(
                    "SphericalStackProblem in CoupledStackBlock requires an explicit infinity_node"
                )
            _validate_node_name(self.infinity_node, "infinity_node")
            expected_ids = self.stack.conductor_ids
        elif isinstance(self.stack, CylindricalStackProblem):
            if self.stack.axial_line_charge_c_per_m != 0.0:
                raise UnsupportedProblem(
                    "CoupledStackBlock requires a source-free CylindricalStackProblem without an axial line charge"
                )
            if self.infinity_node is not None:
                raise UnsupportedProblem(
                    "CylindricalStackProblem has zero exterior displacement and must not specify infinity_node"
                )
            expected_ids = self.stack.conductor_ids
        else:
            if self.infinity_node is not None:
                raise UnsupportedProblem(
                    "PlanarStackProblem has zero exterior displacement and must not specify infinity_node"
                )
            expected_ids = self.stack.plate_ids

        if not isinstance(self.terminal_nodes, Mapping):
            raise TypeError("terminal_nodes must be a mapping from conductor/plate ID to network node name")
        if set(self.terminal_nodes.keys()) != set(expected_ids):
            raise ValueError(
                f"terminal_nodes keys must match stack IDs {expected_ids!r}"
            )
        norm_nodes: dict[str, str] = {}
        for cid in expected_ids:
            node = self.terminal_nodes[cid]
            _validate_node_name(node, f"terminal node for {cid!r}")
            norm_nodes[cid] = node
        object.__setattr__(self, "terminal_nodes", MappingProxyType(norm_nodes))

        if self.initial_charges_c is not None:
            if not isinstance(self.initial_charges_c, Mapping):
                raise TypeError("initial_charges_c must be a mapping from conductor/plate ID to charge in C")
            if set(self.initial_charges_c.keys()) != set(expected_ids):
                raise ValueError(
                    f"initial_charges_c keys must match stack IDs {expected_ids!r}"
                )
            norm_q: dict[str, float] = {}
            for cid in expected_ids:
                val = self.initial_charges_c[cid]
                _finite_si(val, f"initial charge for {cid!r}")
                norm_q[cid] = float(val)
            object.__setattr__(self, "initial_charges_c", MappingProxyType(norm_q))


@dataclass(frozen=True, slots=True)
class VoltageSource:
    """Ideal constant-voltage battery enforcing ``V(positive_node) - V(negative_node) = voltage_v``."""

    source_id: str
    positive_node: str
    negative_node: str
    voltage_v: float

    def __post_init__(self) -> None:
        _identity(self.source_id, "voltage source ID")
        _validate_node_name(self.positive_node, "positive_node")
        _validate_node_name(self.negative_node, "negative_node")
        if self.positive_node == self.negative_node:
            raise ValueError("voltage source terminals must be distinct nodes")
        _finite_si(self.voltage_v, "source voltage")
        object.__setattr__(self, "voltage_v", float(self.voltage_v))


@dataclass(frozen=True, slots=True)
class IdealSwitch:
    """Ideal zero-resistance switch between ``node_a`` and ``node_b``."""

    switch_id: str
    node_a: str
    node_b: str
    closed: bool = False

    def __post_init__(self) -> None:
        _identity(self.switch_id, "switch ID")
        _validate_node_name(self.node_a, "switch node_a")
        _validate_node_name(self.node_b, "switch node_b")
        if self.node_a == self.node_b:
            raise ValueError("switch terminals must be distinct nodes")
        if not isinstance(self.closed, bool):
            raise TypeError("switch closed state must be a bool")


@dataclass(frozen=True, slots=True)
class CapacitiveNetworkProblem:
    """Multi-node ideal capacitive network with optional batteries, switches, and coupled stacks."""

    capacitors: tuple[CapacitorBranch, ...] = ()
    _: KW_ONLY
    blocks: tuple[CoupledStackBlock, ...] = ()
    sources: tuple[VoltageSource, ...] = ()
    switches: tuple[IdealSwitch, ...] = ()
    ground_nodes: tuple[str, ...] = ()
    node_initial_charges_c: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    voltage_reference_node: str | None = None

    def __post_init__(self) -> None:
        caps = tuple(self.capacitors)
        blks = tuple(self.blocks)
        srcs = tuple(self.sources)
        sws = tuple(self.switches)
        if isinstance(self.ground_nodes, str):
            raise TypeError("ground_nodes must be a sequence of node names, not a bare string")
        gnds = tuple(self.ground_nodes)

        if any(type(c) is not CapacitorBranch for c in caps):
            raise UnsupportedProblem("capacitors entries must be CapacitorBranch objects")
        if any(type(b) is not CoupledStackBlock for b in blks):
            raise UnsupportedProblem("blocks entries must be CoupledStackBlock objects")
        if any(type(s) is not VoltageSource for s in srcs):
            raise UnsupportedProblem("sources entries must be VoltageSource objects")
        if any(type(sw) is not IdealSwitch for sw in sws):
            raise UnsupportedProblem("switches entries must be IdealSwitch objects")

        if not caps and not blks:
            raise UnsupportedProblem("capacitive network requires at least one capacitor or coupled stack block")

        if len({c.branch_id for c in caps}) != len(caps):
            raise ValueError("capacitor branch IDs must be unique")
        if len({b.block_id for b in blks}) != len(blks):
            raise ValueError("coupled stack block IDs must be unique")
        if len({s.source_id for s in srcs}) != len(srcs):
            raise ValueError("voltage source IDs must be unique")
        if len({sw.switch_id for sw in sws}) != len(sws):
            raise ValueError("switch IDs must be unique")

        for g in gnds:
            _validate_node_name(g, "ground node")
        if len(set(gnds)) != len(gnds):
            raise ValueError("ground_nodes entries must be distinct")

        if not isinstance(self.node_initial_charges_c, Mapping):
            raise TypeError("node_initial_charges_c must be a mapping from node name to charge in C")
        norm_node_q: dict[str, float] = {}
        for name, val in self.node_initial_charges_c.items():
            _validate_node_name(name, "initial charge node")
            _finite_si(val, f"initial node charge on {name!r}")
            norm_node_q[name] = float(val)

        if self.voltage_reference_node is not None:
            _validate_node_name(self.voltage_reference_node, "voltage_reference_node")

        object.__setattr__(self, "capacitors", caps)
        object.__setattr__(self, "blocks", blks)
        object.__setattr__(self, "sources", srcs)
        object.__setattr__(self, "switches", sws)
        object.__setattr__(self, "ground_nodes", gnds)
        object.__setattr__(self, "node_initial_charges_c", MappingProxyType(norm_node_q))

        known = self.node_names
        for g in gnds:
            if g not in known:
                raise ValueError(f"unknown ground node {g!r}")
        for name in norm_node_q:
            if name not in known:
                raise ValueError(f"unknown node {name!r} in node_initial_charges_c")
        if self.voltage_reference_node is not None and self.voltage_reference_node not in known:
            raise ValueError(f"unknown voltage_reference_node {self.voltage_reference_node!r}")

    @property
    def node_names(self) -> tuple[str, ...]:
        """All distinct node names referenced by capacitors, blocks, sources, and switches."""
        seen: list[str] = []
        seen_set: set[str] = set()

        def add(name: str) -> None:
            if name not in seen_set:
                seen_set.add(name)
                seen.append(name)

        for c in self.capacitors:
            add(c.node_a)
            add(c.node_b)
        for b in self.blocks:
            for node in b.terminal_nodes.values():
                add(node)
            if b.infinity_node is not None:
                add(b.infinity_node)
        for s in self.sources:
            add(s.positive_node)
            add(s.negative_node)
        for sw in self.switches:
            add(sw.node_a)
            add(sw.node_b)
        return tuple(seen)


@dataclass(frozen=True, slots=True)
class CapacitorBranchResult:
    branch_id: str
    node_a: str
    node_b: str
    capacitance_f: float
    voltage_v: float
    charge_c: float
    energy_j: float
    breakdown_voltage_v: float | None
    breakdown_margin_v: float | None
    exceeds_breakdown: bool


@dataclass(frozen=True, slots=True)
class VoltageSourceResult:
    source_id: str
    positive_node: str
    negative_node: str
    voltage_v: float
    charge_delivered_c: float
    work_done_j: float


@dataclass(frozen=True, slots=True)
class CapacitiveNetworkSolution:
    """Solved static state of a capacitive network with exact rational backing."""

    problem: CapacitiveNetworkProblem
    node_potentials_v: Mapping[str, float]
    node_net_charges_c: Mapping[str, float]
    capacitor_results: tuple[CapacitorBranchResult, ...]
    stack_results: Mapping[str, PlanarStackSolution | SphericalStackSolution | CylindricalStackSolution]
    source_results: tuple[VoltageSourceResult, ...]
    switch_charge_transfers_c: Mapping[str, float | None]
    ground_pin_transfers_c: Mapping[str, float | None]
    charge_delivered_to_ground_c: float
    initial_field_energy_j: float | None
    final_field_energy_j: float
    total_supply_work_j: float
    energy_dissipated_j: float | None
    breakdown_violations: tuple[str, ...]
    _node_voltages_exact: Mapping[str, Fraction] = field(repr=False)
    _node_charges_exact: Mapping[str, Fraction] = field(repr=False)
    _cap_charges_exact: Mapping[str, Fraction] = field(repr=False)
    _block_charges_exact: Mapping[str, tuple[Fraction, ...]] = field(repr=False)
    _initial_energy_exact: Fraction | None = field(repr=False)
    _final_energy_exact: Fraction = field(repr=False)
    _total_supply_work_exact: Fraction = field(repr=False)
    _dissipated_energy_exact: Fraction | None = field(repr=False)

    def capacitor_result(self, branch_id: str) -> CapacitorBranchResult:
        for res in self.capacitor_results:
            if res.branch_id == branch_id:
                return res
        raise KeyError(f"unknown capacitor branch {branch_id!r}")

    def source_result(self, source_id: str) -> VoltageSourceResult:
        for res in self.source_results:
            if res.source_id == source_id:
                return res
        raise KeyError(f"unknown voltage source {source_id!r}")


@dataclass(frozen=True, slots=True)
class NetworkSwitchResult:
    """Exact charge redistribution and heat-dissipation ledger for one ideal switching stage."""

    before: CapacitiveNetworkSolution
    after: CapacitiveNetworkSolution
    node_delta_q_c: Mapping[str, float]
    source_transfers: tuple[VoltageSourceResult, ...]
    switch_charge_transfers_c: Mapping[str, float | None]
    ground_pin_transfers_c: Mapping[str, float | None]
    charge_delivered_to_ground_c: float
    initial_field_energy_j: float
    final_field_energy_j: float
    delta_field_energy_j: float
    total_supply_work_j: float
    energy_dissipated_j: float
    breakdown_violations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NetworkQuasistaticResult:
    """Reversible endpoint work ledger for quasi-static capacitance/dielectric changes under fixed topology."""

    before: CapacitiveNetworkSolution
    after: CapacitiveNetworkSolution
    node_delta_q_c: Mapping[str, float]
    source_transfers: tuple[VoltageSourceResult, ...]
    switch_charge_transfers_c: Mapping[str, float | None]
    ground_pin_transfers_c: Mapping[str, float | None]
    charge_delivered_to_ground_c: float
    initial_field_energy_j: float
    final_field_energy_j: float
    delta_field_energy_j: float
    total_supply_work_j: float
    external_work_j: float
    electrostatic_work_on_agent_j: float
    energy_residual_j: float
    breakdown_violations: tuple[str, ...]
    idealization: str = "reversible endpoint capacitance work under unchanged network topology"


# ---------------------------------------------------------------------------
# Internal exact rational stack extraction & MNA linear algebra
# ---------------------------------------------------------------------------


def _block_coupling(block: CoupledStackBlock) -> _Coupling:
    """Extract exact rational _Coupling from a source-free planar, cylindrical, or spherical stack."""
    stack = block.stack
    if isinstance(stack, PlanarStackProblem):
        dummy = replace(
            stack,
            groups=tuple(ConductorGroup((pid,), Grounded()) for pid in stack.plate_ids),
            voltage_reference=None,
        )
        return _solve_planar_stack(dummy)._state.coupling
    if isinstance(stack, CylindricalStackProblem):
        return _build_cylindrical_coupling(stack)[0]
    dummy = replace(
        stack,
        groups=tuple(ConductorGroup((cid,), Grounded()) for cid in stack.conductor_ids),
    )
    return _solve_spherical_stack(dummy)._state.coupling


def _block_initial_energy_and_charges(
    block: CoupledStackBlock,
    coupling: _Coupling,
    override_charges: tuple[Fraction, ...] | None,
) -> tuple[tuple[Fraction, ...], Fraction]:
    """Return exact initial conductor charges and initial stored electrostatic energy for a block."""
    stack = block.stack
    is_zero_exterior = isinstance(stack, (PlanarStackProblem, CylindricalStackProblem))
    ids = stack.plate_ids if isinstance(stack, PlanarStackProblem) else stack.conductor_ids

    if override_charges is not None:
        q_exact = override_charges
    elif block.initial_charges_c is None:
        return (_ZERO,) * len(ids), _ZERO
    else:
        q_exact = tuple(Fraction(block.initial_charges_c[cid]) for cid in ids)
        if is_zero_exterior:
            total = sum(q_exact, _ZERO)
            if total != _ZERO:
                dec = tuple(Fraction(str(block.initial_charges_c[cid])) for cid in ids)
                if sum(dec, _ZERO) == _ZERO:
                    q_exact = dec
                else:
                    max_abs = max((abs(block.initial_charges_c[cid]) for cid in ids), default=0.0)
                    if max_abs > 0.0 and abs(total) <= Fraction(len(ids) * ulp(max_abs)):
                        idx_max = max(range(len(ids)), key=lambda j: abs(q_exact[j]))
                        q_exact = tuple(
                            q - total if j == idx_max else q for j, q in enumerate(q_exact)
                        )
                    else:
                        kind = "planar" if isinstance(stack, PlanarStackProblem) else "cylindrical"
                        raise UnsupportedProblem(
                            f"{kind} block {block.block_id!r} initial_charges_c must sum to zero"
                        )

    if all(q == _ZERO for q in q_exact):
        return q_exact, _ZERO

    if isinstance(stack, PlanarStackProblem):
        groups = tuple(ConductorGroup((cid,), FixedNetCharge(float(q))) for cid, q in zip(ids, q_exact))
        ref = PlanarVoltageReference(ids[0], 0.0)
        state = _solve_coupling(coupling, ids, groups, reference=ref, initial_charges=q_exact)
    elif isinstance(stack, CylindricalStackProblem):
        groups = tuple(ConductorGroup((cid,), FixedNetCharge(float(q))) for cid, q in zip(ids, q_exact))
        ref_c = CylindricalVoltageReference(ids[0], 0.0)
        state = _solve_coupling(
            coupling,
            ids,
            groups,
            reference=ref_c,
            initial_charges=q_exact,
            reference_type=CylindricalVoltageReference,
            stack_label="cylindrical",
        )
    else:
        groups = tuple(ConductorGroup((cid,), FixedNetCharge(float(q))) for cid, q in zip(ids, q_exact))
        state = _solve_coupling(coupling, ids, groups, initial_charges=q_exact)
    return q_exact, state.energy


def _check_constraint_rows(rows: list[list[Fraction]], rhs: list[Fraction]) -> None:
    """Verify voltage constraints are both consistent and linearly independent (exact rational RREF)."""
    if not rows:
        return
    ncols = len(rows[0])
    aug = [row[:] + [b] for row, b in zip(rows, rhs)]
    pivot_row = 0
    for col in range(ncols):
        found = None
        for r in range(pivot_row, len(aug)):
            if aug[r][col] != _ZERO:
                found = r
                break
        if found is None:
            continue
        aug[pivot_row], aug[found] = aug[found], aug[pivot_row]
        piv = aug[pivot_row][col]
        for r in range(pivot_row + 1, len(aug)):
            factor = aug[r][col] / piv
            if factor != _ZERO:
                for c in range(col, ncols + 1):
                    aug[r][c] -= factor * aug[pivot_row][c]
        pivot_row += 1

    for r in range(len(aug)):
        if all(aug[r][c] == _ZERO for c in range(ncols)):
            if aug[r][ncols] != _ZERO:
                raise UnsupportedProblem("contradictory voltage-source loop or ground constraint")
            raise UnsupportedProblem(
                "redundant zero-resistance voltage-source loop has indeterminate battery charge split"
            )


def _merge_switches(nodes: tuple[str, ...], switches: tuple[IdealSwitch, ...]) -> tuple[dict[str, int], list[list[str]]]:
    """Union-find merging nodes connected by closed ideal switches into equipotential supernodes."""
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for sw in switches:
        if sw.closed:
            ra, rb = find(sw.node_a), find(sw.node_b)
            if ra != rb:
                parent[rb] = ra

    root_to_idx: dict[str, int] = {}
    groups: list[list[str]] = []
    node_to_super: dict[str, int] = {}
    for n in nodes:
        r = find(n)
        if r not in root_to_idx:
            root_to_idx[r] = len(groups)
            groups.append([])
        idx = root_to_idx[r]
        node_to_super[n] = idx
        groups[idx].append(n)
    return node_to_super, groups


def _compute_switch_and_ground_transfers(
    problem: CapacitiveNetworkProblem,
    node_to_super: dict[str, int],
    super_members: list[list[str]],
    ground_supers: list[int],
    q_ground_multipliers: tuple[Fraction, ...],
    node_q_init: dict[str, Fraction],
    node_q_final: dict[str, Fraction],
    q_sources: tuple[Fraction, ...],
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """Compute exact signed charge through each IdealSwitch (node_a -> node_b) and each ground pin.

    Returns ``None`` where a closed-switch cycle or multiple ground pins inside one
    closed-switch supernode make the individual branch split physically indeterminate.
    """
    ground_nodes_set = set(problem.ground_nodes)
    # Per-supernode ground pin assignment
    super_ground_nodes: dict[int, list[str]] = {gs: [] for gs in ground_supers}
    for g in problem.ground_nodes:
        super_ground_nodes[node_to_super[g]].append(g)

    ground_pin_transfers: dict[str, float | None] = {}
    for gs, q_from_gnd in zip(ground_supers, q_ground_multipliers):
        g_list = super_ground_nodes[gs]
        if len(g_list) == 1:
            ground_pin_transfers[g_list[0]] = _representable(-q_from_gnd, "ground pin charge transfer")
        else:
            for g in g_list:
                ground_pin_transfers[g] = None

    # Non-switch charge balance at each individual node u:
    # q_from_switches(u) = q_final(u) - q_init(u) - q_from_sources(u)
    # (for non-grounded nodes; a grounded node also receives q_from_ground)
    q_from_src: dict[str, Fraction] = {n: _ZERO for n in problem.node_names}
    for src, q_del in zip(problem.sources, q_sources):
        q_from_src[src.positive_node] += q_del
        q_from_src[src.negative_node] -= q_del

    node_need: dict[str, Fraction] = {
        n: node_q_final[n] - node_q_init[n] - q_from_src[n]
        for n in problem.node_names
    }

    closed_switches = [sw for sw in problem.switches if sw.closed]
    switch_transfers: dict[str, float | None] = {}
    for sw in problem.switches:
        if not sw.closed:
            switch_transfers[sw.switch_id] = 0.0
            continue
        # Test whether removing this closed switch disconnects its supernode into side A and side B
        s_idx = node_to_super[sw.node_a]
        members = super_members[s_idx]
        sw_adj: dict[str, list[str]] = {m: [] for m in members}
        for other in closed_switches:
            if other is sw:
                continue
            if node_to_super[other.node_a] == s_idx:
                sw_adj[other.node_a].append(other.node_b)
                sw_adj[other.node_b].append(other.node_a)
        side_a: set[str] = {sw.node_a}
        queue = deque([sw.node_a])
        while queue:
            cur = queue.popleft()
            for nxt in sw_adj[cur]:
                if nxt not in side_a:
                    side_a.add(nxt)
                    queue.append(nxt)
        if sw.node_b in side_a:
            # Switch lies on a closed-switch cycle -> circulating charge is indeterminate
            switch_transfers[sw.switch_id] = None
            continue
        side_b = set(members) - side_a
        gnd_a = bool(side_a & ground_nodes_set)
        gnd_b = bool(side_b & ground_nodes_set)
        if gnd_a and gnd_b:
            # Parallel earth return connects both sides -> split between switch and earth is indeterminate
            switch_transfers[sw.switch_id] = None
        elif not gnd_a:
            # Net charge flowing OUT of side_a into side_b through sw equals -sum(node_need[u] for u in side_a)
            q_ab = -sum((node_need[u] for u in side_a), _ZERO)
            switch_transfers[sw.switch_id] = _representable(q_ab, "switch charge transfer")
        else:
            # Net charge flowing INTO side_b from side_a through sw equals +sum(node_need[u] for u in side_b)
            q_ab = sum((node_need[u] for u in side_b), _ZERO)
            switch_transfers[sw.switch_id] = _representable(q_ab, "switch charge transfer")

    return switch_transfers, ground_pin_transfers


def _solve_network_core(
    problem: CapacitiveNetworkProblem,
    *,
    cap_init_override: Mapping[str, Fraction] | None = None,
    block_init_override: Mapping[str, tuple[Fraction, ...]] | None = None,
    initial_energy_override: Fraction | None = None,
    reversible: bool = False,
) -> CapacitiveNetworkSolution:
    nodes = problem.node_names
    node_to_super, super_members = _merge_switches(nodes, problem.switches)
    n_super = len(super_members)

    # Assemble exact rational capacitance matrix C and adjacency for connected-component analysis
    c_mat = [[_ZERO] * n_super for _ in range(n_super)]
    adj: list[set[int]] = [set() for _ in range(n_super)]
    q_init = [_ZERO] * n_super
    node_q_init: dict[str, Fraction] = {n: _ZERO for n in nodes}

    # Track whether initial stored electrostatic energy is fully well-defined
    has_raw_node_q = any(q != 0.0 for q in problem.node_initial_charges_c.values())
    initial_energy_exact = _ZERO

    for name, q_val in problem.node_initial_charges_c.items():
        qf = Fraction(q_val)
        q_init[node_to_super[name]] += qf
        node_q_init[name] += qf

    def add_cap_edge(u: int, v: int, cap: Fraction) -> None:
        if u == v:
            return
        c_mat[u][u] += cap
        c_mat[v][v] += cap
        c_mat[u][v] -= cap
        c_mat[v][u] -= cap
        adj[u].add(v)
        adj[v].add(u)

    # Two-terminal capacitors
    for cap in problem.capacitors:
        c_val = Fraction(cap.capacitance_f)
        ua = node_to_super[cap.node_a]
        ub = node_to_super[cap.node_b]
        add_cap_edge(ua, ub, c_val)
        q0 = cap_init_override[cap.branch_id] if cap_init_override is not None else Fraction(cap.initial_charge_c)
        if q0 != _ZERO:
            q_init[ua] += q0
            q_init[ub] -= q0
            node_q_init[cap.node_a] += q0
            node_q_init[cap.node_b] -= q0
            initial_energy_exact += (q0 * q0) / (2 * c_val)

    # Coupled physical stack blocks
    block_couplings: dict[str, _Coupling] = {}
    for block in problem.blocks:
        coupling = _block_coupling(block)
        block_couplings[block.block_id] = coupling
        ids = block.stack.plate_ids if isinstance(block.stack, PlanarStackProblem) else block.stack.conductor_ids
        term_nodes = [block.terminal_nodes[cid] for cid in ids]
        term_supers = [node_to_super[n] for n in term_nodes]
        inf_super = node_to_super[block.infinity_node] if block.infinity_node is not None else None

        for i, j, c_edge in coupling.edges():
            u = term_supers[i]
            v = term_supers[j] if j is not None else inf_super
            assert v is not None
            add_cap_edge(u, v, c_edge)

        ov_q = block_init_override[block.block_id] if block_init_override is not None else None
        q_blk, u_blk = _block_initial_energy_and_charges(block, coupling, ov_q)
        initial_energy_exact += u_blk
        for t_node, u_s, q_c in zip(term_nodes, term_supers, q_blk):
            q_init[u_s] += q_c
            node_q_init[t_node] += q_c
        if block.infinity_node is not None and inf_super is not None:
            q_sum = sum(q_blk, _ZERO)
            q_init[inf_super] -= q_sum
            node_q_init[block.infinity_node] -= q_sum

    if initial_energy_override is not None:
        initial_energy_exact = initial_energy_override

    # Voltage sources also link supernodes into electrical components
    for src in problem.sources:
        up = node_to_super[src.positive_node]
        un = node_to_super[src.negative_node]
        if up == un:
            if src.voltage_v != 0.0:
                raise UnsupportedProblem(
                    f"voltage source {src.source_id!r} is shorted by closed switches"
                )
            raise UnsupportedProblem(
                f"redundant zero-resistance loop at zero-volt source {src.source_id!r}"
            )
        adj[up].add(un)
        adj[un].add(up)

    # Deduplicate ground pins on identical supernodes
    ground_supers: list[int] = []
    ground_set: set[int] = set()
    for g in problem.ground_nodes:
        gs = node_to_super[g]
        if gs not in ground_set:
            ground_set.add(gs)
            ground_supers.append(gs)

    # Partition supernodes into connected components of (capacitances U voltage sources)
    visited = [False] * n_super
    components: list[list[int]] = []
    for s_idx in range(n_super):
        if visited[s_idx]:
            continue
        comp: list[int] = []
        queue = deque([s_idx])
        visited[s_idx] = True
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
        components.append(comp)

    ref_super = (
        node_to_super[problem.voltage_reference_node]
        if problem.voltage_reference_node is not None
        else None
    )
    gauge_supers: list[int] = []
    for comp in components:
        comp_set = set(comp)
        has_ground = bool(comp_set & ground_set)
        has_ref = ref_super is not None and ref_super in comp_set
        if has_ground and has_ref:
            raise UnsupportedProblem(
                "voltage_reference_node is redundant when its subnetwork is already grounded"
            )
        if not has_ground:
            if not has_ref:
                sample_node = super_members[comp[0]][0]
                raise UnsupportedProblem(
                    f"floating subnetwork containing node {sample_node!r} requires a ground node "
                    "or voltage_reference_node"
                )
            # A purely floating component with no ground path must be charge-neutral overall
            comp_q = sum((q_init[i] for i in comp), _ZERO)
            if comp_q != _ZERO:
                # Accept decimal-spelling neutrality for directly authored node_initial_charges_c
                if (
                    cap_init_override is None
                    and block_init_override is None
                    and has_raw_node_q
                ):
                    comp_nodes = {n for i in comp for n in super_members[i]}
                    raw_vals = [problem.node_initial_charges_c[n] for n in comp_nodes if n in problem.node_initial_charges_c]
                    if raw_vals and sum((Fraction(str(v)) for v in raw_vals), _ZERO) == _ZERO:
                        for i in comp:
                            raw_i = sum(
                                (Fraction(str(problem.node_initial_charges_c[n]))
                                 for n in super_members[i]
                                 if n in problem.node_initial_charges_c),
                                _ZERO,
                            )
                            bin_i = sum(
                                (Fraction(problem.node_initial_charges_c[n])
                                 for n in super_members[i]
                                 if n in problem.node_initial_charges_c),
                                _ZERO,
                            )
                            q_init[i] += raw_i - bin_i
                            for n in super_members[i]:
                                if n in problem.node_initial_charges_c:
                                    node_q_init[n] += (
                                        Fraction(str(problem.node_initial_charges_c[n]))
                                        - Fraction(problem.node_initial_charges_c[n])
                                    )
                        comp_q = sum((q_init[i] for i in comp), _ZERO)
                if comp_q != _ZERO:
                    raise UnsupportedProblem(
                        "floating subnetwork has nonzero net charge with no capacitance to ground/infinity"
                    )
            assert ref_super is not None
            gauge_supers.append(ref_super)

    # Assemble constraint rows B*V = v_rhs: [ground pins, gauge pins, voltage sources]
    b_rows: list[list[Fraction]] = []
    v_rhs: list[Fraction] = []
    n_ground_rows = len(ground_supers)
    for gs in ground_supers:
        row = [_ZERO] * n_super
        row[gs] = _ONE
        b_rows.append(row)
        v_rhs.append(_ZERO)

    n_gauge_rows = len(gauge_supers)
    for rs in gauge_supers:
        row = [_ZERO] * n_super
        row[rs] = _ONE
        b_rows.append(row)
        v_rhs.append(_ZERO)

    for src in problem.sources:
        row = [_ZERO] * n_super
        row[node_to_super[src.positive_node]] = _ONE
        row[node_to_super[src.negative_node]] = -_ONE
        b_rows.append(row)
        v_rhs.append(Fraction(src.voltage_v))

    _check_constraint_rows(b_rows, v_rhs)

    # Build exact symmetric MNA saddle-point matrix:
    #   [ C   -B^T ] [ V ]   [ q_init ]
    #   [ B    0   ] [ q ] = [ v_rhs  ]
    n_const = len(b_rows)
    dim = n_super + n_const
    mna = [[_ZERO] * dim for _ in range(dim)]
    rhs = [_ZERO] * dim
    for i in range(n_super):
        for j in range(n_super):
            mna[i][j] = c_mat[i][j]
        rhs[i] = q_init[i]
    for k in range(n_const):
        for j in range(n_super):
            val = b_rows[k][j]
            if val != _ZERO:
                mna[j][n_super + k] = -val
                mna[n_super + k][j] = val
        rhs[n_super + k] = v_rhs[k]

    sol_vec = _solve_linear(mna, rhs, exact=True)
    v_super = tuple(sol_vec[:n_super])
    q_multipliers = tuple(sol_vec[n_super:])

    # Ground and gauge multipliers
    q_from_ground = sum(q_multipliers[:n_ground_rows], _ZERO)
    q_to_ground = -q_from_ground
    for g_idx in range(n_gauge_rows):
        if q_multipliers[n_ground_rows + g_idx] != _ZERO:
            raise UnsupportedProblem("voltage reference gauge carried nonzero charge; subnetwork is inconsistent")
    q_sources = q_multipliers[n_ground_rows + n_gauge_rows:]

    # Map back to individual node potentials and exact node net charges
    node_v_exact: dict[str, Fraction] = {n: v_super[node_to_super[n]] for n in nodes}
    node_q_exact: dict[str, Fraction] = {n: _ZERO for n in nodes}

    cap_results: list[CapacitorBranchResult] = []
    cap_charges_exact: dict[str, Fraction] = {}
    violations: list[str] = []
    final_energy_exact = _ZERO

    for cap in problem.capacitors:
        c_val = Fraction(cap.capacitance_f)
        dv = node_v_exact[cap.node_a] - node_v_exact[cap.node_b]
        q_c = c_val * dv
        u_c = (c_val * dv * dv) / 2
        final_energy_exact += u_c
        cap_charges_exact[cap.branch_id] = q_c
        node_q_exact[cap.node_a] += q_c
        node_q_exact[cap.node_b] -= q_c

        if cap.breakdown_voltage_v is not None:
            v_max = Fraction(cap.breakdown_voltage_v)
            margin = v_max - abs(dv)
            exceeds = abs(dv) > v_max
            if exceeds:
                violations.append(cap.branch_id)
            try:
                margin_f = float(margin)
            except OverflowError as exc:
                raise UnsupportedProblem("breakdown margin outside the binary64 range") from exc
            if margin < _ZERO and margin_f == 0.0:
                margin_f = -ulp(0.0)
        else:
            margin_f = None
            exceeds = False

        cap_results.append(CapacitorBranchResult(
            cap.branch_id,
            cap.node_a,
            cap.node_b,
            cap.capacitance_f,
            _representable(dv, "capacitor voltage"),
            _representable(q_c, "capacitor charge"),
            _representable(u_c, "capacitor energy"),
            cap.breakdown_voltage_v,
            margin_f,
            exceeds,
        ))

    def _exact_constraint(vf: float, ve: Fraction, qf: float, qe: Fraction):
        if Fraction(vf) == ve:
            return FixedPotential(vf)
        if Fraction(qf) == qe:
            return FixedNetCharge(qf)
        return Floating()

    def _choose_planar_reference(
        v_blk: tuple[Fraction, ...],
        v_floats: tuple[float, ...],
    ) -> tuple[int, float]:
        """Pick a (plate_index, binary64 gauge) so every shifted plate potential is representable."""
        v_mid = (min(v_blk) + max(v_blk)) / 2
        max_steps = 2 * len(v_blk) + 2

        def _check_cand(vp: Fraction, cand: float) -> int:
            """Return 0 if valid, +1 if positive overflow, -1 if negative overflow, 2 if underflow."""
            cand_f = Fraction(cand)
            has_underflow = False
            for ve in v_blk:
                shifted = ve - vp + cand_f
                try:
                    sf = float(shifted)
                except OverflowError:
                    return 1 if shifted > _ZERO else -1
                if sf == 0.0 and shifted != _ZERO:
                    has_underflow = True
            return 2 if has_underflow else 0

        for p_idx, (vp, vp_float) in enumerate(zip(v_blk, v_floats)):
            ref_mid_exact = vp - v_mid
            try:
                ref_mid: float | None = float(ref_mid_exact)
            except OverflowError:
                ref_mid = None

            quick: list[float] = [0.0, vp_float]
            if ref_mid is not None:
                quick.insert(1, ref_mid)
            seen: set[float] = set()
            for cand in quick:
                if cand in seen or not isfinite(cand):
                    continue
                seen.add(cand)
                if _check_cand(vp, cand) == 0:
                    return p_idx, cand

            if ref_mid is not None:
                # Each plate's closed underflow interval [-2^-1075, +2^-1075] blocks at most 2 binary64
                # floats, so stepping up to 2*n + 2 ULPs outward from ref_mid in each direction is
                # guaranteed to hit a valid binary64 gauge whenever one exists on this plate.
                for target, stop_code in ((float("inf"), 1), (float("-inf"), -1)):
                    cur = ref_mid
                    for _ in range(max_steps):
                        cur = nextafter(cur, target)
                        if not isfinite(cur):
                            break
                        if cur in seen:
                            continue
                        seen.add(cur)
                        status = _check_cand(vp, cur)
                        if status == 0:
                            return p_idx, cur
                        if status == stop_code:
                            break
        raise UnsupportedProblem("planar stack voltage span outside the binary64 reference range")

    stack_results: dict[str, PlanarStackSolution | SphericalStackSolution | CylindricalStackSolution] = {}
    block_charges_exact: dict[str, tuple[Fraction, ...]] = {}
    for block in problem.blocks:
        stack = block.stack
        if isinstance(stack, PlanarStackProblem):
            v_blk = tuple(node_v_exact[block.terminal_nodes[pid]] for pid in stack.plate_ids)
            raw_blk = _solve_planar_stack(stack, fixed_voltages=v_blk)
            q_blk = raw_blk._state.charges
            v_floats = tuple(_representable(v, "plate potential") for v in v_blk)
            q_floats = tuple(_representable(q, "plate charge") for q in q_blk)
            solved_groups = tuple(
                ConductorGroup((pid,), _exact_constraint(vf, ve, qf, qe))
                for pid, vf, ve, qf, qe in zip(stack.plate_ids, v_floats, v_blk, q_floats, q_blk)
            )
            has_fixed_v = any(type(g.constraint) is FixedPotential for g in solved_groups)
            if not has_fixed_v:
                # No plate has a lossless binary64 potential: choose a (plate, binary64 gauge)
                # whose shifted potentials stay representable (no overflow or nonzero underflow),
                # and mark that plate Floating so standalone re-solve refuses rather than shifting potentials.
                ref_idx, ref_f = _choose_planar_reference(v_blk, v_floats)
                solved_groups = tuple(
                    ConductorGroup((stack.plate_ids[i],), Floating()) if i == ref_idx else g
                    for i, g in enumerate(solved_groups)
                )
                v_ref = PlanarVoltageReference(stack.plate_ids[ref_idx], ref_f)
            else:
                v_ref = None
            solved_stack = replace(
                stack,
                groups=solved_groups,
                voltage_reference=v_ref,
            )
            sol_blk = _solve_planar_stack(solved_stack, fixed_voltages=v_blk)
            for pid, q_p in zip(stack.plate_ids, q_blk):
                node_q_exact[block.terminal_nodes[pid]] += q_p
        elif isinstance(stack, CylindricalStackProblem):
            v_blk = tuple(node_v_exact[block.terminal_nodes[cid]] for cid in stack.conductor_ids)
            raw_blk = _solve_cylindrical_stack(stack, fixed_voltages=v_blk)
            q_blk = raw_blk._state.charges
            v_floats = tuple(_representable(v, "conductor potential") for v in v_blk)
            q_floats = tuple(_representable(q, "conductor charge") for q in q_blk)
            solved_groups = tuple(
                ConductorGroup((cid,), _exact_constraint(vf, ve, qf, qe))
                for cid, vf, ve, qf, qe in zip(stack.conductor_ids, v_floats, v_blk, q_floats, q_blk)
            )
            has_fixed_v = any(type(g.constraint) is FixedPotential for g in solved_groups)
            if not has_fixed_v:
                ref_idx, ref_f = _choose_planar_reference(v_blk, v_floats)
                solved_groups = tuple(
                    ConductorGroup((stack.conductor_ids[i],), Floating()) if i == ref_idx else g
                    for i, g in enumerate(solved_groups)
                )
                v_ref_c = CylindricalVoltageReference(stack.conductor_ids[ref_idx], ref_f)
            else:
                v_ref_c = None
            solved_stack = replace(
                stack,
                groups=solved_groups,
                voltage_reference=v_ref_c,
            )
            sol_blk = _solve_cylindrical_stack(solved_stack, fixed_voltages=v_blk)
            for cid, q_c in zip(stack.conductor_ids, q_blk):
                node_q_exact[block.terminal_nodes[cid]] += q_c
            for v_id in sol_blk.breakdown_violations:
                violations.append(f"{block.block_id}:{v_id}")
        else:
            assert block.infinity_node is not None
            v_inf = node_v_exact[block.infinity_node]
            v_blk = tuple(node_v_exact[block.terminal_nodes[cid]] - v_inf for cid in stack.conductor_ids)
            raw_blk = _solve_spherical_stack(stack, fixed_voltages=v_blk)
            q_blk = raw_blk._state.charges
            v_floats = tuple(_representable(v, "conductor potential") for v in v_blk)
            q_floats = tuple(_representable(q, "conductor charge") for q in q_blk)
            solved_groups = tuple(
                ConductorGroup((cid,), _exact_constraint(vf, ve, qf, qe))
                for cid, vf, ve, qf, qe in zip(stack.conductor_ids, v_floats, v_blk, q_floats, q_blk)
            )
            solved_stack = replace(stack, groups=solved_groups)
            sol_blk = _solve_spherical_stack(solved_stack, fixed_voltages=v_blk)
            for cid, q_c in zip(stack.conductor_ids, q_blk):
                node_q_exact[block.terminal_nodes[cid]] += q_c
            node_q_exact[block.infinity_node] -= sum(q_blk, _ZERO)
        stack_results[block.block_id] = sol_blk
        block_charges_exact[block.block_id] = q_blk
        final_energy_exact += sol_blk._state.energy

    source_results: list[VoltageSourceResult] = []
    total_work_exact = _ZERO
    for src, q_del in zip(problem.sources, q_sources):
        w_src = Fraction(src.voltage_v) * q_del
        total_work_exact += w_src
        source_results.append(VoltageSourceResult(
            src.source_id,
            src.positive_node,
            src.negative_node,
            src.voltage_v,
            _representable(q_del, "source charge delivered"),
            _representable(w_src, "source work"),
        ))

    switch_transfers, ground_pin_transfers = _compute_switch_and_ground_transfers(
        problem,
        node_to_super,
        super_members,
        ground_supers,
        q_multipliers[:n_ground_rows],
        node_q_init,
        node_q_exact,
        q_sources,
    )

    if has_raw_node_q and initial_energy_override is None:
        init_u_exact: Fraction | None = None
        init_u_f = None
        dissipated_exact: Fraction | None = None
        dissipated_f = None
    elif reversible:
        init_u_exact = initial_energy_exact
        init_u_f = _representable(initial_energy_exact, "initial field energy")
        dissipated_exact = None
        dissipated_f = None
    else:
        init_u_exact = initial_energy_exact
        init_u_f = _representable(initial_energy_exact, "initial field energy")
        dissipated_exact = total_work_exact - (final_energy_exact - initial_energy_exact)
        dissipated_f = _representable(dissipated_exact, "dissipated energy")

    return CapacitiveNetworkSolution(
        problem=problem,
        node_potentials_v=MappingProxyType(
            {n: _representable(v, "node potential") for n, v in node_v_exact.items()}
        ),
        node_net_charges_c=MappingProxyType(
            {n: _representable(q, "node net charge") for n, q in node_q_exact.items()}
        ),
        capacitor_results=tuple(cap_results),
        stack_results=MappingProxyType(stack_results),
        source_results=tuple(source_results),
        switch_charge_transfers_c=MappingProxyType(switch_transfers),
        ground_pin_transfers_c=MappingProxyType(ground_pin_transfers),
        charge_delivered_to_ground_c=_representable(q_to_ground, "ground charge transfer"),
        initial_field_energy_j=init_u_f,
        final_field_energy_j=_representable(final_energy_exact, "final field energy"),
        total_supply_work_j=_representable(total_work_exact, "total supply work"),
        energy_dissipated_j=dissipated_f,
        breakdown_violations=tuple(violations),
        _node_voltages_exact=MappingProxyType(node_v_exact),
        _node_charges_exact=MappingProxyType(node_q_exact),
        _cap_charges_exact=MappingProxyType(cap_charges_exact),
        _block_charges_exact=MappingProxyType(block_charges_exact),
        _initial_energy_exact=init_u_exact,
        _final_energy_exact=final_energy_exact,
        _total_supply_work_exact=total_work_exact,
        _dissipated_energy_exact=dissipated_exact,
    )


def solve_capacitive_network(problem: CapacitiveNetworkProblem) -> CapacitiveNetworkSolution:
    """Solve one static capacitive network equilibrium via exact rational MNA."""
    if type(problem) is not CapacitiveNetworkProblem:
        raise UnsupportedProblem("expected a CapacitiveNetworkProblem")
    return _solve_network_core(problem)


def _passive_unit_excitation_exact(
    problem: CapacitiveNetworkProblem, node_a: str, node_b: str
) -> tuple[dict[str, Fraction] | None, Fraction, tuple[str, ...], str | None]:
    """Solve a unit 1 V passive excitation purely in exact Fraction arithmetic without binary64 rounding."""
    if type(problem) is not CapacitiveNetworkProblem:
        raise UnsupportedProblem("expected a CapacitiveNetworkProblem")
    _validate_node_name(node_a, "node_a")
    _validate_node_name(node_b, "node_b")
    if node_a == node_b:
        raise ValueError("terminal nodes must be distinct")
    known = set(problem.node_names)
    if node_a not in known:
        raise ValueError(f"unknown terminal node {node_a!r}")
    if node_b not in known:
        raise ValueError(f"unknown terminal node {node_b!r}")
    if problem.sources:
        raise UnsupportedProblem("passive terminal characterization requires a network without active voltage sources")
    if problem.ground_nodes:
        gnd_set = set(problem.ground_nodes)
        if node_a in gnd_set and node_b in gnd_set:
            raise UnsupportedProblem("both terminal nodes are grounded; equivalent capacitance is unbounded")
        if not (gnd_set <= {node_a} or gnd_set <= {node_b}):
            raise UnsupportedProblem(
                "passive terminal characterization refuses extra grounded nodes outside (node_a, node_b); "
                "remove extra ground_nodes or measure relative to the grounded node"
            )

    nodes = problem.node_names
    node_to_super, super_members = _merge_switches(nodes, problem.switches)
    sa, sb = node_to_super[node_a], node_to_super[node_b]
    if sa == sb:
        raise UnsupportedProblem("terminals are shorted together by closed switches; equivalent capacitance is unbounded")

    n_super = len(super_members)
    c_mat = [[_ZERO] * n_super for _ in range(n_super)]
    adj: list[set[int]] = [set() for _ in range(n_super)]

    def add_cap_edge(u: int, v: int, cap: Fraction) -> None:
        if u == v:
            return
        c_mat[u][u] += cap
        c_mat[v][v] += cap
        c_mat[u][v] -= cap
        c_mat[v][u] -= cap
        adj[u].add(v)
        adj[v].add(u)

    for cap in problem.capacitors:
        add_cap_edge(node_to_super[cap.node_a], node_to_super[cap.node_b], Fraction(cap.capacitance_f))
    for block in problem.blocks:
        coupling = _block_coupling(block)
        ids = block.stack.plate_ids if isinstance(block.stack, PlanarStackProblem) else block.stack.conductor_ids
        term_supers = [node_to_super[block.terminal_nodes[cid]] for cid in ids]
        inf_super = node_to_super[block.infinity_node] if block.infinity_node is not None else None
        for i, j, c_edge in coupling.edges():
            u = term_supers[i]
            v = term_supers[j] if j is not None else inf_super
            assert v is not None
            add_cap_edge(u, v, c_edge)

    visited = [False] * n_super
    comp_of = [-1] * n_super
    comp_rep: list[str] = []
    for s_idx in range(n_super):
        if visited[s_idx]:
            continue
        cid = len(comp_rep)
        comp_rep.append(super_members[s_idx][0])
        queue = deque([s_idx])
        visited[s_idx] = True
        while queue:
            cur = queue.popleft()
            comp_of[cur] = cid
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)

    active_comp = comp_of[sa]
    ref_node = problem.voltage_reference_node
    ref_comp = comp_of[node_to_super[ref_node]] if ref_node is not None else None

    if problem.ground_nodes:
        anchor = node_a if node_a in problem.ground_nodes else node_b
        if ref_node is not None and ref_comp == comp_of[node_to_super[anchor]]:
            raise UnsupportedProblem(
                "voltage_reference_node is redundant when its subnetwork is already grounded"
            )
        verify_ref: str | None = ref_node
        grounds = [anchor]
        for cid, rep_node in enumerate(comp_rep):
            if cid != comp_of[node_to_super[anchor]] and cid != ref_comp:
                grounds.append(rep_node)
    elif ref_node is not None and ref_comp == active_comp:
        verify_ref = ref_node
        grounds = [rep_node for cid, rep_node in enumerate(comp_rep) if cid != active_comp]
    elif ref_node is not None:
        verify_ref = ref_node
        grounds = [node_b]
        for cid, rep_node in enumerate(comp_rep):
            if cid != comp_of[sb] and cid != ref_comp:
                grounds.append(rep_node)
    else:
        verify_ref = None
        grounds = [node_b]
        for cid, rep_node in enumerate(comp_rep):
            if cid != comp_of[sb]:
                grounds.append(rep_node)

    if comp_of[sa] != comp_of[sb]:
        return None, _ZERO, tuple(grounds), verify_ref

    # Assemble exact MNA system for V(node_a) - V(node_b) = 1 V with grounds/reference pinned at 0 V
    pin_nodes = list(grounds)
    if verify_ref is not None:
        pin_nodes.append(verify_ref)
    ground_supers: list[int] = []
    seen_gs: set[int] = set()
    for g in pin_nodes:
        gs = node_to_super[g]
        if gs not in seen_gs:
            seen_gs.add(gs)
            ground_supers.append(gs)

    b_rows: list[list[Fraction]] = []
    v_rhs: list[Fraction] = []
    for gs in ground_supers:
        row = [_ZERO] * n_super
        row[gs] = _ONE
        b_rows.append(row)
        v_rhs.append(_ZERO)
    src_row = [_ZERO] * n_super
    src_row[sa] = _ONE
    src_row[sb] = -_ONE
    b_rows.append(src_row)
    v_rhs.append(_ONE)

    n_const = len(b_rows)
    dim = n_super + n_const
    mna = [[_ZERO] * dim for _ in range(dim)]
    rhs = [_ZERO] * dim
    for i in range(n_super):
        for j in range(n_super):
            mna[i][j] = c_mat[i][j]
    for k in range(n_const):
        for j in range(n_super):
            val = b_rows[k][j]
            if val != _ZERO:
                mna[j][n_super + k] = -val
                mna[n_super + k][j] = val
        rhs[n_super + k] = v_rhs[k]

    sol_vec = _solve_linear(mna, rhs, exact=True)
    v_super = tuple(sol_vec[:n_super])
    q_test = sol_vec[n_super + n_const - 1]
    node_v_exact = {n: v_super[node_to_super[n]] for n in nodes}
    # For a 1 V test source on an uncharged passive network, C_eq = Q_test / 1 V exactly.
    return node_v_exact, q_test, tuple(grounds), verify_ref


def equivalent_capacitance_f(problem: CapacitiveNetworkProblem, node_a: str, node_b: str) -> float:
    """Compute exact passive equivalent capacitance (in farads) between ``node_a`` and ``node_b``."""
    _, c_eq_exact, _, _ = _passive_unit_excitation_exact(problem, node_a, node_b)
    return _representable(c_eq_exact, "equivalent capacitance")


def max_safe_terminal_voltage_v(problem: CapacitiveNetworkProblem, node_a: str, node_b: str) -> float:
    """Compute exact maximum safe DC voltage across ``(node_a, node_b)`` for an uncharged passive network.

    Returns the largest binary64 float ``<=`` the exact rational breakdown limit that solves
    cleanly within binary64 without triggering any capacitor or coaxial dielectric violation.
    """
    if type(problem) is not CapacitiveNetworkProblem:
        raise UnsupportedProblem("expected a CapacitiveNetworkProblem")
    has_precharge = (
        any(c.initial_charge_c != 0.0 for c in problem.capacitors)
        or any(
            b.initial_charges_c is not None and any(q != 0.0 for q in b.initial_charges_c.values())
            for b in problem.blocks
        )
        or any(q != 0.0 for q in problem.node_initial_charges_c.values())
    )
    if has_precharge:
        raise UnsupportedProblem(
            "max_safe_terminal_voltage_v requires an initially uncharged passive network; "
            "precharged networks have asymmetric +/- breakdown limits"
        )
    node_v_exact, _, grounds, verify_ref = _passive_unit_excitation_exact(problem, node_a, node_b)
    if node_v_exact is None:
        raise UnsupportedProblem("terminals are disconnected; safe terminal voltage is unbounded by the network")
    limits: list[Fraction] = []
    for cap in problem.capacitors:
        if cap.breakdown_voltage_v is None:
            continue
        dv = abs(node_v_exact[cap.node_a] - node_v_exact[cap.node_b])
        if dv > _ZERO:
            limits.append(Fraction(cap.breakdown_voltage_v) / dv)
    for block in problem.blocks:
        if not isinstance(block.stack, CylindricalStackProblem):
            continue
        coupling, gap_sublayers, _len_f, two_pi_eps0_l, *_ = _build_cylindrical_coupling(block.stack)
        v_blk = tuple(node_v_exact[block.terminal_nodes[cid]] for cid in block.stack.conductor_ids)
        _, right_faces = coupling.face_charges(v_blk)
        for g, sublayers in enumerate(gap_sublayers):
            q_enc = abs(right_faces[g])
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
            "no voltage-stressed capacitor between the terminals specifies breakdown_voltage_v"
        )
    v_exact = min(limits)
    if v_exact > Fraction(sys.float_info.max):
        v_float = sys.float_info.max
    else:
        v_float = float(v_exact)
        if Fraction(v_float) > v_exact:
            v_float = nextafter(v_float, 0.0)
        if v_float == 0.0 and v_exact > _ZERO:
            raise UnsupportedProblem("maximum safe terminal voltage outside the binary64 range")

    # Verify the returned safe voltage actually solves cleanly within binary64 without violation.
    zero_caps = tuple(replace(c, initial_charge_c=0.0) for c in problem.capacitors)
    zero_blocks = tuple(replace(b, initial_charges_c=None) for b in problem.blocks)
    verify_prob = CapacitiveNetworkProblem(
        capacitors=zero_caps,
        blocks=zero_blocks,
        sources=(VoltageSource("__m47_safe_verify_source__", node_a, node_b, v_float),),
        switches=problem.switches,
        ground_nodes=grounds,
        voltage_reference_node=verify_ref,
    )
    verify_sol = _solve_network_core(verify_prob)
    for blk_sol in verify_sol.stack_results.values():
        if isinstance(blk_sol, CylindricalStackSolution):
            _ = blk_sol.field_energy_j
            _ = blk_sol.field_energy_per_length_j_per_m
    if verify_sol.breakdown_violations:
        raise UnsupportedProblem("maximum safe terminal voltage could not be certified without breakdown")
    return v_float


def switch_capacitive_network(
    before: CapacitiveNetworkSolution,
    *,
    switches: tuple[IdealSwitch, ...] | None = None,
    sources: tuple[VoltageSource, ...] | None = None,
    ground_nodes: tuple[str, ...] | None = None,
    voltage_reference_node: str | None | object = _UNSET,
) -> NetworkSwitchResult:
    """Transition a solved capacitive network to a new switch/source/ground configuration.

    Conserves exact rational charges across every floating island and reports exact per-battery
    work, ground charge transfer, field-energy change, and heat dissipated (``>= 0``).
    """
    if type(before) is not CapacitiveNetworkSolution:
        raise UnsupportedProblem("switch_capacitive_network requires a CapacitiveNetworkSolution")

    base = before.problem
    next_switches = base.switches if switches is None else tuple(switches)
    next_sources = base.sources if sources is None else tuple(sources)
    next_grounds = base.ground_nodes if ground_nodes is None else tuple(ground_nodes)
    next_ref = base.voltage_reference_node if voltage_reference_node is _UNSET else voltage_reference_node

    # Carry forward solved capacitor & block charges cleanly into problem metadata too
    next_caps = tuple(
        replace(c, initial_charge_c=before.capacitor_result(c.branch_id).charge_c)
        for c in base.capacitors
    )
    next_blocks = tuple(
        replace(
            b,
            initial_charges_c={
                cid: float(q)
                for cid, q in zip(
                    b.stack.plate_ids if isinstance(b.stack, PlanarStackProblem) else b.stack.conductor_ids,
                    before._block_charges_exact[b.block_id],
                )
            },
        )
        for b in base.blocks
    )
    after_problem = CapacitiveNetworkProblem(
        capacitors=next_caps,
        blocks=next_blocks,
        sources=next_sources,
        switches=next_switches,
        ground_nodes=next_grounds,
        node_initial_charges_c={},
        voltage_reference_node=next_ref,
    )
    after = _solve_network_core(
        after_problem,
        cap_init_override=before._cap_charges_exact,
        block_init_override=before._block_charges_exact,
        initial_energy_override=before._final_energy_exact,
    )

    all_nodes = tuple(dict.fromkeys((*base.node_names, *after_problem.node_names)))
    delta_q = {
        n: _representable(
            after._node_charges_exact.get(n, _ZERO) - before._node_charges_exact.get(n, _ZERO),
            "node charge transfer",
        )
        for n in all_nodes
    }
    u_i = before._final_energy_exact
    u_f = after._final_energy_exact
    du = u_f - u_i
    assert after.energy_dissipated_j is not None
    return NetworkSwitchResult(
        before=before,
        after=after,
        node_delta_q_c=MappingProxyType(delta_q),
        source_transfers=after.source_results,
        switch_charge_transfers_c=after.switch_charge_transfers_c,
        ground_pin_transfers_c=after.ground_pin_transfers_c,
        charge_delivered_to_ground_c=after.charge_delivered_to_ground_c,
        initial_field_energy_j=_representable(u_i, "initial field energy"),
        final_field_energy_j=_representable(u_f, "final field energy"),
        delta_field_energy_j=_representable(du, "delta field energy"),
        total_supply_work_j=after.total_supply_work_j,
        energy_dissipated_j=after.energy_dissipated_j,
        breakdown_violations=after.breakdown_violations,
    )


def _same_network_topology(before: CapacitiveNetworkProblem, after: CapacitiveNetworkProblem) -> bool:
    """Verify unchanged branches/blocks, switch supernodes, grounds, and constant battery constraints."""
    if tuple(c.branch_id for c in before.capacitors) != tuple(c.branch_id for c in after.capacitors):
        return False
    for cb, ca in zip(before.capacitors, after.capacitors):
        if (cb.node_a, cb.node_b) != (ca.node_a, ca.node_b):
            return False
    if tuple(b.block_id for b in before.blocks) != tuple(b.block_id for b in after.blocks):
        return False
    for bb, ba in zip(before.blocks, after.blocks):
        if type(bb.stack) is not type(ba.stack):
            return False
        if dict(bb.terminal_nodes) != dict(ba.terminal_nodes) or bb.infinity_node != ba.infinity_node:
            return False
    if before.node_names != after.node_names:
        return False
    if any(q != 0.0 for q in after.node_initial_charges_c.values()):
        return False

    map_b, groups_b = _merge_switches(before.node_names, before.switches)
    map_a, groups_a = _merge_switches(after.node_names, after.switches)
    part_b = {frozenset(g) for g in groups_b}
    part_a = {frozenset(g) for g in groups_a}
    if part_b != part_a:
        return False

    gnd_b = {frozenset(groups_b[map_b[g]]) for g in before.ground_nodes}
    gnd_a = {frozenset(groups_a[map_a[g]]) for g in after.ground_nodes}
    if gnd_b != gnd_a:
        return False

    if len(before.sources) != len(after.sources):
        return False
    src_b = {(s.source_id, s.positive_node, s.negative_node, Fraction(s.voltage_v)) for s in before.sources}
    src_a = {(s.source_id, s.positive_node, s.negative_node, Fraction(s.voltage_v)) for s in after.sources}
    return src_b == src_a


def quasistatic_network_transition(
    before: CapacitiveNetworkSolution,
    after_problem: CapacitiveNetworkProblem,
) -> NetworkQuasistaticResult:
    """Compute reversible endpoint work for a quasi-static capacitance/dielectric change.

    Requires unchanged network topology (same capacitor/block terminal wiring, same closed-switch
    supernode partition, same grounded supernodes, and identical constant-voltage batteries).
    Energy balance: ``total_supply_work_j + external_work_j == delta_field_energy_j``,
    ``energy_residual_j == 0.0``.
    """
    if type(before) is not CapacitiveNetworkSolution:
        raise UnsupportedProblem("quasistatic_network_transition requires a CapacitiveNetworkSolution")
    if type(after_problem) is not CapacitiveNetworkProblem:
        raise UnsupportedProblem("quasistatic_network_transition requires a CapacitiveNetworkProblem endpoint")
    if not _same_network_topology(before.problem, after_problem):
        raise UnsupportedProblem(
            "quasistatic_network_transition requires unchanged wiring, switch partition, grounds, and constant batteries; "
            "use switch_capacitive_network for switching"
        )
    for cap in after_problem.capacitors:
        if cap.initial_charge_c != 0.0 and cap.initial_charge_c != before.capacitor_result(cap.branch_id).charge_c:
            raise UnsupportedProblem(
                f"quasistatic_network_transition conserves charges from before; "
                f"omit conflicting initial_charge_c on capacitor {cap.branch_id!r}"
            )
    for blk in after_problem.blocks:
        if blk.initial_charges_c is not None:
            ids = blk.stack.plate_ids if isinstance(blk.stack, PlanarStackProblem) else blk.stack.conductor_ids
            before_q = before._block_charges_exact[blk.block_id]
            for cid, q_ex in zip(ids, before_q):
                if blk.initial_charges_c[cid] != float(q_ex):
                    raise UnsupportedProblem(
                        f"quasistatic_network_transition conserves charges from before; "
                        f"omit conflicting initial_charges_c on block {blk.block_id!r}"
                    )

    after = _solve_network_core(
        after_problem,
        cap_init_override=before._cap_charges_exact,
        block_init_override=before._block_charges_exact,
        initial_energy_override=before._final_energy_exact,
        reversible=True,
    )
    delta_q = {
        n: _representable(after._node_charges_exact[n] - before._node_charges_exact[n], "node charge transfer")
        for n in after_problem.node_names
    }
    u_i = before._final_energy_exact
    u_f = after._final_energy_exact
    du = u_f - u_i
    w_exact = after._total_supply_work_exact
    w_ext = du - w_exact
    return NetworkQuasistaticResult(
        before=before,
        after=after,
        node_delta_q_c=MappingProxyType(delta_q),
        source_transfers=after.source_results,
        switch_charge_transfers_c=after.switch_charge_transfers_c,
        ground_pin_transfers_c=after.ground_pin_transfers_c,
        charge_delivered_to_ground_c=after.charge_delivered_to_ground_c,
        initial_field_energy_j=_representable(u_i, "initial field energy"),
        final_field_energy_j=_representable(u_f, "final field energy"),
        delta_field_energy_j=_representable(du, "delta field energy"),
        total_supply_work_j=after.total_supply_work_j,
        external_work_j=_representable(w_ext, "external work"),
        electrostatic_work_on_agent_j=_representable(-w_ext, "electrostatic work on agent"),
        energy_residual_j=0.0,
        breakdown_violations=after.breakdown_violations,
    )
