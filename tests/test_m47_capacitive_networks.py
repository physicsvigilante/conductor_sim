"""M47 tests: exact rational capacitive networks, switching, breakdown, stack coupling, and reports."""
from __future__ import annotations

import copy
import json
from math import isclose, pi
import re

import pytest

from conductor_sim import (
    CapacitiveNetworkProblem,
    CapacitorBranch,
    ConcentricConductor,
    ConductorGroup,
    CoupledStackBlock,
    DielectricLayer,
    EPSILON_0,
    FixedNetCharge,
    FixedPotential,
    Floating,
    Grounded,
    IdealSwitch,
    PlanarStackProblem,
    PlanarVoltageReference,
    SphericalStackProblem,
    StackPointCharge,
    UnsupportedProblem,
    VoltageSource,
    equivalent_capacitance_f,
    max_safe_terminal_voltage_v,
    quasistatic_network_transition,
    quasistatic_stack_transition,
    render_capacitive_network_html,
    sample_capacitive_network_view,
    solve_capacitive_network,
    solve_planar_stack,
    solve_spherical_stack,
    switch_capacitive_network,
    switch_conductor_stack,
    write_capacitive_network_html,
)


# ---------------------------------------------------------------------------
# 1. Exact equivalent capacitance: unbalanced Wheatstone bridge & 12-edge cube
# ---------------------------------------------------------------------------


def test_m47_unbalanced_wheatstone_bridge_matches_star_delta_formula():
    c1, c2, c3, c4, c5 = 2e-6, 3e-6, 5e-6, 7e-6, 11e-6
    prob = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "A", "M", c1),
            CapacitorBranch("C2", "A", "N", c2),
            CapacitorBranch("C3", "M", "B", c3),
            CapacitorBranch("C4", "N", "B", c4),
            CapacitorBranch("C5", "M", "N", c5),
        )
    )
    c_eq = equivalent_capacitance_f(prob, "A", "B")
    # Independent analytical formula for 5-capacitor Wheatstone bridge between A and B:
    # C_eq = [c5*(c1+c2)*(c3+c4) + c1*c3*(c2+c4) + c2*c4*(c1+c3)] / [c5*(c1+c2+c3+c4) + (c1+c3)*(c2+c4)]
    num = c5 * (c1 + c2) * (c3 + c4) + c1 * c3 * (c2 + c4) + c2 * c4 * (c1 + c3)
    den = c5 * (c1 + c2 + c3 + c4) + (c1 + c3) * (c2 + c4)
    assert isclose(c_eq, num / den, rel_tol=1e-13)
    # Symmetry: C_eq(A, B) == C_eq(B, A)
    assert isclose(equivalent_capacitance_f(prob, "B", "A"), c_eq, rel_tol=1e-14)


def test_m47_capacitor_cube_body_face_and_edge_equivalents():
    """Classic JEE 12-capacitor cube: body diagonal 6/5 C, face diagonal 4/3 C, adjacent edge 12/7 C."""
    c_edge = 5e-6
    edges = [
        ("000", "100"), ("000", "010"), ("000", "001"),
        ("100", "110"), ("100", "101"),
        ("010", "110"), ("010", "011"),
        ("001", "101"), ("001", "011"),
        ("110", "111"), ("101", "111"), ("011", "111"),
    ]
    cube = CapacitiveNetworkProblem(
        capacitors=tuple(
            CapacitorBranch(f"E{i}", u, v, c_edge) for i, (u, v) in enumerate(edges)
        )
    )
    assert isclose(equivalent_capacitance_f(cube, "000", "111"), (6.0 / 5.0) * c_edge, rel_tol=1e-13)
    assert isclose(equivalent_capacitance_f(cube, "000", "110"), (4.0 / 3.0) * c_edge, rel_tol=1e-13)
    assert isclose(equivalent_capacitance_f(cube, "000", "100"), (12.0 / 7.0) * c_edge, rel_tol=1e-13)


# ---------------------------------------------------------------------------
# 2. Dielectric breakdown limits & max safe terminal voltage
# ---------------------------------------------------------------------------


def test_m47_dielectric_breakdown_max_safe_voltage_and_violation_reporting():
    # C1 = 2 uF (Vmax = 100 V) in series with parallel (C2 = 3 uF Vmax=60 V, C3 = 1 uF Vmax=50 V)
    # Parallel C23 = 4 uF. Under applied V: V_C1 = (4/6) V = 2/3 V, V_C23 = (2/6) V = 1/3 V.
    # Limits: C1 -> 100 / (2/3) = 150 V; C2 -> 60 / (1/3) = 180 V; C3 -> 50 / (1/3) = 150 V.
    # Tightening C3 Vmax to 40 V makes C3 limit = 120 V!
    prob = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "in", "mid", 2e-6, breakdown_voltage_v=100.0),
            CapacitorBranch("C2", "mid", "gnd", 3e-6, breakdown_voltage_v=60.0),
            CapacitorBranch("C3", "mid", "gnd", 1e-6, breakdown_voltage_v=40.0),
        )
    )
    v_safe = max_safe_terminal_voltage_v(prob, "in", "gnd")
    assert isclose(v_safe, 120.0, rel_tol=1e-13)

    sol_ok = solve_capacitive_network(
        CapacitiveNetworkProblem(
            capacitors=prob.capacitors,
            sources=(VoltageSource("V", "in", "gnd", 120.0),),
            ground_nodes=("gnd",),
        )
    )
    assert sol_ok.breakdown_violations == ()
    assert isclose(sol_ok.capacitor_result("C3").breakdown_margin_v, 0.0, abs_tol=1e-14)

    sol_bad = solve_capacitive_network(
        CapacitiveNetworkProblem(
            capacitors=prob.capacitors,
            sources=(VoltageSource("V", "in", "gnd", 135.0),),
            ground_nodes=("gnd",),
        )
    )
    assert sol_bad.breakdown_violations == ("C3",)
    assert sol_bad.capacitor_result("C3").exceeds_breakdown is True
    assert isclose(sol_bad.capacitor_result("C3").breakdown_margin_v, -5.0, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 3. Floating batteries, reversed-polarity switching, shorting & multi-stage heat
# ---------------------------------------------------------------------------


def test_m47_floating_battery_and_multi_stage_switching_energy_ledger():
    # Stage 0: C1 = 4 uF charged by floating battery V1 = 12 V (between a and b),
    # C2 = 6 uF initially uncharged between c and d; switches S1(a-c), S2(b-d) OPEN.
    # Ground b and d so both sides are referenced before closing switches.
    c1, c2 = 4e-6, 6e-6
    v1 = 12.0
    p0 = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "a", "b", c1),
            CapacitorBranch("C2", "c", "d", c2),
        ),
        sources=(VoltageSource("B1", "a", "b", v1),),
        switches=(
            IdealSwitch("S1", "a", "c", closed=False),
            IdealSwitch("S2", "b", "d", closed=False),
        ),
        ground_nodes=("b", "d"),
    )
    s0 = solve_capacitive_network(p0)
    assert isclose(s0.capacitor_result("C1").charge_c, c1 * v1, rel_tol=1e-13)
    assert isclose(s0.capacitor_result("C2").charge_c, 0.0, abs_tol=1e-24)
    assert isclose(s0.total_supply_work_j, c1 * v1**2, rel_tol=1e-13)
    assert isclose(s0.energy_dissipated_j, 0.5 * c1 * v1**2, rel_tol=1e-13)

    # Stage 1: Disconnect B1, remove ground (completely floating!), close S1 and S2,
    # set pure gauge voltage_reference_node="b". Charge Q0 = c1*v1 shares between C1 and C2.
    sw1 = switch_capacitive_network(
        s0,
        sources=(),
        switches=(
            IdealSwitch("S1", "a", "c", closed=True),
            IdealSwitch("S2", "b", "d", closed=True),
        ),
        ground_nodes=(),
        voltage_reference_node="b",
    )
    v_common = (c1 * v1) / (c1 + c2)  # 48 uC / 10 uF = 4.8 V
    assert isclose(sw1.after.node_potentials_v["a"], v_common, rel_tol=1e-13)
    assert isclose(sw1.after.node_potentials_v["c"], v_common, rel_tol=1e-13)
    # Floating island charge conserved: Q_a + Q_c == c1 * v1
    q_island = sw1.after.capacitor_result("C1").charge_c + sw1.after.capacitor_result("C2").charge_c
    assert isclose(q_island, c1 * v1, rel_tol=1e-13)
    # Exact heat dissipated: 0.5 * (c1*c2/(c1+c2)) * (v1 - 0)^2
    expected_heat_1 = 0.5 * (c1 * c2 / (c1 + c2)) * v1**2
    assert isclose(sw1.energy_dissipated_j, expected_heat_1, rel_tol=1e-13)
    assert isclose(sw1.charge_delivered_to_ground_c, 0.0, abs_tol=1e-24)
    # Exact signed charge flowing through S1 (a -> c) and returning through S2 (d -> b)
    expected_q_flow = (c1 * c2 / (c1 + c2)) * v1  # 28.8 uC
    assert isclose(sw1.switch_charge_transfers_c["S1"], expected_q_flow, rel_tol=1e-13)
    assert isclose(sw1.switch_charge_transfers_c["S2"], -expected_q_flow, rel_tol=1e-13)

    # Stage 2: Reconnect reversed-polarity battery B2 = -10 V (V_a - V_b = -10 V) while S1, S2 stay closed!
    # C_tot = c1 + c2 = 10 uF. Initial V = +4.8 V, Final V = -10.0 V.
    # Delta Q on (a,c) = C_tot * (-10 - 4.8) = -148 uC -> battery (+ at a, - at b, V = -10 V) delivers -148 uC!
    # Battery work W = (-10 V) * (-148 uC) = +1.48e-3 J!
    # U_i = 0.5 * 10e-6 * 4.8^2, U_f = 0.5 * 10e-6 * 10^2; Heat = 0.5 * C_tot * (-10 - 4.8)^2!
    sw2 = switch_capacitive_network(
        sw1.after,
        sources=(VoltageSource("B2", "a", "b", -10.0),),
    )
    c_tot = c1 + c2
    expected_w2 = (-10.0) * (c_tot * (-10.0 - v_common))
    expected_h2 = 0.5 * c_tot * (-10.0 - v_common) ** 2
    assert isclose(sw2.total_supply_work_j, expected_w2, rel_tol=1e-13)
    assert isclose(sw2.energy_dissipated_j, expected_h2, rel_tol=1e-13)
    assert isclose(sw2.total_supply_work_j - sw2.delta_field_energy_j, sw2.energy_dissipated_j, rel_tol=1e-13)

    # Stage 3: Disconnect battery and short a to b via a new closed switch -> complete discharge into heat!
    sw3 = switch_capacitive_network(
        sw2.after,
        sources=(),
        switches=(
            IdealSwitch("S1", "a", "c", closed=True),
            IdealSwitch("S2", "b", "d", closed=True),
            IdealSwitch("S_short", "a", "b", closed=True),
        ),
    )
    assert isclose(sw3.after.final_field_energy_j, 0.0, abs_tol=1e-24)
    assert isclose(sw3.energy_dissipated_j, sw2.after.final_field_energy_j, rel_tol=1e-13)


def test_m47_floating_battery_between_two_ungrounded_nodes_and_zero_dissipation_equipotential_switch():
    # Two series capacitors C1=2 uF, C2=6 uF with a floating 20 V battery inserted in the middle!
    # Loop: gnd --(C1)-- n1 --(B: +n2, -n1, 20V)-- n2 --(C2)-- gnd
    # Exact physics: loop has C_series = 2*6/(2+6) = 1.5 uF across 20 V -> Q = 30 uC!
    # V(n1) = -Q/C1 = -15 V, V(n2) = +Q/C2 = +5 V -> V(n2) - V(n1) = 20 V!
    prob = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "n1", "gnd", 2e-6),
            CapacitorBranch("C2", "n2", "gnd", 6e-6),
        ),
        sources=(VoltageSource("B_float", "n2", "n1", 20.0),),
        ground_nodes=("gnd",),
    )
    sol = solve_capacitive_network(prob)
    assert isclose(sol.node_potentials_v["n1"], -15.0, rel_tol=1e-13)
    assert isclose(sol.node_potentials_v["n2"], 5.0, rel_tol=1e-13)
    assert isclose(sol.source_result("B_float").charge_delivered_c, 30e-6, rel_tol=1e-13)
    # Zero net charge flows to ground because the closed loop is balanced!
    assert isclose(sol.charge_delivered_to_ground_c, 0.0, abs_tol=1e-24)

    # Closing a switch between two equipotential nodes dissipates strictly 0 J!
    bal_before = solve_capacitive_network(
        CapacitiveNetworkProblem(
            capacitors=(
                CapacitorBranch("C1", "top", "m1", 2e-6),
                CapacitorBranch("C2", "m1", "gnd", 2e-6),
                CapacitorBranch("C3", "top", "m2", 5e-6),
                CapacitorBranch("C4", "m2", "gnd", 5e-6),
            ),
            sources=(VoltageSource("V", "top", "gnd", 10.0),),
            switches=(IdealSwitch("S_mid", "m1", "m2", closed=False),),
            ground_nodes=("gnd",),
        )
    )
    sw_eq = switch_capacitive_network(
        bal_before, switches=(IdealSwitch("S_mid", "m1", "m2", closed=True),)
    )
    assert isclose(sw_eq.energy_dissipated_j, 0.0, abs_tol=1e-24)
    assert isclose(sw_eq.switch_charge_transfers_c["S_mid"], 0.0, abs_tol=1e-24)

    # Parallel closed-switch loop reports None (indeterminate split), while node potentials & energy stay exact
    sw_loop = switch_capacitive_network(
        bal_before,
        switches=(
            IdealSwitch("S_a", "m1", "m2", closed=True),
            IdealSwitch("S_b", "m1", "m2", closed=True),
        ),
    )
    assert sw_loop.switch_charge_transfers_c["S_a"] is None
    assert sw_loop.switch_charge_transfers_c["S_b"] is None


# ---------------------------------------------------------------------------
# 4. Genuine composability: CoupledStackBlock (M42b/M43 planar & spherical)
# ---------------------------------------------------------------------------


def test_m47_coupled_planar_and_spherical_stacks_match_standalone_m43_solvers():
    # A. Layered-dielectric 3-plate PlanarStackProblem embedded in a network matches standalone M43 identically
    planar_stack = PlanarStackProblem(
        ("P1", "P2", "P3"),
        (0.0, 0.004, 0.010),
        0.05,
        (
            ConductorGroup(("P1",), Grounded()),
            ConductorGroup(("P2",), FixedNetCharge(0.0)),
            ConductorGroup(("P3",), FixedPotential(100.0)),
        ),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=(
            (DielectricLayer(0.001, 2.0), DielectricLayer(0.003, 5.0)),
            (DielectricLayer(0.006, 3.0),),
        ),
    )
    ref_planar = solve_planar_stack(planar_stack)
    net_planar = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(
                CoupledStackBlock(
                    "pl_blk",
                    planar_stack,
                    {"P1": "n1", "P2": "n2", "P3": "n3"},
                ),
            ),
            sources=(VoltageSource("V_in", "n3", "n1", 100.0),),
            ground_nodes=("n1",),
        )
    )
    blk_sol = net_planar.stack_results["pl_blk"]
    for ref_p, net_p in zip(ref_planar.plate_results, blk_sol.plate_results):
        assert isclose(net_p.potential_v, ref_p.potential_v, rel_tol=1e-13)
        assert isclose(net_p.net_charge_c, ref_p.net_charge_c, rel_tol=1e-13)
    assert isclose(net_planar.final_field_energy_j, ref_planar.field_energy_j, rel_tol=1e-13)
    assert len(blk_sol.dielectric_interfaces) == len(ref_planar.dielectric_interfaces)

    # B. Concentric layered-dielectric SphericalStackProblem wired to an external capacitor + battery!
    sp_stack = SphericalStackProblem(
        (ConcentricConductor("core", 0.0, 0.04), ConcentricConductor("shell", 0.08, 0.10)),
        (ConductorGroup(("core",), FixedNetCharge(5e-9)), ConductorGroup(("shell",), FixedNetCharge(0.0))),
        gap_layers=((DielectricLayer(0.02, 2.0), DielectricLayer(0.02, 4.0)),),
        exterior_layers=(DielectricLayer(0.02, 3.0),),
    )
    # First check exact standalone switch parity when no external capacitor is attached
    ref_sp_before = solve_spherical_stack(sp_stack)
    ref_sp_sw = switch_conductor_stack(
        ref_sp_before,
        (ConductorGroup(("core",), Floating()), ConductorGroup(("shell",), Grounded())),
    )
    net_sp_before = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(
                CoupledStackBlock(
                    "sp_blk",
                    sp_stack,
                    {"core": "n_core", "shell": "n_shell"},
                    infinity_node="inf",
                    initial_charges_c={"core": 5e-9, "shell": 0.0},
                ),
            ),
            switches=(IdealSwitch("S_earth", "n_shell", "inf", closed=False),),
            ground_nodes=("inf",),
        )
    )
    assert isclose(net_sp_before.final_field_energy_j, ref_sp_before.field_energy_j, rel_tol=1e-13)
    net_sp_sw = switch_capacitive_network(
        net_sp_before,
        switches=(IdealSwitch("S_earth", "n_shell", "inf", closed=True),),
    )
    assert isclose(net_sp_sw.after.final_field_energy_j, ref_sp_sw.final_field_energy_j, rel_tol=1e-13)
    assert isclose(net_sp_sw.energy_dissipated_j, ref_sp_sw.energy_residual_j, rel_tol=1e-13)
    # Exact charge flowing through the earthing switch S_earth (n_shell -> inf) matches M42b charge_delivered_to_ground_c!
    assert isclose(net_sp_sw.switch_charge_transfers_c["S_earth"], ref_sp_sw.charge_delivered_to_ground_c, rel_tol=1e-13)
    assert isclose(-net_sp_sw.node_delta_q_c["n_shell"], ref_sp_sw.charge_delivered_to_ground_c, rel_tol=1e-13)
    # Also verify grounding n_shell via a separate ground pin (without switch merge) gives per-pin +5 nC on n_shell
    net_sp_gnd = switch_capacitive_network(net_sp_before, ground_nodes=("inf", "n_shell"))
    assert isclose(net_sp_gnd.ground_pin_transfers_c["n_shell"], ref_sp_sw.charge_delivered_to_ground_c, rel_tol=1e-13)
    assert isclose(net_sp_gnd.ground_pin_transfers_c["inf"], -ref_sp_sw.charge_delivered_to_ground_c, rel_tol=1e-13)

    # C. Genuine cross-layer composition: wire spherical stack + external capacitor + floating battery!
    c_ext = 20e-12
    comp_prob = CapacitiveNetworkProblem(
        capacitors=(CapacitorBranch("C_ext", "n_core", "n_bus", c_ext),),
        blocks=(
            CoupledStackBlock(
                "sp_blk",
                sp_stack,
                {"core": "n_core", "shell": "n_shell"},
                infinity_node="inf",
            ),
        ),
        sources=(VoltageSource("V_bus", "n_bus", "n_shell", 50.0),),
        ground_nodes=("inf",),
    )
    comp_sol = solve_capacitive_network(comp_prob)
    # Verify exact Kirchhoff nodal charge conservation at floating n_core: Q_Cext(n_core) + Q_core == 0
    q_core_blk = comp_sol.stack_results["sp_blk"].conductor_results[0].net_charge_c
    q_cext = comp_sol.capacitor_result("C_ext").charge_c
    assert isclose(q_core_blk + q_cext, 0.0, abs_tol=1e-24)
    # Verify exact global energy balance W_supply - U_final == energy_dissipated >= 0
    assert isclose(comp_sol.total_supply_work_j - comp_sol.final_field_energy_j, comp_sol.energy_dissipated_j, rel_tol=1e-13)
    assert comp_sol.energy_dissipated_j >= 0.0


def test_m47_quasistatic_network_transition_dielectric_insertion_in_circuit():
    # Planar dielectric stack in series with a fixed 50 pF capacitor across a 100 V battery.
    # Quasistatically replace air (k=1) with dielectric (k=4) in the planar stack.
    def make_prob(kappa: float):
        stack = PlanarStackProblem(
            ("A", "B"),
            (0.0, 0.005),
            0.02,
            (ConductorGroup(("A",), Grounded()), ConductorGroup(("B",), FixedPotential(0.0))),
            d_left_c_per_m2=0.0,
            d_right_c_per_m2=0.0,
            gap_layers=((DielectricLayer(0.005, kappa),),),
        )
        return CapacitiveNetworkProblem(
            capacitors=(CapacitorBranch("C_ser", "vcc", "mid", 50e-12),),
            blocks=(CoupledStackBlock("slab", stack, {"A": "mid", "B": "gnd"}),),
            sources=(VoltageSource("V0", "vcc", "gnd", 100.0),),
            ground_nodes=("gnd",),
        )

    before = solve_capacitive_network(make_prob(1.0))
    qs = quasistatic_network_transition(before, make_prob(4.0))
    assert qs.energy_residual_j == 0.0
    assert qs.after.energy_dissipated_j is None  # reversible transition does not misreport heat
    assert isclose(qs.total_supply_work_j + qs.external_work_j, qs.delta_field_energy_j, rel_tol=1e-13)
    # Inserting dielectric increases C_eq under constant V -> draws slab in -> external_work_j < 0!
    c_before = equivalent_capacitance_f(
        CapacitiveNetworkProblem(capacitors=before.problem.capacitors, blocks=before.problem.blocks),
        "vcc", "gnd",
    )
    c_after = equivalent_capacitance_f(
        CapacitiveNetworkProblem(capacitors=qs.after.problem.capacitors, blocks=qs.after.problem.blocks),
        "vcc", "gnd",
    )
    assert c_after > c_before
    # Exact analytical work for constant-V series network: W_ext = -0.5 * (C_after - C_before) * V^2
    assert isclose(qs.external_work_j, -0.5 * (c_after - c_before) * 100.0**2, rel_tol=1e-13)
    assert isclose(qs.electrostatic_work_on_agent_j, -qs.external_work_j, rel_tol=1e-13)


# ---------------------------------------------------------------------------
# 5. Offline HTML+SVG report & XSS/JSON safety
# ---------------------------------------------------------------------------


def test_m47_network_html_report_and_escaping(tmp_path):
    p0 = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C<1>", "a", "gnd", 2e-6, breakdown_voltage_v=8.0),
            CapacitorBranch("C2", "b", "gnd", 4e-6, breakdown_voltage_v=20.0),
        ),
        sources=(VoltageSource("B1", "a", "gnd", 10.0),),
        switches=(IdealSwitch("S1", "a", "b", closed=False),),
        ground_nodes=("gnd",),
    )
    s0 = solve_capacitive_network(p0)
    sw = switch_capacitive_network(s0, sources=(), switches=(IdealSwitch("S1", "a", "b", closed=True),))
    rec = sample_capacitive_network_view(sw)
    assert rec["schema"] == "conductor_sim.capacitive_network_view.v1"
    assert [st["label"] for st in rec["states"]] == ["Before", "After"]
    assert rec["states"][0]["breakdown_violations"] == ["C<1>"]

    out = write_capacitive_network_html(rec, tmp_path / "m47_net.html", title="M47 <Switch> & Heat")
    html = out.read_text(encoding="utf-8")
    assert "<svg" in html
    assert "M47 &lt;Switch&gt; &amp; Heat" in html
    assert "C&lt;1&gt;" in html
    assert "Transition Ledger (switch)" in html
    assert "Dielectric breakdown exceeded" in html
    assert "NaN" not in html
    match = re.search(r'<script id="capacitive-network-data" type="application/json">(.*?)</script>', html, re.S)
    assert match is not None
    parsed = json.loads(match.group(1))
    assert parsed["schema"] == "conductor_sim.capacitive_network_view.v1"

    bad = copy.deepcopy(rec)
    bad["states"][0]["capacitors"][0]["energy_j"] = "<b>bad</b>"
    with pytest.raises(ValueError):
        render_capacitive_network_html(bad)


# ---------------------------------------------------------------------------
# 6. Explicit physical & contract refusals
# ---------------------------------------------------------------------------


def test_m47_explicit_refusals():
    # Contradictory parallel batteries
    with pytest.raises(UnsupportedProblem, match="contradictory"):
        solve_capacitive_network(
            CapacitiveNetworkProblem(
                capacitors=(CapacitorBranch("C1", "a", "gnd", 1e-6),),
                sources=(
                    VoltageSource("V1", "a", "gnd", 5.0),
                    VoltageSource("V2", "a", "gnd", 10.0),
                ),
                ground_nodes=("gnd",),
            )
        )

    # Redundant identical parallel batteries (indeterminate current split)
    with pytest.raises(UnsupportedProblem, match="redundant"):
        solve_capacitive_network(
            CapacitiveNetworkProblem(
                capacitors=(CapacitorBranch("C1", "a", "gnd", 1e-6),),
                sources=(
                    VoltageSource("V1", "a", "gnd", 5.0),
                    VoltageSource("V2", "a", "gnd", 5.0),
                ),
                ground_nodes=("gnd",),
            )
        )

    # Shorted nonzero battery
    with pytest.raises(UnsupportedProblem, match="shorted"):
        solve_capacitive_network(
            CapacitiveNetworkProblem(
                capacitors=(CapacitorBranch("C1", "a", "b", 1e-6),),
                sources=(VoltageSource("V1", "a", "b", 5.0),),
                switches=(IdealSwitch("S1", "a", "b", closed=True),),
                ground_nodes=("b",),
            )
        )

    # Floating unreferenced subnetwork
    with pytest.raises(UnsupportedProblem, match="floating subnetwork"):
        solve_capacitive_network(
            CapacitiveNetworkProblem(
                capacitors=(CapacitorBranch("C1", "a", "b", 1e-6),),
            )
        )

    # Nonzero net charge on floating lumped subnetwork (no path to ground/infinity)
    with pytest.raises(UnsupportedProblem, match="nonzero net charge"):
        solve_capacitive_network(
            CapacitiveNetworkProblem(
                capacitors=(CapacitorBranch("C1", "a", "b", 1e-6),),
                node_initial_charges_c={"a": 1e-9},
                voltage_reference_node="b",
            )
        )

    # Redundant voltage_reference_node on grounded subnetwork
    with pytest.raises(UnsupportedProblem, match="redundant"):
        solve_capacitive_network(
            CapacitiveNetworkProblem(
                capacitors=(CapacitorBranch("C1", "a", "gnd", 1e-6),),
                ground_nodes=("gnd",),
                voltage_reference_node="a",
            )
        )

    # equivalent_capacitance_f refuses active sources and shorted terminals
    with pytest.raises(UnsupportedProblem, match="active voltage sources"):
        equivalent_capacitance_f(
            CapacitiveNetworkProblem(
                capacitors=(CapacitorBranch("C1", "a", "b", 1e-6),),
                sources=(VoltageSource("V1", "a", "b", 5.0),),
            ),
            "a", "b",
        )
    with pytest.raises(UnsupportedProblem, match="shorted"):
        equivalent_capacitance_f(
            CapacitiveNetworkProblem(
                capacitors=(CapacitorBranch("C1", "a", "b", 1e-6),),
                switches=(IdealSwitch("S1", "a", "b", closed=True),),
            ),
            "a", "b",
        )

    # Disconnected terminals have 0 equivalent capacitance
    disc = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "a", "b", 1e-6),
            CapacitorBranch("C2", "c", "d", 2e-6),
        )
    )
    assert equivalent_capacitance_f(disc, "a", "c") == 0.0

    # SphericalStackProblem with active point charges refused in CoupledStackBlock
    sp_charged = SphericalStackProblem(
        (ConcentricConductor("c", 0.0, 0.05),),
        (ConductorGroup(("c",), Grounded()),),
        sources=(StackPointCharge("q", 1e-9, (0.10, 0.0, 0.0)),),
    )
    with pytest.raises(UnsupportedProblem, match="source-free"):
        CoupledStackBlock("bad", sp_charged, {"c": "n1"}, infinity_node="inf")

    # quasistatic_network_transition refuses topology / switch change
    s0 = solve_capacitive_network(
        CapacitiveNetworkProblem(
            capacitors=(CapacitorBranch("C1", "a", "gnd", 1e-6),),
            switches=(IdealSwitch("S1", "a", "gnd", closed=False),),
            ground_nodes=("gnd",),
        )
    )
    with pytest.raises(UnsupportedProblem, match="unchanged wiring"):
        quasistatic_network_transition(
            s0,
            CapacitiveNetworkProblem(
                capacitors=(CapacitorBranch("C1", "a", "gnd", 2e-6),),
                switches=(IdealSwitch("S1", "a", "gnd", closed=True),),
                ground_nodes=("gnd",),
            ),
        )


def test_m47_sol_v1_reproducers():
    # 1a. max_safe_terminal_voltage_v refuses precharged networks
    p_pre = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "a", "m", 1e-6, initial_charge_c=-10e-6),
            CapacitorBranch("C2", "m", "b", 1e-6, breakdown_voltage_v=10.0),
        )
    )
    with pytest.raises(UnsupportedProblem, match="uncharged"):
        max_safe_terminal_voltage_v(p_pre, "a", "b")

    # 1b. max_safe_terminal_voltage_v rounds DOWN so solving at returned V never trips breakdown
    p_frac = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "a", "m", 2e-6, breakdown_voltage_v=1.0),
            CapacitorBranch("C2", "m", "b", 3e-6),
        )
    )
    v_safe = max_safe_terminal_voltage_v(p_frac, "a", "b")
    assert v_safe <= 5.0 / 3.0
    sol_safe = solve_capacitive_network(
        CapacitiveNetworkProblem(
            capacitors=p_frac.capacitors,
            sources=(VoltageSource("V", "a", "b", v_safe),),
            ground_nodes=("b",),
        )
    )
    assert sol_safe.breakdown_violations == ()
    assert sol_safe.capacitor_result("C1").exceeds_breakdown is False

    # 2. Embedded stack solution updates its problem.groups to solved voltages so no-op transition gives 0 work
    pl = PlanarStackProblem(
        ("L", "R"),
        (0.0, 0.01),
        0.05,
        (ConductorGroup(("L",), Grounded()), ConductorGroup(("R",), Grounded())),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
    )
    net_sol = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("P", pl, {"L": "nL", "R": "nR"}),),
            sources=(VoltageSource("V", "nL", "nR", 100.0),),
            ground_nodes=("nR",),
        )
    )
    b_sol = net_sol.stack_results["P"]
    qs_noop = quasistatic_stack_transition(b_sol, b_sol.problem)
    assert qs_noop.external_work_j == 0.0
    assert qs_noop.delta_field_energy_j == 0.0

    # 3. No-op switch on 3-plate planar stack returns a re-solvable after.problem despite float rounding
    pl3 = PlanarStackProblem(
        ("P1", "P2", "P3"),
        (0.0, 1.0 / 128.0, 1.0 / 64.0),
        1.0 / 32.0,
        (
            ConductorGroup(("P1",), FixedPotential(8.0)),
            ConductorGroup(("P2",), FixedPotential(1.0)),
            ConductorGroup(("P3",), FixedPotential(0.0)),
        ),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
    )
    s_pl3 = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("B3", pl3, {"P1": "n1", "P2": "n2", "P3": "n3"}),),
            sources=(
                VoltageSource("V1", "n1", "n3", 8.0),
                VoltageSource("V2", "n2", "n3", 1.0),
            ),
            ground_nodes=("n3",),
        )
    )
    sw_noop = switch_capacitive_network(s_pl3)
    res_again = solve_capacitive_network(sw_noop.after.problem)
    assert isclose(res_again.final_field_energy_j, s_pl3.final_field_energy_j, rel_tol=1e-12)

    # 4. quasistatic_network_transition refuses explicit conflicting zero initial_charges_c on a charged block
    with pytest.raises(UnsupportedProblem, match="conflicting initial_charges_c"):
        quasistatic_network_transition(
            net_sol,
            CapacitiveNetworkProblem(
                blocks=(
                    CoupledStackBlock(
                        "P",
                        pl,
                        {"L": "nL", "R": "nR"},
                        initial_charges_c={"L": 0.0, "R": 0.0},
                    ),
                ),
                sources=(VoltageSource("V", "nL", "nR", 100.0),),
                ground_nodes=("nR",),
            ),
        )

    # 5. Visible HTML renders both per-switch charge transfers and per-ground-pin transfers
    p_vis = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "a", "g1", 2e-6),
            CapacitorBranch("C2", "b", "g2", 2e-6),
        ),
        sources=(VoltageSource("V", "a", "g1", 12.0),),
        switches=(IdealSwitch("S1", "a", "b", closed=False),),
        ground_nodes=("g1", "g2"),
    )
    sw_vis = switch_capacitive_network(
        solve_capacitive_network(p_vis),
        sources=(),
        switches=(IdealSwitch("S1", "a", "b", closed=True),),
    )
    html = render_capacitive_network_html(sample_capacitive_network_view(sw_vis))
    visible_html = html.split('<script id="capacitive-network-data"')[0]
    assert "<h3>Ideal Switches</h3>" in visible_html
    assert "<th>Charge a → b (µC)</th>" in visible_html
    assert "<th>To Ground (µC)</th>" in visible_html
    # S1 carries +12 uC (from 24 uC on C1 splitting evenly to 12 uC on C1 and 12 uC on C2)
    assert "<td>12</td>" in visible_html
    assert "<td>-12</td>" in visible_html


def test_m47_sol_v2_reproducers():
    import sys

    # 1a. Embedded planar stack at 2**54 V and 2**54 + 1 V retains exact energy & 0 J self-transition
    pl2 = PlanarStackProblem(
        ("L", "R"),
        (0.0, 0.01),
        0.04,
        (ConductorGroup(("L",), Grounded()), ConductorGroup(("R",), Grounded())),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
    )
    sol_hi = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("P", pl2, {"L": "nL", "R": "nR"}),),
            sources=(
                VoltageSource("V_base", "nR", "gnd", float(2**54)),
                VoltageSource("V_diff", "nL", "nR", 1.0),
            ),
            ground_nodes=("gnd",),
        )
    )
    b_pl = sol_hi.stack_results["P"]
    assert b_pl.field_energy_j > 0.0
    qs_pl = quasistatic_stack_transition(b_pl, b_pl.problem)
    assert qs_pl.external_work_j == 0.0
    assert qs_pl.delta_field_energy_j == 0.0
    # Here q_L = 4 * EPSILON_0 is exact in binary64, so standalone re-solve is bit-exact too!
    assert solve_planar_stack(b_pl.problem).field_energy_j == b_pl.field_energy_j

    # 1b. Ordinary 3-plate divider with 1/3 V floating middle plate (Q_mid == 0 exact) re-solves bit-exact
    pl3 = PlanarStackProblem(
        ("P1", "P2", "P3"),
        (0.0, 0.01, 0.03),
        0.05,
        (
            ConductorGroup(("P1",), Grounded()),
            ConductorGroup(("P2",), FixedNetCharge(0.0)),
            ConductorGroup(("P3",), Grounded()),
        ),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
    )
    sol_div = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("D", pl3, {"P1": "n1", "P2": "n2", "P3": "n3"}),),
            sources=(VoltageSource("V", "n3", "n1", 1.0),),
            ground_nodes=("n1",),
        )
    )
    b_div = sol_div.stack_results["D"]
    assert isclose(b_div.plate_results[1].potential_v, 1.0 / 3.0, rel_tol=1e-13)
    assert isclose(solve_planar_stack(b_div.problem).field_energy_j, b_div.field_energy_j, rel_tol=1e-14)
    qs_div = quasistatic_stack_transition(b_div, b_div.problem)
    assert qs_div.external_work_j == 0.0

    # 1c. Embedded spherical stack at 2**54 V and 2**54 + 1 V: exact 0 J self-transition, refuses lossy re-solve
    sp2 = SphericalStackProblem(
        (ConcentricConductor("core", 0.0, 0.04), ConcentricConductor("shell", 0.08, 0.10)),
        (ConductorGroup(("core",), Grounded()), ConductorGroup(("shell",), Grounded())),
    )
    sol_sp_hi = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("S", sp2, {"core": "nc", "shell": "ns"}, infinity_node="inf"),),
            sources=(
                VoltageSource("V_c", "nc", "inf", float(2**54)),
                VoltageSource("V_sc", "ns", "nc", 1.0),
            ),
            ground_nodes=("inf",),
        )
    )
    b_sp = sol_sp_hi.stack_results["S"]
    assert b_sp.conductor_results[0].net_charge_c < 0.0
    qs_sp = quasistatic_stack_transition(b_sp, b_sp.problem)
    assert qs_sp.external_work_j == 0.0
    with pytest.raises(UnsupportedProblem, match="FixedNetCharge"):
        solve_spherical_stack(b_sp.problem)

    # 1d. Sol v3: 4-plate (0, 2**54+1, 2**54+1.25, 0) & all-non-exact 3-plate (2**54+1, 2**54+2, 2**54+1)
    pl4 = PlanarStackProblem(
        ("P0", "P1", "P2", "P3"),
        (0.0, 1.0, 2.0, 3.0),
        1.0,
        tuple(ConductorGroup((f"P{i}",), Grounded()) for i in range(4)),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        permittivity_f_per_m=1.0,
    )
    # Build direct 4-plate case at exact (0, 2**54+1, 2**54+1.25, 0)
    sol_pl4_exact = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("Q4", pl4, {"P0": "n0", "P1": "n1", "P2": "n2", "P3": "n3"}),),
            sources=(
                VoltageSource("Vbase", "nb", "n0", float(2**54)),
                VoltageSource("V1", "n1", "nb", 1.0),
                VoltageSource("V2", "n2", "n1", 0.25),
            ),
            ground_nodes=("n0", "n3"),
        )
    )
    b4 = sol_pl4_exact.stack_results["Q4"]
    assert isclose(b4.gap_fields_v_per_m[1], -0.25, rel_tol=1e-13)
    assert quasistatic_stack_transition(b4, b4.problem).external_work_j == 0.0
    with pytest.raises(UnsupportedProblem, match="FixedNetCharge"):
        solve_planar_stack(b4.problem)

    pl3_ne = PlanarStackProblem(
        ("A", "B", "C"),
        (0.0, 2.0, 5.0),
        1.0,
        tuple(ConductorGroup((pid,), Grounded()) for pid in ("A", "B", "C")),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        permittivity_f_per_m=1.0,
    )
    sol_ne = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("NE", pl3_ne, {"A": "na", "B": "nb", "C": "nc"}),),
            sources=(
                VoltageSource("V0", "nref", "gnd", float(2**54)),
                VoltageSource("Va", "na", "nref", 1.0),
                VoltageSource("Vb", "nb", "na", 1.0),
                VoltageSource("Vc", "nc", "nref", 1.0),
            ),
            ground_nodes=("gnd",),
        )
    )
    b_ne = sol_ne.stack_results["NE"]
    qs_ne = quasistatic_stack_transition(b_ne, b_ne.problem)
    assert qs_ne.external_work_j == 0.0
    assert qs_ne.delta_field_energy_j == 0.0
    with pytest.raises(UnsupportedProblem, match="FixedNetCharge"):
        solve_planar_stack(b_ne.problem)

    # 1e. Sol v4: all-non-exact planar with exact charges (2**54+1, 2**54+3, 2**54+1) & near-float-max (M-2**969, M+2**969)
    pl3_exq = PlanarStackProblem(
        ("A", "B", "C"),
        (0.0, 1.0, 2.0),
        1.0,
        tuple(ConductorGroup((pid,), Grounded()) for pid in ("A", "B", "C")),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        permittivity_f_per_m=1.0,
    )
    sol_exq = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("EXQ", pl3_exq, {"A": "na", "B": "nb", "C": "nc"}),),
            sources=(
                VoltageSource("V0", "nref", "gnd", float(2**54)),
                VoltageSource("Va", "na", "nref", 1.0),
                VoltageSource("Vb", "nb", "na", 2.0),
                VoltageSource("Vc", "nc", "nref", 1.0),
            ),
            ground_nodes=("gnd",),
        )
    )
    b_exq = sol_exq.stack_results["EXQ"]
    assert quasistatic_stack_transition(b_exq, b_exq.problem).external_work_j == 0.0
    with pytest.raises(UnsupportedProblem, match="FixedNetCharge"):
        solve_planar_stack(b_exq.problem)

    big_m = sys.float_info.max
    step = float(2**969)
    pl2_max = PlanarStackProblem(
        ("A", "B"),
        (0.0, 1.0),
        float(2**-1000),
        (ConductorGroup(("A",), Grounded()), ConductorGroup(("B",), Grounded())),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        permittivity_f_per_m=1.0,
    )
    # Build two-plate network at exact (M - 2**969, M + 2**969) via midpoint M and +/- 2**969
    sol_max = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("MAX", pl2_max, {"A": "na", "B": "nb"}),),
            sources=(
                VoltageSource("Vm", "nm", "gnd", big_m),
                VoltageSource("Va", "nm", "na", step),
                VoltageSource("Vb", "nb", "nm", step),
            ),
            ground_nodes=("gnd",),
        )
    )
    b_max = sol_max.stack_results["MAX"]
    qs_max = quasistatic_stack_transition(b_max, b_max.problem)
    assert qs_max.external_work_j == 0.0
    assert qs_max.delta_field_energy_j == 0.0
    with pytest.raises(UnsupportedProblem, match="FixedNetCharge"):
        solve_planar_stack(b_max.problem)

    # 1f. Sol v5: full-span (1 - 2**1023, 1 + 2**1023) planar stack stays centered & exact 0.0 J on self-transition
    pl2_span = PlanarStackProblem(
        ("A", "B"),
        (0.0, 2.0),
        float(2**-1070),
        (ConductorGroup(("A",), Grounded()), ConductorGroup(("B",), Grounded())),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        permittivity_f_per_m=1.0,
    )
    half_span = float(2**1023)
    sol_span = solve_capacitive_network(
        CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("SPAN", pl2_span, {"A": "na", "B": "nb"}),),
            sources=(
                VoltageSource("V1", "nc", "gnd", 1.0),
                VoltageSource("Va", "nc", "na", half_span),
                VoltageSource("Vb", "nb", "nc", half_span),
            ),
            ground_nodes=("gnd",),
        )
    )
    b_span = sol_span.stack_results["SPAN"]
    qs_span = quasistatic_stack_transition(b_span, b_span.problem)
    assert qs_span.external_work_j == 0.0
    assert qs_span.delta_field_energy_j == 0.0
    with pytest.raises(UnsupportedProblem, match="FixedNetCharge"):
        solve_planar_stack(b_span.problem)

    # 1g. Sol v6: (-M - 2**969, M + 2**969) has no binary64 gauge and refuses cleanly at network solve;
    # and (B+1, B+4+3t/(32+t), B+7) avoids midpoint underflow and yields exact 0.0 J self-transition.
    pl2_super = PlanarStackProblem(
        ("A", "B"),
        (0.0, 4.0),
        float(2**-1070),
        (ConductorGroup(("A",), Grounded()), ConductorGroup(("B",), Grounded())),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        permittivity_f_per_m=1.0,
    )
    with pytest.raises(UnsupportedProblem, match="binary64"):
        solve_capacitive_network(
            CapacitiveNetworkProblem(
                blocks=(CoupledStackBlock("SUPER", pl2_super, {"A": "na", "B": "nb"}),),
                sources=(
                    VoltageSource("V_hi1", "nh", "gnd", big_m),
                    VoltageSource("V_hi2", "nb", "nh", step),
                    VoltageSource("V_lo1", "gnd", "nl", big_m),
                    VoltageSource("V_lo2", "nl", "na", step),
                ),
                ground_nodes=("gnd",),
            )
        )

    b_base = float(2**54)
    tiny_t = float(2**-1074)
    pl3_sub = PlanarStackProblem(
        ("L", "M", "H"),
        (0.0, 1.0, 3.0),
        1.0,
        tuple(ConductorGroup((pid,), Grounded()) for pid in ("L", "M", "H")),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        permittivity_f_per_m=1.0,
    )
    sol_sub_mid = solve_capacitive_network(
        CapacitiveNetworkProblem(
            capacitors=(
                CapacitorBranch("C_lo", "nL", "nM", 15.0),
                CapacitorBranch("C_hi1", "nH", "nM", 15.5),
                CapacitorBranch("C_hi2", "nH", "nM", tiny_t),
            ),
            blocks=(CoupledStackBlock("SUB", pl3_sub, {"L": "nL", "M": "nM", "H": "nH"}),),
            sources=(
                VoltageSource("V0", "nb", "gnd", b_base),
                VoltageSource("VL", "nL", "nb", 1.0),
                VoltageSource("VH", "nH", "nb", 7.0),
            ),
            ground_nodes=("gnd",),
        )
    )
    b_sub_mid = sol_sub_mid.stack_results["SUB"]
    qs_sub_mid = quasistatic_stack_transition(b_sub_mid, b_sub_mid.problem)
    assert qs_sub_mid.external_work_j == 0.0
    assert qs_sub_mid.delta_field_energy_j == 0.0
    with pytest.raises(UnsupportedProblem, match="FixedNetCharge"):
        solve_planar_stack(b_sub_mid.problem)

    # 1h. Sol v7: valid binary64 reference only on a later plate (R = 1 + 2**-54) works in any plate order
    step970 = float(2**970)
    for order in (("P", "L", "H", "R"), ("R", "H", "L", "P")):
        pl4_order = PlanarStackProblem(
            order,
            (0.0, 4.0, 8.0, 12.0),
            float(2**-1070),
            tuple(ConductorGroup((pid,), Grounded()) for pid in order),
            d_left_c_per_m2=0.0,
            d_right_c_per_m2=0.0,
            permittivity_f_per_m=1.0,
        )
        sol_ord = solve_capacitive_network(
            CapacitiveNetworkProblem(
                blocks=(CoupledStackBlock("ORD", pl4_order, {"P": "nP", "L": "nL", "H": "nH", "R": "nR"}),),
                sources=(
                    VoltageSource("VP1", "np0", "gnd", b_base),
                    VoltageSource("VP2", "nP", "np0", 2.0),
                    VoltageSource("VL1", "gnd", "nl0", step970),
                    VoltageSource("VL2", "nl1", "nl0", 1.0),
                    VoltageSource("VL3", "nl1", "nL", big_m),
                    VoltageSource("VH1", "nh0", "gnd", step970),
                    VoltageSource("VH2", "nh0", "nh1", 1.0),
                    VoltageSource("VH3", "nH", "nh1", big_m),
                    VoltageSource("VR1", "nr0", "gnd", 1.0),
                    VoltageSource("VR2", "nR", "nr0", float(2**-54)),
                ),
                ground_nodes=("gnd",),
            )
        )
        b_ord = sol_ord.stack_results["ORD"]
        qs_ord = quasistatic_stack_transition(b_ord, b_ord.problem)
        assert qs_ord.external_work_j == 0.0
        assert qs_ord.delta_field_energy_j == 0.0
        with pytest.raises(UnsupportedProblem, match="FixedNetCharge"):
            solve_planar_stack(b_ord.problem)

    # 2a. Subnormal breakdown margin at 1e-310 V does not crash when solving at max_safe_terminal_voltage_v
    p_sub = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "a", "m", float(2**1000), breakdown_voltage_v=1e-310),
            CapacitorBranch("C2", "m", "b", float(2**1001)),
        )
    )
    v_sub = max_safe_terminal_voltage_v(p_sub, "a", "b")
    sol_sub = solve_capacitive_network(
        CapacitiveNetworkProblem(
            capacitors=p_sub.capacitors,
            sources=(VoltageSource("V", "a", "b", v_sub),),
            ground_nodes=("b",),
        )
    )
    assert sol_sub.breakdown_violations == ()
    assert sol_sub.capacitor_result("C1").breakdown_margin_v >= 0.0

    # 2b. Safe voltage above sys.float_info.max caps cleanly to sys.float_info.max and solves safely
    p_huge = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "a", "m", 1e-308, breakdown_voltage_v=1e308),
            CapacitorBranch("C2", "m", "b", 1e-308, breakdown_voltage_v=1e308),
        )
    )
    v_huge = max_safe_terminal_voltage_v(p_huge, "a", "b")
    assert v_huge == sys.float_info.max
    sol_huge = solve_capacitive_network(
        CapacitiveNetworkProblem(
            capacitors=p_huge.capacitors,
            sources=(VoltageSource("V", "a", "b", v_huge),),
            ground_nodes=("b",),
        )
    )
    assert sol_huge.breakdown_violations == ()
