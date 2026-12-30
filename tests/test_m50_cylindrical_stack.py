"""M50 verification suite: coaxial cylindrical stacks, radial dielectrics, breakdown, and composition."""
from __future__ import annotations

from dataclasses import replace
import json
from math import e, isclose, log, nextafter, pi
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

import conductor_sim
from conductor_sim import (
    EPSILON_0,
    CapacitiveNetworkProblem,
    CapacitorBranch,
    ConcentricConductor,
    ConductorGroup,
    CoupledStackBlock,
    CylindricalStackProblem,
    CylindricalStackSolution,
    CylindricalVoltageReference,
    DielectricLayer,
    FixedNetCharge,
    FixedPotential,
    Floating,
    Grounded,
    IdealSwitch,
    PlanarVoltageReference,
    SingularField,
    UnsupportedProblem,
    VoltageSource,
    describe_capabilities,
    equivalent_capacitance_f,
    export_html_report,
    find_capabilities,
    max_safe_coaxial_voltage_v,
    max_safe_terminal_voltage_v,
    quasistatic_network_transition,
    quasistatic_stack_transition,
    render_capacitive_network_html,
    render_cylindrical_stack_html,
    render_html_report,
    sample_capacitive_network_view,
    sample_cylindrical_stack_view,
    solve_cylindrical_stack,
    solve_model,
    summarize_result,
    sweep_parameter,
    switch_capacitive_network,
    switch_conductor_stack,
    write_cylindrical_stack_html,
)


def _basic_coax(
    a: float = 0.01,
    b: float = 0.04,
    c: float = 0.045,
    length: float = 2.0,
    v_inner: float = 100.0,
    **kwargs,
) -> CylindricalStackProblem:
    return CylindricalStackProblem(
        conductors=(
            ConcentricConductor("core", 0.0, a),
            ConcentricConductor("shield", b, c),
        ),
        length_m=length,
        groups=(
            ConductorGroup(("core",), FixedPotential(v_inner)),
            ConductorGroup(("shield",), Grounded()),
        ),
        **kwargs,
    )


class TestBasicCoaxialPhysics:
    def test_exact_capacitance_fields_potential_energy_and_sign_reversal(self):
        a, b, c, L, V0 = 0.01, 0.04, 0.045, 2.0, 120.0
        prob = _basic_coax(a, b, c, L, V0)
        sol = solve_cylindrical_stack(prob)

        c_exact = 2.0 * pi * EPSILON_0 * L / log(b / a)
        q_exact = c_exact * V0
        u_exact = 0.5 * c_exact * V0 * V0

        assert isclose(sol.capacitance_matrix_f[0][0], c_exact, rel_tol=1e-14)
        assert isclose(sol.capacitance_matrix_f[0][1], -c_exact, rel_tol=1e-14)
        assert isclose(sol.capacitance_per_length_matrix_f_per_m[0][0], c_exact / L, rel_tol=1e-14)

        core = sol.conductor_result("core")
        shield = sol.conductor_result("shield")
        assert core.potential_v == V0
        assert shield.potential_v == 0.0
        assert isclose(core.net_charge_c, q_exact, rel_tol=1e-14)
        assert isclose(shield.net_charge_c, -q_exact, rel_tol=1e-14)
        assert core.inner_face_charge_c == 0.0
        assert core.inner_sigma_c_per_m2 is None
        assert isclose(core.outer_sigma_c_per_m2, q_exact / (2.0 * pi * a * L), rel_tol=1e-14)
        assert isclose(shield.inner_sigma_c_per_m2, -q_exact / (2.0 * pi * b * L), rel_tol=1e-14)
        assert shield.outer_face_charge_c == 0.0
        assert shield.outer_sigma_c_per_m2 == 0.0
        assert isclose(sol.field_energy_j, u_exact, rel_tol=1e-14)
        assert isclose(sol.field_energy_per_length_j_per_m, u_exact / L, rel_tol=1e-14)

        # Verify V(r), E_r(r), D_r(r), and E_r = -dV/dr across interior, gap, metal, exterior
        assert sol.potential_at(0.0) == V0
        assert sol.electric_field_at(0.0) == 0.0
        assert sol.potential_at(0.5 * a) == V0
        assert sol.electric_field_at(0.5 * a) == 0.0
        assert sol.potential_at(a) == V0
        assert sol.potential_at(b) == 0.0
        assert sol.potential_at(0.5 * (b + c)) == 0.0
        assert sol.electric_field_at(0.5 * (b + c)) == 0.0
        assert sol.potential_at(0.20) == 0.0
        assert sol.electric_field_at(0.20) == 0.0
        assert sol.displacement_at(0.20) == 0.0

        for r in (0.015, 0.02, 0.035):
            v_ana = V0 * log(b / r) / log(b / a)
            e_ana = q_exact / (2.0 * pi * EPSILON_0 * L * r)
            d_ana = q_exact / (2.0 * pi * L * r)
            assert isclose(sol.potential_at(r), v_ana, rel_tol=1e-14)
            assert isclose(sol.electric_field_at(r), e_ana, rel_tol=1e-14)
            assert isclose(sol.displacement_at(r), d_ana, rel_tol=1e-14)
            # Independent centered finite-difference check of E_r = -dV/dr
            dr = 1e-7
            e_fd = -(sol.potential_at(r + dr) - sol.potential_at(r - dr)) / (2.0 * dr)
            assert isclose(sol.electric_field_at(r), e_fd, rel_tol=1e-9)

        # Sign reversal exposes any wrong sign convention
        sol_neg = solve_cylindrical_stack(_basic_coax(a, b, c, L, -V0))
        assert isclose(sol_neg.conductor_result("core").net_charge_c, -core.net_charge_c, rel_tol=1e-14)
        assert isclose(sol_neg.electric_field_at(0.02), -sol.electric_field_at(0.02), rel_tol=1e-14)
        assert isclose(sol_neg.field_energy_j, sol.field_energy_j, rel_tol=1e-14)

    def test_charge_only_stack_with_cylindrical_voltage_reference_and_decimal_neutrality(self):
        prob = CylindricalStackProblem(
            conductors=(
                ConcentricConductor("inner", 0.0, 0.01),
                ConcentricConductor("mid", 0.02, 0.025),
                ConcentricConductor("outer", 0.05, 0.055),
            ),
            length_m=1.0,
            groups=(
                ConductorGroup(("inner",), FixedNetCharge(1e-9)),
                ConductorGroup(("mid",), FixedNetCharge(2e-9)),
                ConductorGroup(("outer",), FixedNetCharge(-3e-9)),
            ),
            voltage_reference=CylindricalVoltageReference("outer", 5.0),
        )
        sol = solve_cylindrical_stack(prob)
        assert sol.conductor_result("outer").potential_v == 5.0
        # Gap 0 carries 1 nC; gap 1 carries 3 nC
        assert isclose(sol.gap_enclosed_charges_c[0], 1e-9, rel_tol=1e-14)
        assert isclose(sol.gap_enclosed_charges_c[1], 3e-9, rel_tol=1e-14)
        dv1 = 3e-9 * log(0.05 / 0.025) / (2.0 * pi * EPSILON_0)
        dv0 = 1e-9 * log(0.02 / 0.01) / (2.0 * pi * EPSILON_0)
        assert isclose(sol.conductor_result("mid").potential_v, 5.0 + dv1, rel_tol=1e-14)
        assert isclose(sol.conductor_result("inner").potential_v, 5.0 + dv1 + dv0, rel_tol=1e-14)


class TestLayeredDielectricsAndBoundCharges:
    def test_two_layer_radial_dielectric_bound_charges_and_gauss_law(self):
        a, rm, b, L, V0 = 0.01, 0.02, 0.04, 1.5, 200.0
        k1, k2 = 4.0, 2.0
        prob = _basic_coax(
            a, b, 0.045, L, V0,
            gap_layers=((DielectricLayer(rm - a, k1), DielectricLayer(b - rm, k2)),),
        )
        sol = solve_cylindrical_stack(prob)

        s_exact = (log(rm / a) / k1 + log(b / rm) / k2) / (2.0 * pi * EPSILON_0 * L)
        q_exact = V0 / s_exact
        assert isclose(sol.conductor_result("core").net_charge_c, q_exact, rel_tol=1e-14)

        # Continuous D_r and V(r), jumping E_r across r = rm
        d_if = q_exact / (2.0 * pi * L * rm)
        assert isclose(sol.displacement_at(rm), d_if, rel_tol=1e-14)
        v_if_exact = q_exact * log(b / rm) / (2.0 * pi * EPSILON_0 * k2 * L)
        assert isclose(sol.potential_at(rm), v_if_exact, rel_tol=1e-14)
        with pytest.raises(SingularField):
            sol.electric_field_at(rm)

        # Left and right one-sided fields at r = rm
        eps_r = 1e-9
        assert isclose(sol.electric_field_at(rm - eps_r), d_if / (EPSILON_0 * k1), rel_tol=1e-6)
        assert isclose(sol.electric_field_at(rm + eps_r), d_if / (EPSILON_0 * k2), rel_tol=1e-6)

        # Bound charge ledger: 3 interfaces, total bound charge == 0, non-canceling sigma_b
        assert len(sol.dielectric_interfaces) == 3
        i0, i1, i2 = sol.dielectric_interfaces
        assert isclose(i0.total_bound_charge_c, -(1.0 - 1.0 / k1) * q_exact, rel_tol=1e-14)
        assert isclose(i1.total_bound_charge_c, (1.0 / k2 - 1.0 / k1) * q_exact, rel_tol=1e-14)
        assert isclose(i2.total_bound_charge_c, (1.0 - 1.0 / k2) * q_exact, rel_tol=1e-14)
        assert abs(sum(di.total_bound_charge_c for di in sol.dielectric_interfaces)) <= 1e-15 * abs(q_exact)
        assert not isclose(abs(i0.sigma_bound_c_per_m2), abs(i2.sigma_bound_c_per_m2), rel_tol=1e-3)

        # Independent Gauss check in layer 2: E(r) = (Q_free + Q_b0 + Q_b1) / (2*pi*eps0*L*r)
        r_test = 0.03
        q_tot_enc = q_exact + i0.total_bound_charge_c + i1.total_bound_charge_c
        assert isclose(sol.electric_field_at(r_test), q_tot_enc / (2.0 * pi * EPSILON_0 * L * r_test), rel_tol=1e-14)

    def test_equal_kappa_interface_has_continuous_field(self):
        prob = _basic_coax(
            0.01, 0.04, 0.045, 1.0, 100.0,
            gap_layers=((DielectricLayer(0.015, 3.0), DielectricLayer(0.015, 3.0)),),
        )
        sol = solve_cylindrical_stack(prob)
        e_mid = sol.electric_field_at(0.025)
        assert isclose(e_mid, sol.electric_field_at(0.025 - 1e-9), rel_tol=1e-6)


class TestBreakdownAndOptimalRadiusSweep:
    def test_single_layer_breakdown_exact_rounding_down(self):
        a, b, e_bd = 0.01, 0.03, 5.0e6
        prob = _basic_coax(a, b, 0.035, 1.0, 1.0, breakdown_field_v_per_m=e_bd)
        v_safe = max_safe_coaxial_voltage_v(prob, "core", "shield")
        v_ana = e_bd * a * log(b / a)
        assert isclose(v_safe, v_ana, rel_tol=1e-14)

        sol_safe = solve_cylindrical_stack(_basic_coax(a, b, 0.035, 1.0, v_safe, breakdown_field_v_per_m=e_bd))
        assert sol_safe.breakdown_violations == ()
        assert sol_safe.gap_layer_fields[0].exceeds_breakdown is False
        assert sol_safe.gap_layer_fields[0].breakdown_margin_v_per_m >= 0.0

        v_over = nextafter(v_safe, float("inf"))
        sol_over = solve_cylindrical_stack(_basic_coax(a, b, 0.035, 1.0, v_over, breakdown_field_v_per_m=e_bd))
        assert sol_over.breakdown_violations == ("gap0:layer0",)
        assert sol_over.gap_layer_fields[0].exceeds_breakdown is True
        assert sol_over.gap_layer_fields[0].breakdown_margin_v_per_m < 0.0

    def test_two_layer_outer_breaks_down_first(self):
        # Inner layer: a=0.01, k1=6, E_bd1=20 MV/m -> k1*a*E_bd1 = 1.2e6
        # Outer layer: rm=0.02, k2=2, E_bd2=10 MV/m -> k2*rm*E_bd2 = 0.4e6 (limiting!)
        a, rm, b = 0.01, 0.02, 0.04
        k1, k2 = 6.0, 2.0
        ebd1, ebd2 = 20.0e6, 10.0e6
        prob = _basic_coax(
            a, b, 0.045, 1.0, 1.0,
            gap_layers=((DielectricLayer(rm - a, k1), DielectricLayer(b - rm, k2)),),
            layer_breakdown_fields_v_per_m=((ebd1, ebd2),),
        )
        v_safe = max_safe_coaxial_voltage_v(prob, "core", "shield")
        v_ana = ebd2 * k2 * rm * (log(rm / a) / k1 + log(b / rm) / k2)
        assert isclose(v_safe, v_ana, rel_tol=1e-14)

        sol_over = solve_cylindrical_stack(
            replace(
                prob,
                groups=(
                    ConductorGroup(("core",), FixedPotential(v_safe * 1.001)),
                    ConductorGroup(("shield",), Grounded()),
                ),
            )
        )
        assert sol_over.breakdown_violations == ("gap0:layer1",)

    def test_olympiad_optimal_inner_radius_b_over_e_via_sweep_parameter(self):
        b = 0.10
        e_bd = 3.0e6

        def v_bd(a_m: float) -> float:
            p = _basic_coax(a_m, b, b + 0.005, 1.0, 1.0, breakdown_field_v_per_m=e_bd)
            return max_safe_coaxial_voltage_v(p, "core", "shield")

        sweep = sweep_parameter(
            v_bd, (0.005, 0.095), num_samples=37,
            parameter_name="a", parameter_unit="m",
            observable_name="V_bd", observable_unit="V",
        )
        assert sweep.maximum is not None
        assert sweep.maximum.interior is True
        assert isclose(sweep.maximum.parameter, b / e, rel_tol=1e-8)
        assert isclose(sweep.maximum.value, e_bd * b / e, rel_tol=1e-12)


class TestSwitchingQuasistaticAndAxialLineCharge:
    def test_three_shell_switching_thomson_heat_and_ground_transfer(self):
        conds = (
            ConcentricConductor("A", 0.0, 0.01),
            ConcentricConductor("B", 0.02, 0.025),
            ConcentricConductor("C", 0.05, 0.055),
        )
        # Charge B to 100 V with A and C grounded
        init = CylindricalStackProblem(
            conds, 1.0,
            (
                ConductorGroup(("A", "C"), Grounded()),
                ConductorGroup(("B",), FixedPotential(100.0)),
            ),
        )
        before = solve_cylindrical_stack(init)
        # Disconnect B (floating), wire B to A while C stays grounded -> redistributes charge on A+B!
        sw = switch_conductor_stack(
            before,
            (
                ConductorGroup(("A", "B"), Floating()),
                ConductorGroup(("C",), Grounded()),
            ),
        )
        # C0 (between A and B) is shorted out -> its stored energy is dissipated as heat!
        u_gap0 = 0.5 * before.capacitance_matrix_f[0][0] * 100.0**2
        assert sw.supply_work_j == 0.0
        assert sw.energy_residual_j > 0.0
        assert isclose(sw.energy_residual_j, u_gap0, rel_tol=1e-13)
        # Floating A+B conserves Q_A + Q_B
        q_ab_before = before.conductor_result("A").net_charge_c + before.conductor_result("B").net_charge_c
        q_ab_after = sw.after.conductor_result("A").net_charge_c + sw.after.conductor_result("B").net_charge_c
        assert isclose(q_ab_after, q_ab_before, rel_tol=1e-14)

    def test_quasistatic_dielectric_extraction_fixed_v_and_fixed_q(self):
        k = 4.0
        a, b, L, V0 = 0.01, 0.03, 1.0, 100.0
        p_filled = _basic_coax(a, b, 0.035, L, V0, gap_layers=((DielectricLayer(b - a, k),),))
        p_empty = _basic_coax(a, b, 0.035, L, V0, gap_layers=((DielectricLayer(b - a, 1.0),),))
        s_filled = solve_cylindrical_stack(p_filled)
        tr_v = quasistatic_stack_transition(s_filled, p_empty)

        c0 = 2.0 * pi * EPSILON_0 * L / log(b / a)
        c_i, c_f = k * c0, c0
        assert tr_v.energy_residual_j == 0.0
        assert isclose(tr_v.delta_field_energy_j, 0.5 * (c_f - c_i) * V0**2, rel_tol=1e-14)
        assert isclose(tr_v.supply_work_j, (c_f - c_i) * V0**2, rel_tol=1e-14)
        assert isclose(tr_v.external_work_j, 0.5 * (c_i - c_f) * V0**2, rel_tol=1e-14)
        assert tr_v.external_work_j > 0.0

        # Self-transition must be identically zero work
        tr_self = quasistatic_stack_transition(s_filled, s_filled.problem)
        assert tr_self.external_work_j == 0.0
        assert tr_self.delta_field_energy_j == 0.0
        assert tr_self.energy_residual_j == 0.0

        # Fixed-Q dielectric extraction
        q0 = s_filled.conductor_result("core").net_charge_c
        p_q_filled = CylindricalStackProblem(
            p_filled.conductors, L,
            (ConductorGroup(("core",), FixedNetCharge(q0)), ConductorGroup(("shield",), FixedNetCharge(-q0))),
            voltage_reference=CylindricalVoltageReference("shield", 0.0),
            gap_layers=((DielectricLayer(b - a, k),),),
        )
        p_q_empty = replace(p_q_filled, gap_layers=((DielectricLayer(b - a, 1.0),),))
        tr_q = quasistatic_stack_transition(solve_cylindrical_stack(p_q_filled), p_q_empty)
        assert tr_q.supply_work_j == 0.0
        assert tr_q.energy_residual_j == 0.0
        assert isclose(tr_q.external_work_j, 0.5 * q0**2 * (1.0 / c_f - 1.0 / c_i), rel_tol=1e-14)

    def test_hollow_shell_with_axial_line_charge(self):
        lam = 2e-9  # C/m
        L = 3.0
        prob = CylindricalStackProblem(
            conductors=(
                ConcentricConductor("inner", 0.02, 0.03),
                ConcentricConductor("outer", 0.06, 0.07),
            ),
            length_m=L,
            groups=(
                ConductorGroup(("inner",), FixedNetCharge(0.0)),
                ConductorGroup(("outer",), Grounded()),
            ),
            axial_line_charge_c_per_m=lam,
        )
        sol = solve_cylindrical_stack(prob)
        assert sol.has_axial_line_charge is True
        assert sol.field_energy_j is None
        assert sol.field_energy_per_length_j_per_m is None

        inner = sol.conductor_result("inner")
        outer = sol.conductor_result("outer")
        # Inner wall gets -lam*L; neutral inner shell pushes +lam*L to outer face; grounded outer gets -lam*L on inner face
        assert isclose(inner.inner_face_charge_c, -lam * L, rel_tol=1e-14)
        assert isclose(inner.outer_face_charge_c, lam * L, rel_tol=1e-14)
        assert isclose(outer.inner_face_charge_c, -lam * L, rel_tol=1e-14)
        assert outer.outer_face_charge_c == 0.0

        # Cavity field and potential
        r_cav = 0.01
        assert isclose(sol.electric_field_at(r_cav), lam / (2.0 * pi * EPSILON_0 * r_cav), rel_tol=1e-14)
        assert isclose(sol.displacement_at(r_cav), lam / (2.0 * pi * r_cav), rel_tol=1e-14)
        v_inner = lam * log(0.06 / 0.03) / (2.0 * pi * EPSILON_0)
        assert isclose(inner.potential_v, v_inner, rel_tol=1e-14)
        assert isclose(sol.potential_at(r_cav), v_inner + lam * log(0.02 / r_cav) / (2.0 * pi * EPSILON_0), rel_tol=1e-14)

        with pytest.raises(SingularField):
            sol.potential_at(0.0)
        with pytest.raises(SingularField):
            sol.electric_field_at(0.0)
        with pytest.raises(SingularField):
            sol.displacement_at(0.0)

        # Charge-only neutrality with axial line charge: Q_inner + Q_outer = -lam*L
        prob_q = CylindricalStackProblem(
            conductors=prob.conductors,
            length_m=L,
            groups=(
                ConductorGroup(("inner",), FixedNetCharge(0.0)),
                ConductorGroup(("outer",), FixedNetCharge(-lam * L)),
            ),
            voltage_reference=CylindricalVoltageReference("outer", 0.0),
            axial_line_charge_c_per_m=lam,
        )
        sol_q = solve_cylindrical_stack(prob_q)
        assert isclose(sol_q.conductor_result("inner").potential_v, v_inner, rel_tol=1e-14)


class TestCapacitiveNetworkComposition:
    def test_vertical_partially_filled_liquid_dielectric_axial_force(self):
        # Sardana Ch2 #121 / Solved #12: coaxial capacitor of length L filled to height h with liquid kappa
        a, b, L, k, V0 = 0.01, 0.02, 1.0, 5.0, 500.0
        h1, h2 = 0.30, 0.45

        def make_net(h: float) -> CapacitiveNetworkProblem:
            conds = (ConcentricConductor("in", 0.0, a), ConcentricConductor("out", b, b + 0.005))
            dummy_g = (ConductorGroup(("in",), Grounded()), ConductorGroup(("out",), Grounded()))
            wet = CylindricalStackProblem(conds, h, dummy_g, gap_layers=((DielectricLayer(b - a, k),),))
            dry = CylindricalStackProblem(conds, L - h, dummy_g, gap_layers=((DielectricLayer(b - a, 1.0),),))
            return CapacitiveNetworkProblem(
                blocks=(
                    CoupledStackBlock("wet", wet, {"in": "hi", "out": "gnd"}),
                    CoupledStackBlock("dry", dry, {"in": "hi", "out": "gnd"}),
                ),
                sources=(VoltageSource("V", "hi", "gnd", V0),),
                ground_nodes=("gnd",),
            )

        net1 = make_net(h1)
        net2 = make_net(h2)
        c_unit = 2.0 * pi * EPSILON_0 / log(b / a)
        # Equivalent capacitance (passive version)
        passive1 = replace(net1, sources=(), ground_nodes=())
        assert isclose(equivalent_capacitance_f(passive1, "hi", "gnd"), c_unit * (k * h1 + (L - h1)), rel_tol=1e-14)

        sol1 = solve_model(net1)
        tr = quasistatic_network_transition(sol1, net2)
        assert tr.energy_residual_j == 0.0
        # Electrostatic force pulling liquid upward: F_elec = +0.5 * V0^2 * dC/dh = 0.5 * V0^2 * c_unit * (k - 1)
        f_elec_exact = 0.5 * V0**2 * c_unit * (k - 1.0)
        assert isclose(tr.electrostatic_work_on_agent_j / (h2 - h1), f_elec_exact, rel_tol=1e-14)

    def test_hybrid_lumped_and_coaxial_breakdown_switching_and_self_transition(self):
        a, b = 0.01, 0.03
        coax = _basic_coax(a, b, 0.035, 1.0, 0.0, breakdown_field_v_per_m=2.0e6)
        c_coax = 2.0 * pi * EPSILON_0 / log(b / a)
        c_lump = c_coax  # equal capacitance -> 50/50 voltage divider!

        # Passive hybrid series network: coax (breakdown ~21972 V) in series with C1 (breakdown 30000 V)
        passive = CapacitiveNetworkProblem(
            capacitors=(CapacitorBranch("C1", "in", "mid", c_lump, breakdown_voltage_v=30000.0),),
            blocks=(CoupledStackBlock("coax", coax, {"core": "mid", "shield": "gnd"}),),
        )
        c_eq = equivalent_capacitance_f(passive, "in", "gnd")
        assert isclose(c_eq, 0.5 * c_coax, rel_tol=1e-14)

        # Coax breaks down first at V_coax = E_bd * a * ln(b/a), so V_in_max = 2 * V_coax
        v_safe = max_safe_terminal_voltage_v(passive, "in", "gnd")
        assert isclose(v_safe, 2.0 * 2.0e6 * a * log(b / a), rel_tol=1e-14)

        sol_safe = solve_model(
            replace(passive, sources=(VoltageSource("V", "in", "gnd", v_safe),), ground_nodes=("gnd",))
        )
        assert sol_safe.breakdown_violations == ()

        # Embedded cylindrical stack self-transition must have exact zero work (even at non-exact float V!)
        blk_sol = sol_safe.stack_results["coax"]
        assert isinstance(blk_sol, CylindricalStackSolution)
        tr_self = quasistatic_stack_transition(blk_sol, blk_sol.problem)
        assert tr_self.external_work_j == 0.0
        assert tr_self.delta_field_energy_j == 0.0
        assert tr_self.energy_residual_j == 0.0

        # Exceeding v_safe triggers coaxial breakdown surfaced in CapacitiveNetworkSolution.breakdown_violations
        sol_over = solve_model(
            replace(passive, sources=(VoltageSource("V", "in", "gnd", v_safe * 1.001),), ground_nodes=("gnd",))
        )
        assert sol_over.breakdown_violations == ("coax:gap0:layer0",)

        # Switching: charge coax to 100 V, then close switch to uncharged C1 -> half energy dissipated!
        net_open = CapacitiveNetworkProblem(
            capacitors=(CapacitorBranch("C1", "n1", "gnd", c_lump),),
            blocks=(CoupledStackBlock("coax", coax, {"core": "n2", "shield": "gnd"}),),
            sources=(VoltageSource("V", "n2", "gnd", 100.0),),
            switches=(IdealSwitch("S1", "n1", "n2", closed=False),),
            ground_nodes=("gnd",),
        )
        s0 = solve_model(net_open)
        sw = switch_capacitive_network(s0, sources=(), switches=(IdealSwitch("S1", "n1", "n2", closed=True),))
        u0 = 0.5 * c_coax * 100.0**2
        assert isclose(sw.energy_dissipated_j, 0.5 * u0, rel_tol=1e-13)
        assert isclose(sw.after.node_potentials_v["n1"], 50.0, rel_tol=1e-13)

        # Capacitive network viewer recognizes embedded cylindrical_stack kind
        rec = sample_capacitive_network_view(sw)
        assert rec["states"][0]["blocks"][0]["kind"] == "cylindrical_stack"
        html = render_capacitive_network_html(rec)
        assert "cylindrical_stack" in html

    def test_embedded_coaxial_nonexact_binary64_potentials_lossless_self_transition(self):
        # Mirror M47 Sol boundary probe: potentials 2^54+1 and 2^54+2 round in binary64,
        # yet embedded self-transition returns exact 0.0 J and standalone re-solve refuses cleanly.
        coax = _basic_coax(0.01, 0.02, 0.025, 1.0, 0.0)
        base_v = float(2**54)
        net = CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("coax", coax, {"core": "a", "shield": "b"}),),
            sources=(
                VoltageSource("V_base", "ref", "gnd", base_v),
                VoltageSource("V_a", "a", "ref", 1.0),
                VoltageSource("V_b", "b", "ref", 2.0),
            ),
            ground_nodes=("gnd",),
        )
        sol = solve_model(net)
        blk = sol.stack_results["coax"]
        assert isinstance(blk, CylindricalStackSolution)
        assert blk.field_energy_j > 0.0
        tr = quasistatic_stack_transition(blk, blk.problem)
        assert tr.external_work_j == 0.0
        assert tr.delta_field_energy_j == 0.0
        assert tr.energy_residual_j == 0.0
        with pytest.raises(UnsupportedProblem):
            solve_cylindrical_stack(blk.problem)


class TestPrecisionAndRefusals:
    def test_one_ulp_gap_large_radius_and_scale_invariance(self):
        # 1-ULP gap at r = 1.0 m: zero cancellation!
        r0 = 1.0
        r1 = nextafter(r0, float("inf"))
        p_ulp = _basic_coax(r0, r1, r1 + 0.1, 1.0, 1.0)
        s_ulp = solve_cylindrical_stack(p_ulp)
        # ln(1 + eps) = eps * (1 - eps/2 + ...)
        eps = r1 - r0
        c_ana = 2.0 * pi * EPSILON_0 / (eps * (1.0 - 0.5 * eps))
        assert isclose(s_ulp.capacitance_matrix_f[0][0], c_ana, rel_tol=1e-13)

        # Large radius thin gap: r_in = 1e6, r_out = 1e6 + 1e-6 (compare against actual binary64 gap)
        r_big_in = 1e6
        r_big_out = 1e6 + 1e-6
        p_big = _basic_coax(r_big_in, r_big_out, r_big_in + 1.0, 1.0, 10.0)
        s_big = solve_cylindrical_stack(p_big)
        rel_gap = (r_big_out - r_big_in) / r_big_in
        c_big = 2.0 * pi * EPSILON_0 / (rel_gap * (1.0 - 0.5 * rel_gap))
        assert isclose(s_big.capacitance_matrix_f[0][0], c_big, rel_tol=1e-13)

        # Scale invariance: C/L depends only on b/a across 100 orders of magnitude
        s_tiny = solve_cylindrical_stack(_basic_coax(1e-100, 2e-100, 3e-100, 1.0, 1.0))
        s_unit = solve_cylindrical_stack(_basic_coax(1.0, 2.0, 3.0, 1.0, 1.0))
        assert isclose(s_tiny.capacitance_matrix_f[0][0], s_unit.capacitance_matrix_f[0][0], rel_tol=1e-14)

    def test_explicit_refusals_and_domain_guards(self):
        # Nonzero exterior displacement
        with pytest.raises(UnsupportedProblem):
            _basic_coax(d_outer_c_per_m2=1e-9)
        # Single conductor
        with pytest.raises(UnsupportedProblem):
            CylindricalStackProblem(
                (ConcentricConductor("only", 0.0, 0.01),), 1.0, (ConductorGroup(("only",), Grounded()),)
            )
        # Touching/overlapping radii
        with pytest.raises(UnsupportedProblem):
            CylindricalStackProblem(
                (ConcentricConductor("a", 0.0, 0.02), ConcentricConductor("b", 0.02, 0.03)),
                1.0,
                (ConductorGroup(("a",), Grounded()), ConductorGroup(("b",), Grounded())),
            )
        # Axial line charge on solid core
        with pytest.raises(UnsupportedProblem):
            _basic_coax(axial_line_charge_c_per_m=1e-9)
        # Both uniform and per-layer breakdown fields
        with pytest.raises(UnsupportedProblem):
            _basic_coax(breakdown_field_v_per_m=1e6, layer_breakdown_fields_v_per_m=((1e6,),))
        # Wrong per-layer breakdown shape
        with pytest.raises(UnsupportedProblem):
            _basic_coax(layer_breakdown_fields_v_per_m=((1e6, 2e6),))
        # Wrong voltage reference type
        with pytest.raises(UnsupportedProblem):
            _basic_coax(voltage_reference=PlanarVoltageReference("core", 0.0))
        # Unneutral charge-only stack
        with pytest.raises(UnsupportedProblem):
            solve_cylindrical_stack(
                CylindricalStackProblem(
                    (ConcentricConductor("a", 0.0, 0.01), ConcentricConductor("b", 0.02, 0.03)),
                    1.0,
                    (ConductorGroup(("a",), FixedNetCharge(1e-9)), ConductorGroup(("b",), FixedNetCharge(0.0))),
                    voltage_reference=CylindricalVoltageReference("b", 0.0),
                )
            )
        # CoupledStackBlock with infinity_node or axial line charge
        with pytest.raises(UnsupportedProblem):
            CoupledStackBlock("c", _basic_coax(), {"core": "n1", "shield": "n2"}, infinity_node="gnd")
        hollow_line = CylindricalStackProblem(
            (ConcentricConductor("a", 0.01, 0.02), ConcentricConductor("b", 0.04, 0.05)),
            1.0,
            (ConductorGroup(("a",), Grounded()), ConductorGroup(("b",), Grounded())),
            axial_line_charge_c_per_m=1e-9,
        )
        with pytest.raises(UnsupportedProblem):
            CoupledStackBlock("c", hollow_line, {"a": "n1", "b": "n2"})
        sol_line = solve_cylindrical_stack(hollow_line)
        with pytest.raises(UnsupportedProblem):
            switch_conductor_stack(sol_line, hollow_line.groups)
        with pytest.raises(UnsupportedProblem):
            quasistatic_stack_transition(sol_line, hollow_line)
        with pytest.raises(UnsupportedProblem):
            max_safe_coaxial_voltage_v(hollow_line, "a", "b")

        # Negative radius and conductor-wall SingularField
        sol = solve_cylindrical_stack(_basic_coax())
        with pytest.raises(ValueError):
            sol.potential_at(-0.01)
        with pytest.raises(SingularField):
            sol.electric_field_at(0.01)
        with pytest.raises(SingularField):
            sol.displacement_at(0.04)


class TestVisualsFacadeAndExample:
    def test_html_report_escaping_json_roundtrip_and_pathlike(self, tmp_path: Path):
        prob = CylindricalStackProblem(
            conductors=(
                ConcentricConductor('core"</script>', 0.0, 0.01),
                ConcentricConductor("shield&<1>", 0.04, 0.045),
            ),
            length_m=1.0,
            groups=(
                ConductorGroup(('core"</script>',), FixedPotential(100.0)),
                ConductorGroup(("shield&<1>",), Grounded()),
            ),
            gap_layers=((DielectricLayer(0.01, 4.0), DielectricLayer(0.02, 2.0)),),
            layer_breakdown_fields_v_per_m=((15.0e6, 10.0e6),),
        )
        sol = solve_model(prob)
        rec = sample_cylindrical_stack_view(sol, samples_per_layer=11)
        assert rec["schema"] == "conductor_sim.cylindrical_stack_view.v1"
        html = render_cylindrical_stack_html(rec, title='Coax </script><img src=x>')
        assert "</script><img" not in html
        assert "<svg" in html

        # Extract embedded JSON and confirm strict round-trip
        m = re.search(r'<script id="cylindrical-stack-data" type="application/json">(.*?)</script>', html, re.S)
        assert m is not None
        parsed = json.loads(m.group(1))
        assert parsed["schema"] == "conductor_sim.cylindrical_stack_view.v1"
        assert parsed["states"][0]["conductors"][0]["conductor_id"] == 'core"</script>'

        # Custom os.PathLike writer
        class _CustomPath(os.PathLike):
            def __init__(self, target: Path) -> None:
                self._target = target

            def __fspath__(self) -> str:
                return str(self._target)

        out_path = tmp_path / "coax_custom.html"
        written = write_cylindrical_stack_html(rec, _CustomPath(out_path), title='Coax </script><img src=x>')
        assert written == out_path
        assert out_path.read_text(encoding="utf-8") == html

        # Thin-gap large-radius coaxial stack must display distinct full-precision radii in tables
        thin_prob = _basic_coax(1.0, 1.0 + 1e-6, 1.0 + 2e-6, 1.0, 10.0)
        thin_html = render_cylindrical_stack_html(sample_cylindrical_stack_view(thin_prob))
        assert f"<td>{1.0 + 1e-6!r}</td>" in thin_html

        # Unified facade report for solution and transition
        out_facade = export_html_report(sol, tmp_path / "facade_coax.html")
        assert "<svg" in out_facade.read_text(encoding="utf-8")
        tr = quasistatic_stack_transition(sol, sol.problem)
        html_tr = render_html_report(tr)
        assert "Quasi-Static Transition Ledger" in html_tr
        with pytest.raises(UnsupportedProblem):
            render_html_report(sol, resolution=21)

    def test_facade_catalog_summary_and_observable_audit(self):
        caps = describe_capabilities()
        matches = find_capabilities("coaxial dielectric breakdown")
        assert matches and matches[0]["family_id"] == "cylindrical_stack"

        entry = next(f for f in caps["families"] if f["family_id"] == "cylindrical_stack")
        for obs_name in entry["supported_observables"]:
            assert hasattr(CylindricalStackSolution, obs_name) or hasattr(conductor_sim, obs_name), (
                f"advertised observable {obs_name!r} missing from CylindricalStackSolution / conductor_sim"
            )

        sol = solve_model(_basic_coax(breakdown_field_v_per_m=1.0e3))
        summary = summarize_result(sol)
        assert summary["family"] == "cylindrical_stack"
        assert summary["invariants"]["all_within_breakdown_limits"] is False
        assert summary["invariants"]["breakdown_violations"] == ["gap0:layer0"]
        json.dumps(summary, allow_nan=False)

        tr_summary = summarize_result(quasistatic_stack_transition(sol, sol.problem))
        assert tr_summary["family"] == "cylindrical_stack"
        assert tr_summary["invariants"]["reversible_exact_zero_residual"] is True

    def test_example_script_runs_cleanly(self, tmp_path: Path):
        repo_root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root / "src")
        proc = subprocess.run(
            [sys.executable, str(repo_root / "examples" / "coaxial_cylindrical_stack.py"), "--out", str(tmp_path)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert (tmp_path / "coaxial_cable_report.html").is_file()
        assert (tmp_path / "coaxial_optimal_radius_sweep.html").is_file()
        assert "Optimal inner radius" in proc.stdout


class TestSolV1RegressionProbes:
    def test_safe_voltage_refuses_unsolvable_overflow_and_underflow_limits(self):
        # P1: safe-voltage APIs must never return a voltage whose solve fails on overflow or underflow
        for length, rating in ((1e300, 1e100), (1.0, 1e-320)):
            stack = CylindricalStackProblem(
                (ConcentricConductor("a", 0.0, 1.0), ConcentricConductor("b", 2.0, 2.0)),
                length,
                (ConductorGroup(("a",), FixedPotential(1.0)), ConductorGroup(("b",), Grounded())),
                breakdown_field_v_per_m=rating,
            )
            with pytest.raises(UnsupportedProblem):
                max_safe_coaxial_voltage_v(stack, "a", "b")
            net = CapacitiveNetworkProblem(
                blocks=(CoupledStackBlock("coax", stack, {"a": "A", "b": "G"}),),
                capacitors=(CapacitorBranch("lump", "A", "G", 1.0),),
            )
            with pytest.raises(UnsupportedProblem):
                max_safe_terminal_voltage_v(net, "A", "G")

    def test_unit_probe_does_not_overflow_when_actual_safe_voltage_is_solvable(self):
        # P2 #2: tiny radii where 1V overflows breakdown margin, yet actual safe voltage ~6.93e-151 V solves cleanly
        stack = CylindricalStackProblem(
            (ConcentricConductor("a", 0.0, 1e-310), ConcentricConductor("b", 2e-310, 2e-310)),
            1.0,
            (ConductorGroup(("a",), FixedPotential(1.0)), ConductorGroup(("b",), Grounded())),
            breakdown_field_v_per_m=1e160,
        )
        v_safe = max_safe_coaxial_voltage_v(stack, "a", "b")
        assert isclose(v_safe, 1e160 * 1e-310 * log(2.0), rel_tol=1e-14)
        sol_safe = solve_cylindrical_stack(
            replace(
                stack,
                groups=(ConductorGroup(("a",), FixedPotential(v_safe)), ConductorGroup(("b",), Grounded())),
            )
        )
        assert sol_safe.breakdown_violations == ()

        net = CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("coax", stack, {"a": "A", "b": "G"}),),
            capacitors=(CapacitorBranch("lump", "A", "G", 1.0),),
        )
        v_net = max_safe_terminal_voltage_v(net, "A", "G")
        assert v_net == v_safe
        sol_net = solve_model(
            replace(net, sources=(VoltageSource("V", "A", "G", v_net),), ground_nodes=("G",))
        )
        assert sol_net.breakdown_violations == ()

    def test_charge_only_1ulp_neutrality_preserves_zero_gauge_and_self_transition(self):
        # P2 #3: zero-charge gauge conductor stays exact 0 C and self-transition returns exact 0 J
        stack = CylindricalStackProblem(
            (
                ConcentricConductor("a", 0.0, 1.0),
                ConcentricConductor("b", 2.0, 2.0),
                ConcentricConductor("c", 3.0, 3.0),
            ),
            1.0,
            (
                ConductorGroup(("a",), FixedNetCharge(0.0)),
                ConductorGroup(("b",), FixedNetCharge(1e-9)),
                ConductorGroup(("c",), FixedNetCharge(-nextafter(1e-9, 0.0))),
            ),
            voltage_reference=CylindricalVoltageReference("a", 0.0),
        )
        solved = solve_cylindrical_stack(stack)
        assert solved.conductor_result("a").net_charge_c == 0.0
        tr = quasistatic_stack_transition(solved, stack)
        assert tr.external_work_j == 0.0
        assert tr.delta_field_energy_j == 0.0
        assert tr.energy_residual_j == 0.0

    def test_extreme_unbalanced_axial_charge_raises_unsupported_not_overflow(self):
        # P2 #4: extreme axial charge neutrality failure raises UnsupportedProblem, not raw OverflowError
        stack = CylindricalStackProblem(
            (ConcentricConductor("a", 0.25, 1.0), ConcentricConductor("b", 2.0, 2.0)),
            2.0,
            (
                ConductorGroup(("a",), FixedNetCharge(-sys.float_info.max)),
                ConductorGroup(("b",), FixedNetCharge(-1.0)),
            ),
            voltage_reference=CylindricalVoltageReference("b", 0.0),
            axial_line_charge_c_per_m=sys.float_info.max,
        )
        with pytest.raises(UnsupportedProblem):
            solve_cylindrical_stack(stack)

    def test_report_handles_float_max_common_mode_and_rejects_malformed_records(self):
        from copy import deepcopy
        from math import ulp

        # P2 #5: finite common-mode voltage at sys.float_info.max renders cleanly without overflow
        stack = CylindricalStackProblem(
            (ConcentricConductor("a", 0.0, 1.0), ConcentricConductor("b", 2.0, 2.0)),
            1.0,
            (ConductorGroup(("a", "b"), FixedPotential(sys.float_info.max)),),
        )
        html = render_html_report(solve_cylindrical_stack(stack))
        assert "<svg" in html

        # P2 #6: malformed profile lengths and non-bool exceeds_breakdown raise ValueError
        rec = sample_cylindrical_stack_view(_basic_coax(breakdown_field_v_per_m=10.0))
        bad_len = deepcopy(rec)
        bad_len["states"][0]["profile"]["potential_v"].pop()
        with pytest.raises(ValueError):
            render_cylindrical_stack_html(bad_len)

        bad_flag = deepcopy(rec)
        bad_flag["states"][0]["gap_layers"][0]["exceeds_breakdown"] = "false"
        with pytest.raises(ValueError):
            render_cylindrical_stack_html(bad_flag)

        # P2 #7a: sub-ULP dielectric layer split is explicitly refused rather than reporting zero width
        width = ulp(1.0)
        with pytest.raises(UnsupportedProblem):
            CylindricalStackProblem(
                (ConcentricConductor("a", 0.0, 1.0), ConcentricConductor("b", nextafter(1.0, float("inf")), 2.0)),
                1.0,
                (ConductorGroup(("a",), FixedPotential(1.0)), ConductorGroup(("b",), Grounded())),
                gap_layers=((DielectricLayer(width / 4.0, 2.0), DielectricLayer(3.0 * width / 4.0, 3.0)),),
            )

        # P2 #7b: active axial line charge inside ulp(0.0) cavity never emits a finite field sample at r = 0
        tiny_cav = CylindricalStackProblem(
            (ConcentricConductor("a", ulp(0.0), 1.0), ConcentricConductor("b", 2.0, 2.0)),
            1.0,
            (ConductorGroup(("a",), FixedPotential(0.0)), ConductorGroup(("b",), Grounded())),
            axial_line_charge_c_per_m=ulp(0.0),
        )
        tiny_sol = solve_cylindrical_stack(tiny_cav)
        tiny_prof = sample_cylindrical_stack_view(tiny_sol)["states"][0]["profile"]
        for r_val, e_val in zip(tiny_prof["r_m"], tiny_prof["electric_field_v_per_m"]):
            assert not (r_val == 0.0 and e_val is not None)


class TestSolV2RegressionProbes:
    def test_network_safe_voltage_respects_declared_first_terminal_ground(self):
        from conductor_sim import PlanarStackProblem

        # v2 P1: grounding A (the first query terminal) underflows intermediate node M, so safe voltage must refuse;
        # grounding B keeps V(M) == 1.0 V, finite Q, finite E, and finite field_energy_j.
        planar = PlanarStackProblem(
            ("a", "b"),
            (0.0, 1e-200),
            1e200,
            (ConductorGroup(("a",), Grounded()), ConductorGroup(("b",), Grounded())),
            d_left_c_per_m2=0.0,
            d_right_c_per_m2=0.0,
            permittivity_f_per_m=1.0,
        )
        net_a_gnd = CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("p", planar, {"a": "A", "b": "M"}),),
            capacitors=(CapacitorBranch("lump", "M", "B", 1e75, breakdown_voltage_v=1.0),),
            ground_nodes=("A",),
        )
        with pytest.raises(UnsupportedProblem):
            max_safe_terminal_voltage_v(net_a_gnd, "A", "B")

        # With B grounded, the same network solves cleanly at 1.0 V with finite embedded energy
        net_b_gnd = replace(net_a_gnd, ground_nodes=("B",))
        v_safe = max_safe_terminal_voltage_v(net_b_gnd, "A", "B")
        assert v_safe == 1.0
        sol_b = solve_model(replace(net_b_gnd, sources=(VoltageSource("src", "A", "B", v_safe),)))
        assert sol_b.breakdown_violations == ()
        assert sol_b.stack_results["p"].field_energy_j > 0.0

        # Original v2 coax reproducer (L=1e300) also refuses cleanly on ground_nodes=("A",)
        coax = CylindricalStackProblem(
            (ConcentricConductor("a", 0.0, 1.0), ConcentricConductor("b", nextafter(1.0, float("inf")), 2.0)),
            1e300,
            (ConductorGroup(("a",), Grounded()), ConductorGroup(("b",), Grounded())),
        )
        coax_net = CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("coax", coax, {"a": "A", "b": "M"}),),
            capacitors=(CapacitorBranch("lump", "M", "B", 1e-20, breakdown_voltage_v=1.0),),
            ground_nodes=("A",),
        )
        with pytest.raises(UnsupportedProblem):
            max_safe_terminal_voltage_v(coax_net, "A", "B")

    def test_neutrality_reconciliation_never_reverses_tiny_charge(self):
        # v2 P2 #2: (1e-40, 1e-9, -nextafter(1e-9, 0)) must keep 1e-40 positive on both coax and planar stacks
        from conductor_sim import PlanarStackProblem

        coax = CylindricalStackProblem(
            (
                ConcentricConductor("a", 0.0, 1.0),
                ConcentricConductor("b", 2.0, 2.0),
                ConcentricConductor("c", 3.0, 3.0),
            ),
            1.0,
            (
                ConductorGroup(("a",), FixedNetCharge(1e-40)),
                ConductorGroup(("b",), FixedNetCharge(1e-9)),
                ConductorGroup(("c",), FixedNetCharge(-nextafter(1e-9, 0.0))),
            ),
            voltage_reference=CylindricalVoltageReference("b", 0.0),
        )
        sol_c = solve_cylindrical_stack(coax)
        assert sol_c.conductor_result("a").net_charge_c == 1e-40
        assert sol_c.electric_field_at(1.5) > 0.0

        planar = PlanarStackProblem(
            ("a", "b", "c"),
            (0.0, 1.0, 2.0),
            1.0,
            (
                ConductorGroup(("a",), FixedNetCharge(1e-40)),
                ConductorGroup(("b",), FixedNetCharge(1e-9)),
                ConductorGroup(("c",), FixedNetCharge(-nextafter(1e-9, 0.0))),
            ),
            d_left_c_per_m2=0.0,
            d_right_c_per_m2=0.0,
            voltage_reference=PlanarVoltageReference("b", 0.0),
        )
        sol_p = solve_model(planar)
        assert sol_p.plate_results[0].net_charge_c == 1e-40
        assert sol_p.electric_field_at(0.5) > 0.0

    def test_standalone_safe_voltage_verifies_field_energy_representability(self):
        # v2 P2 #3: energy overflow (1e160 V/m) and underflow (1e-160 V/m) must both be refused
        for rating in (1e160, 1e-160):
            stack = CylindricalStackProblem(
                (ConcentricConductor("a", 0.0, 1.0), ConcentricConductor("b", 2.0, 2.0)),
                1.0,
                (ConductorGroup(("a",), FixedPotential(1.0)), ConductorGroup(("b",), Grounded())),
                breakdown_field_v_per_m=rating,
            )
            with pytest.raises(UnsupportedProblem):
                max_safe_coaxial_voltage_v(stack, "a", "b")

    def test_report_rejects_deleted_exceeds_breakdown_and_out_of_range_discontinuity(self):
        from copy import deepcopy

        stack = CylindricalStackProblem(
            (ConcentricConductor("a", 0.0, 1.0), ConcentricConductor("b", 2.0, 2.0)),
            1.0,
            (ConductorGroup(("a",), FixedPotential(1.0)), ConductorGroup(("b",), Grounded())),
            breakdown_field_v_per_m=1.0,
        )
        rec = sample_cylindrical_stack_view(stack)
        deleted_flag = deepcopy(rec)
        del deleted_flag["states"][0]["gap_layers"][0]["exceeds_breakdown"]
        with pytest.raises(ValueError):
            render_cylindrical_stack_html(deleted_flag)

        huge_disc = deepcopy(rec)
        huge_disc["states"][0]["profile"]["discontinuities"].append({"r_m": sys.float_info.max})
        with pytest.raises(ValueError):
            render_cylindrical_stack_html(huge_disc)


class TestSolV3RegressionProbes:
    def test_network_safe_voltage_honors_voltage_reference_node(self):
        from conductor_sim import PlanarStackProblem

        # v3 P1: voltage_reference_node="A" has the same intermediate underflow as ground_nodes=("A",)
        planar = PlanarStackProblem(
            ("a", "b"),
            (0.0, 1e-200),
            1e200,
            (ConductorGroup(("a",), Grounded()), ConductorGroup(("b",), Grounded())),
            d_left_c_per_m2=0.0,
            d_right_c_per_m2=0.0,
            permittivity_f_per_m=1.0,
        )
        net_a_ref = CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("p", planar, {"a": "A", "b": "M"}),),
            capacitors=(CapacitorBranch("lump", "M", "B", 1e75, breakdown_voltage_v=1.0),),
            voltage_reference_node="A",
        )
        with pytest.raises(UnsupportedProblem):
            max_safe_terminal_voltage_v(net_a_ref, "A", "B")

        net_b_ref = replace(net_a_ref, voltage_reference_node="B")
        v_safe = max_safe_terminal_voltage_v(net_b_ref, "A", "B")
        assert v_safe == 1.0
        sol_b = solve_model(replace(net_b_ref, sources=(VoltageSource("src", "A", "B", v_safe),)))
        assert sol_b.breakdown_violations == ()
        assert sol_b.stack_results["p"].field_energy_j > 0.0

        # Original v3 coax reproducer with voltage_reference_node="A" also refuses cleanly
        coax = CylindricalStackProblem(
            (ConcentricConductor("a", 0.0, 1.0), ConcentricConductor("b", nextafter(1.0, float("inf")), 2.0)),
            1e300,
            (ConductorGroup(("a",), Grounded()), ConductorGroup(("b",), Grounded())),
        )
        coax_ref = CapacitiveNetworkProblem(
            blocks=(CoupledStackBlock("coax", coax, {"a": "A", "b": "M"}),),
            capacitors=(CapacitorBranch("lump", "M", "B", 1e-20, breakdown_voltage_v=1.0),),
            voltage_reference_node="A",
        )
        with pytest.raises(UnsupportedProblem):
            max_safe_terminal_voltage_v(coax_ref, "A", "B")

    def test_neutrality_reconciliation_avoids_float_max_overflow(self):
        from math import ulp

        # v3 P2 #2: candidate selection must skip float_info.max + residual overflow and pick finite candidate
        m = sys.float_info.max
        stack = CylindricalStackProblem(
            (
                ConcentricConductor("a", 0.0, 1.0),
                ConcentricConductor("b", 2.0, 2.0),
                ConcentricConductor("c", 3.0, 3.0),
            ),
            1e200,
            (
                ConductorGroup(("a",), FixedNetCharge(m)),
                ConductorGroup(("b",), FixedNetCharge(-nextafter(m, 0.0))),
                ConductorGroup(("c",), FixedNetCharge(-1.75 * ulp(m))),
            ),
            permittivity_f_per_m=1e200,
            voltage_reference=CylindricalVoltageReference("b", 0.0),
        )
        sol = solve_cylindrical_stack(stack)
        assert sol.conductor_result("a").net_charge_c == m
        assert sol.conductor_result("b").net_charge_c < 0.0

    def test_report_rejects_per_layer_breakdown_flag_inconsistency(self):
        from copy import deepcopy

        # v3 P2 #3: flipping one of two failing layers to exceeds_breakdown=False must be rejected
        stack = CylindricalStackProblem(
            (ConcentricConductor("a", 0.0, 1.0), ConcentricConductor("b", 2.0, 2.0)),
            1.0,
            (ConductorGroup(("a",), FixedPotential(10.0)), ConductorGroup(("b",), Grounded())),
            gap_layers=((DielectricLayer(0.5, 1.0), DielectricLayer(0.5, 2.0)),),
            layer_breakdown_fields_v_per_m=((1.0, 1.0),),
        )
        rec = sample_cylindrical_stack_view(stack)
        assert rec["states"][0]["breakdown_violations"] == ["gap0:layer0", "gap0:layer1"]
        corrupted = deepcopy(rec)
        corrupted["states"][0]["gap_layers"][0]["exceeds_breakdown"] = False
        with pytest.raises(ValueError):
            render_cylindrical_stack_html(corrupted)

    def test_network_safe_voltage_verifies_embedded_coaxial_energy_per_length(self):
        # v3 P2 #4: both (1e100, 1e-160) and (1e-100, 1e160) overflow/underflow energy_per_length
        for length, rating in ((1e100, 1e-160), (1e-100, 1e160)):
            coax = CylindricalStackProblem(
                (ConcentricConductor("a", 0.0, 1.0), ConcentricConductor("b", 2.0, 2.0)),
                length,
                (ConductorGroup(("a",), Grounded()), ConductorGroup(("b",), Grounded())),
                breakdown_field_v_per_m=rating,
            )
            net = CapacitiveNetworkProblem(
                blocks=(CoupledStackBlock("coax", coax, {"a": "A", "b": "B"}),),
                ground_nodes=("B",),
            )
            with pytest.raises(UnsupportedProblem):
                max_safe_terminal_voltage_v(net, "A", "B")


class TestSolV4RegressionProbes:
    def test_report_rejects_tampered_breakdown_rating_below_displayed_peak(self):
        from copy import deepcopy

        # v4 P2 #1: lowering breakdown_field_v_per_m below max_field_magnitude_v_per_m must be rejected
        stack = CylindricalStackProblem(
            (ConcentricConductor("a", 0.0, 1.0), ConcentricConductor("b", 2.0, 2.0)),
            1.0,
            (ConductorGroup(("a",), FixedPotential(10.0)), ConductorGroup(("b",), Grounded())),
            breakdown_field_v_per_m=100.0,
        )
        rec = sample_cylindrical_stack_view(stack)
        tampered = deepcopy(rec)
        tampered["states"][0]["gap_layers"][0]["breakdown_field_v_per_m"] = 1.0
        with pytest.raises(ValueError):
            render_cylindrical_stack_html(tampered)

    def test_subnormal_same_sign_charges_are_refused_as_non_neutral(self):
        from math import ulp

        # v4 P2 #2: two strictly positive subnormal charges (u, 2*u) must be refused, never sign-flipped
        u = ulp(0.0)
        stack = CylindricalStackProblem(
            (ConcentricConductor("a", 0.0, 0.1), ConcentricConductor("b", 0.2, 0.2)),
            0.1,
            (
                ConductorGroup(("a",), FixedNetCharge(u)),
                ConductorGroup(("b",), FixedNetCharge(2.0 * u)),
            ),
            permittivity_f_per_m=1.0,
            voltage_reference=CylindricalVoltageReference("b", 0.0),
        )
        with pytest.raises(UnsupportedProblem):
            solve_cylindrical_stack(stack)

    def test_correctly_rounded_subnormal_cavity_balance_is_accepted(self):
        from math import ulp

        # v5 P2: exact enclosed charge 7.875*u rounds in binary64 to 8*u; (-8*u, 0.0) must solve cleanly
        u = ulp(0.0)
        sol = solve_cylindrical_stack(
            CylindricalStackProblem(
                (ConcentricConductor("a", 0.05, 0.1), ConcentricConductor("b", 0.2, 0.2)),
                1.125,
                (
                    ConductorGroup(("a",), FixedNetCharge(-(7 * u * 1.125))),
                    ConductorGroup(("b",), FixedNetCharge(0.0)),
                ),
                permittivity_f_per_m=1.0,
                axial_line_charge_c_per_m=7 * u,
                voltage_reference=CylindricalVoltageReference("b", 0.0),
            )
        )
        assert sol.conductor_result("a").net_charge_c == -(7 * u * 1.125)
        assert sol.conductor_result("b").net_charge_c == 0.0
        assert sol.gap_enclosed_charges_c == (0.0,)

    def test_half_ulp_cavity_balance_is_order_invariant_and_preserves_authored_charges(self):
        from math import ulp

        # v6 P2: exact axial charge 10.5*u with two equal -5*u shells must allocate -5.25*u each,
        # preserving (-5*u, -5*u) and identical gap charge regardless of group ordering.
        u = ulp(0.0)
        shells = (ConcentricConductor("a", 0.01, 0.02), ConcentricConductor("b", 0.03, 0.04))
        groups = tuple(ConductorGroup((name,), FixedNetCharge(-5 * u)) for name in ("a", "b"))
        sol_fwd = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells, 1.5, groups, permittivity_f_per_m=1e-12,
                axial_line_charge_c_per_m=7 * u,
                voltage_reference=CylindricalVoltageReference("b", 0.0),
            )
        )
        sol_rev = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells, 1.5, groups[::-1], permittivity_f_per_m=1e-12,
                axial_line_charge_c_per_m=7 * u,
                voltage_reference=CylindricalVoltageReference("b", 0.0),
            )
        )
        assert tuple(c.net_charge_c for c in sol_fwd.conductor_results) == (-5 * u, -5 * u)
        assert tuple(c.net_charge_c for c in sol_rev.conductor_results) == (-5 * u, -5 * u)
        assert sol_fwd.gap_enclosed_charges_c == sol_rev.gap_enclosed_charges_c
        assert sol_fwd.conductor_result("a").potential_v == sol_rev.conductor_result("a").potential_v

    def test_unequal_subnormal_cavity_balance_leaves_smaller_shell_untouched(self):
        from math import ulp

        # v7 P2: (-9*u, -u) with L=1.9375 and axial 5*u -> exact -9.6875*u; only the unique max
        # shell (-9*u) absorbs -0.3125*u, leaving -u untouched so Q_b / L = -(16/31)*u does not underflow.
        u = ulp(0.0)
        shells = (ConcentricConductor("a", 0.01, 0.02), ConcentricConductor("b", 0.03, 0.04))
        groups = (
            ConductorGroup(("a",), FixedNetCharge(-9 * u)),
            ConductorGroup(("b",), FixedNetCharge(-u)),
        )
        for order in (groups, groups[::-1]):
            sol = solve_cylindrical_stack(
                CylindricalStackProblem(
                    shells, 1.9375, order, permittivity_f_per_m=1e-12,
                    axial_line_charge_c_per_m=5 * u,
                    voltage_reference=CylindricalVoltageReference("b", 0.0),
                )
            )
            assert sol.conductor_result("a").net_charge_c == -9 * u
            assert sol.conductor_result("b").net_charge_c == -u
            assert sol.gap_linear_charge_densities_c_per_m == (u,)

    def test_v8_subnormal_surface_density_and_half_ulp_tie_preserve_authored_charges(self):
        from math import ulp

        u = ulp(0.0)
        # v8 P2 #1: (-u, -9*u) with L=1.375, r_b_in=2.0, axial=7*u keeps inner surface density representable
        shells1 = (ConcentricConductor("a", 0.5, 1.0), ConcentricConductor("b", 2.0, 3.0))
        groups1 = (
            ConductorGroup(("a",), FixedNetCharge(-u)),
            ConductorGroup(("b",), FixedNetCharge(-9 * u)),
        )
        for order in (groups1, groups1[::-1]):
            sol1 = solve_cylindrical_stack(
                CylindricalStackProblem(
                    shells1, 1.375, order, permittivity_f_per_m=1e-12,
                    axial_line_charge_c_per_m=7 * u,
                    voltage_reference=CylindricalVoltageReference("b", 0.0),
                )
            )
            assert sol1.conductor_result("a").net_charge_c == -u
            assert sol1.conductor_result("b").net_charge_c == -9 * u
            assert sol1.conductor_result("b").inner_sigma_c_per_m2 == -u

        # v8 P2 #2: (-15*u, -u) with L=1.9375, axial=8*u (exact 15.5*u) preserves both authored charges
        shells2 = (ConcentricConductor("a", 0.01, 0.02), ConcentricConductor("b", 0.03, 0.04))
        groups2 = (
            ConductorGroup(("a",), FixedNetCharge(-15 * u)),
            ConductorGroup(("b",), FixedNetCharge(-u)),
        )
        for order in (groups2, groups2[::-1]):
            sol2 = solve_cylindrical_stack(
                CylindricalStackProblem(
                    shells2, 1.9375, order, permittivity_f_per_m=1e-12,
                    axial_line_charge_c_per_m=8 * u,
                    voltage_reference=CylindricalVoltageReference("b", 0.0),
                )
            )
            assert sol2.conductor_result("a").net_charge_c == -15 * u
            assert sol2.conductor_result("b").net_charge_c == -u
            assert sol2.conductor_result("b").linear_charge_density_c_per_m == -u

    def test_v9_box_feasible_four_shell_mixed_sign_and_two_shell_split(self):
        from math import ulp

        u = ulp(0.0)
        # v9 P2 #1: 4-shell mixed-sign stack preserves all four authored charges and outer sigma_in = -u
        shells1 = (
            ConcentricConductor("a", 0.01, 0.02),
            ConcentricConductor("b", 0.04, 0.06),
            ConcentricConductor("c", 0.10, 0.15),
            ConcentricConductor("d", 0.292, 0.35),
        )
        groups1 = (
            ConductorGroup(("a",), FixedNetCharge(u)),
            ConductorGroup(("b",), FixedNetCharge(-u)),
            ConductorGroup(("c",), FixedNetCharge(-u)),
            ConductorGroup(("d",), FixedNetCharge(-u)),
        )
        for order in (groups1, groups1[::-1]):
            sol1 = solve_cylindrical_stack(
                CylindricalStackProblem(
                    shells1, 1.25, order, permittivity_f_per_m=1e-12,
                    axial_line_charge_c_per_m=2 * u,
                    voltage_reference=CylindricalVoltageReference("d", 0.0),
                )
            )
            assert tuple(c.net_charge_c for c in sol1.conductor_results) == (u, -u, -u, -u)
            assert sol1.conductor_result("d").inner_sigma_c_per_m2 == -u

        # v9 P2 #2: 2-shell stack with tight Q_a/L and sigma_b_in bounds simultaneously satisfied
        shells2 = (ConcentricConductor("a", 0.5, 1.0), ConcentricConductor("b", 1.43, 2.0))
        groups2 = (
            ConductorGroup(("a",), FixedNetCharge(-u)),
            ConductorGroup(("b",), FixedNetCharge(-9 * u)),
        )
        for order in (groups2, groups2[::-1]):
            sol2 = solve_cylindrical_stack(
                CylindricalStackProblem(
                    shells2, 1.9375, order, permittivity_f_per_m=1e-12,
                    axial_line_charge_c_per_m=5 * u,
                    voltage_reference=CylindricalVoltageReference("b", 0.0),
                )
            )
            assert tuple(c.net_charge_c for c in sol2.conductor_results) == (-u, -9 * u)
            assert sol2.conductor_result("a").linear_charge_density_c_per_m == -u
            assert sol2.conductor_result("b").inner_sigma_c_per_m2 == -u

    def test_v10_padding_free_bounds_and_polarization_representability(self):
        from math import ulp

        u = ulp(0.0)
        # v10 P2 #1a: rounding-cell boundary without arbitrary padding
        shells_a = (ConcentricConductor("a", 0.05, 0.1), ConcentricConductor("b", 0.2, 0.2))
        groups_a = (ConductorGroup(("a",), FixedNetCharge(-u)), ConductorGroup(("b",), FixedNetCharge(0.0)))
        for order in (groups_a, groups_a[::-1]):
            sol_a = solve_cylindrical_stack(
                CylindricalStackProblem(
                    shells_a, nextafter(1.5, 0.0), order, permittivity_f_per_m=1.0,
                    axial_line_charge_c_per_m=u,
                    voltage_reference=CylindricalVoltageReference("b", 0.0),
                )
            )
            assert sol_a.conductor_result("a").net_charge_c == -u
            assert sol_a.conductor_result("b").net_charge_c == 0.0

        # v10 P2 #1b: density-bound boundary without arbitrary padding
        shells_b = (
            ConcentricConductor("a", 0.5, 1.0),
            ConcentricConductor("b", nextafter(7.0 / pi, 0.0), 3.0),
        )
        groups_b = (ConductorGroup(("a",), FixedNetCharge(0.0)), ConductorGroup(("b",), FixedNetCharge(-8 * u)))
        for order in (groups_b, groups_b[::-1]):
            sol_b = solve_cylindrical_stack(
                CylindricalStackProblem(
                    shells_b, 1.125, order, permittivity_f_per_m=1e-12,
                    axial_line_charge_c_per_m=7 * u,
                    voltage_reference=CylindricalVoltageReference("b", 0.0),
                )
            )
            assert sol_b.conductor_result("b").net_charge_c == -8 * u
            assert sol_b.conductor_result("b").inner_sigma_c_per_m2 == -u

        # v10 P2 #2: polarization representability included in outermost-shell lower bound
        shells_c = (ConcentricConductor("a", 0.5, 1.0), ConcentricConductor("b", 1.3, 3.0))
        groups_c = (ConductorGroup(("a",), FixedNetCharge(-u)), ConductorGroup(("b",), FixedNetCharge(-9 * u)))
        for order in (groups_c, groups_c[::-1]):
            sol_c = solve_cylindrical_stack(
                CylindricalStackProblem(
                    shells_c, 1.9375, order, permittivity_f_per_m=1e-10,
                    axial_line_charge_c_per_m=5 * u,
                    voltage_reference=CylindricalVoltageReference("b", 0.0),
                )
            )
            assert tuple(c.net_charge_c for c in sol_c.conductor_results) == (-u, -9 * u)
            assert sol_c.gap_layer_fields[0].outer_polarization_c_per_m2 == u

    def test_v11_total_bound_charge_and_interior_gap_chain_feasibility(self):
        from math import log, ulp

        u = ulp(0.0)
        # v11 P2 #1: single-layer bound face charge and two-layer bound interface charge representability
        shells1 = (ConcentricConductor("a", 1 / 64, 1 / 32), ConcentricConductor("b", 1 / 16, 1 / 8))
        groups1 = (ConductorGroup(("a",), FixedNetCharge(-u)), ConductorGroup(("b",), FixedNetCharge(-9 * u)))
        for layers in (
            ((DielectricLayer(1 / 32, 1.0612),),),
            ((DielectricLayer(1 / 64, 2.0), DielectricLayer(1 / 64, 2.261)),),
        ):
            for order in (groups1, groups1[::-1]):
                sol = solve_cylindrical_stack(
                    CylindricalStackProblem(
                        shells1, 1.9375, order,
                        axial_line_charge_c_per_m=5 * u,
                        gap_layers=layers,
                        voltage_reference=CylindricalVoltageReference("b", 0.0),
                    )
                )
                assert tuple(c.net_charge_c for c in sol.conductor_results) == (-u, -9 * u)

        # v11 P2 #2: 3-shell interior-gap feasibility DP keeps gap-0 inner surface density representable
        shells2 = (
            ConcentricConductor("a", 1 / 4, 1 / 2),
            ConcentricConductor("b", 21 / 32, 3 / 4),
            ConcentricConductor("c", 7 / 8, 1.0),
        )
        groups2 = (
            ConductorGroup(("a",), FixedNetCharge(-5 * u)),
            ConductorGroup(("b",), FixedNetCharge(13 * u)),
            ConductorGroup(("c",), FixedNetCharge(-10 * u)),
        )
        for order in (groups2, groups2[::-1]):
            sol2 = solve_cylindrical_stack(
                CylindricalStackProblem(
                    shells2, 1.25, order,
                    axial_line_charge_c_per_m=2 * u,
                    gap_layers=((DielectricLayer(5 / 32, 1.0),), (DielectricLayer(1 / 8, 1.5),)),
                    voltage_reference=CylindricalVoltageReference("c", 0.0),
                )
            )
            assert tuple(c.net_charge_c for c in sol2.conductor_results) == (-5 * u, 13 * u, -10 * u)
            assert sol2.conductor_result("b").inner_sigma_c_per_m2 == u

        # Potential-aware DP selection avoids cumulative-potential underflow on multi-shell and shifted gauges
        shells3 = (
            ConcentricConductor("a", 0.01, 0.02),
            ConcentricConductor("b", 0.04, 0.05),
            ConcentricConductor("c", 0.10, 0.12),
        )
        groups3 = (
            ConductorGroup(("a",), FixedNetCharge(-7 * u)),
            ConductorGroup(("b",), FixedNetCharge(4 * u)),
            ConductorGroup(("c",), FixedNetCharge(-2 * u)),
        )
        # Choose permittivity so s_gap ~ 1 V/C (ln(2) / (2*pi*eps*L) ~ 1), making V_a near cancellation
        eps_unit = log(2.0) / (2.0 * pi * 1.05)
        for ref_id, ref_v in (("c", 0.0), ("b", -2 * u), ("a", 0.0)):
            for order in (groups3, groups3[::-1]):
                sol3 = solve_cylindrical_stack(
                    CylindricalStackProblem(
                        shells3, 1.05, order, permittivity_f_per_m=eps_unit,
                        axial_line_charge_c_per_m=5 * u,
                        voltage_reference=CylindricalVoltageReference(ref_id, ref_v),
                    )
                )
                assert tuple(c.net_charge_c for c in sol3.conductor_results) == (-7 * u, 4 * u, -2 * u)

    def test_v12_exact_lp_potential_normal_range_wired_groups_and_unknown_ref(self):
        from math import log, ulp

        u = ulp(0.0)
        shells = (
            ConcentricConductor("a", 0.01, 0.02),
            ConcentricConductor("b", 0.04, 0.05),
            ConcentricConductor("c", 0.10, 0.12),
        )

        # v12 P2 #1: non-greedy exact LP solves multi-gap potential cancellation in both orders
        L1 = 1.05
        eps1 = 2.0 * log(2.0) / (2.0 * pi * L1)
        g1 = (
            ConductorGroup(("a",), FixedNetCharge(-8 * u)),
            ConductorGroup(("b",), FixedNetCharge(-14 * u)),
            ConductorGroup(("c",), FixedNetCharge(7 * u)),
        )
        r1_f = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells, L1, g1, permittivity_f_per_m=eps1,
                axial_line_charge_c_per_m=14 * u,
                voltage_reference=CylindricalVoltageReference("a", 0.0),
            )
        )
        r1_r = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells, L1, g1[::-1], permittivity_f_per_m=eps1,
                axial_line_charge_c_per_m=14 * u,
                voltage_reference=CylindricalVoltageReference("a", 0.0),
            )
        )
        assert tuple(c.net_charge_c for c in r1_f.conductor_results) == (-8 * u, -14 * u, 7 * u)
        assert r1_f.conductor_results == r1_r.conductor_results
        assert r1_f.gap_enclosed_charges_c == r1_r.gap_enclosed_charges_c

        # v12 P2 #2: normal-range rounding balance is order-invariant, preserves both q values, avoids V overflow
        L2 = nextafter(1.0, float("inf"))
        q2 = -(3.0 * L2) / 2.0
        eps2 = float.fromhex("0x1.52e572b9ef0f5p-972")
        g2 = (
            ConductorGroup(("a",), FixedNetCharge(q2)),
            ConductorGroup(("b",), FixedNetCharge(0.0)),
            ConductorGroup(("c",), FixedNetCharge(q2)),
        )
        r2_f = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells, L2, g2, permittivity_f_per_m=eps2,
                axial_line_charge_c_per_m=3.0,
                voltage_reference=CylindricalVoltageReference("c", sys.float_info.max),
            )
        )
        r2_r = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells, L2, g2[::-1], permittivity_f_per_m=eps2,
                axial_line_charge_c_per_m=3.0,
                voltage_reference=CylindricalVoltageReference("c", sys.float_info.max),
            )
        )
        assert tuple(c.net_charge_c for c in r2_f.conductor_results) == (q2, 0.0, q2)
        assert r2_f.conductor_results == r2_r.conductor_results
        assert r2_f.gap_enclosed_charges_c == r2_r.gap_enclosed_charges_c

        # v12 P2 #3: wired-group interior-gap feasibility preserves group charges and inner sigma
        shells3 = (
            ConcentricConductor("x", 1 / 16, 1 / 8),
            ConcentricConductor("a", 1 / 4, 1 / 2),
            ConcentricConductor("b", 21 / 32, 3 / 4),
            ConcentricConductor("c", 7 / 8, 1.0),
        )
        g3 = (
            ConductorGroup(("x", "a"), FixedNetCharge(-5 * u)),
            ConductorGroup(("b",), FixedNetCharge(13 * u)),
            ConductorGroup(("c",), FixedNetCharge(-10 * u)),
        )
        layers3 = (
            (DielectricLayer(1 / 8, 1.0),),
            (DielectricLayer(5 / 32, 1.0),),
            (DielectricLayer(1 / 8, 1.5),),
        )
        r3_f = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells3, 1.25, g3, axial_line_charge_c_per_m=2 * u,
                gap_layers=layers3,
                voltage_reference=CylindricalVoltageReference("c", 0.0),
            )
        )
        r3_r = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells3, 1.25, g3[::-1], axial_line_charge_c_per_m=2 * u,
                gap_layers=layers3,
                voltage_reference=CylindricalVoltageReference("c", 0.0),
            )
        )
        assert r3_f.conductor_result("b").inner_sigma_c_per_m2 == u
        assert r3_f.conductor_results == r3_r.conductor_results
        assert r3_f.gap_enclosed_charges_c == r3_r.gap_enclosed_charges_c

        # v12 validation regression: unknown conductor at 0 V raises UnsupportedProblem, not ValueError
        for ref_v in (0.0, 1.0):
            with pytest.raises(UnsupportedProblem):
                solve_cylindrical_stack(
                    CylindricalStackProblem(
                        shells, 1.0,
                        (
                            ConductorGroup(("a",), FixedNetCharge(-1.0)),
                            ConductorGroup(("b",), FixedNetCharge(0.0)),
                            ConductorGroup(("c",), FixedNetCharge(0.0)),
                        ),
                        axial_line_charge_c_per_m=1.0,
                        voltage_reference=CylindricalVoltageReference("missing", ref_v),
                    )
                )

        # Decimal axial-charge balance must not pollute a zero-charge gauge shell
        sol_dec = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells, 1.0,
                (
                    ConductorGroup(("a",), FixedNetCharge(-0.1)),
                    ConductorGroup(("b",), FixedNetCharge(-0.2)),
                    ConductorGroup(("c",), FixedNetCharge(0.0)),
                ),
                axial_line_charge_c_per_m=0.3,
                voltage_reference=CylindricalVoltageReference("c", 0.0),
            )
        )
        assert sol_dec.conductor_result("c").net_charge_c == 0.0
        assert sol_dec.gap_enclosed_charges_c[1] == 0.0

    def test_v13_planar_layer_field_absorption_and_cylindrical_lp_admission_gates(self):
        from math import fsum, ulp
        from conductor_sim import PlanarStackProblem, PlanarVoltageReference, solve_planar_stack

        u = ulp(0.0)
        # v13 P2 #1: layered planar stack candidate selection respects layer-field overflow bounds
        d = 2.0 ** -20
        area = 2.0 ** -988
        a_val = float.fromhex("0x1.37876f1206634p-1")
        p_groups = (
            ConductorGroup(("a",), FixedNetCharge(a_val)),
            ConductorGroup(("b",), FixedNetCharge(-ulp(a_val))),
            ConductorGroup(("c",), FixedNetCharge(-a_val)),
        )
        p_layers = ((DielectricLayer(d, 2.0),), (DielectricLayer(d, 1.0),))
        p_fwd = solve_planar_stack(
            PlanarStackProblem(
                ("a", "b", "c"), (0.0, d, 2.0 * d), area, p_groups,
                d_left_c_per_m2=0.0, d_right_c_per_m2=0.0,
                gap_layers=p_layers,
                voltage_reference=PlanarVoltageReference("c", 0.0),
            )
        )
        p_rev = solve_planar_stack(
            PlanarStackProblem(
                ("a", "b", "c"), (0.0, d, 2.0 * d), area, p_groups[::-1],
                d_left_c_per_m2=0.0, d_right_c_per_m2=0.0,
                gap_layers=p_layers,
                voltage_reference=PlanarVoltageReference("c", 0.0),
            )
        )
        assert fsum(r.net_charge_c for r in p_fwd.plate_results) == 0.0
        assert p_fwd.plate_results == p_rev.plate_results
        assert p_fwd.gap_layer_fields == p_rev.gap_layer_fields

        # v13 P2 #2a: LP admits any nonzero cavity balance inside sum of rounding cells ((-6u, -6u), L=1.875, 6u)
        shells_a = (ConcentricConductor("a", 0.01, 0.02), ConcentricConductor("b", 0.03, 0.04))
        groups_a = (
            ConductorGroup(("a",), FixedNetCharge(-6 * u)),
            ConductorGroup(("b",), FixedNetCharge(-6 * u)),
        )
        ca_fwd = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells_a, 1.875, groups_a, permittivity_f_per_m=1e-12,
                axial_line_charge_c_per_m=6 * u,
                voltage_reference=CylindricalVoltageReference("b", 0.0),
            )
        )
        ca_rev = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells_a, 1.875, groups_a[::-1], permittivity_f_per_m=1e-12,
                axial_line_charge_c_per_m=6 * u,
                voltage_reference=CylindricalVoltageReference("b", 0.0),
            )
        )
        assert tuple(c.net_charge_c for c in ca_fwd.conductor_results) == (-6 * u, -6 * u)
        assert ca_fwd.conductor_results == ca_rev.conductor_results

        # v13 P2 #2b: exact-total stack retries inside rounding cells when exact authored point underflows sigma
        shells_b = (ConcentricConductor("a", 0.5, 1.0), ConcentricConductor("b", 1.3, 2.0))
        groups_b = (
            ConductorGroup(("a",), FixedNetCharge(-5 * u)),
            ConductorGroup(("b",), FixedNetCharge(-5 * u)),
        )
        cb_fwd = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells_b, 1.25, groups_b, permittivity_f_per_m=1e-12,
                axial_line_charge_c_per_m=8 * u,
                voltage_reference=CylindricalVoltageReference("b", 0.0),
            )
        )
        cb_rev = solve_cylindrical_stack(
            CylindricalStackProblem(
                shells_b, 1.25, groups_b[::-1], permittivity_f_per_m=1e-12,
                axial_line_charge_c_per_m=8 * u,
                voltage_reference=CylindricalVoltageReference("b", 0.0),
            )
        )
        assert tuple(c.net_charge_c for c in cb_fwd.conductor_results) == (-5 * u, -5 * u)
        assert cb_fwd.conductor_result("b").inner_sigma_c_per_m2 == -u
        assert cb_fwd.conductor_results == cb_rev.conductor_results

        # v14 P2: rounding cell for non-exact integer charge centers on float(q), never crosses to next cell
        q_int = (1 << 54) + 2
        int_groups = (
            ConductorGroup(("a",), FixedNetCharge(q_int)),
            ConductorGroup(("b",), FixedNetCharge(-q_int)),
        )
        for order in (int_groups, int_groups[::-1]):
            with pytest.raises(UnsupportedProblem, match="gap field"):
                solve_planar_stack(
                    PlanarStackProblem(
                        ("a", "b"), (0.0, 2.0), 3 * 2.0**564, order,
                        d_left_c_per_m2=0.0, d_right_c_per_m2=0.0,
                        permittivity_f_per_m=(((1 << 53) + 1) // 3) * 2.0**512,
                        voltage_reference=PlanarVoltageReference("b"),
                    )
                )
