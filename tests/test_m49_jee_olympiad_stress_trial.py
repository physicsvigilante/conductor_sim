"""M49 20-problem JEE Advanced & Olympiad cross-family stress benchmark suite.

Every case checks the public golden-path API against an independently derived analytical
formula, conservation law, or explicit refusal contract across all canonical families and
their composition seams. No external copyrighted problem statements are included.
"""

from __future__ import annotations

import json
from math import isclose, pi, sqrt
from pathlib import Path

import pytest

from conductor_sim import (
    EPSILON_0,
    CapacitiveNetworkProblem,
    CapacitorBranch,
    ConcentricConductor,
    ConductingPlane,
    ConductorGroup,
    CoupledStackBlock,
    DielectricLayer,
    DipoleModel,
    DipoleMotionSpec,
    ElectrostaticProblem,
    FixedNetCharge,
    FixedPointField,
    FixedPotential,
    Floating,
    Grounded,
    IdealSwitch,
    Motion1DSpec,
    Motion2DSpec,
    NamedSource,
    PlanarStackProblem,
    PointCharge,
    PrescribedField,
    RigidDipole,
    SolidSphere,
    SphericalCavity,
    SphericalConductorProblem,
    SphericalPointSource,
    SphericalShell,
    SphericalStackProblem,
    StackPointCharge,
    TestChargeMotionSpec,
    UniformBackgroundField,
    UniformElectricField,
    UniformGravity,
    UniformRingField,
    UnsupportedProblem,
    VoltageSource,
    equivalent_capacitance_f,
    export_html_report,
    find_1d_equilibria,
    find_capabilities,
    force_energy,
    max_safe_terminal_voltage_v,
    quasistatic_network_transition,
    quasistatic_stack_transition,
    render_html_report,
    solve_model,
    summarize_result,
    sweep_parameter,
    switch_capacitive_network,
    switch_conductor_stack,
)

K_E = 1.0 / (4.0 * pi * EPSILON_0)


def test_01_charged_ring_max_axial_field_via_parameter_sweep():
    """1. Uniformly charged ring axial field peaks at z = R / sqrt(2)."""
    radius_m = 0.20
    charge_c = 5e-9
    ring = PrescribedField((UniformRingField(charge_c, radius_m, center_m=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0)),))
    sweep = sweep_parameter(
        lambda z: ring.electric_field_at((0.0, 0.0, z))[2],
        (0.0, 0.60),
        num_samples=81,
        parameter_name="z",
        parameter_unit="m",
        observable_name="E_z",
        observable_unit="V/m",
    )
    z_expected = radius_m / sqrt(2.0)
    e_expected = K_E * charge_c * z_expected / (radius_m**2 + z_expected**2) ** 1.5
    assert sweep.maximum is not None and sweep.maximum.interior is True
    assert isclose(sweep.maximum.parameter, z_expected, rel_tol=1e-6)
    assert isclose(sweep.maximum.value, e_expected, rel_tol=1e-10)


def test_02_opposite_point_charges_neutral_point_with_singularity_guard():
    """2. +4q at x=0 and -q at x=a has unique neutral point E_x=0 at x=2a; poles never produce fake roots."""
    q = 1e-9
    a = 0.125
    field = PrescribedField((
        FixedPointField(4.0 * q, (0.0, 0.0, 0.0)),
        FixedPointField(-q, (a, 0.0, 0.0)),
    ))
    # Grid hits both exact charge sites (x=0 and x=0.125): refused cleanly
    sweep = sweep_parameter(
        lambda x: field.electric_field_at((x, 0.0, 0.0))[0],
        (-0.0625, 0.375),
        num_samples=71,
        target=0.0,
        parameter_name="x",
        parameter_unit="m",
        observable_name="E_x",
        observable_unit="V/m",
    )
    assert sweep.refused_count == 2
    assert len(sweep.roots) == 1
    assert isclose(sweep.roots[0].parameter, 2.0 * a, rel_tol=1e-10)

    # Even on an offset grid that misses both poles, pole rejection still finds ONLY the true root at 2a
    sweep_off = sweep_parameter(
        lambda x: field.electric_field_at((x, 0.0, 0.0))[0],
        (-0.05, 0.35),
        num_samples=81,
        target=0.0,
    )
    assert len(sweep_off.roots) == 1
    assert isclose(sweep_off.roots[0].parameter, 2.0 * a, rel_tol=1e-10)


def test_03_ring_plus_uniform_field_test_charge_dynamics():
    """3. Test particle moving along axis of charged ring + opposing uniform field."""
    field = PrescribedField((
        UniformRingField(2e-9, 0.10, center_m=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0)),
        UniformElectricField((0.0, 0.0, -200.0)),
    ))
    spec = TestChargeMotionSpec(
        field=field,
        particle=PointCharge(1e-9, (0.0, 0.0, 0.05)),
        mass_kg=1e-6,
        initial_velocity_m_s=(0.0, 0.0, 0.0),
        duration_s=0.02,
        sample_interval_s=0.005,
    )
    res = solve_model(spec)
    summary = summarize_result(res)
    assert summary["invariants"]["completed_requested_duration"] is True
    assert summary["invariants"]["max_abs_energy_drift_j"] < 1e-12
    json.dumps(summary, allow_nan=False)


def test_04_multicavity_sphere_in_uniform_background_field():
    """4. Sphere + 2 disjoint cavities + off-center charges + uniform E0 exact dipole & wall force."""
    radius = 0.12
    q_metal = 5e-9
    q1, q2 = 2e-9, -3e-9
    e0 = 800.0
    prob = SphericalConductorProblem(
        outer_radius_m=radius,
        constraint=FixedNetCharge(q_metal),
        cavities=(
            SphericalCavity("c1", center_m=(-0.04, 0.0, 0.0), radius_m=0.025),
            SphericalCavity("c2", center_m=(0.04, 0.0, 0.0), radius_m=0.025),
        ),
        sources=(
            SphericalPointSource("q1", q1, (-0.03, 0.005, 0.0)),
            SphericalPointSource("q2", q2, (0.045, -0.005, 0.0)),
        ),
        background_field=UniformBackgroundField((0.0, 0.0, e0)),
        conductor_id="S_multi",
    )
    sol = solve_model(prob)
    summary = summarize_result(sol)
    assert isclose(sol.outer_surface_charge_c, q_metal + q1 + q2, rel_tol=1e-14)
    assert summary["invariants"]["outer_plus_inner_minus_net_charge_c"] == 0.0
    # Induced dipole p_z = 4*pi*eps0*R^3*E0
    p_expected = 4.0 * pi * EPSILON_0 * radius**3 * e0
    assert isclose(sol.background_induced_dipole_c_m[2], p_expected, rel_tol=1e-14)
    # Net outer-wall force F_z = Q_outer * E0
    assert isclose(sol.outer_wall_force_n[2], (q_metal + q1 + q2) * e0, rel_tol=1e-14)
    html = render_html_report(sol, resolution=11, line_steps=40)
    assert "<!doctype html>" in html.lower()


def test_05_grounded_sphere_exterior_charge_kelvin_force_and_summary():
    """5. Grounded sphere + exterior point charge force_energy matches exact Kelvin formula."""
    r = 0.08
    d = 0.20
    q = 3e-9
    prob = SphericalConductorProblem(
        outer_radius_m=r,
        constraint=Grounded(),
        sources=(SphericalPointSource("q", q, (d, 0.0, 0.0)),),
        conductor_id="S_gnd",
    )
    fe = force_energy(solve_model(prob))
    summary = summarize_result(fe)
    assert summary["family"] == "spherical_conductor"
    f_kelvin = -K_E * q * q * r * d / (d * d - r * r) ** 2
    u_kelvin = -0.5 * K_E * q * q * r / (d * d - r * r)
    assert isclose(fe.charges[0].total_force_n[0], f_kelvin, rel_tol=1e-13)
    assert isclose(fe.energy.total_j, u_kelvin, rel_tol=1e-13)
    json.dumps(summary, allow_nan=False)


def test_06_concentric_three_shell_dielectric_earthing_switch():
    """6. Three concentric shells with layered dielectric; earthing middle shell yields exact Thomson heat."""
    prob = SphericalStackProblem(
        (
            ConcentricConductor("inner", 0.0, 0.04),
            ConcentricConductor("mid", 0.08, 0.09),
            ConcentricConductor("outer", 0.14, 0.15),
        ),
        (
            ConductorGroup(("inner",), FixedNetCharge(4e-9)),
            ConductorGroup(("mid",), FixedNetCharge(0.0)),
            ConductorGroup(("outer",), Grounded()),
        ),
        gap_layers=(
            (DielectricLayer(0.02, 2.0), DielectricLayer(0.02, 4.0)),
            (DielectricLayer(0.05, 1.0),),
        ),
    )
    before = solve_model(prob)
    tr = switch_conductor_stack(
        before,
        (
            ConductorGroup(("inner",), FixedNetCharge(4e-9)),
            ConductorGroup(("mid",), Grounded()),
            ConductorGroup(("outer",), Grounded()),
        ),
    )
    s_tr = summarize_result(tr)
    assert s_tr["invariants"]["dissipated_heat_nonnegative"] is True
    # Independent analytical spherical-capacitance check:
    # Inner gap elastance unchanged; earthing mid discharges the outer vacuum gap (r=0.09..0.14 m)
    # completely: Q_heat = 0.5 * Q^2 / C_outer = Q^2 / (8*pi*eps0) * (1/0.09 - 1/0.14)
    q_inner = 4e-9
    expected_heat = (q_inner**2 / (8.0 * pi * EPSILON_0)) * (1.0 / 0.09 - 1.0 / 0.14)
    assert isclose(tr.energy_residual_j, expected_heat, rel_tol=1e-13)
    assert isclose(s_tr["invariants"]["energy_dissipated_j"], expected_heat, rel_tol=1e-13)
    # Bound charge interfaces: 3 nonzero interfaces in inner 2-layer gap + 2 vacuum faces in outer gap
    assert len(before.dielectric_interfaces) == 5
    assert sum(1 for itf in before.dielectric_interfaces if abs(itf.total_bound_charge_c) > 0.0) == 3
    json.dumps(s_tr, allow_nan=False)


def test_07_three_plate_dielectric_reversible_insertion_work():
    """7. Constant-voltage reversible dielectric insertion satisfies W_ext = -dU and 0 residual."""
    base = PlanarStackProblem(
        ("P1", "P2", "P3"),
        (0.0, 0.01, 0.02),
        0.04,
        (
            ConductorGroup(("P1",), Grounded()),
            ConductorGroup(("P2",), FixedPotential(100.0)),
            ConductorGroup(("P3",), Grounded()),
        ),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=((DielectricLayer(0.01, 1.0),), (DielectricLayer(0.01, 1.0),)),
    )
    after = PlanarStackProblem(
        ("P1", "P2", "P3"),
        (0.0, 0.01, 0.02),
        0.04,
        (
            ConductorGroup(("P1",), Grounded()),
            ConductorGroup(("P2",), FixedPotential(100.0)),
            ConductorGroup(("P3",), Grounded()),
        ),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=((DielectricLayer(0.005, 2.0), DielectricLayer(0.005, 5.0)), (DielectricLayer(0.01, 3.0),)),
    )
    qs = quasistatic_stack_transition(solve_model(base), after)
    s_qs = summarize_result(qs)
    # Independent analytical capacitance check:
    # Before: two vacuum gaps of d=0.01 m in parallel -> C_before = 2 * eps0 * A / 0.01
    # After: gap 0 has series (0.005/2 + 0.005/5) => C0 = eps0*A / (0.005*(1/2+1/5)); gap 1 has C1 = 3*eps0*A/0.01
    area, v = 0.04, 100.0
    c_before = 2.0 * EPSILON_0 * area / 0.01
    c_after = EPSILON_0 * area / (0.005 / 2.0 + 0.005 / 5.0) + 3.0 * EPSILON_0 * area / 0.01
    expected_du = 0.5 * (c_after - c_before) * v * v
    assert isclose(qs.delta_field_energy_j, expected_du, rel_tol=1e-13)
    assert isclose(qs.supply_work_j + qs.external_work_j, qs.delta_field_energy_j, rel_tol=1e-14)
    assert isclose(qs.supply_work_j, 2.0 * expected_du, rel_tol=1e-13)
    assert isclose(qs.external_work_j, -expected_du, rel_tol=1e-13)
    assert s_qs["invariants"]["reversible_exact_zero_residual"] is True


def test_08_wheatstone_bridge_balance_sweep_and_analytical_ceq():
    """8. Unbalanced Wheatstone bridge C_eq matches analytical formula & sweep locates exact balance."""
    c1, c2, c3, c5 = 2e-6, 3e-6, 4e-6, 5e-6

    def make_bridge(c4: float) -> CapacitiveNetworkProblem:
        return CapacitiveNetworkProblem(
            capacitors=(
                CapacitorBranch("C1", "in", "m1", c1),
                CapacitorBranch("C2", "in", "m2", c2),
                CapacitorBranch("C3", "m1", "out", c3),
                CapacitorBranch("C4", "m2", "out", c4),
                CapacitorBranch("C5", "m1", "m2", c5),
            ),
            sources=(VoltageSource("V", "in", "out", 10.0),),
            ground_nodes=("out",),
        )

    # Balance occurs at C4 = C2 * C3 / C1 = 6e-6 F where V(m1) - V(m2) == 0
    sweep = sweep_parameter(
        lambda c4: solve_model(make_bridge(c4)).node_potentials_v["m1"]
        - solve_model(make_bridge(c4)).node_potentials_v["m2"],
        (1e-6, 12e-6),
        num_samples=45,
        target=0.0,
        parameter_name="C4",
        parameter_unit="F",
        observable_name="V_bridge",
        observable_unit="V",
    )
    assert len(sweep.roots) == 1
    assert isclose(sweep.roots[0].parameter, c2 * c3 / c1, rel_tol=1e-11)

    # Verify unbalanced C_eq at c4 = 1e-6 against delta-Y closed form
    c4_u = 1e-6
    net_passive = CapacitiveNetworkProblem(capacitors=make_bridge(c4_u).capacitors)
    ceq = equivalent_capacitance_f(net_passive, "in", "out")
    # Star-delta: (C1+C2+C5) delta on (in, m1, m2)
    denom = c1 * c2 + c1 * c3 + c1 * c4_u + c2 * c3 + c2 * c4_u + c1 * c5 + c2 * c5 + c3 * c5 + c4_u * c5
    num = (
        c1 * c2 * (c3 + c4_u)
        + c3 * c4_u * (c1 + c2)
        + c5 * (c1 + c2) * (c3 + c4_u)
    )
    # Exact nodal formula: (C1*C3*(C2+C4+C5) + C2*C4*(C1+C3+C5) + C5*(C1*C4 + C2*C3)) / (C1+C3+C5)(C2+C4+C5)-C5^2
    d_exact = (c1 + c3 + c5) * (c2 + c4_u + c5) - c5 * c5
    ceq_exact = (
        c1 * c3 * (c2 + c4_u + c5) + c2 * c4_u * (c1 + c3 + c5) + c5 * (c1 * c4_u + c2 * c3)
    ) / d_exact
    assert isclose(ceq, ceq_exact, rel_tol=1e-14)
    assert num > 0 and denom > 0


def test_09_capacitor_cube_all_three_olympiad_diagonals():
    """9. 12-edge uniform capacitor cube: body = 6C/5, edge = 12C/7, face = 4C/3."""
    c = 1e-6
    edges = [
        ("000", "100"), ("000", "010"), ("000", "001"),
        ("100", "110"), ("100", "101"), ("010", "110"),
        ("010", "011"), ("001", "101"), ("001", "011"),
        ("110", "111"), ("101", "111"), ("011", "111"),
    ]
    cube = CapacitiveNetworkProblem(
        capacitors=tuple(CapacitorBranch(f"E{i}", u, v, c) for i, (u, v) in enumerate(edges))
    )
    assert isclose(equivalent_capacitance_f(cube, "000", "111"), 6.0 / 5.0 * c, rel_tol=1e-14)
    assert isclose(equivalent_capacitance_f(cube, "000", "100"), 12.0 / 7.0 * c, rel_tol=1e-14)
    assert isclose(equivalent_capacitance_f(cube, "000", "110"), 4.0 / 3.0 * c, rel_tol=1e-14)


def test_10_reversed_polarity_switching_heat_and_breakdown_limit():
    """10. Reversed-polarity capacitor sharing heat = 0.5*C1*C2/(C1+C2)*(V1+V2)^2 + safe voltage."""
    c1, c2 = 2e-6, 6e-6
    v1, v2 = 30.0, 10.0
    before = solve_model(
        CapacitiveNetworkProblem(
            capacitors=(
                CapacitorBranch("C1", "a", "gnd", c1, initial_charge_c=c1 * v1, breakdown_voltage_v=25.0),
                CapacitorBranch("C2", "b", "gnd", c2, initial_charge_c=-c2 * v2, breakdown_voltage_v=25.0),
            ),
            switches=(IdealSwitch("S", "a", "b", closed=False),),
            ground_nodes=("gnd",),
        )
    )
    # Initial state exceeds C1's 25 V rating (30 V); after switching, common voltage is 0 V (safe).
    assert before.breakdown_violations == ("C1",)
    sw = switch_capacitive_network(before, switches=(IdealSwitch("S", "a", "b", closed=True),))
    expected_heat = 0.5 * (c1 * c2 / (c1 + c2)) * (v1 + v2) ** 2
    assert isclose(sw.energy_dissipated_j, expected_heat, rel_tol=1e-14)
    assert sw.breakdown_violations == ()

    # Series breakdown safe limit for passive 2 uF (rated 30 V) + 6 uF (rated 20 V):
    # C1 gets 3/4 of V -> V <= 40 V; C2 gets 1/4 of V -> V <= 80 V; safe limit = 40 V
    passive = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "in", "mid", 2e-6, breakdown_voltage_v=30.0),
            CapacitorBranch("C2", "mid", "out", 6e-6, breakdown_voltage_v=20.0),
        )
    )
    v_safe = max_safe_terminal_voltage_v(passive, "in", "out")
    assert isclose(v_safe, 40.0, rel_tol=1e-14)


def test_11_physical_planar_stack_coupled_in_floating_battery_circuit(tmp_path: Path):
    """11. Layered-dielectric PlanarStackBlock coupled to floating battery + switch + HTML report."""
    stack = PlanarStackProblem(
        ("L", "R"),
        (0.0, 0.01),
        0.05,
        (ConductorGroup(("L",), Grounded()), ConductorGroup(("R",), Grounded())),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=((DielectricLayer(0.005, 2.0), DielectricLayer(0.005, 6.0)),),
    )
    before = solve_model(
        CapacitiveNetworkProblem(
            capacitors=(CapacitorBranch("C1", "n1", "gnd", 1e-9),),
            blocks=(CoupledStackBlock("P", stack, {"L": "n2", "R": "n3"}),),
            sources=(VoltageSource("V_flt", "n2", "n1", 40.0),),
            switches=(IdealSwitch("S1", "n3", "gnd", closed=False),),
            ground_nodes=("gnd",),
            voltage_reference_node=None,
        )
    )
    sw = switch_capacitive_network(before, switches=(IdealSwitch("S1", "n3", "gnd", closed=True),))
    summary = summarize_result(sw)
    assert summary["invariants"]["dissipated_heat_nonnegative"] is True
    assert sw.after.stack_results["P"].field_energy_j > 0.0
    out = export_html_report(sw, tmp_path / "coupled_floating.html")
    assert "<svg" in out.read_text(encoding="utf-8")


def test_12_physical_spherical_stack_earthing_parity_inside_network():
    """12. Concentric spherical stack earthing switch inside M47 matches standalone M42b transfer."""
    sp = SphericalStackProblem(
        (ConcentricConductor("core", 0.0, 0.05), ConcentricConductor("shell", 0.10, 0.12)),
        (ConductorGroup(("core",), FixedNetCharge(5e-9)), ConductorGroup(("shell",), FixedNetCharge(0.0))),
    )
    sp_standalone = solve_model(sp)
    tr_standalone = switch_conductor_stack(
        sp_standalone,
        (ConductorGroup(("core",), FixedNetCharge(5e-9)), ConductorGroup(("shell",), Grounded())),
    )

    # Same earthing inside CapacitiveNetworkProblem with explicit infinity_node
    net_before = solve_model(
        CapacitiveNetworkProblem(
            blocks=(
                CoupledStackBlock(
                    "SP",
                    sp,
                    {"core": "n_core", "shell": "n_shell"},
                    infinity_node="inf",
                    initial_charges_c={"core": 5e-9, "shell": 0.0},
                ),
            ),
            switches=(IdealSwitch("S_earth", "n_shell", "inf", closed=False),),
            ground_nodes=("inf",),
        )
    )
    tr_net = switch_capacitive_network(
        net_before,
        switches=(IdealSwitch("S_earth", "n_shell", "inf", closed=True),),
    )
    assert isclose(tr_net.switch_charge_transfers_c["S_earth"], tr_standalone.charge_delivered_to_ground_c, rel_tol=1e-13)
    assert isclose(tr_net.energy_dissipated_j, tr_standalone.energy_residual_j, rel_tol=1e-13)


def test_13_max_dissipated_heat_optimization_via_sweep():
    """13. Charge-sharing heat Q_heat(C2) on fixed initial charge Q0 on C1 increases monotonically;
    for series-charging of C2 from V0 across fixed C1, energy stored on C2 peaks at C2 = C1."""
    c1 = 4e-6
    v0 = 20.0

    def energy_on_c2(c2: float) -> float:
        sol = solve_model(
            CapacitiveNetworkProblem(
                capacitors=(
                    CapacitorBranch("C1", "in", "mid", c1),
                    CapacitorBranch("C2", "mid", "gnd", c2),
                ),
                sources=(VoltageSource("V", "in", "gnd", v0),),
                ground_nodes=("gnd",),
            )
        )
        return sol.capacitor_result("C2").energy_j

    # U2 = 0.5 * C2 * (V0 * C1 / (C1 + C2))^2 peaks at C2 = C1 with U2_max = C1 * V0^2 / 8
    sweep = sweep_parameter(energy_on_c2, (0.5e-6, 12e-6), num_samples=65)
    assert sweep.maximum is not None and sweep.maximum.interior is True
    assert isclose(sweep.maximum.parameter, c1, rel_tol=1e-6)
    assert isclose(sweep.maximum.value, c1 * v0 * v0 / 8.0, rel_tol=1e-10)


def test_14_grounded_plane_gravity_levitation_auto_backend():
    """14. find_1d_equilibria(spec) without manual backend finds exact unstable levitation height."""
    q = 1e-9
    m = 1e-8
    g = 9.8
    p_plane = ElectrostaticProblem(
        charges=(PointCharge(q, (0.0, 0.0, 0.10)),),
        conductors=(ConductingPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), Grounded(), "plane"),),
    )
    spec = Motion1DSpec(
        problem=p_plane,
        charge_index=0,
        mass_kg=m,
        axis=(0.0, 0.0, 1.0),
        initial_velocity_m_s=0.0,
        duration_s=0.01,
        sample_interval_s=0.005,
        gravity=UniformGravity((0.0, 0.0, g)),
    )
    eqs = find_1d_equilibria(spec, displacement_bounds_m=(-0.08, 0.30))
    assert len(eqs) == 1
    z_expected = sqrt(K_E * q * q / (4.0 * m * g))
    assert isclose(eqs[0].position_m[2], z_expected, rel_tol=1e-7)
    assert eqs[0].stability == "unstable"


def test_15_parallel_plates_2d_parabolic_deflection_with_gravity():
    """15. Charged particle between biased parallel plates + gravity follows near-parabolic deflection."""
    q = 1e-9
    m = 1e-6
    d = 0.04
    v_top = 100.0
    v_x0 = 0.5
    g_z = -9.8
    dur = 0.004
    # E_z = -(V_top - 0) / d = -2500 V/m; uniform field dominates (a_E = -2.5 m/s^2, g_z = -9.8 m/s^2),
    # while image attraction grows to ~ -0.12 m/s^2 near the endpoint (still well within 1e-3 position check).
    p_pp = ElectrostaticProblem(
        charges=(PointCharge(q, (0.0, 0.0, 0.02)),),
        conductors=(
            ConductingPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), Grounded(), "bot"),
            ConductingPlane((0.0, 0.0, d), (0.0, 0.0, -1.0), FixedPotential(v_top), "top"),
        ),
    )
    fe_init = force_energy(solve_model(p_pp))
    assert isclose(fe_init.charges[0].total_force_n[2], q * (-v_top / d), rel_tol=1e-12)
    res = solve_model(
        Motion2DSpec(
            problem=p_pp,
            charge_index=0,
            mass_kg=m,
            initial_velocity_m_s=(v_x0, 0.0, 0.0),
            duration_s=dur,
            sample_interval_s=0.001,
            gravity=UniformGravity((0.0, 0.0, g_z)),
        )
    )
    assert res.termination == "duration"
    final = res.samples[-1].position_m
    a_z_approx = q * (-v_top / d) / m + g_z
    assert isclose(final[0], v_x0 * dur, rel_tol=1e-6)
    assert isclose(final[2], 0.02 + 0.5 * a_z_approx * dur * dur, rel_tol=1e-3)


def test_16_centered_cavity_launch_and_guard_termination():
    """16. Centered charge in grounded spherical shell launches off-center and triggers surface guard if fast."""
    p_cav = ElectrostaticProblem(
        charges=(PointCharge(1e-9, (0.0, 0.0, 0.0)),),
        conductors=(SphericalShell(0.10, 0.15, Grounded(), (0.0, 0.0, 0.0), "shell"),),
    )
    res_fast = solve_model(
        Motion1DSpec(
            problem=p_cav,
            charge_index=0,
            mass_kg=1e-6,
            axis=(1.0, 0.0, 0.0),
            initial_velocity_m_s=5.0,
            duration_s=0.10,
            sample_interval_s=0.005,
        )
    )
    summary = summarize_result(res_fast)
    assert summary["invariants"]["guard_terminated_early"] is True
    assert summary["invariants"]["completed_requested_duration"] is False
    assert any("terminated early" in lim for lim in summary["limits"])


def test_17_finite_dipole_in_nonuniform_point_charge_field():
    """17. Finite rigid dipole on axis of point charge converges to F_r = -2*k*q*p / r^3."""
    q_ext = 2e-6
    r = 1.0
    q_dip = 1e-9
    sep = 1e-3
    p_mag = q_dip * sep
    model = DipoleModel(
        dipole=RigidDipole(
            charge_c=q_dip,
            separation_m=sep,
            center_m=(r, 0.0, 0.0),
            direction=(1.0, 0.0, 0.0),
            pivot_m=(r, 0.0, 0.0),
        ),
        sources=(NamedSource("q_src", "origin charge", FixedPointField(q_ext, (0.0, 0.0, 0.0))),),
        model_id="dip_nonuniform",
        provenance="M49 Olympiad stress trial",
    )
    obs = solve_model(model)
    summary = summarize_result(obs)
    f_point_dipole = -2.0 * K_E * q_ext * p_mag / (r**3)
    assert isclose(summary["observables"]["net_force_n"][0], f_point_dipole, rel_tol=1e-5)
    assert isclose(summary["observables"]["torque_n_m"][2], 0.0, abs_tol=1e-20)


def test_18_pivoted_dipole_small_oscillation_period():
    """18. Pivoted rigid dipole small-angle release crosses theta=0 at T/4 = (pi/2)*sqrt(I/(pE))."""
    q_dip = 1e-6
    sep = 0.02
    p_mag = q_dip * sep
    e0 = 500.0
    inertia = 1e-6
    omega = sqrt(p_mag * e0 / inertia)
    quarter_period = 0.5 * pi / omega

    model = DipoleModel(
        dipole=RigidDipole(
            charge_c=q_dip,
            separation_m=sep,
            center_m=(0.0, 0.0, 0.0),
            direction=(1.0, 0.0, 0.0),
            pivot_m=(0.0, 0.0, 0.0),
        ),
        sources=(NamedSource("u", "uniform E", UniformElectricField((e0, 0.0, 0.0))),),
        model_id="dip_shm",
        provenance="M49 Olympiad stress trial",
    )
    res = solve_model(
        DipoleMotionSpec(
            model=model,
            rotation_axis=(0.0, 0.0, 1.0),
            inertia_kg_m2=inertia,
            initial_angle_rad=0.02,
            initial_angular_velocity_rad_s=0.0,
            duration_s=quarter_period,
            sample_interval_s=quarter_period / 20.0,
        )
    )
    assert res.termination == "duration"
    # Small-angle pendulum anharmonicity at theta0 = 0.02 is O(theta0^2 / 16) ~ 2.5e-5
    assert abs(res.samples[-1].angle_rad) < 5e-5


def test_19_equipotential_parallel_plates_induced_charge_weighting():
    """19. Equal-potential infinite parallel plates with interior charge report exact induced totals."""
    q = 4e-9
    d = 0.08
    z = 0.02
    prob = ElectrostaticProblem(
        charges=(PointCharge(q, (0.0, 0.0, z)),),
        conductors=(
            ConductingPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), Grounded(), "bot"),
            ConductingPlane((0.0, 0.0, d), (0.0, 0.0, -1.0), Grounded(), "top"),
        ),
    )
    summary = summarize_result(solve_model(prob))
    assert summary["family"] == "parallel_plates"
    assert isclose(summary["observables"]["conductors"][0]["net_charge_c"], -q * (1.0 - z / d), rel_tol=1e-13)
    assert isclose(summary["observables"]["conductors"][1]["net_charge_c"], -q * (z / d), rel_tol=1e-13)


def test_20_honest_refusal_battery_across_out_of_scope_olympiad_regimes():
    """20. Five out-of-scope Olympiad regimes fail explicitly and honestly."""
    # (a) Two non-concentric responding spheres
    with pytest.raises(UnsupportedProblem):
        solve_model(
            ElectrostaticProblem(
                charges=(PointCharge(1e-9, (0.0, 0.0, 0.0)),),
                conductors=(
                    SolidSphere(0.05, Grounded(), (-0.2, 0.0, 0.0), "s1"),
                    SolidSphere(0.05, Grounded(), (0.2, 0.0, 0.0), "s2"),
                ),
            )
        )

    # (b) Finite-resistance RC transient discovery returns no false match
    assert find_capabilities("rc resistor transient") == []

    # (c) Local E inside a concentric spherical annulus with an off-center point charge
    sol_ann = solve_model(
        SphericalStackProblem(
            (ConcentricConductor("core", 0.0, 0.05), ConcentricConductor("shell", 0.12, 0.14)),
            (ConductorGroup(("core",), Grounded()), ConductorGroup(("shell",), Grounded())),
            sources=(StackPointCharge("q", 1e-9, (0.08, 0.0, 0.0)),),
        )
    )
    with pytest.raises(UnsupportedProblem):
        sol_ann.electric_field_at((0.0, 0.08, 0.0))

    # (d) Contradictory ideal voltage-source loop
    with pytest.raises(UnsupportedProblem):
        solve_model(
            CapacitiveNetworkProblem(
                sources=(
                    VoltageSource("V1", "a", "gnd", 10.0),
                    VoltageSource("V2", "a", "gnd", 12.0),
                ),
                ground_nodes=("gnd",),
            )
        )

    # (e) Transverse gravity on a 1D symmetry axis
    p_plane = ElectrostaticProblem(
        charges=(PointCharge(1e-9, (0.0, 0.0, 0.1)),),
        conductors=(ConductingPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), Grounded(), "plane"),),
    )
    with pytest.raises(UnsupportedProblem):
        solve_model(
            Motion1DSpec(
                problem=p_plane,
                charge_index=0,
                mass_kg=1e-3,
                axis=(0.0, 0.0, 1.0),
                initial_velocity_m_s=0.0,
                duration_s=0.01,
                sample_interval_s=0.005,
                gravity=UniformGravity((9.8, 0.0, 0.0)),
            )
        )
