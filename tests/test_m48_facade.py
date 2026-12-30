"""Tests for M48 LLM golden-path facade, unified summary/reporting, CLI, and hygiene fixes."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from math import isclose
from pathlib import Path

import pytest

import conductor_sim as cs
from conductor_sim import (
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
    FixedPotential,
    FixedPointField,
    Grounded,
    IdealSwitch,
    Motion1DSpec,
    Motion2DSpec,
    NamedSource,
    PlanarStackProblem,
    PointCharge,
    PrescribedField,
    RigidDipole,
    SliceSpec,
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
    UnsupportedProblem,
    VoltageSource,
    describe_capabilities,
    export_html_report,
    find_1d_equilibria,
    find_capabilities,
    llm_authoring_guide,
    quasistatic_network_transition,
    quasistatic_stack_transition,
    render_html_report,
    solve_model,
    summarize_result,
    switch_capacitive_network,
    switch_conductor_stack,
)
from conductor_sim.__main__ import main as cli_main


def test_describe_capabilities_schema_and_immutability():
    caps1 = describe_capabilities()
    assert caps1["schema"] == "conductor_sim.capabilities.v1"
    assert caps1["units"] == "SI"
    assert len(caps1["families"]) == 9
    assert len(caps1["explicitly_unsupported"]) >= 5
    # Must serialize strictly with no NaN/Inf
    encoded = json.dumps(caps1, allow_nan=False)
    assert "spherical_conductor" in encoded
    assert "capacitive_network" in encoded

    # Mutating returned object must not affect subsequent calls
    caps1["families"][0]["family_id"] = "corrupted"
    caps1["explicitly_unsupported"].clear()
    caps2 = describe_capabilities()
    assert caps2["families"][0]["family_id"] == "spherical_conductor"
    assert len(caps2["explicitly_unsupported"]) >= 5

    # Every declared canonical problem type and entrypoint must be directly importable from conductor_sim
    for fam in caps2["families"]:
        for ptype in fam["problem_types"]:
            assert hasattr(cs, ptype), f"missing problem type {ptype}"
        for verb in fam["solve_entrypoints"] + fam["transition_entrypoints"]:
            root = verb.split(".")[0]
            assert hasattr(cs, root), f"missing entrypoint {verb}"


def test_find_capabilities_routing_and_honest_misses():
    cap_hits = find_capabilities("wheatstone bridge breakdown switch")
    assert cap_hits and cap_hits[0]["family_id"] == "capacitive_network"

    sph_hits = find_capabilities("cavity uniform field")
    assert sph_hits and sph_hits[0]["family_id"] == "spherical_conductor"

    planar_hits = find_capabilities("parallel plate series dielectric")
    assert any(h["family_id"] == "planar_stack" for h in planar_hits)

    # Explicitly unsupported regime must not falsely match
    assert find_capabilities("rc resistor transient") == []
    assert find_capabilities("") == []
    assert find_capabilities("   ") == []
    with pytest.raises(TypeError):
        find_capabilities(123)  # type: ignore[arg-type]

    guide = llm_authoring_guide()
    assert "solve_model" in guide and "summarize_result" in guide and "export_html_report" in guide
    assert len(guide) < 8000


def test_solve_model_and_summarize_result_across_canonical_families():
    # 1. SphericalConductorProblem (without & with UniformBackgroundField + active exterior charge)
    p_sph_bg = SphericalConductorProblem(
        conductor_id="S",
        outer_radius_m=0.10,
        constraint=FixedNetCharge(2e-9),
        cavities=(SphericalCavity("cav", center_m=(0.02, 0.0, 0.0), radius_m=0.03),),
        sources=(SphericalPointSource("qin", 1e-9, (0.03, 0.0, 0.0)),),
        background_field=UniformBackgroundField((0.0, 0.0, 500.0)),
    )
    sol_sph_bg = solve_model(p_sph_bg)
    sum_sph_bg = summarize_result(sol_sph_bg)
    assert sum_sph_bg["schema"] == "conductor_sim.result_summary.v1"
    assert sum_sph_bg["family"] == "spherical_conductor"
    assert isclose(sum_sph_bg["invariants"]["outer_plus_inner_minus_net_charge_c"], 0.0, abs_tol=1e-24)
    assert sum_sph_bg["observables"]["background_induced_dipole_c_m"] is not None
    assert sum_sph_bg["observables"]["outer_wall_force_n"] is not None
    json.dumps(sum_sph_bg, allow_nan=False)

    # Active exterior source + uniform background field: outer_wall_force_n is refused cleanly into limits
    p_sph_ext = SphericalConductorProblem(
        conductor_id="S2",
        outer_radius_m=0.10,
        constraint=Grounded(),
        sources=(SphericalPointSource("qout", 1e-9, (0.30, 0.0, 0.0)),),
        background_field=UniformBackgroundField((0.0, 0.0, 200.0)),
    )
    sum_sph_ext = summarize_result(solve_model(p_sph_ext))
    assert sum_sph_ext["observables"]["outer_wall_force_n"] is None
    assert any("outer_wall_force_n" in lim for lim in sum_sph_ext["limits"])

    # 2. SphericalStackProblem (source-free + with active annulus point charge)
    p_sstack = SphericalStackProblem(
        (ConcentricConductor("core", 0.0, 0.05), ConcentricConductor("shell", 0.10, 0.12)),
        (ConductorGroup(("core",), FixedPotential(50.0)), ConductorGroup(("shell",), Grounded())),
    )
    sol_sstack = solve_model(p_sstack)
    sum_sstack = summarize_result(sol_sstack)
    assert sum_sstack["family"] == "spherical_stack"
    assert sum_sstack["invariants"]["field_energy_defined"] is True
    assert sum_sstack["observables"]["field_energy_j"] > 0.0

    p_sstack_q = SphericalStackProblem(
        (ConcentricConductor("core", 0.0, 0.05), ConcentricConductor("shell", 0.10, 0.12)),
        (ConductorGroup(("core",), Grounded()), ConductorGroup(("shell",), Grounded())),
        sources=(StackPointCharge("q1", 1e-9, (0.075, 0.0, 0.0)),),
    )
    sum_sstack_q = summarize_result(solve_model(p_sstack_q))
    assert sum_sstack_q["observables"]["field_energy_j"] is None
    assert sum_sstack_q["invariants"]["field_energy_defined"] is False
    assert any("annuli" in lim for lim in sum_sstack_q["limits"])

    # 3. PlanarStackProblem + switch + quasistatic transitions
    p_planar = PlanarStackProblem(
        ("A", "B"),
        (0.0, 0.01),
        0.05,
        (ConductorGroup(("A",), Grounded()), ConductorGroup(("B",), FixedPotential(100.0))),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=((DielectricLayer(0.005, 2.0), DielectricLayer(0.005, 4.0)),),
    )
    sol_planar = solve_model(p_planar)
    sum_planar = summarize_result(sol_planar)
    assert sum_planar["family"] == "planar_stack"
    assert isclose(sum_planar["invariants"]["total_plate_charge_c"], 0.0, abs_tol=1e-24)

    sw_planar = switch_conductor_stack(
        sol_planar,
        (ConductorGroup(("A", "B"), Grounded()),),
    )
    sum_sw_p = summarize_result(sw_planar)
    assert sum_sw_p["invariants"]["dissipated_heat_nonnegative"] is True
    assert sum_sw_p["invariants"]["energy_dissipated_j"] > 0.0

    qs_planar = quasistatic_stack_transition(sol_planar, p_planar)
    sum_qs_p = summarize_result(qs_planar)
    assert sum_qs_p["invariants"]["reversible_exact_zero_residual"] is True

    # 4. CapacitiveNetworkProblem (normal, breakdown, switch, quasistatic)
    p_net = CapacitiveNetworkProblem(
        capacitors=(CapacitorBranch("C1", "n1", "gnd", 2e-6, breakdown_voltage_v=50.0),),
        blocks=(CoupledStackBlock("P", p_planar, {"A": "gnd", "B": "n2"}),),
        sources=(VoltageSource("V", "n1", "gnd", 100.0),),
        switches=(IdealSwitch("S1", "n1", "n2", closed=False),),
        ground_nodes=("gnd",),
    )
    sol_net = solve_model(p_net)
    sum_net = summarize_result(sol_net)
    assert sum_net["family"] == "capacitive_network"
    assert sum_net["invariants"]["all_within_breakdown_limits"] is False
    assert sum_net["invariants"]["breakdown_violations"] == ["C1"]
    assert sum_net["invariants"]["dissipated_heat_nonnegative"] is True

    sw_net = switch_capacitive_network(sol_net, switches=(IdealSwitch("S1", "n1", "n2", closed=True),))
    sum_sw_net = summarize_result(sw_net)
    assert sum_sw_net["invariants"]["dissipated_heat_nonnegative"] is True
    assert sum_sw_net["observables"]["energy_dissipated_j"] > 0.0

    p_net_qs_after = CapacitiveNetworkProblem(
        capacitors=(CapacitorBranch("C1", "n1", "gnd", 4e-6, breakdown_voltage_v=50.0),),
        blocks=(CoupledStackBlock("P", p_planar, {"A": "gnd", "B": "n2"}),),
        sources=(VoltageSource("V", "n1", "gnd", 100.0),),
        switches=(IdealSwitch("S1", "n1", "n2", closed=True),),
        ground_nodes=("gnd",),
    )
    qs_net = quasistatic_network_transition(sw_net.after, p_net_qs_after)
    sum_qs_net = summarize_result(qs_net)
    assert sum_qs_net["invariants"]["reversible_exact_zero_residual"] is True

    # 5. ElectrostaticProblem dispatch (grounded plane & parallel plates)
    p_plane = ElectrostaticProblem(
        charges=(PointCharge(1e-9, (0.0, 0.0, 0.1)),),
        conductors=(ConductingPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), Grounded(), "plane"),),
    )
    sol_plane = solve_model(p_plane)
    sum_plane = summarize_result(sol_plane)
    assert sum_plane["family"] == "grounded_plane"

    p_pp = ElectrostaticProblem(
        charges=(),
        conductors=(
            ConductingPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), Grounded(), "bot"),
            ConductingPlane((0.0, 0.0, 0.02), (0.0, 0.0, -1.0), FixedPotential(20.0), "top"),
        ),
    )
    sum_pp = summarize_result(solve_model(p_pp))
    assert sum_pp["family"] == "parallel_plates"

    # 6. Motion & equilibrium specs
    m1_spec = Motion1DSpec(
        problem=p_plane,
        charge_index=0,
        mass_kg=1e-3,
        axis=(0.0, 0.0, 1.0),
        initial_velocity_m_s=0.0,
        duration_s=0.02,
        sample_interval_s=0.005,
        gravity=UniformGravity((0.0, 0.0, -9.8)),
    )
    sol_m1 = solve_model(m1_spec)
    sum_m1 = summarize_result(sol_m1)
    assert sum_m1["family"] == "particle_motion_and_gravity"
    assert sum_m1["invariants"]["completed_requested_duration"] is True

    m1_eq_spec = Motion1DSpec(
        problem=p_plane,
        charge_index=0,
        mass_kg=1e-8,
        axis=(0.0, 0.0, 1.0),
        initial_velocity_m_s=0.0,
        duration_s=0.02,
        sample_interval_s=0.005,
        gravity=UniformGravity((0.0, 0.0, 9.8)),
    )
    eqs = find_1d_equilibria(
        m1_eq_spec,
        cs.GroundedPlaneBackend(),
        displacement_bounds_m=(-0.08, 0.30),
    )
    assert eqs
    sum_eq = summarize_result(eqs[0])
    assert sum_eq["result_type"] == "ConductingGravityEquilibrium"
    assert isclose(sum_eq["invariants"]["net_force_residual_n"], 0.0, abs_tol=1e-9)

    p_m2 = ElectrostaticProblem(
        charges=(PointCharge(1e-9, (0.0, 0.0, 0.01)),),
        conductors=(
            ConductingPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), Grounded(), "bot"),
            ConductingPlane((0.0, 0.0, 0.04), (0.0, 0.0, -1.0), FixedPotential(100.0), "top"),
        ),
    )
    m2_spec = Motion2DSpec(
        problem=p_m2,
        charge_index=0,
        mass_kg=1e-6,
        initial_velocity_m_s=(0.1, 0.0, 0.0),
        duration_s=0.005,
        sample_interval_s=0.001,
    )
    sum_m2 = summarize_result(solve_model(m2_spec))
    assert sum_m2["family"] == "particle_motion_and_gravity"
    assert sum_m2["observables"]["sample_count"] >= 2

    tc_spec = TestChargeMotionSpec(
        field=PrescribedField((UniformElectricField((0.0, 0.0, 100.0)),)),
        particle=PointCharge(1e-9, (0.0, 0.0, 0.0)),
        mass_kg=1e-6,
        initial_velocity_m_s=(0.0, 0.0, 0.0),
        duration_s=0.01,
        sample_interval_s=0.005,
    )
    sum_tc = summarize_result(solve_model(tc_spec))
    assert sum_tc["invariants"]["completed_requested_duration"] is True

    dip_model = DipoleModel(
        dipole=RigidDipole(
            charge_c=1e-9,
            separation_m=0.02,
            center_m=(0.0, 0.0, 0.0),
            direction=(1.0, 0.0, 0.0),
            pivot_m=(0.0, 0.0, 0.0),
        ),
        sources=(NamedSource("u1", "uniform E", UniformElectricField((100.0, 0.0, 0.0))),),
        model_id="dip_test",
        provenance="M48 unit test",
    )
    dip_obs = solve_model(dip_model)
    assert dip_obs["schema"] == "conductor_sim.dipole_observation.v1"
    sum_dip_obs = summarize_result(dip_obs)
    assert sum_dip_obs["family"] == "rigid_dipole"
    assert sum_dip_obs["invariants"]["endpoint_forces_defined"] is True
    json.dumps(sum_dip_obs, allow_nan=False)

    dip_spec = DipoleMotionSpec(
        model=dip_model,
        rotation_axis=(0.0, 0.0, 1.0),
        inertia_kg_m2=1e-5,
        initial_angle_rad=0.2,
        initial_angular_velocity_rad_s=0.0,
        duration_s=0.05,
        sample_interval_s=0.01,
    )
    sum_dip = summarize_result(solve_model(dip_spec))
    assert sum_dip["family"] == "rigid_dipole"
    assert sum_dip["invariants"]["completed_requested_duration"] is True
    json.dumps(sum_dip, allow_nan=False)


def test_solve_model_and_summarize_refusals():
    # Two non-concentric spheres -> unsupported by analytical ElectrostaticProblem backends
    two_spheres = ElectrostaticProblem(
        charges=(PointCharge(1e-9, (0.0, 0.0, 0.0)),),
        conductors=(
            SolidSphere(0.05, Grounded(), (-0.2, 0.0, 0.0), "s1"),
            SolidSphere(0.05, Grounded(), (0.2, 0.0, 0.0), "s2"),
        ),
    )
    with pytest.raises(UnsupportedProblem, match="SphericalConductorProblem"):
        solve_model(two_spheres)

    with pytest.raises(UnsupportedProblem):
        solve_model({"not": "a problem"})

    # Forged subclass must be refused by strict type check
    class ForgedPlanar(PlanarStackProblem):
        pass

    forged = ForgedPlanar(
        ("A", "B"), (0.0, 0.01), 0.04,
        (ConductorGroup(("A",), Grounded()), ConductorGroup(("B",), Grounded())),
        d_left_c_per_m2=0.0, d_right_c_per_m2=0.0,
    )
    with pytest.raises(UnsupportedProblem):
        solve_model(forged)

    with pytest.raises(UnsupportedProblem):
        summarize_result({"not": "a result"})

    # Forged dipole observation dict with non-finite energy or bad vector must be refused
    with pytest.raises(UnsupportedProblem):
        summarize_result({
            "schema": "conductor_sim.dipole_observation.v1",
            "dipole_moment_c_m": [1.0, 0.0, 0.0],
            "interaction_energy_j": float("nan"),
            "net_force_n": [0.0, 0.0, 0.0],
            "torque_n_m": [0.0, 0.0, 0.0],
            "positive_position_m": [0.01, 0.0, 0.0],
            "negative_position_m": [-0.01, 0.0, 0.0],
            "torque_origin_m": [0.0, 0.0, 0.0],
        })


def test_unified_html_reports_and_option_refusals(tmp_path: Path):
    # Spherical conductor
    sol_sph = solve_model(
        SphericalConductorProblem(
            0.10, Grounded(), conductor_id="S",
            sources=(SphericalPointSource("q1", 1e-9, (0.25, 0.0, 0.0)),),
        )
    )
    out_sph = export_html_report(sol_sph, tmp_path / "sph.html", title="Sphere <Test>", resolution=11, line_steps=40)
    html_sph = out_sph.read_text(encoding="utf-8")
    assert "<!doctype html>" in html_sph.lower()
    assert "Sphere &lt;Test&gt;" in html_sph
    with pytest.raises(UnsupportedProblem, match="samples_per_layer"):
        render_html_report(sol_sph, samples_per_layer=5)

    # Spherical stack & transition
    sol_sstack = solve_model(
        SphericalStackProblem(
            (ConcentricConductor("c", 0.0, 0.05), ConcentricConductor("s", 0.10, 0.12)),
            (ConductorGroup(("c",), FixedPotential(10.0)), ConductorGroup(("s",), Grounded())),
        )
    )
    html_ss = render_html_report(sol_sstack, resolution=11, line_steps=40)
    assert "<!doctype html>" in html_ss.lower()
    sw_ss = switch_conductor_stack(sol_sstack, (ConductorGroup(("c", "s"), Grounded()),))
    html_ss_sw = render_html_report(sw_ss, resolution=11, line_steps=40)
    assert "<!doctype html>" in html_ss_sw.lower()

    # Planar stack & transition
    p_pl = PlanarStackProblem(
        ("A", "B"), (0.0, 0.01), 0.05,
        (ConductorGroup(("A",), Grounded()), ConductorGroup(("B",), FixedPotential(10.0))),
        d_left_c_per_m2=0.0, d_right_c_per_m2=0.0,
    )
    sol_pl = solve_model(p_pl)
    out_pl = export_html_report(sol_pl, tmp_path / "sub" / "planar.html", samples_per_layer=7)
    assert out_pl.exists() and "<svg" in out_pl.read_text(encoding="utf-8")
    with pytest.raises(UnsupportedProblem, match="2D slice options"):
        render_html_report(sol_pl, plane=SliceSpec(x_range_m=(-0.1, 0.1), y_range_m=(-0.1, 0.1)))

    # Capacitive network & transition
    sol_net = solve_model(
        CapacitiveNetworkProblem(
            capacitors=(CapacitorBranch("C1", "a", "gnd", 1e-6),),
            sources=(VoltageSource("V", "a", "gnd", 12.0),),
            ground_nodes=("gnd",),
        )
    )
    out_net = export_html_report(sol_net, tmp_path / "net.html")
    assert "<svg" in out_net.read_text(encoding="utf-8")
    with pytest.raises(UnsupportedProblem, match="2D slice options"):
        render_html_report(sol_net, resolution=15)
    with pytest.raises(UnsupportedProblem, match="samples_per_layer"):
        render_html_report(sol_net, samples_per_layer=5)

    # Unsupported result type & invalid title/path
    p_plane = ElectrostaticProblem(
        charges=(PointCharge(1e-9, (0.0, 0.0, 0.1)),),
        conductors=(ConductingPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), Grounded(), "p"),),
    )
    with pytest.raises(UnsupportedProblem):
        render_html_report(solve_model(p_plane))
    with pytest.raises(TypeError):
        render_html_report(sol_net, title=42)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        render_html_report(sol_net, title="   ")
    with pytest.raises(TypeError):
        export_html_report(sol_net, 123)  # type: ignore[arg-type]


def test_cli_entry_points_and_subprocess(capsys):
    assert cli_main(["guide"]) == 0
    out_guide = capsys.readouterr().out
    assert "conductor_sim" in out_guide and "solve_model" in out_guide

    assert cli_main(["capabilities", "--json"]) == 0
    caps = json.loads(capsys.readouterr().out)
    assert caps["schema"] == "conductor_sim.capabilities.v1"

    assert cli_main(["capabilities", "--query", "capacitor breakdown", "--json"]) == 0
    qres = json.loads(capsys.readouterr().out)
    assert qres["matches"] and qres["matches"][0]["family_id"] == "capacitive_network"

    assert cli_main(["capabilities", "--query", "nonexistent_physics_xyz"]) == 0
    assert "No canonical family matched" in capsys.readouterr().out

    assert cli_main(["capabilities"]) == 0
    assert "Explicitly unsupported" in capsys.readouterr().out

    # Subprocess execution via python -m conductor_sim
    proc = subprocess.run(
        [sys.executable, "-m", "conductor_sim", "capabilities", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(proc.stdout)["schema"] == "conductor_sim.capabilities.v1"


def test_test_charge_motion_spec_hygiene():
    assert TestChargeMotionSpec.__test__ is False
    field_names = {f.name for f in dataclasses.fields(TestChargeMotionSpec)}
    assert "__test__" not in field_names
    spec = TestChargeMotionSpec(
        field=PrescribedField((FixedPointField(1e-9, (0.0, 0.0, 0.0)),)),
        particle=PointCharge(1e-9, (0.1, 0.0, 0.0)),
        mass_kg=1e-6,
        initial_velocity_m_s=(0.0, 0.0, 0.0),
        duration_s=0.01,
        sample_interval_s=0.005,
    )
    assert "__test__" not in dataclasses.asdict(spec)
