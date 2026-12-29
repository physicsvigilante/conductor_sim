"""M46 tests: composable M42a force_energy and M42a-M44 offline visualization bridges."""
from __future__ import annotations

import json
from math import cos, isclose, isfinite, pi, sin
import re

import pytest

from conductor_sim import (
    ConcentricConductor,
    ConcentricShellBackend,
    ConductorGroup,
    DielectricLayer,
    EPSILON_0,
    ElectrostaticProblem,
    ExternalGroundedSphereBackend,
    ExternalIsolatedSphereBackend,
    ExternalMultiSphereBackend,
    FixedNetCharge,
    FixedPotential,
    Floating,
    Grounded,
    ImageChargeShellBackend,
    MultiImageShellBackend,
    PlanarStackProblem,
    PlanarVoltageReference,
    PointCharge,
    SolidSphere,
    SphericalCavity,
    SphericalConductorProblem,
    SphericalPointSource,
    SphericalShell,
    SphericalStackProblem,
    StackPointCharge,
    UniformBackgroundField,
    UnsupportedProblem,
    force_energy,
    quasistatic_stack_transition,
    render_planar_stack_html,
    sample_planar_stack_view,
    sample_spherical_conductor_sweep,
    sample_spherical_stack_sweep,
    solve_planar_stack,
    solve_spherical_conductor,
    solve_spherical_stack,
    switch_conductor_stack,
    write_planar_stack_html,
)
from conductor_sim.viewer import render_html
from conductor_sim.visualization import SliceSpec, write_visualization


def _vec_close(a, b, *, rel_tol=1e-9, abs_tol=1e-18):
    return all(isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# 1. M42a force_energy: parity with legacy backends, -grad(U)=F, Faraday & refusals
# ---------------------------------------------------------------------------


def test_m46_force_energy_parity_with_legacy_external_and_cavity_backends():
    r_sphere = 0.08
    center = (0.02, -0.01, 0.03)
    p1 = (0.02 + 0.14, -0.01 + 0.03, 0.03)
    p2 = (0.02 - 0.11, -0.01 + 0.09, 0.03 - 0.02)
    q1, q2 = 3.5e-9, -2.0e-9

    # 1. Grounded solid sphere + 1 exterior charge
    leg_g = ExternalGroundedSphereBackend().solve(
        ElectrostaticProblem(
            conductors=(SolidSphere(r_sphere, Grounded(), center_m=center, name="s"),),
            charges=(PointCharge(q1, p1),),
        )
    )
    m42_g = solve_spherical_conductor(
        SphericalConductorProblem(
            r_sphere, Grounded(), center_m=center,
            sources=(SphericalPointSource("q1", q1, p1),),
        )
    )
    fe_lg, fe_mg = force_energy(leg_g), force_energy(m42_g)
    assert _vec_close(fe_mg.charges[0].total_force_n, fe_lg.charges[0].total_force_n)
    assert isclose(fe_mg.energy.total_j, fe_lg.energy.total_j, rel_tol=1e-11)

    # 2. Isolated solid sphere (FixedNetCharge) + 1 exterior charge
    q_net = 4.0e-9
    leg_i = ExternalIsolatedSphereBackend().solve(
        ElectrostaticProblem(
            conductors=(SolidSphere(r_sphere, FixedNetCharge(q_net), center_m=center, name="s"),),
            charges=(PointCharge(q1, p1),),
        )
    )
    m42_i = solve_spherical_conductor(
        SphericalConductorProblem(
            r_sphere, FixedNetCharge(q_net), center_m=center,
            sources=(SphericalPointSource("q1", q1, p1),),
        )
    )
    fe_li, fe_mi = force_energy(leg_i), force_energy(m42_i)
    assert _vec_close(fe_mi.charges[0].total_force_n, fe_li.charges[0].total_force_n)
    assert _vec_close(fe_mi.charges[0].induced_force_n, fe_li.charges[0].induced_force_n)
    assert _vec_close(fe_mi.charges[0].background_force_n, fe_li.charges[0].background_force_n)
    assert isclose(fe_mi.energy.induced_j, fe_li.energy.induced_j, rel_tol=1e-11)
    assert isclose(fe_mi.energy.background_j, fe_li.energy.background_j, rel_tol=1e-11)
    assert isclose(fe_mi.energy.total_j, fe_li.energy.total_j, rel_tol=1e-11)

    # 3. Isolated solid sphere + 2 exterior charges
    leg_m = ExternalMultiSphereBackend().solve(
        ElectrostaticProblem(
            conductors=(SolidSphere(r_sphere, FixedNetCharge(q_net), center_m=center, name="s"),),
            charges=(PointCharge(q1, p1), PointCharge(q2, p2)),
        )
    )
    m42_m = solve_spherical_conductor(
        SphericalConductorProblem(
            r_sphere, FixedNetCharge(q_net), center_m=center,
            sources=(SphericalPointSource("q1", q1, p1), SphericalPointSource("q2", q2, p2)),
        )
    )
    fe_lm, fe_mm = force_energy(leg_m), force_energy(m42_m)
    for k in range(2):
        assert _vec_close(fe_mm.charges[k].direct_force_n, fe_lm.charges[k].direct_force_n)
        assert _vec_close(fe_mm.charges[k].induced_force_n, fe_lm.charges[k].induced_force_n)
        assert _vec_close(fe_mm.charges[k].background_force_n, fe_lm.charges[k].background_force_n)
        assert _vec_close(fe_mm.charges[k].total_force_n, fe_lm.charges[k].total_force_n)
    assert isclose(fe_mm.energy.direct_j, fe_lm.energy.direct_j, rel_tol=1e-11)
    assert isclose(fe_mm.energy.induced_j, fe_lm.energy.induced_j, rel_tol=1e-11)
    assert isclose(fe_mm.energy.background_j, fe_lm.energy.background_j, rel_tol=1e-11)
    assert isclose(fe_mm.energy.total_j, fe_lm.energy.total_j, rel_tol=1e-11)

    # 4. Single concentric spherical shell + 2 interior cavity charges
    a, b = 0.06, 0.10
    c1 = (center[0] + 0.02, center[1] - 0.01, center[2])
    c2 = (center[0] - 0.015, center[1] + 0.02, center[2] + 0.01)
    leg_c = MultiImageShellBackend().solve(
        ElectrostaticProblem(
            conductors=(SphericalShell(a, b, FixedNetCharge(q_net), center_m=center, name="sh"),),
            charges=(PointCharge(q1, c1), PointCharge(q2, c2)),
        )
    )
    m42_c = solve_spherical_conductor(
        SphericalConductorProblem(
            b, FixedNetCharge(q_net), center_m=center,
            cavities=(SphericalCavity("cav", center, a),),
            sources=(SphericalPointSource("q1", q1, c1), SphericalPointSource("q2", q2, c2)),
        )
    )
    fe_lc, fe_mc = force_energy(leg_c), force_energy(m42_c)
    for k in range(2):
        assert _vec_close(fe_mc.charges[k].total_force_n, fe_lc.charges[k].total_force_n)
    assert isclose(fe_mc.energy.direct_j, fe_lc.energy.direct_j, rel_tol=1e-11)
    assert isclose(fe_mc.energy.induced_j, fe_lc.energy.induced_j, rel_tol=1e-11)
    assert isclose(fe_mc.energy.background_j, fe_lc.energy.background_j, rel_tol=1e-11)
    assert isclose(fe_mc.energy.total_j, fe_lc.energy.total_j, rel_tol=1e-11)

    # 5. Single-charge cavity and centered-charge cavity parity
    leg_1 = ImageChargeShellBackend().solve(
        ElectrostaticProblem(
            conductors=(SphericalShell(a, b, Grounded(), center_m=center, name="sh"),),
            charges=(PointCharge(q1, c1),),
        )
    )
    m42_1 = solve_spherical_conductor(
        SphericalConductorProblem(
            b, Grounded(), center_m=center,
            cavities=(SphericalCavity("cav", center, a),),
            sources=(SphericalPointSource("q1", q1, c1),),
        )
    )
    assert _vec_close(force_energy(m42_1).charges[0].total_force_n, force_energy(leg_1).charges[0].total_force_n)
    assert isclose(force_energy(m42_1).energy.total_j, force_energy(leg_1).energy.total_j, rel_tol=1e-11)

    leg_0 = ConcentricShellBackend().solve(
        ElectrostaticProblem(
            conductors=(SphericalShell(a, b, FixedNetCharge(q_net), center_m=center, name="sh"),),
            charges=(PointCharge(q1, center),),
        )
    )
    m42_0 = solve_spherical_conductor(
        SphericalConductorProblem(
            b, FixedNetCharge(q_net), center_m=center,
            cavities=(SphericalCavity("cav", center, a),),
            sources=(SphericalPointSource("q1", q1, center),),
        )
    )
    assert _vec_close(force_energy(m42_0).charges[0].total_force_n, (0.0, 0.0, 0.0), abs_tol=1e-24)
    assert isclose(force_energy(m42_0).energy.total_j, force_energy(leg_0).energy.total_j, rel_tol=1e-11)


@pytest.mark.parametrize("constraint", [Grounded(), FixedNetCharge(6.0e-9), FixedNetCharge(-4.5e-9)])
@pytest.mark.parametrize("eps_scale", [1.0, 2.5])
def test_m46_force_energy_multicavity_and_exterior_matches_negative_energy_gradient(constraint, eps_scale):
    """Independent -grad(U_total) == F check on a shifted 2-cavity + exterior conductor."""
    center = (0.05, -0.02, 0.01)
    cav1 = SphericalCavity("c1", (0.05 - 0.04, -0.02 + 0.01, 0.01), 0.03)
    cav2 = SphericalCavity("c2", (0.05 + 0.045, -0.02 - 0.01, 0.01), 0.025)
    base_positions = [
        (0.05 - 0.04 + 0.011, -0.02 + 0.01 - 0.007, 0.01 + 0.004),  # in cav1
        (0.05 + 0.045 - 0.006, -0.02 - 0.01 + 0.009, 0.01 - 0.003),  # in cav2
        (0.05 + 0.17, -0.02 + 0.04, 0.01 - 0.02),  # exterior
    ]
    charges = (3.2e-9, -1.8e-9, 2.7e-9)

    def make_prob(positions):
        return SphericalConductorProblem(
            0.10,
            constraint,
            center_m=center,
            cavities=(cav1, cav2),
            sources=tuple(
                SphericalPointSource(f"q{i}", q, p)
                for i, (q, p) in enumerate(zip(charges, positions))
            ),
            permittivity_f_per_m=eps_scale * EPSILON_0,
        )

    base_fe = force_energy(solve_spherical_conductor(make_prob(base_positions)))
    h = 1.0e-7
    for idx in range(3):
        for axis in range(3):
            p_plus = list(base_positions)
            p_minus = list(base_positions)
            pt_p = list(base_positions[idx])
            pt_m = list(base_positions[idx])
            pt_p[axis] += h
            pt_m[axis] -= h
            p_plus[idx] = tuple(pt_p)
            p_minus[idx] = tuple(pt_m)
            u_plus = force_energy(solve_spherical_conductor(make_prob(p_plus))).energy.total_j
            u_minus = force_energy(solve_spherical_conductor(make_prob(p_minus))).energy.total_j
            f_fd = -(u_plus - u_minus) / (2.0 * h)
            assert isclose(base_fe.charges[idx].total_force_n[axis], f_fd, rel_tol=1e-7, abs_tol=1e-14)


def test_m46_faraday_shielding_and_fixed_charge_cross_coupling():
    """Moving a cavity charge cannot alter another cavity or exterior force; changing its charge couples via Q_outer."""
    cav1 = SphericalCavity("c1", (-0.04, 0.0, 0.0), 0.03)
    cav2 = SphericalCavity("c2", (0.04, 0.0, 0.0), 0.03)
    p_c2 = (0.05, 0.005, 0.0)
    p_ext = (0.20, 0.0, 0.0)

    def solve_case(p_c1, q_c1, constraint):
        return force_energy(
            solve_spherical_conductor(
                SphericalConductorProblem(
                    0.10,
                    constraint,
                    cavities=(cav1, cav2),
                    sources=(
                        SphericalPointSource("q1", q_c1, p_c1),
                        SphericalPointSource("q2", -2.0e-9, p_c2),
                        SphericalPointSource("q3", 4.0e-9, p_ext),
                    ),
                )
            )
        )

    # Displace q1 inside cav1 while keeping q1 fixed -> cav2 & exterior forces invariant!
    fe_a = solve_case((-0.03, 0.0, 0.0), 5.0e-9, FixedNetCharge(1.0e-9))
    fe_b = solve_case((-0.05, 0.01, 0.0), 5.0e-9, FixedNetCharge(1.0e-9))
    assert _vec_close(fe_a.charges[1].total_force_n, fe_b.charges[1].total_force_n, rel_tol=1e-12)
    assert _vec_close(fe_a.charges[2].total_force_n, fe_b.charges[2].total_force_n, rel_tol=1e-12)
    assert not _vec_close(fe_a.charges[0].total_force_n, fe_b.charges[0].total_force_n, rel_tol=1e-3)

    # Change q1 value on Grounded sphere -> exterior force still invariant (shielded by V=0)!
    fe_g1 = solve_case((-0.03, 0.0, 0.0), 5.0e-9, Grounded())
    fe_g2 = solve_case((-0.03, 0.0, 0.0), -8.0e-9, Grounded())
    assert _vec_close(fe_g1.charges[2].total_force_n, fe_g2.charges[2].total_force_n, rel_tol=1e-12)

    # Change q1 value on FixedNetCharge sphere -> exterior force shifts by exact Coulomb delta_q1 * q3 / (4*pi*eps0*d^2)!
    fe_q1 = solve_case((-0.03, 0.0, 0.0), 2.0e-9, FixedNetCharge(0.0))
    fe_q2 = solve_case((-0.03, 0.0, 0.0), 7.0e-9, FixedNetCharge(0.0))
    delta_fx_expected = (5.0e-9 * 4.0e-9) / (4.0 * pi * EPSILON_0 * 0.20**2)
    delta_fx_actual = fe_q2.charges[2].total_force_n[0] - fe_q1.charges[2].total_force_n[0]
    assert isclose(delta_fx_actual, delta_fx_expected, rel_tol=1e-11)


def test_m46_force_energy_refuses_m44_background_field_and_handles_cancelling_sources():
    m44_sol = solve_spherical_conductor(
        SphericalConductorProblem(
            0.1,
            Grounded(),
            sources=(SphericalPointSource("q", 1e-9, (0.2, 0.0, 0.0)),),
            background_field=UniformBackgroundField((0.0, 0.0, 500.0)),
        )
    )
    with pytest.raises(UnsupportedProblem, match="uniform background field"):
        force_energy(m44_sol)

    # Coincident opposite charges coalesce to a net-zero site (no active sources)
    cancel_sol = solve_spherical_conductor(
        SphericalConductorProblem(
            0.1,
            FixedNetCharge(3e-9),
            sources=(
                SphericalPointSource("qp", 2e-9, (0.2, 0.0, 0.0)),
                SphericalPointSource("qm", -2e-9, (0.2, 0.0, 0.0)),
            ),
        )
    )
    fe_cancel = force_energy(cancel_sol)
    assert fe_cancel.charges == ()
    assert fe_cancel.energy.total_j == 0.0

    # Coincident non-cancelling charges coalesce cleanly to one active site of net charge 3 nC
    coalesce_sol = solve_spherical_conductor(
        SphericalConductorProblem(
            0.1,
            FixedNetCharge(4e-9),
            sources=(
                SphericalPointSource("qa", 2e-9, (0.2, 0.0, 0.0)),
                SphericalPointSource("qb", 1e-9, (0.2, 0.0, 0.0)),
            ),
        )
    )
    single_sol = solve_spherical_conductor(
        SphericalConductorProblem(
            0.1,
            FixedNetCharge(4e-9),
            sources=(SphericalPointSource("qab", 3e-9, (0.2, 0.0, 0.0)),),
        )
    )
    fe_coal, fe_sing = force_energy(coalesce_sol), force_energy(single_sol)
    assert len(fe_coal.charges) == 1
    assert isclose(fe_coal.charges[0].source.charge_c, 3e-9, rel_tol=1e-12)
    assert _vec_close(fe_coal.charges[0].total_force_n, fe_sing.charges[0].total_force_n)
    assert isclose(fe_coal.energy.total_j, fe_sing.energy.total_j, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. M42a / M44 offline visualization bridge
# ---------------------------------------------------------------------------


def test_m46_spherical_conductor_multicavity_and_m44_sweep(tmp_path):
    # M42a multicavity + exterior charge
    cav1 = SphericalCavity("left", (-0.04, 0.0, 0.0), 0.028)
    cav2 = SphericalCavity("right", (0.042, 0.0, 0.0), 0.024)
    prob_mc = SphericalConductorProblem(
        0.10,
        FixedNetCharge(2.0e-9),
        cavities=(cav1, cav2),
        sources=(
            SphericalPointSource("q_in1", 4.0e-9, (-0.032, 0.0, 0.0)),
            SphericalPointSource("q_in2", -1.5e-9, (0.048, 0.0, 0.0)),
            SphericalPointSource("q_out", 3.0e-9, (0.18, 0.0, 0.0)),
        ),
    )
    bundle_mc = sample_spherical_conductor_sweep(
        [("Multicavity + exterior", prob_mc)], resolution=25, line_steps=160, profile_samples=37
    )
    assert bundle_mc["schema"] == "conductor_sim.visualization.v1"
    frame = bundle_mc["frames"][0]
    assert frame["geometry"][0]["kind"] == "multicavity_sphere"
    assert len(frame["geometry"][0]["cavities"]) == 2
    assert all(c["visible"] for c in frame["geometry"][0]["cavities"])
    surfaces = [p["surface"] for p in frame["profiles"]]
    assert surfaces == ["outer", "cavity:left", "cavity:right"]
    # Conservative potential interpolation: must have some safe vacuum cells and never bridge pure metal cells
    cells = frame["potential_interpolation"]["cells"]
    assert any(flag for row in cells for flag in row)
    assert any(not flag for row in cells for flag in row)
    assert len(frame["field_lines"]) > 0
    out_html = write_visualization(bundle_mc, tmp_path / "m46_multicavity.html", title="M46 Multicavity")
    text = out_html.read_text(encoding="utf-8")
    assert "multicavity_sphere" in text
    assert "NaN" not in text

    # M44 conducting sphere in uniform field E0 along +z with FixedNetCharge
    e0 = 2500.0
    q_net = 3.0e-9
    r = 0.08
    prob_m44 = SphericalConductorProblem(
        r,
        FixedNetCharge(q_net),
        background_field=UniformBackgroundField((0.0, 0.0, e0)),
    )
    bundle_m44 = sample_spherical_conductor_sweep(
        [("Isolated sphere in E0", prob_m44)], resolution=25, line_steps=160, profile_samples=37
    )
    f44 = bundle_m44["frames"][0]
    assert any("Uniform background field" in n for n in f44["notes"])
    assert any("force_energy is intentionally unsupported" in n for n in f44["notes"])
    # Check outer density profile matches exact sigma(theta) = Q/(4*pi*R^2) + 3*eps0*E0*cos(theta)
    prof = f44["profiles"][0]
    assert prof["surface"] == "outer"
    sigma_u = q_net / (4.0 * pi * r * r)
    for theta, sigma in zip(prof["theta_rad"], prof["sigma_c_per_m2"]):
        expected = sigma_u + 3.0 * EPSILON_0 * e0 * cos(theta)
        assert isclose(sigma, expected, rel_tol=1e-11, abs_tol=1e-18)
    # Inflow field lines must be traced
    assert any(line.get("seed_family") == "background:inflow" for line in f44["field_lines"])
    html_m44 = render_html(bundle_m44, title="M46 Uniform Field")
    assert "Isolated sphere in E0" in html_m44


# ---------------------------------------------------------------------------
# 3. M42b / M43 spherical stack sweep, transitions & honest refusals
# ---------------------------------------------------------------------------


def test_m46_spherical_stack_layered_dielectrics_and_switch_transition(tmp_path):
    # Solid inner conductor + outer thin shell, 2-layer dielectric gap + exterior coating
    c1 = ConcentricConductor("core", 0.0, 0.05)
    c2 = ConcentricConductor("shell", 0.11, 0.11)  # thin shell!
    gap = (DielectricLayer(0.03, 2.0), DielectricLayer(0.03, 5.0))
    ext = (DielectricLayer(0.04, 3.0),)
    p_before = SphericalStackProblem(
        (c1, c2),
        (ConductorGroup(("core",), FixedNetCharge(6.0e-9)), ConductorGroup(("shell",), FixedNetCharge(0.0))),
        gap_layers=(gap,),
        exterior_layers=ext,
    )
    sol_before = solve_spherical_stack(p_before)
    sw = switch_conductor_stack(
        sol_before,
        (ConductorGroup(("core",), Floating()), ConductorGroup(("shell",), Grounded())),
    )

    bundle = sample_spherical_stack_sweep(sw, resolution=25, line_steps=160, profile_samples=25)
    assert bundle["schema"] == "conductor_sim.visualization.v1"
    assert [f["label"] for f in bundle["frames"]] == ["Before", "After"]

    f_before = bundle["frames"][0]
    kinds = [g["kind"] for g in f_before["geometry"]]
    assert "sphere" in kinds
    assert "thin_sphere" in kinds
    assert "dielectric_interface" in kinds
    # Dielectric interfaces at r=0.08 (gap 2->5) and r=0.15 (ext 3->1)
    if_radii = sorted(g["radius_m"] for g in f_before["geometry"] if g["kind"] == "dielectric_interface")
    assert len(if_radii) == 2
    assert isclose(if_radii[0], 0.08, rel_tol=1e-12)
    assert isclose(if_radii[1], 0.15, rel_tol=1e-12)
    # Transition notes included
    assert any("Ideal switch transition ledger" in n for n in f_before["notes"])
    # Free profiles exist for core/outer, shell/inner, shell/outer
    prof_keys = [(p["conductor"], p["surface"]) for p in f_before["profiles"]]
    assert prof_keys == [("core", "outer"), ("shell", "inner"), ("shell", "outer")]

    # Verify E-field jump ratio kappa1/kappa2 across r=0.08 directly in the underlying solution
    e_in = sol_before.electric_field_at((0.0799, 0.0, 0.0))[0]
    e_out = sol_before.electric_field_at((0.0801, 0.0, 0.0))[0]
    assert isclose((e_in * 0.0799**2) / (e_out * 0.0801**2), 5.0 / 2.0, rel_tol=1e-11)

    out_html = write_visualization(bundle, tmp_path / "m46_spherical_stack.html", title="M46 Spherical Switch")
    text = out_html.read_text(encoding="utf-8")
    assert "thin_sphere" in text
    assert "dielectric_interface" in text
    assert "NaN" not in text


def test_m46_spherical_stack_unfamiliar_kappa_sweep():
    """Unfamiliar parameter sweep varying exterior coating kappa under fixed charge."""
    c1 = ConcentricConductor("inner", 0.0, 0.04)
    c2 = ConcentricConductor("outer", 0.08, 0.09)
    cases = []
    energies = []
    for k_ext in (1.0, 2.0, 4.0, 6.0):
        prob = SphericalStackProblem(
            (c1, c2),
            (ConductorGroup(("inner", "outer"), FixedNetCharge(5.0e-9)),),
            exterior_layers=(DielectricLayer(0.03, k_ext),),
        )
        sol = solve_spherical_stack(prob)
        energies.append(sol.field_energy_j)
        cases.append((f"κ_ext = {k_ext:g}", sol))
    assert energies[0] > energies[1] > energies[2] > energies[3] > 0.0
    bundle = sample_spherical_stack_sweep(cases, resolution=19, line_steps=120, profile_samples=19)
    assert len(bundle["frames"]) == 4
    # At k_ext=1.0 there is no permittivity jump (coating matches vacuum), so 0 dielectric_interface circles;
    # at k_ext>1.0 there is 1 dielectric_interface circle at r=0.12.
    assert sum(g["kind"] == "dielectric_interface" for g in bundle["frames"][0]["geometry"]) == 0
    assert sum(g["kind"] == "dielectric_interface" for g in bundle["frames"][3]["geometry"]) == 1


def test_m46_spherical_stack_refuses_charged_annulus_and_planar_transition():
    prob_ann = SphericalStackProblem(
        (ConcentricConductor("a", 0.0, 0.05), ConcentricConductor("b", 0.10, 0.12)),
        (ConductorGroup(("a",), Grounded()), ConductorGroup(("b",), FixedNetCharge(0.0))),
        sources=(StackPointCharge("q_gap", 1.0e-9, (0.075, 0.0, 0.0)),),
    )
    with pytest.raises(UnsupportedProblem, match="annulus"):
        sample_spherical_stack_sweep([("Charged annulus", prob_ann)], resolution=15)

    p_planar = PlanarStackProblem(
        ("L", "R"),
        (0.0, 0.01),
        0.02,
        (ConductorGroup(("L",), FixedPotential(0.0)), ConductorGroup(("R",), FixedPotential(10.0))),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
    )
    sw_planar = switch_conductor_stack(
        solve_planar_stack(p_planar),
        (ConductorGroup(("L",), Grounded()), ConductorGroup(("R",), Grounded())),
    )
    with pytest.raises(UnsupportedProblem, match="planar"):
        sample_spherical_stack_sweep(sw_planar)


# ---------------------------------------------------------------------------
# 4. M42b / M43 honest 1D planar stack viewer & HTML+SVG output
# ---------------------------------------------------------------------------


def test_m46_planar_stack_1d_view_layered_dielectrics_and_quasistatic_transition(tmp_path):
    # 3 plates with 2 gaps; gap 0 has kappa=2 and kappa=4, gap 1 has air (kappa=1) -> replaced with kappa=3
    p_before = PlanarStackProblem(
        ("P1", "P2", "P3"),
        (0.0, 0.006, 0.012),
        0.05,
        (
            ConductorGroup(("P1",), Grounded()),
            ConductorGroup(("P2",), FixedNetCharge(0.0)),
            ConductorGroup(("P3",), FixedPotential(120.0)),
        ),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=(
            (DielectricLayer(0.002, 2.0), DielectricLayer(0.004, 4.0)),
            (DielectricLayer(0.006, 1.0),),
        ),
    )
    p_after = PlanarStackProblem(
        ("P1", "P2", "P3"),
        (0.0, 0.006, 0.012),
        0.05,
        (
            ConductorGroup(("P1",), Grounded()),
            ConductorGroup(("P2",), Floating()),
            ConductorGroup(("P3",), FixedPotential(120.0)),
        ),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=(
            (DielectricLayer(0.002, 2.0), DielectricLayer(0.004, 4.0)),
            (DielectricLayer(0.006, 3.0),),
        ),
    )
    qs = quasistatic_stack_transition(solve_planar_stack(p_before), p_after)
    record = sample_planar_stack_view(qs, samples_per_layer=9)

    assert record["schema"] == "conductor_sim.planar_stack_view.v1"
    assert [s["label"] for s in record["states"]] == ["Before", "After"]
    tr = record["transition"]
    assert tr["kind"] == "quasistatic"
    assert isclose(tr["supply_work_j"] + tr["external_work_j"], tr["delta_field_energy_j"], rel_tol=1e-12)
    assert isclose(tr["energy_residual_j"], 0.0, abs_tol=1e-24)
    # Inserting dielectric at constant voltage draws slab IN -> electrostatic work on agent > 0, external work < 0
    assert tr["external_work_j"] < 0.0
    assert tr["electrostatic_work_on_agent_j"] > 0.0

    # Check explicit None discontinuity breaks at all 3 plates + 1 kappa jump (x=0.002)
    prof = record["states"][0]["profile"]
    discs = prof["discontinuities"]
    assert [(d["kind"], round(d["x_m"], 6)) for d in discs] == [
        ("plate", 0.0),
        ("dielectric_interface", 0.002),
        ("plate", 0.006),
        ("plate", 0.012),
    ]
    assert sum(e is None for e in prof["electric_field_v_per_m"]) == 4
    # Potential is continuous everywhere (no None in V)
    assert all(v is not None and isfinite(v) for v in prof["potential_v"])
    # Verify E_x ratio across x=0.002 equals kappa_2 / kappa_1 = 2.0
    gap0 = record["states"][0]["gaps"][0]["layers"]
    assert isclose(gap0[0]["electric_field_v_per_m"] / gap0[1]["electric_field_v_per_m"], 2.0, rel_tol=1e-12)

    # Render & write offline HTML+SVG; verify JS-off completeness and escaped embedded JSON
    out = write_planar_stack_html(record, tmp_path / "m46_planar_qs.html", title="M46 Planar <Test> & Work")
    html = out.read_text(encoding="utf-8")
    assert "<svg" in html
    assert "M46 Planar &lt;Test&gt; &amp; Work" in html
    assert "Transition Ledger (quasistatic)" in html
    assert "Bound Dielectric Interface Charges" in html
    assert "NaN" not in html
    match = re.search(r'<script id="planar-stack-data" type="application/json">(.*?)</script>', html, re.S)
    assert match is not None
    parsed = json.loads(match.group(1))
    assert parsed["schema"] == "conductor_sim.planar_stack_view.v1"
    assert len(parsed["states"]) == 2


def test_m46_planar_view_equal_kappa_no_spurious_break_and_refusals():
    # Two adjacent sublayers with the same kappa=3.0 should NOT emit a dielectric_interface discontinuity break
    prob = PlanarStackProblem(
        ("A", "B"),
        (0.0, 0.01),
        0.02,
        (ConductorGroup(("A",), Grounded()), ConductorGroup(("B",), FixedPotential(50.0))),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=((DielectricLayer(0.004, 3.0), DielectricLayer(0.006, 3.0)),),
    )
    rec = sample_planar_stack_view(prob, samples_per_layer=5)
    discs = rec["states"][0]["profile"]["discontinuities"]
    assert [d["kind"] for d in discs] == ["plate", "plate"]
    assert "<svg" in render_planar_stack_html(rec)

    # Refuses spherical transition
    sp = SphericalStackProblem(
        (ConcentricConductor("c", 0.0, 0.05),),
        (ConductorGroup(("c",), FixedNetCharge(1e-9)),),
    )
    sw_sp = switch_conductor_stack(solve_spherical_stack(sp), (ConductorGroup(("c",), Grounded()),))
    with pytest.raises(UnsupportedProblem, match="spherical"):
        sample_planar_stack_view(sw_sp)

    with pytest.raises(ValueError):
        sample_planar_stack_view(prob, samples_per_layer=1)
    with pytest.raises(ValueError):
        render_planar_stack_html({"schema": "wrong"})


def test_m46_sol_v1_reproducers():
    from math import ulp
    import copy

    # 1. Near-wall grid node must not crash sample_spherical_conductor_sweep via region_at
    b1 = sample_spherical_conductor_sweep(
        [("Near wall", SphericalConductorProblem(0.1, Grounded()))],
        plane=SliceSpec(x_range_m=(-0.2, 0.2), y_range_m=(-0.2, 0.2), resolution=9),
        seeds=[],
    )
    assert b1["schema"] == "conductor_sim.visualization.v1"

    # 2. Nearly parallel sources must produce strictly orthogonal default slice axes
    b2 = sample_spherical_conductor_sweep(
        [(
            "Nearly parallel",
            SphericalConductorProblem(
                0.1,
                Grounded(),
                sources=(
                    SphericalPointSource("a", 1e-9, (0.2, 0.2, 0.0)),
                    SphericalPointSource("b", 1e-9, (0.21, 0.210000001, 0.0)),
                ),
            ),
        )],
        resolution=11,
        seeds=[],
    )
    p2 = b2["frames"][0]["plane"]
    assert abs(sum(a * b for a, b in zip(p2["u"], p2["v"]))) < 1e-12

    # 3. Translated sphere density must match origin-centered density (local-coordinate separation)
    x_shifted_src = 1000000.001000001
    dx_exact = x_shifted_src - 1e6
    sol_origin = solve_spherical_conductor(
        SphericalConductorProblem(
            0.001, Grounded(), center_m=(0.0, 0.0, 0.0),
            sources=(SphericalPointSource("q", 1e-12, (dx_exact, 0.0, 0.0)),),
        )
    )
    sol_shifted = solve_spherical_conductor(
        SphericalConductorProblem(
            0.001, Grounded(), center_m=(1e6, 0.0, 0.0),
            sources=(SphericalPointSource("q", 1e-12, (x_shifted_src, 0.0, 0.0)),),
        )
    )
    d_origin = sol_origin._outer_surface_density_direction((1.0, 0.0, 0.0))
    d_shifted = sol_shifted._outer_surface_density_direction((1.0, 0.0, 0.0))
    assert isclose(d_shifted, d_origin, rel_tol=1e-12)

    # 4. Nanoscale off-slice cavity must NOT emit cavity profile or in-plane charge seeds
    prob_nano = SphericalConductorProblem(
        3e-9,
        Grounded(),
        cavities=(SphericalCavity("off", (0.0, 7e-11, 0.0), 3e-11),),
        sources=(SphericalPointSource("q_off", 1e-12, (0.0, 7e-11, 0.0)),),
        background_field=UniformBackgroundField((0.0, 0.0, 1.0)),
    )
    b4 = sample_spherical_conductor_sweep(
        [("Nano off-slice", prob_nano)],
        plane=SliceSpec(x_range_m=(-4.1e-9, 4.1e-9), y_range_m=(-4.1e-9, 4.1e-9), resolution=9),
        seeds=[],
    )
    f4 = b4["frames"][0]
    assert not f4["geometry"][0]["cavities"][0]["visible"]
    assert [p["surface"] for p in f4["profiles"]] == ["outer"]

    # 5. Ultra-thin translated planar gap must not crash sample_planar_stack_view
    x0 = 1e6
    x1 = x0 + 32.0 * ulp(x0)
    p5 = PlanarStackProblem(
        ("L", "R"), (x0, x1), 0.01,
        (ConductorGroup(("L",), FixedPotential(0.0)), ConductorGroup(("R",), FixedPotential(1.0))),
        d_left_c_per_m2=0.0, d_right_c_per_m2=0.0,
    )
    rec5 = sample_planar_stack_view(p5)
    xs5 = rec5["states"][0]["profile"]["x_m"]
    assert all(a <= b for a, b in zip(xs5, xs5[1:]))

    # 6. Crafted non-integer gap_index / layer_index in planar HTML renderer must be rejected
    bad = copy.deepcopy(rec5)
    bad["states"][0]["gaps"][0]["gap_index"] = "<b>injected</b>"
    with pytest.raises(ValueError, match="gap_index"):
        render_planar_stack_html(bad)
    bad2 = copy.deepcopy(rec5)
    bad2["states"][0]["gaps"][0]["layers"][0]["layer_index"] = "<script>x</script>"
    with pytest.raises(ValueError, match="layer_index"):
        render_planar_stack_html(bad2)

    # 7. Sign sanity on FixedNetCharge exterior background_j (matches corrected doc formula)
    fe7 = force_energy(
        solve_spherical_conductor(
            SphericalConductorProblem(
                0.1, FixedNetCharge(2e-9),
                sources=(SphericalPointSource("q", 1e-9, (0.2, 0.0, 0.0)),),
            )
        )
    )
    expected_bg_j = (2e-9 * 1e-9) / (4.0 * pi * EPSILON_0 * 0.2)
    assert isclose(fe7.energy.background_j, expected_bg_j, rel_tol=1e-12)
    assert fe7.energy.background_j > 0.0


def test_m46_sol_v2_reproducers():
    from math import ulp
    from conductor_sim.composable_visuals import _spherical_stack_face_density

    # 1. Spherical-stack density retains finite near-wall peak when center is shifted by 1e-12 m at R=1e6 m
    sol_cav = solve_spherical_stack(
        SphericalStackProblem(
            (ConcentricConductor("sh", 1e6, 2e6),),
            (ConductorGroup(("sh",), Grounded()),),
            center_m=(1e-12, 0.0, 0.0),
            sources=(StackPointCharge("q", 1e-12, (1e6, 0.0, 0.0)),),
        )
    )
    sigma_in = _spherical_stack_face_density(sol_cav, 0, "inner", (1.0, 0.0, 0.0))
    # Exact Kelvin peak: -q * (a^2 - d^2) / (4*pi*a*(a-d)^3) = -q * (a+d) / (4*pi*a*(a-d)^2)
    # With a=1e6, a-d=1e-12, a+d ~= 2e6: sigma ~= -1e-12 * 2 / (4*pi*1e-24) = -1/(2*pi) * 1e12 = -1.5915494e11
    expected_in = -1e-12 * 2.0 / (4.0 * pi * (1e-12) ** 2)
    assert isclose(sigma_in, expected_in, rel_tol=1e-9)

    sol_ext = solve_spherical_stack(
        SphericalStackProblem(
            (ConcentricConductor("sp", 0.0, 1e6),),
            (ConductorGroup(("sp",), Grounded()),),
            center_m=(-1e-12, 0.0, 0.0),
            sources=(StackPointCharge("q", 1e-12, (1e6, 0.0, 0.0)),),
        )
    )
    sigma_out = _spherical_stack_face_density(sol_ext, 0, "outer", (1.0, 0.0, 0.0))
    assert isclose(sigma_out, expected_in, rel_tol=1e-9)

    # 2. Wide viewport with tiny off-slice cavity still marks off-slice charge as outside metal/slice
    prob_wide = SphericalConductorProblem(
        3e-3,
        Grounded(),
        cavities=(SphericalCavity("off", (0.0, 7e-11, 0.0), 3e-11),),
        sources=(SphericalPointSource("q_off", 1e-12, (0.0, 7e-11, 0.0)),),
    )
    b_wide = sample_spherical_conductor_sweep(
        [("Wide viewport off-slice", prob_wide)],
        plane=SliceSpec(x_range_m=(-0.051, 0.051), y_range_m=(-0.051, 0.051), resolution=9),
        seeds=[],
    )
    f_wide = b_wide["frames"][0]
    assert not f_wide["geometry"][0]["cavities"][0]["visible"]
    assert [p["surface"] for p in f_wide["profiles"]] == ["outer"]
    html_wide = render_html(b_wide, title="Wide off-slice")
    assert "chargeOnSlice" in html_wide and "inMetal2D" in html_wide

    # 3. Spherical stack checks slice membership per face (misses inner 1e-12 face while intersecting outer 1.0 m face)
    prob_face = SphericalStackProblem(
        (ConcentricConductor("sh", 1e-12, 1.0),),
        (ConductorGroup(("sh",), Grounded()),),
    )
    b_face = sample_spherical_stack_sweep(
        [("Off-inner", prob_face)],
        plane=SliceSpec(origin_m=(0.0, 5e-11, 0.0), x_range_m=(-1.5, 1.5), y_range_m=(-1.5, 1.5), resolution=9),
        seeds=[],
    )
    f_face = b_face["frames"][0]
    assert f_face["geometry"][0]["inner_radius_m"] == 0.0
    assert [p["surface"] for p in f_face["profiles"]] == ["outer"]

    # 4. Translated 1-ULP planar gap split into equal kappa=2 and kappa=4 layers preserves both layers in local coords
    x0 = 1e6
    gap_w = ulp(x0)
    p_ulp = PlanarStackProblem(
        ("L", "R"),
        (x0, x0 + gap_w),
        0.01,
        (ConductorGroup(("L",), FixedPotential(0.0)), ConductorGroup(("R",), FixedPotential(3.0))),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=((DielectricLayer(gap_w / 2.0, 2.0), DielectricLayer(gap_w / 2.0, 4.0)),),
    )
    rec_ulp = sample_planar_stack_view(p_ulp, samples_per_layer=5)
    st = rec_ulp["states"][0]
    layers = st["gaps"][0]["layers"]
    assert isclose(layers[0]["x_local_start_m"], 0.0, abs_tol=1e-24)
    assert isclose(layers[0]["x_local_end_m"], gap_w / 2.0, rel_tol=1e-12)
    assert isclose(layers[1]["x_local_start_m"], gap_w / 2.0, rel_tol=1e-12)
    assert isclose(layers[1]["x_local_end_m"], gap_w, rel_tol=1e-12)
    # Potential at midpoint must be 2.0 V (2:1 field ratio over equal widths -> 2 V drop in k=2, 1 V drop in k=4)
    mid_disc = [d for d in st["profile"]["discontinuities"] if d["kind"] == "dielectric_interface"]
    assert len(mid_disc) == 1
    assert isclose(mid_disc[0]["x_local_m"], gap_w / 2.0, rel_tol=1e-12)
    none_indices = [i for i, e in enumerate(st["profile"]["electric_field_v_per_m"]) if e is None]
    assert len(none_indices) == 3
    idx_mid = none_indices[1]
    assert isclose(st["profile"]["potential_v"][idx_mid], 2.0, rel_tol=1e-12)
    html_ulp = render_planar_stack_html(rec_ulp, title="Translated 1-ULP gap")
    assert "x − x₀ (m)" in html_ulp

    # 5. Sol v3: translated 1 um gap starting at 0.123456789 m prints full-precision origin and local table spans
    x_orig = 0.123456789
    x_end = x_orig + 1e-6
    half_gap = (x_end - x_orig) / 2.0
    p_um = PlanarStackProblem(
        ("P0", "P1"),
        (x_orig, x_end),
        0.01,
        (ConductorGroup(("P0",), Grounded()), ConductorGroup(("P1",), FixedPotential(10.0))),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=((DielectricLayer(half_gap, 2.0), DielectricLayer(half_gap, 4.0)),),
    )
    rec_um = sample_planar_stack_view(p_um, samples_per_layer=5)
    html_um = render_planar_stack_html(rec_um, title="Translated 1 um gap")
    assert "0.123456789 m" in html_um
    assert "[0, 5e-07]" in html_um
    assert "[5e-07, 1e-06]" in html_um
    assert "<th>x − x₀ (m)</th>" in html_um

    # 6. Sol v4: older v1 record lacking dielectric_interfaces[*].x_local_m still renders local interface coords
    import copy
    rec_v3_shape = copy.deepcopy(rec_um)
    for d in rec_v3_shape["states"][0]["dielectric_interfaces"]:
        d.pop("x_local_m", None)
    html_v3_shape = render_planar_stack_html(rec_v3_shape, title="Older v1 shape")
    iface_part = html_v3_shape.split("Bound Dielectric Interface Charges")[1].split("</table>")[0]
    assert "0.1235" not in iface_part
    assert "<td>0</td>" in iface_part
    assert "<td>5e-07</td>" in iface_part
    assert "<td>1e-06</td>" in iface_part

    # 7. Sol v5: partial local-coordinate omission keeps SVG in-bounds and preserves per-boundary interface recovery
    rec_partial = copy.deepcopy(rec_um)
    rec_partial["states"][0]["plates"][0].pop("x_local_m", None)
    rec_partial["states"][0]["gaps"][0]["layers"][0].pop("x_local_end_m", None)
    html_partial = render_planar_stack_html(rec_partial, title="Partial local fallback")
    plate_xs = [float(m) for m in re.findall(r'<line x1="([^"]+)" y1="16" x2="[^"]+" y2="102"', html_partial)]
    assert len(plate_xs) == 2
    assert all(78.0 <= px <= 732.0 for px in plate_xs)

    # Two-gap 1-ULP stack: omitting interface x_local_m, gap 1 layer 0 x_local_end_m, AND its guide x_local_m
    # still recovers exact gap 1 midpoint (1.5 * gap_w) from adjacent layer 1 x_local_start_m and profile break
    p_2gap = PlanarStackProblem(
        ("P0", "P1", "P2"),
        (x0, x0 + gap_w, x0 + 2.0 * gap_w),
        0.01,
        (
            ConductorGroup(("P0",), FixedPotential(0.0)),
            ConductorGroup(("P1",), FixedNetCharge(0.0)),
            ConductorGroup(("P2",), FixedPotential(6.0)),
        ),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=(
            (DielectricLayer(gap_w / 2.0, 2.0), DielectricLayer(gap_w / 2.0, 4.0)),
            (DielectricLayer(gap_w / 2.0, 2.0), DielectricLayer(gap_w / 2.0, 4.0)),
        ),
    )
    rec_2gap = sample_planar_stack_view(p_2gap, samples_per_layer=3)
    for d in rec_2gap["states"][0]["dielectric_interfaces"]:
        d.pop("x_local_m", None)
    rec_2gap["states"][0]["gaps"][1]["layers"][0].pop("x_local_end_m", None)
    for disc in rec_2gap["states"][0]["profile"]["discontinuities"]:
        if disc["kind"] == "dielectric_interface":
            disc.pop("x_local_m", None)
    html_2gap = render_planar_stack_html(rec_2gap, title="Two-gap partial")
    iface_2gap = html_2gap.split("Bound Dielectric Interface Charges")[1].split("</table>")[0]
    assert f"<td>{gap_w / 2.0:.4g}</td>" in iface_2gap
    assert f"<td>{1.5 * gap_w:.4g}</td>" in iface_2gap
    # Schematic layer rects in gap 1 must have equal widths (not doubled)
    rect_widths = [float(m) for m in re.findall(r'<rect x="[^"]+" y="22" width="([^"]+)" height="74" fill="[^"]+" stroke="#7ea69f"', html_2gap)]
    assert len(rect_widths) == 4
    assert all(isclose(w, rect_widths[0], rel_tol=1e-2) for w in rect_widths)

    # Non-numeric x_origin_m raises ValueError cleanly (not TypeError)
    bad_orig = copy.deepcopy(rec_um)
    bad_orig["states"][0]["x_origin_m"] = None
    with pytest.raises(ValueError, match="x_origin_m"):
        render_planar_stack_html(bad_orig)
