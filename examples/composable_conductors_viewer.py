"""Generate offline HTML viewers for M42a-M44 composable conductor & dielectric systems."""
from __future__ import annotations

import argparse
from pathlib import Path

from conductor_sim import (
    ConcentricConductor,
    ConductorGroup,
    DielectricLayer,
    FixedNetCharge,
    FixedPotential,
    Floating,
    Grounded,
    PlanarStackProblem,
    SphericalCavity,
    SphericalConductorProblem,
    SphericalPointSource,
    SphericalStackProblem,
    UniformBackgroundField,
    force_energy,
    quasistatic_stack_transition,
    sample_planar_stack_view,
    sample_spherical_conductor_sweep,
    sample_spherical_stack_sweep,
    solve_planar_stack,
    solve_spherical_conductor,
    solve_spherical_stack,
    switch_conductor_stack,
    write_planar_stack_html,
)
from conductor_sim.visualization import write_visualization


def generate_demos(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. M42a multicavity + exterior charge + M44 uniform-field comparison
    mc_prob = SphericalConductorProblem(
        0.10,
        FixedNetCharge(2.0e-9),
        cavities=(
            SphericalCavity("left", (-0.04, 0.0, 0.0), 0.028),
            SphericalCavity("right", (0.042, 0.0, 0.0), 0.024),
        ),
        sources=(
            SphericalPointSource("q_in1", 4.0e-9, (-0.032, 0.0, 0.0)),
            SphericalPointSource("q_in2", -1.5e-9, (0.048, 0.0, 0.0)),
            SphericalPointSource("q_out", 3.0e-9, (0.18, 0.0, 0.0)),
        ),
    )
    mc_sol = solve_spherical_conductor(mc_prob)
    mc_fe = force_energy(mc_sol)
    print(f"Multicavity U_total = {mc_fe.energy.total_j:.6g} J")
    mc_bundle = sample_spherical_conductor_sweep([("Multicavity + exterior", mc_sol)], resolution=41)
    written.append(write_visualization(mc_bundle, output_dir / "m46_multicavity.html", title="M46 Multicavity Conductor"))

    e0_prob = SphericalConductorProblem(
        0.08,
        FixedNetCharge(3.0e-9),
        background_field=UniformBackgroundField((0.0, 0.0, 2500.0)),
    )
    e0_bundle = sample_spherical_conductor_sweep([("Isolated sphere in uniform E0", e0_prob)], resolution=41)
    written.append(write_visualization(e0_bundle, output_dir / "m46_uniform_field.html", title="M46 Sphere in Uniform E0"))

    # 2. M43 spherical dielectric stack earthing switch
    sp_before = solve_spherical_stack(
        SphericalStackProblem(
            (ConcentricConductor("core", 0.0, 0.05), ConcentricConductor("shell", 0.11, 0.11)),
            (ConductorGroup(("core",), FixedNetCharge(6.0e-9)), ConductorGroup(("shell",), FixedNetCharge(0.0))),
            gap_layers=((DielectricLayer(0.03, 2.0), DielectricLayer(0.03, 5.0)),),
            exterior_layers=(DielectricLayer(0.04, 3.0),),
        )
    )
    sp_switch = switch_conductor_stack(
        sp_before,
        (ConductorGroup(("core",), Floating()), ConductorGroup(("shell",), Grounded())),
    )
    sp_bundle = sample_spherical_stack_sweep(sp_switch, resolution=41)
    written.append(write_visualization(sp_bundle, output_dir / "m46_spherical_switch.html", title="M46 Spherical Dielectric Switch"))

    # 3. M43 planar dielectric insertion quasi-static transition (1D HTML+SVG)
    pl_before = solve_planar_stack(
        PlanarStackProblem(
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
            gap_layers=((DielectricLayer(0.002, 2.0), DielectricLayer(0.004, 4.0)), (DielectricLayer(0.006, 1.0),)),
        )
    )
    pl_qs = quasistatic_stack_transition(
        pl_before,
        PlanarStackProblem(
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
            gap_layers=((DielectricLayer(0.002, 2.0), DielectricLayer(0.004, 4.0)), (DielectricLayer(0.006, 3.0),)),
        ),
    )
    pl_rec = sample_planar_stack_view(pl_qs)
    written.append(write_planar_stack_html(pl_rec, output_dir / "m46_planar_quasistatic.html", title="M46 Planar Dielectric Transition"))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate M46 composable offline HTML viewers.")
    parser.add_argument("--out", type=Path, default=Path("build/m46_demos"), help="Output directory")
    args = parser.parse_args()
    for path in generate_demos(args.out):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
