"""M48 golden-path workflow: discover, solve, verify invariants, and export offline reports.

Demonstrates the uniform LLM-first facade across three composable families:
1. Single spherical conductor with cavity + uniform background field (M42a/M44)
2. Layered-dielectric parallel-plate stack + reversible transition (M42b/M43)
3. Capacitive network coupled to a physical stack + switching heat ledger (M47)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from conductor_sim import (
    CapacitiveNetworkProblem,
    CapacitorBranch,
    ConductorGroup,
    CoupledStackBlock,
    DielectricLayer,
    FixedNetCharge,
    FixedPotential,
    Grounded,
    IdealSwitch,
    PlanarStackProblem,
    SphericalCavity,
    SphericalConductorProblem,
    SphericalPointSource,
    UniformBackgroundField,
    VoltageSource,
    describe_capabilities,
    export_html_report,
    quasistatic_stack_transition,
    solve_model,
    summarize_result,
    switch_capacitive_network,
)


def run_demo(output_dir: Path) -> dict[str, dict]:
    """Run all three golden-path models, verify invariants, and write offline HTML reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    caps = describe_capabilities()

    # 1. Spherical conductor + off-center cavity charge + uniform background field
    sphere_problem = SphericalConductorProblem(
        conductor_id="S",
        outer_radius_m=0.10,
        constraint=FixedNetCharge(2e-9),
        cavities=(SphericalCavity("cav", center_m=(0.02, 0.0, 0.0), radius_m=0.03),),
        sources=(SphericalPointSource("q_in", charge_c=1e-9, position_m=(0.03, 0.0, 0.0)),),
        background_field=UniformBackgroundField((0.0, 0.0, 500.0)),
    )
    sphere_sol = solve_model(sphere_problem)
    sphere_summary = summarize_result(sphere_sol)
    export_html_report(
        sphere_sol,
        output_dir / "m48_sphere_in_field.html",
        title="M48 Demo: Cavity Sphere in Uniform Field",
        resolution=21,
        line_steps=120,
    )

    # 2. Layered-dielectric parallel-plate stack + reversible dielectric insertion
    planar_before = solve_model(
        PlanarStackProblem(
            ("L", "R"),
            (0.0, 0.01),
            0.04,
            (ConductorGroup(("L",), Grounded()), ConductorGroup(("R",), FixedPotential(100.0))),
            d_left_c_per_m2=0.0,
            d_right_c_per_m2=0.0,
            gap_layers=((DielectricLayer(0.01, 1.0),),),
        )
    )
    planar_after_problem = PlanarStackProblem(
        ("L", "R"),
        (0.0, 0.01),
        0.04,
        (ConductorGroup(("L",), Grounded()), ConductorGroup(("R",), FixedPotential(100.0))),
        d_left_c_per_m2=0.0,
        d_right_c_per_m2=0.0,
        gap_layers=((DielectricLayer(0.005, 2.0), DielectricLayer(0.005, 4.0)),),
    )
    planar_qs = quasistatic_stack_transition(planar_before, planar_after_problem)
    planar_summary = summarize_result(planar_qs)
    export_html_report(
        planar_qs,
        output_dir / "m48_planar_dielectric_transition.html",
        title="M48 Demo: Reversible Layered-Dielectric Insertion",
    )

    # 3. Capacitive network coupled to a physical planar stack + switch closure
    net_before = solve_model(
        CapacitiveNetworkProblem(
            capacitors=(CapacitorBranch("C1", "n1", "gnd", 1e-9, breakdown_voltage_v=200.0),),
            blocks=(CoupledStackBlock("P", planar_after_problem, {"L": "gnd", "R": "n2"}),),
            sources=(VoltageSource("V1", "n1", "gnd", 100.0),),
            switches=(IdealSwitch("S1", "n1", "n2", closed=False),),
            ground_nodes=("gnd",),
        )
    )
    net_switch = switch_capacitive_network(
        net_before,
        switches=(IdealSwitch("S1", "n1", "n2", closed=True),),
    )
    net_summary = summarize_result(net_switch)
    export_html_report(
        net_switch,
        output_dir / "m48_coupled_network_switch.html",
        title="M48 Demo: Coupled Stack Network Switch",
    )

    payload = {
        "capability_family_count": len(caps["families"]),
        "sphere": sphere_summary,
        "planar_quasistatic": planar_summary,
        "network_switch": net_summary,
    }
    (output_dir / "m48_summaries.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M48 LLM golden-path workflow examples.")
    parser.add_argument("--output-dir", type=Path, default=Path("output/m48"))
    args = parser.parse_args(argv)
    payload = run_demo(args.output_dir)
    print(f"Wrote M48 golden-path reports ({payload['capability_family_count']} canonical families) to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
