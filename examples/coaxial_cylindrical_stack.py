"""Runnable M50 example: two-layer coaxial cable breakdown & optimal inner radius (b/a = e).

Demonstrates:
1. Solving a two-layer radial dielectric coaxial cable with inner-wall breakdown checks.
2. Computing exact maximum safe DC voltage across the coaxial conductors.
3. Sweeping inner radius ``a`` at fixed outer radius ``b`` with ``sweep_parameter`` to verify
   the classic Olympiad/JEE Advanced optimum ``a* = b / e``.
4. Exporting standalone JS-off HTML+SVG reports for both the coaxial stack and the sweep.
"""
from __future__ import annotations

import argparse
from math import e
from pathlib import Path

from conductor_sim import (
    ConcentricConductor,
    ConductorGroup,
    CylindricalStackProblem,
    DielectricLayer,
    FixedPotential,
    Grounded,
    export_html_report,
    max_safe_coaxial_voltage_v,
    solve_model,
    summarize_result,
    sweep_parameter,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M50 coaxial cylindrical stack demo.")
    parser.add_argument("--out", type=Path, default=Path("output/m50"), help="Output directory")
    args = parser.parse_args()

    # 1. Two-layer coaxial cable: inner solid core a=1 cm, dielectric 1 (k=4, E_bd=15 MV/m) to r=2 cm,
    #    dielectric 2 (k=2, E_bd=10 MV/m) to outer shell b=4 cm, length L=1 m.
    cable = CylindricalStackProblem(
        conductors=(
            ConcentricConductor("core", 0.0, 0.01),
            ConcentricConductor("shield", 0.04, 0.045),
        ),
        length_m=1.0,
        groups=(
            ConductorGroup(("core",), FixedPotential(1.0e5)),
            ConductorGroup(("shield",), Grounded()),
        ),
        gap_layers=((DielectricLayer(0.01, 4.0), DielectricLayer(0.02, 2.0)),),
        layer_breakdown_fields_v_per_m=((15.0e6, 10.0e6),),
    )
    sol = solve_model(cable)
    v_safe = max_safe_coaxial_voltage_v(cable, "core", "shield")
    summary = summarize_result(sol)

    # 2. Classic Olympiad optimization: maximize V_bd(a) = E_bd * a * ln(b / a) over a in [0.005, 0.095] m
    b_outer = 0.10
    e_bd = 3.0e6

    def safe_voltage_for_inner_radius(a_m: float) -> float:
        prob = CylindricalStackProblem(
            conductors=(
                ConcentricConductor("inner", 0.0, a_m),
                ConcentricConductor("outer", b_outer, b_outer + 0.005),
            ),
            length_m=1.0,
            groups=(
                ConductorGroup(("inner",), FixedPotential(1.0)),
                ConductorGroup(("outer",), Grounded()),
            ),
            breakdown_field_v_per_m=e_bd,
        )
        return max_safe_coaxial_voltage_v(prob, "inner", "outer")

    sweep = sweep_parameter(
        safe_voltage_for_inner_radius,
        (0.005, 0.095),
        num_samples=37,
        parameter_name="inner radius a",
        parameter_unit="m",
        observable_name="max safe voltage V_bd",
        observable_unit="V",
    )

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    export_html_report(sol, out_dir / "coaxial_cable_report.html")
    export_html_report(sweep, out_dir / "coaxial_optimal_radius_sweep.html")

    print(f"Two-layer coaxial cable max safe voltage: {v_safe:.2f} V")
    print(f"At 100 kV: breakdown_violations={summary['invariants']['breakdown_violations']}")
    assert sweep.maximum is not None
    print(
        f"Optimal inner radius a* = {sweep.maximum.parameter:.6f} m "
        f"(analytical b/e = {b_outer / e:.6f} m), V_max = {sweep.maximum.value:.2f} V"
    )


if __name__ == "__main__":
    main()
