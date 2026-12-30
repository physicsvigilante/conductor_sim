"""Generate an offline M47 capacitive-network switching & coupled-dielectric HTML report."""
from __future__ import annotations

import argparse
from pathlib import Path

from conductor_sim import (
    CapacitiveNetworkProblem,
    CapacitorBranch,
    ConductorGroup,
    CoupledStackBlock,
    DielectricLayer,
    FixedPotential,
    Grounded,
    IdealSwitch,
    PlanarStackProblem,
    VoltageSource,
    equivalent_capacitance_f,
    quasistatic_network_transition,
    sample_capacitive_network_view,
    solve_capacitive_network,
    switch_capacitive_network,
    write_capacitive_network_html,
)


def generate_demos(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. Multi-stage battery charging -> floating charge sharing -> reversed battery switch
    p0 = CapacitiveNetworkProblem(
        capacitors=(
            CapacitorBranch("C1", "a", "b", 4e-6, breakdown_voltage_v=20.0),
            CapacitorBranch("C2", "c", "d", 6e-6, breakdown_voltage_v=20.0),
        ),
        sources=(VoltageSource("B1", "a", "b", 12.0),),
        switches=(IdealSwitch("S1", "a", "c", closed=False), IdealSwitch("S2", "b", "d", closed=False)),
        ground_nodes=("b", "d"),
    )
    s0 = solve_capacitive_network(p0)
    sw1 = switch_capacitive_network(
        s0,
        sources=(),
        switches=(IdealSwitch("S1", "a", "c", closed=True), IdealSwitch("S2", "b", "d", closed=True)),
        ground_nodes=(),
        voltage_reference_node="b",
    )
    written.append(
        write_capacitive_network_html(
            sample_capacitive_network_view(sw1),
            output_dir / "m47_charge_sharing.html",
            title="M47 Floating Charge Sharing & Heat Dissipation",
        )
    )

    # 2. Coupled layered-dielectric PlanarStackProblem in series with a fixed capacitor under 100 V
    def make_slab_net(kappa: float):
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
            capacitors=(CapacitorBranch("C_series", "vcc", "mid", 50e-12),),
            blocks=(CoupledStackBlock("dielectric_cell", stack, {"A": "mid", "B": "gnd"}),),
            sources=(VoltageSource("V_supply", "vcc", "gnd", 100.0),),
            ground_nodes=("gnd",),
        )

    before = solve_capacitive_network(make_slab_net(1.0))
    qs = quasistatic_network_transition(before, make_slab_net(4.0))
    c_eq = equivalent_capacitance_f(
        CapacitiveNetworkProblem(capacitors=qs.after.problem.capacitors, blocks=qs.after.problem.blocks),
        "vcc", "gnd",
    )
    print(f"Final coupled C_eq = {c_eq * 1e12:.3f} pF, W_external = {qs.external_work_j:.6g} J")
    written.append(
        write_capacitive_network_html(
            sample_capacitive_network_view(qs),
            output_dir / "m47_coupled_dielectric_insertion.html",
            title="M47 Coupled Dielectric Slab Insertion in Series Network",
        )
    )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate M47 capacitive network HTML reports.")
    parser.add_argument("--out", type=Path, default=Path("build/m47_demos"), help="Output directory")
    args = parser.parse_args()
    for path in generate_demos(args.out):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
