# LLM Golden-Path Authoring Guide

This compact reference is designed for LLMs and engineers authoring JEE Advanced & Olympiad electrostatics simulations with `conductor_sim`. You can also print it from any shell via `python -m conductor_sim guide` or inspect the machine-readable catalog via `python -m conductor_sim capabilities --json`.

## 1. Golden Rules

1. **Strict SI units everywhere:** `m`, `C`, `V`, `F`, `N`, `J`, `s`, `kg`.
2. **Never superpose separately solved responding conductors.** Put all cavities, charges, shells, plates, or circuit elements into one qualified model.
3. **Prefer the M42a–M50 composable core** over legacy `*Backend` classes (`ConcentricShellBackend`, `ImageChargeShellBackend`, `External*SphereBackend`, etc.), which are kept for backward compatibility.
4. **Always inspect `summarize_result(sol)["invariants"]` and `["limits"]`** before quoting a numerical answer.
5. **Refuse honestly** when a problem falls outside the qualified scope rather than substituting a different physical model.

## 2. Canonical Family Routing Table

| If the problem involves… | Author this model | Primary operations | Unified HTML report |
| --- | --- | --- | --- |
| 1 conducting sphere + 0–N spherical cavities + 3D charges + optional uniform $\mathbf{E}_0$ | `SphericalConductorProblem` | `solve_model` (`solve_spherical_conductor`), `force_energy` | `export_html_report` |
| 1–N concentric spherical shells/spheres + wires + layered dielectrics + switching | `SphericalStackProblem` | `solve_model` (`solve_spherical_stack`), `switch_conductor_stack`, `quasistatic_stack_transition` | `export_html_report` |
| 2–N parallel conducting plates + wires + series dielectric layers + switching | `PlanarStackProblem` | `solve_model` (`solve_planar_stack`), `switch_conductor_stack`, `quasistatic_stack_transition` | `export_html_report` |
| 2–N concentric coaxial cylinders + radial dielectric layers + breakdown + axial line charge + switching | `CylindricalStackProblem` | `solve_model` (`solve_cylindrical_stack`), `max_safe_coaxial_voltage_v`, `switch_conductor_stack`, `quasistatic_stack_transition` | `export_html_report` |
| Capacitor circuits (bridges, cubes, ladders) + floating/grounded batteries + switches + breakdown + coupled stacks | `CapacitiveNetworkProblem` | `solve_model` (`solve_capacitive_network`), `equivalent_capacitance_f`, `max_safe_terminal_voltage_v`, `switch_capacitive_network`, `quasistatic_network_transition` | `export_html_report` |
| 1 grounded infinite plane or 2 facing parallel plates with 3D slab charges | `ElectrostaticProblem` + `ConductingPlane` | `solve_model` (`GroundedPlaneBackend` / `ParallelPlateBackend`), `force_energy` | — |
| Fixed nonresponding charge distributions (point, uniform, sphere, shell, 3D ring, disk-axis, rod) | `PrescribedField` | `.potential_at(r)`, `.electric_field_at(r)` | — |
| Single-particle 1D/2D dynamics & gravity-coupled 1D equilibria | `Motion1DSpec`, `Motion2DSpec`, `TestChargeMotionSpec` | `solve_model`, `find_1d_equilibria(spec)` | — |
| Finite rigid electric dipole in prescribed static fields | `DipoleModel`, `DipoleMotionSpec` | `solve_model` (`observe_dipole` / `integrate_dipole_motion`) | — |
| 1D parameter sweeps, neutral points, bridge balance & extrema | `sweep_parameter(fn, bounds, ...)` | `summarize_result`, `export_html_report` | `export_html_report` |

## 3. Minimal Authoring Patterns

### Uniform Discovery, Solve, Verify, Report
```python
from conductor_sim import (
    CapacitiveNetworkProblem,
    CapacitorBranch,
    VoltageSource,
    find_capabilities,
    solve_model,
    summarize_result,
    export_html_report,
)

matches = find_capabilities("capacitor switch dielectric")
problem = CapacitiveNetworkProblem(
    capacitors=(CapacitorBranch("C1", "in", "gnd", 2e-6, breakdown_voltage_v=100.0),),
    sources=(VoltageSource("V", "in", "gnd", 50.0),),
    ground_nodes=("gnd",),
)
sol = solve_model(problem)
summary = summarize_result(sol)
assert summary["invariants"].get("all_within_breakdown_limits", True)
export_html_report(sol, "output/report.html")  # JS-off HTML+SVG (interactive Canvas/HTML for spherical slices)
```

### Sphere with Off-Center Cavity Charge + Uniform Background Field (M42a/M44)
```python
from conductor_sim import (
    FixedNetCharge, SphericalCavity, SphericalConductorProblem,
    SphericalPointSource, UniformBackgroundField, solve_model, summarize_result,
)

prob = SphericalConductorProblem(
    conductor_id="S",
    outer_radius_m=0.10,
    constraint=FixedNetCharge(2e-9),
    cavities=(SphericalCavity("cav", center_m=(0.02, 0.0, 0.0), radius_m=0.03),),
    sources=(SphericalPointSource("q1", charge_c=1e-9, position_m=(0.03, 0.0, 0.0)),),
    background_field=UniformBackgroundField((0.0, 0.0, 500.0)),
)
summary = summarize_result(solve_model(prob))
```

### Coupled Physical Parallel-Plate Stack Inside a Switched Battery Network (M43/M47)
```python
from conductor_sim import (
    CapacitiveNetworkProblem, CapacitorBranch, ConductorGroup, CoupledStackBlock,
    DielectricLayer, Grounded, IdealSwitch, PlanarStackProblem, VoltageSource,
    solve_model, switch_capacitive_network, summarize_result, export_html_report,
)

stack = PlanarStackProblem(
    ("A", "B"), (0.0, 0.01), 0.05,
    (ConductorGroup(("A",), Grounded()), ConductorGroup(("B",), Grounded())),
    d_left_c_per_m2=0.0, d_right_c_per_m2=0.0,
    gap_layers=((DielectricLayer(0.005, 2.0), DielectricLayer(0.005, 4.0)),),
)
before = solve_model(CapacitiveNetworkProblem(
    capacitors=(CapacitorBranch("C1", "n1", "gnd", 1e-9),),
    blocks=(CoupledStackBlock("P", stack, {"A": "n2", "B": "gnd"}),),
    sources=(VoltageSource("V1", "n1", "gnd", 100.0),),
    switches=(IdealSwitch("S1", "n1", "n2", closed=False),),
    ground_nodes=("gnd",),
))
tr = switch_capacitive_network(before, switches=(IdealSwitch("S1", "n1", "n2", closed=True),))
summary = summarize_result(tr)
export_html_report(tr, "output/switched_stack.html")
```

## 4. Sign & Energy Conventions

- $\mathbf{E} = -\nabla V$; field work on test charge $q$ moving from $A$ to $B$ is $q(V_A - V_B)$.
- Energy ledger: $W_{\text{supply}} + W_{\text{external}} = \Delta U_{\text{field}} + Q_{\text{dissipated}}$.
  - Ideal switching: $W_{\text{external}} = 0$, $Q_{\text{dissipated}} \ge 0$.
  - Reversible quasi-static transition: $Q_{\text{dissipated}}$ is `None`, `energy_residual_j == 0.0`.
- `VoltageSourceResult.charge_delivered_c` is signed conventional charge leaving the `+` terminal.
- `switch_charge_transfers_c[id]` is signed conventional charge from `node_a` to `node_b` (`None` if indeterminate inside a closed-switch/ground loop).

## 5. Explicitly Unsupported (Refuse Honestly)

Do not hack around these regimes—report them as outside qualified scope:
- Finite-resistance RC / RL / RLC continuous time-domain transients
- Two or more non-concentric interacting responding spheres, non-coaxial cylinders, or sphere-plus-plane image series
- Off-axis infinite line charges inside or outside cylindrical conductors
- Parallel side-by-side or partially inserted planar dielectric slabs with edge fringing
- Constrained mechanical linkages (strings/pendulums, springs, pulleys, inclines, movable capacitor plates)
- N-body mutual moving-charge Coulomb dynamics and arbitrary irregular 3D conductor shapes
- Local $V/\mathbf{E}$ inside a concentric spherical annulus containing an off-center point charge
