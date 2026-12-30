# conductor_sim

Scientifically qualified, zero-dependency, LLM-authorable **composable simulations for JEE Advanced & Olympiad electrostatics**. Every solver operates in strict SI units, uses exact rational (`fractions.Fraction`) or certified analytical numerics, and explicitly refuses unsupported regimes rather than silently approximating.

## Quick start (LLM & human golden path)

Install in an isolated Python 3.10+ environment:

```sh
python -m pip install -e ".[test]"
```

Inspect supported composable families, limits, and authoring rules in one command:

```sh
python -m conductor_sim guide
python -m conductor_sim capabilities --json
python -m conductor_sim capabilities --query "dielectric switch"
```

Run any canonical composable model with the same 3-step workflow:

```python
from conductor_sim import (
    CapacitiveNetworkProblem, CapacitorBranch, VoltageSource,
    solve_model, summarize_result, export_html_report,
)

problem = CapacitiveNetworkProblem(
    capacitors=(
        CapacitorBranch("C1", "in", "mid", 2e-6, breakdown_voltage_v=100.0),
        CapacitorBranch("C2", "mid", "gnd", 6e-6, breakdown_voltage_v=100.0),
    ),
    sources=(VoltageSource("V", "in", "gnd", 80.0),),
    ground_nodes=("gnd",),
)
sol = solve_model(problem)
summary = summarize_result(sol)              # JSON-safe observables + conservation/breakdown invariants
export_html_report(sol, "output/report.html") # offline standalone HTML+SVG report
```

See the [LLM golden-path authoring guide](docs/llm_authoring_guide.md), the full [capability map](docs/current_capabilities.md), and the runnable [golden-path example](examples/llm_golden_path_workflow.py).

## Canonical composable families (M42a–M50)

| Physical system | Canonical entry points | Key observables & reports |
| --- | --- | --- |
| **Single connected sphere** + 0–N spherical cavities + 3D interior/exterior charges + optional uniform $\mathbf{E}_0$ ([M44](docs/m44_uniform_field_sphere.md), [M46](docs/m46_composable_observables_and_visuals.md)) | `SphericalConductorProblem`, `SphericalCavity`, `SphericalPointSource`, `UniformBackgroundField`, `solve_spherical_conductor` / `solve_model` | Exact $V$, $Q$, face charges, local $V/\mathbf{E}/\sigma$, Maxwell pressure, induced dipole, `force_energy`, interactive offline Canvas/HTML slice viewer |
| **Concentric spherical stack** (1–N solid/thick/thin shells) + wires + layered dielectrics + switching (M42b/M43/[M46](docs/m46_composable_observables_and_visuals.md)) | `SphericalStackProblem`, `ConcentricConductor`, `ConductorGroup`, `DielectricLayer`, `solve_spherical_stack`, `switch_conductor_stack`, `quasistatic_stack_transition` | Exact $V$, $Q$, bound charges $\sigma_b$, $C$-matrix, switch Thomson heat, reversible endpoint work, interactive offline Canvas/HTML slice viewer |
| **Planar parallel-plate stack** (2–N plates) + wires + series dielectrics + switching (M42b/M43/[M46](docs/m46_composable_observables_and_visuals.md)) | `PlanarStackProblem`, `PlanarVoltageReference`, `ConductorGroup`, `DielectricLayer`, `solve_planar_stack`, `switch_conductor_stack`, `quasistatic_stack_transition` | Exact per-plate $V/Q/\sigma$, per-layer $D/E/P$, $\sigma_b$, $C$-matrix, switch heat & reversible work, JS-off 1D HTML+SVG report |
| **Coaxial cylindrical stack** (2–N concentric cylinders) + radial dielectrics + breakdown + axial line charge + switching (M50) | `CylindricalStackProblem`, `CylindricalVoltageReference`, `ConcentricConductor`, `ConductorGroup`, `DielectricLayer`, `solve_cylindrical_stack`, `max_safe_coaxial_voltage_v`, `switch_conductor_stack`, `quasistatic_stack_transition` | Exact $V/Q/\lambda/\sigma$, radial $V(r)/E_r(r)/D_r(r)$, inner-wall peak $|E_{\max}|$ & breakdown margin, $\sigma_b$, $C$ & $C/L$ matrices, switch heat & reversible work, JS-off HTML+SVG cross-section + radial report |
| **Composable capacitive networks** + floating/grounded batteries + switches + breakdown + coupled stacks ([M47](docs/m47_capacitive_networks.md)) | `CapacitiveNetworkProblem`, `CapacitorBranch`, `CoupledStackBlock`, `VoltageSource`, `IdealSwitch`, `solve_capacitive_network`, `equivalent_capacitance_f`, `max_safe_terminal_voltage_v`, `switch_capacitive_network`, `quasistatic_network_transition` | Exact rational MNA $V/Q/U$, bridges/cubes $C_{\text{eq}}$, safe voltage limits (branches + coaxial layers), per-switch & ground-pin charge ledgers, battery work & Thomson heat, live `PlanarStack`/`SphericalStack`/`CylindricalStack` coupling, JS-off HTML+SVG report |
| **Grounded plane & parallel plates** with 3D point charges | `ElectrostaticProblem`, `ConductingPlane`, `GroundedPlaneBackend`, `ParallelPlateBackend`, `solve_model` | Certified local $V/\mathbf{E}/\sigma$, `force_energy` |
| **Prescribed nonresponding sources** | `PrescribedField` + point, uniform, sphere, shell, 3D ring, disk-axis, rod providers | Superposed $V/\mathbf{E}$ over shared valid domains |
| **1D/2D particle dynamics, gravity & equilibria** ([M45](docs/m45_gravity_responding_conductors.md)) | `Motion1DSpec`, `Motion2DSpec`, `TestChargeMotionSpec`, `UniformGravity`, `find_1d_equilibria`, `solve_model` | Guarded real-time trajectories, separated electric/gravity ledgers, 1D equilibrium stability & small-oscillation $\omega$ |
| **Rigid electric dipole** | `RigidDipole`, `DipoleModel`, `DipoleMotionSpec`, `observe_dipole`, `integrate_dipole_motion`, `solve_model` | Exact finite-pair $U/\mathbf{F}/\boldsymbol{\tau}$ and fixed-axis angular dynamics in prescribed static fields |
| **1D parameter sweeps, roots & extrema** | `sweep_parameter`, `ParameterSweepResult`, `summarize_result`, `export_html_report` | Guard-preserving threshold/root refinement (rejecting poles & jump discontinuities), interior extrema, JS-off HTML+SVG curve report |

## Run example reports

```sh
python examples/llm_golden_path_workflow.py --output-dir output/m48
python examples/capacitive_network_switching.py --out output/m47
```

Legacy source-backed workbook walkthroughs (M36–M41a) remain available; see [M41a source trial](docs/m41a.md) and [M40b spherical atlas](docs/m40b.md).

## Validation and authoring boundaries

```sh
python -m pytest -m "not femm5" -q
```

This runs the native Python suite without optional local FEMM 5 tests (never report it as FEMM numerical validation). Hosted CI additionally validates Python 3.10 & 3.12, real FEMM 5, independent scientific references, and real headless Chromium rendering.

Models are reusable **within their declared physical and numerical regimes**. Every revision is requalified; never superpose separately solved responding conductors, and never conflate static equilibrium pairs with physical time transients. Explicitly unsupported regimes—including finite-resistance RC/RLC transients, 2+ non-concentric interacting responding spheres, non-coaxial cylinders, off-axis infinite line charges, parallel/partial planar dielectric slabs with edge fringing, constrained mechanical linkages, N-body moving-charge dynamics, and irregular 3D conductors—are refused honestly. See [architecture](docs/architecture.md), [composability contract](docs/composability_contract.md), and [evaluation contract](docs/evaluation_contract.md).

## Historical milestone reference

The earlier long README is preserved byte-for-byte in [README-MILESTONE-HISTORY.md](README-MILESTONE-HISTORY.md). Use [docs/current_capabilities.md](docs/current_capabilities.md) and `describe_capabilities()` for the current released scope.
