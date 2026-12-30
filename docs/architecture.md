# Architecture: qualified physical reuse, not a universal solver

See the [current capability map](current_capabilities.md) and [LLM golden-path authoring guide](llm_authoring_guide.md) for the exact canonical entry points and validation boundaries. This document describes the current **M42a–M50 composable architecture** alongside the retained compatibility layers.

## Four deliberately different physical contracts

1. **Responding conductors (`SphericalConductorProblem`, `SphericalStackProblem`, `PlanarStackProblem`, `CylindricalStackProblem`, `ElectrostaticProblem`).**
   Immutable typed models declare conductor geometry, electrical constraints (`Grounded`, `FixedPotential`, `FixedNetCharge`, `Floating`, `ConductorGroup`), optional layered dielectrics (`DielectricLayer`), optional uniform background fields (`UniformBackgroundField`), coaxial inner-wall dielectric strength ratings, and SI permittivity. Solvers validate the whole geometry and boundary conditions and use exact rational (`Fraction`, with 42-digit `Decimal` logarithmic ratios for coaxial shells) or certified analytical Kelvin/image kernels. Two individually solved conductors cannot generally be combined by adding their separately solved response fields because the shared boundary-value problem changes.
2. **Exact lumped & stack-coupled capacitive networks (`CapacitiveNetworkProblem`).**
   Exact rational Modified Nodal Analysis (MNA) solves arbitrary lumped capacitor graphs, floating and grounded ideal batteries, ideal switches, dielectric breakdown limits, multi-stage switching heat dissipation, and reversible quasi-static transitions. Physical source-free `PlanarStackProblem`, `SphericalStackProblem`, and `CylindricalStackProblem` blocks couple bidirectionally via `CoupledStackBlock` through their exact rational Maxwell capacitance matrices (`_Coupling`), preserving lossless self-transitions and exact energy ledgers.
3. **Prescribed nonresponding sources, dynamics & 1D parameter sweeps (`PrescribedField`, `Motion1DSpec`, `Motion2DSpec`, `TestChargeMotionSpec`, `DipoleMotionSpec`, `sweep_parameter`).**
   `PrescribedField` superposes nonresponding source providers over their common valid domain while preserving source geometry, guards, and axis/plane restrictions. Native 1D/2D particle dynamics and `find_1d_equilibria` reuse both prescribed fields and qualified responding-conductor symmetry axes/planes, keeping electric and gravitational energy conventions explicit and separate. `sweep_parameter` performs guard-preserving 1D root/threshold and extremum refinement over any composable scalar observable.
4. **Topology-only & specialized multicavity observations (`GaussCavityAssembly`, `SphericalSigmaModel`).**
   Whole-face Gauss totals (`GaussCavityAssembly`) prove exact face charge ledgers from declared sealed-cavity membership without claiming local $V/\mathbf{E}/\sigma$. Local spherical multicavity density (`SphericalSigmaModel`) intentionally refuses general $V/\mathbf{E}$, forces, and dynamics.

## Flow of responsibilities

```text
LLM / human discovery (`facade.describe_capabilities`, `python -m conductor_sim guide`)
  -> typed authored physical model (strict SI, frozen dataclasses)
  -> whole-model geometry / boundary / topology qualification
  -> exact rational or certified analytical solver (`solve_model` / `solve_*`)
  -> uniform structured summary & invariant checks (`summarize_result`)
  -> offline HTML presentation of actual solved data (`export_html_report`)
```

`facade.py` is strictly a **thin discovery, exact-type dispatch, summary, and reporting facade**—it performs no silent coercion, adds no hidden approximations, and delegates directly to the qualified solvers and offline viewers.

## Reuse that is justified

- An unfamiliar arrangement inside an existing regime should require a new authored model, not a new force law or hardcoded textbook formula.
- Do not force all backends into a generic graph compiler, callback registry, or universal geometry object. Extract a shared internal layer only when multiple concrete consumers share the same exact semantic contract (as `_Coupling` does across M42b/M43 planar stacks, spherical stacks, and M47 `CoupledStackBlock`).
- Legacy single-purpose backends (`ConcentricShellBackend`, `ImageChargeShellBackend`, `MultiImageShellBackend`, `NestedShellBackend`, `External*SphereBackend`, `ConnectedShellBackend`, `MixedRadialBackend`) remain exported for backward compatibility and frozen historical checks; new authoring should use the M42a–M48 composable core.

## Numerical, backend, and trust boundaries

- **Exactness and binary64 guards:** Core stack and network linear systems solve in exact `Fraction` arithmetic and convert outputs through `_representable`, refusing overflow or silent nonzero underflow explicitly rather than returning corrupted floats.
- **FEMM 5:** Remains optional and axisymmetric in its adapter. Global symmetry and mesh rules belong to that backend, never silently substituting for analytical 3D claims.
- **Guards and termination:** A guard-truncated trajectory (`termination != "duration"`) is not a completed requested motion. Point samples are not cell averages; static switching endpoints are not finite-resistance RC transients.
- **Presentation trust:** Offline HTML+SVG viewers display already-computed observables and never hide solver logic in browser JavaScript. Embedded JSON consistency checks verify structure and escaping, not cryptographic authentication of independently edited files.
