# M46: Composable Observables and Offline Visualization Bridge

M46 bridges the composable M42a–M44 electrostatic core (`SphericalConductorSolution`, `SphericalStackSolution`, `PlanarStackSolution`, `StackSwitchResult`, and `QuasistaticTransitionResult`) into `force_energy` and self-contained offline HTML/SVG visualization without duplicating solver physics or altering legacy `visualization.v1` outputs.

## 1. Point-charge forces and interaction energy for M42a (`force_energy`)

`force_energy(solution)` in [`src/conductor_sim/observables.py`](../src/conductor_sim/observables.py) now accepts `SphericalConductorSolution` (with `background_field is None`):

- Computes exact self-field-free per-charge forces (`direct_force_n`, `induced_force_n`, `background_force_n`, `conductor_force_n`, `total_force_n`) and configuration interaction energies (`direct_j`, `induced_j`, `background_j`, `total_j`) across any number of disjoint sealed spherical cavities plus exterior point charges, using exact rational + `_RootSum` arithmetic.
- Preserves Faraday shielding between sealed cavities and the exterior: moving an interior charge changes only its own cavity's induced force/energy while leaving other cavities and exterior charges unchanged.
- Includes the exact `FixedNetCharge(Q)` outer-surface cross-coupling:
  $$U_{\text{ind,outer}} = \frac{(Q_{\text{cav}} + S_{\text{ext}})^2}{2 C_0}, \qquad U_{\text{bg,outer}} = \frac{Q (Q_{\text{cav}} + S_{\text{ext}})}{C_0}, \qquad C_0 = 4\pi\varepsilon R,$$
  where $Q_{\text{cav}}$ is the sum of all interior cavity charges and $S_{\text{ext}} = \sum_{j\in\text{ext}} q_j R/d_j$ is the uniform compensating charge on the outer surface (equal to minus the sum of the exterior Kelvin image charges).
- Explicitly refuses M44 (`background_field is not None`) with `UnsupportedProblem`, because point-charge interaction energy in an unbounded affine background field is not a zero-at-infinity configuration energy.

## 2. Offline 2D spherical visualization (`conductor_sim.visualization.v1`)

[`src/conductor_sim/composable_visuals.py`](../src/conductor_sim/composable_visuals.py) adds two public sweep builders emitting standard `conductor_sim.visualization.v1` bundles rendered directly by `render_html` / `write_visualization`:

- `sample_spherical_conductor_sweep(cases, *, plane=None, resolution=41, line_steps=400, seeds=None, profile_samples=91)`:
  - Visualizes 1–24 M42a multicavity or M44 uniform-field `SphericalConductorProblem` / `SphericalConductorSolution` states.
  - Emits `multicavity_sphere` geometry for cavity-bearing conductors (conservatively masked in `potential_display.py` and rendered with even-odd fills in `viewer.py`) and great-circle surface charge density profiles for the outer wall and each in-plane cavity wall.
  - Seeds upstream inflow field lines automatically when `UniformBackgroundField` is active.
- `sample_spherical_stack_sweep(cases_or_transition, *, plane=None, resolution=41, line_steps=400, seeds=None, profile_samples=91)`:
  - Visualizes 1–24 M42b/M43 `SphericalStackProblem` / `SphericalStackSolution` states, or directly accepts a spherical `StackSwitchResult` / `QuasistaticTransitionResult` as a 2-frame `"Before"` / `"After"` sweep with charge-transfer and energy-ledger notes.
  - Renders thick/solid shells (`sphere`), zero-thickness conducting shells (`thin_sphere`), and permittivity-jump boundaries (`dielectric_interface` dashed teal circles) while reporting exact free surface densities and bound interface charges.
  - Explicitly refuses any state with active point charges inside a concentric annulus (`UnsupportedProblem`), matching the solver's local-field boundary.

## 3. Honest 1D planar stack visualization (`conductor_sim.planar_stack_view.v1`)

Because `PlanarStackSolution` is a fringe-free 1D electrostatic model normal to $+x$ with zero exterior displacement, M46 provides a dedicated 1D viewer instead of fabricating a 2D fringing map:

- `sample_planar_stack_view(item, *, samples_per_layer=21)` accepts a `PlanarStackProblem`, `PlanarStackSolution`, 1–24 `(label, problem_or_solution)` pairs, or a planar `StackSwitchResult` / `QuasistaticTransitionResult`.
- Emits continuous $V(x)$ and piecewise-constant $E_x(x)$ with explicit `null` discontinuity breaks at every conducting plate and every permittivity jump ($\kappa_L \neq \kappa_R$).
- `render_planar_stack_html(record, *, title=...)` and `write_planar_stack_html(record, path, *, title=...)` produce a self-contained, JS-off-complete HTML5 + inline SVG report with schematic, $V(x)$ and $E_x(x)$ plots, free and bound charge tables, transition ledgers, and escaped embedded JSON.
