# M47: Composable Capacitive Networks with Floating Batteries, Switches, and Stack Coupling

M47 adds an exact rational (`Fraction`) Modified Nodal Analysis (MNA) capacitive network engine in [`src/conductor_sim/capacitive_network.py`](../src/conductor_sim/capacitive_network.py) and a JS-off-complete offline HTML+SVG report renderer in [`src/conductor_sim/capacitive_network_viewer.py`](../src/conductor_sim/capacitive_network_viewer.py).

## Capabilities

1. **Exact Multi-Node Capacitive Equilibria (`solve_capacitive_network`)**
   - Combines two-terminal `CapacitorBranch` elements (with optional `initial_charge_c` and `breakdown_voltage_v`), floating or grounded ideal `VoltageSource` batteries between any two nodes, `IdealSwitch` elements, `ground_nodes`, and pure gauge `voltage_reference_node`.
   - Embeds source-free physical `PlanarStackProblem` and `SphericalStackProblem` instances directly via `CoupledStackBlock` using their exact rational Maxwell capacitance matrices (`_Coupling`), reconstructing exact `PlanarStackSolution` / `SphericalStackSolution` objects at the solved network potentials.
   - Tracks exact node potentials, node net charges, per-capacitor voltage/charge/energy/breakdown margin, per-battery charge flow & work $W_b = V_b \Delta q_b$, per-switch charge transfers (`switch_charge_transfers_c`, `None` when on a closed-switch/ground loop), per-ground-pin transfers (`ground_pin_transfers_c`), net charge delivered to ground, field energy, and heat dissipated $\Delta H = \sum W_b - \Delta U \ge 0$.

2. **Passive Terminal Characterization (`equivalent_capacitance_f`, `max_safe_terminal_voltage_v`)**
   - Computes exact equivalent capacitance between any two nodes (arbitrary bridges, symmetric cubes, ladders, and embedded physical stacks) via exact rational unit-voltage MNA.
   - Computes exact maximum safe DC terminal voltage respecting every branch's `breakdown_voltage_v`.

3. **Multi-Stage Ideal Switching & Reversible Quasi-Static Work (`switch_capacitive_network`, `quasistatic_network_transition`)**
   - `switch_capacitive_network` carries exact rational capacitor and coupled-stack charges across arbitrary sequential switching stages ($S_1 \to S_2 \to \dots$), enforcing exact floating-island charge conservation and reporting exact heat dissipated ($\ge 0$).
   - `quasistatic_network_transition` computes reversible endpoint work ($W_{\text{supply}} + W_{\text{external}} = \Delta U$, `energy_residual_j == 0.0`) when branch capacitances or embedded stack dielectric layers change under unchanged network topology and constant batteries.

4. **Explicit Refusals**
   - Refuses contradictory voltage-source/switch loops, redundant zero-resistance battery loops (indeterminate current split), floating unreferenced subnetworks, nonzero net charge on ungrounded floating lumped subnetworks, active point charges inside `CoupledStackBlock`, and active sources inside `equivalent_capacitance_f`.

5. **Offline HTML+SVG Report (`sample_capacitive_network_view`, `render_capacitive_network_html`, `write_capacitive_network_html`)**
   - Emits `conductor_sim.capacitive_network_view.v1` and renders a self-contained, JS-off-complete HTML5 + inline SVG report with energy bars, node/capacitor/block/source tables, breakdown alerts, transition ledgers, and escaped embedded JSON.
