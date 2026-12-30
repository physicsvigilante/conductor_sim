"""LLM-first golden-path discovery, strict solve dispatch, summary, and unified reporting facade.

Provides a thin, zero-magic entry layer over conductor_sim's canonical composable families:
- ``describe_capabilities()`` / ``find_capabilities(query)``: machine-readable catalog of
  supported physical families, observables, explicit refusal boundaries, and superseded legacy
  backends.
- ``llm_authoring_guide()``: compact in-package quick-start guide for LLM and human authors.
- ``solve_model(problem)``: strict exact-type dispatch to the qualified solver without silent
  coercion or hidden approximations.
- ``summarize_result(result)``: uniform JSON-serializable SI summary with automated physical
  invariants and explicit limits.
- ``render_html_report(result, ...)`` / ``export_html_report(result, path, ...)``: unified
  offline HTML report generation (interactive Canvas/HTML for spherical slices; JS-off
  HTML+SVG for planar stacks and capacitive networks).
"""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from math import isfinite
from pathlib import Path
import re
from typing import Any

from ._spherical_precision import _RootSum
from .analytical import ConcentricShellBackend, ConcentricShellSolution
from .capacitive_network import (
    CapacitiveNetworkProblem,
    CapacitiveNetworkSolution,
    NetworkQuasistaticResult,
    NetworkSwitchResult,
    solve_capacitive_network,
)
from .capacitive_network_viewer import (
    render_capacitive_network_html,
    sample_capacitive_network_view,
)
from .composable_visuals import (
    render_cylindrical_stack_html,
    render_planar_stack_html,
    sample_cylindrical_stack_view,
    sample_planar_stack_view,
    sample_spherical_conductor_sweep,
    sample_spherical_stack_sweep,
)
from .conductor_gravity import ConductingGravityEquilibrium
from .cylindrical_stack import (
    CylindricalStackProblem,
    CylindricalStackSolution,
    solve_cylindrical_stack,
)
from .dipole_motion import DipoleMotionResult, DipoleMotionSpec, integrate_dipole_motion
from .dipoles import DipoleModel, observe_dipole
from .external_isolated import ExternalIsolatedSphereBackend, ExternalIsolatedSphereSolution
from .external_multi import ExternalMultiSphereBackend, ExternalMultiSphereSolution
from .external_sphere import ExternalGroundedSphereBackend, ExternalGroundedSphereSolution
from .grounded_plane import GroundedPlaneBackend, GroundedPlaneSolution
from .image_charge import ImageChargeShellBackend, ImageChargeShellSolution
from .model import ElectrostaticProblem
from .motion_1d import Motion1DResult, Motion1DSpec, integrate_motion_1d
from .motion_2d import Motion2DResult, Motion2DSpec, integrate_motion_2d
from .multi_image import MultiImageShellBackend, MultiImageShellSolution
from .nested_shells import NestedShellBackend, NestedShellSolution
from .observables import ForceEnergyResult
from .parallel_plates import ParallelPlateBackend, ParallelPlateSolution
from .parameter_sweep import ParameterSweepResult, render_parameter_sweep_html
from .planar_stack import PlanarStackProblem, PlanarStackSolution, solve_planar_stack
from .prescribed_motion import (
    TestChargeMotionResult,
    TestChargeMotionSpec,
    integrate_test_charge,
)
from .solver import UnsupportedProblem
from .spherical_conductor import (
    SphericalConductorProblem,
    SphericalConductorSolution,
    solve_spherical_conductor,
)
from .spherical_stack import (
    SphericalStackProblem,
    SphericalStackSolution,
    solve_spherical_stack,
)
from .stack_switching import QuasistaticTransitionResult, StackSwitchResult
from .viewer import render_html
from .visualization import SliceSpec

__all__ = [
    "describe_capabilities",
    "find_capabilities",
    "llm_authoring_guide",
    "solve_model",
    "summarize_result",
    "render_html_report",
    "export_html_report",
]

_CAPABILITY_FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "family_id": "spherical_conductor",
        "title": "Single connected spherical conductor with cavities, 3D charges, and optional uniform field",
        "when_to_use": (
            "One connected conducting sphere with 0-N disjoint sealed spherical cavities, arbitrary 3D "
            "interior/exterior point charges, and optional UniformBackgroundField (M42a/M44/M46)."
        ),
        "keywords": [
            "sphere", "conductor", "cavity", "multicavity", "kelvin", "image", "uniform field",
            "induced dipole", "surface charge", "sigma", "maxwell pressure", "shielding",
        ],
        "problem_types": ["SphericalConductorProblem"],
        "solve_entrypoints": ["solve_spherical_conductor", "solve_model"],
        "transition_entrypoints": [],
        "supported_observables": [
            "potential_v", "net_charge_c", "outer_surface_charge_c", "inner_surface_charge_c",
            "region_at", "potential_at", "electric_field_at", "outer_surface_charge_density_at",
            "outer_wall_electric_field_at", "outer_wall_pressure_at",
            "background_induced_dipole_c_m", "outer_wall_force_n", "force_energy",
        ],
        "report_supported": True,
        "hard_limits": [
            "Single connected spherical conductor only (refuses two or more non-concentric responding spheres).",
            "Without background_field: Grounded, FixedNetCharge, or FixedPotential(0) only; nonzero FixedPotential refused.",
            "With background_field: outer_wall_force_n and generic force_energy refuse active exterior point charges.",
            "Touching/overlapping cavities and point sources on metal or walls are refused.",
        ],
        "supersedes_legacy": [
            "ConcentricShellBackend", "ImageChargeShellBackend", "MultiImageShellBackend",
            "ExternalGroundedSphereBackend", "ExternalIsolatedSphereBackend", "ExternalMultiSphereBackend",
            "conductor_sim.spherical_multicavity.SphericalSigmaModel",
            "conductor_sim.spherical_exterior.SphericalCavityExterior",
        ],
    },
    {
        "family_id": "spherical_stack",
        "title": "Concentric spherical multi-conductor stack with layered dielectrics and switching",
        "when_to_use": (
            "1-N concentric solid/thick/thin conducting spheres/shells with arbitrary wiring groups, "
            "fixed potentials/charges, concentric layered dielectrics, switching heat, and reversible work (M42b/M43/M46)."
        ),
        "keywords": [
            "concentric", "shells", "spherical capacitor", "dielectric", "bound charge", "wiring",
            "earthing", "grounding", "switch", "quasistatic", "capacitance matrix", "stack",
        ],
        "problem_types": ["SphericalStackProblem"],
        "solve_entrypoints": ["solve_spherical_stack", "solve_model"],
        "transition_entrypoints": ["switch_conductor_stack", "quasistatic_stack_transition"],
        "supported_observables": [
            "conductor_results", "capacitance_matrix_f", "dielectric_interfaces", "field_energy_j",
            "region_at", "potential_at", "electric_field_at",
            "switch_conductor_stack", "quasistatic_stack_transition",
        ],
        "report_supported": True,
        "hard_limits": [
            "Active point charges in vacuum/uniform annuli yield exact conductor/face charges via reciprocity, "
            "but refuse local annulus V/E and visual sampling.",
            "Refuses active point charges inside multi-kappa dielectric gaps or dielectric-coated exteriors.",
            "field_energy_j is None whenever active point charges are present.",
        ],
        "supersedes_legacy": [
            "NestedShellBackend", "ConnectedShellBackend", "MixedRadialBackend",
            "conductor_sim.thin_shells.ConcentricThinShell", "prepare_radial_voltages",
        ],
    },
    {
        "family_id": "planar_stack",
        "title": "Planar parallel-plate multi-conductor stack with series dielectrics and switching",
        "when_to_use": (
            "2-N infinite parallel conducting plates with arbitrary wiring, fixed potentials/charges, "
            "piecewise-homogeneous series dielectric layers, switching heat, and reversible slab/spacing work (M42b/M43/M46)."
        ),
        "keywords": [
            "parallel plate", "plates", "planar", "slab", "dielectric", "bound charge",
            "parallel plate capacitor", "switch", "quasistatic", "capacitance matrix",
            "surface density", "1d",
        ],
        "problem_types": ["PlanarStackProblem"],
        "solve_entrypoints": ["solve_planar_stack", "solve_model"],
        "transition_entrypoints": ["switch_conductor_stack", "quasistatic_stack_transition"],
        "supported_observables": [
            "plate_results", "gap_displacements_c_per_m2", "gap_fields_v_per_m", "gap_layer_fields",
            "dielectric_interfaces", "capacitance_matrix_f", "field_energy_j",
            "potential_at", "electric_field_at",
            "switch_conductor_stack", "quasistatic_stack_transition",
        ],
        "report_supported": True,
        "hard_limits": [
            "Fringe-free 1D idealization; requires d_left_c_per_m2 == 0 and d_right_c_per_m2 == 0.",
            "Series dielectric layers along x only (no parallel side-by-side strips or partial lateral slab fringing).",
            "Charge-only stacks require neutral total charge and an explicit PlanarVoltageReference.",
        ],
        "supersedes_legacy": [],
    },
    {
        "family_id": "capacitive_network",
        "title": "Exact rational capacitive networks with floating batteries, switches, breakdown, and coupled stacks",
        "when_to_use": (
            "Arbitrary lumped capacitor circuits (bridges, cubes, ladders), floating or grounded ideal batteries, "
            "ideal switches, dielectric breakdown limits, multi-stage switching heat, reversible transitions, and "
            "live coupling to physical PlanarStackProblem / SphericalStackProblem / CylindricalStackProblem blocks (M47/M50)."
        ),
        "keywords": [
            "capacitor", "circuit", "network", "battery", "floating battery", "switch", "wheatstone",
            "bridge", "cube", "ladder", "equivalent capacitance", "breakdown", "charge sharing",
            "redistribution", "heat", "thomson", "mna", "coupled stack",
        ],
        "problem_types": ["CapacitiveNetworkProblem"],
        "solve_entrypoints": [
            "solve_capacitive_network", "equivalent_capacitance_f", "max_safe_terminal_voltage_v", "solve_model",
        ],
        "transition_entrypoints": ["switch_capacitive_network", "quasistatic_network_transition"],
        "supported_observables": [
            "node_potentials_v", "node_net_charges_c", "capacitor_results", "stack_results",
            "source_results", "switch_charge_transfers_c", "ground_pin_transfers_c",
            "charge_delivered_to_ground_c", "initial_field_energy_j", "final_field_energy_j",
            "total_supply_work_j", "energy_dissipated_j", "breakdown_violations",
            "equivalent_capacitance_f", "max_safe_terminal_voltage_v",
        ],
        "report_supported": True,
        "hard_limits": [
            "Ideal zero-resistance steady-state equilibria only (no finite-resistance RC/RLC time transients).",
            "Refuses contradictory or redundant zero-resistance voltage-source loops.",
            "Refuses unreferenced floating subnetworks and active point charges inside CoupledStackBlock.",
            "Switch transfer across a closed-switch/ground loop is reported as None (physically indeterminate).",
        ],
        "supersedes_legacy": [],
    },
    {
        "family_id": "cylindrical_stack",
        "title": "Coaxial cylindrical multi-conductor stack with radial dielectrics, breakdown checks, and switching",
        "when_to_use": (
            "2-N concentric coaxial cylindrical conductors of ideal axial length L (solid core or hollow/thick/thin "
            "shells) with arbitrary wiring, fixed potentials/charges, concentric radial dielectric layers, "
            "inner-wall breakdown checks, optional axial line charge, switching heat, and reversible work (M50)."
        ),
        "keywords": [
            "coaxial", "cylinder", "cylindrical", "cylindrical capacitor", "coaxial cable", "radial dielectric",
            "dielectric breakdown", "breakdown", "bound charge", "axial line charge", "line charge",
            "switch", "quasistatic", "capacitance per length", "stack",
        ],
        "problem_types": ["CylindricalStackProblem"],
        "solve_entrypoints": ["solve_cylindrical_stack", "max_safe_coaxial_voltage_v", "solve_model"],
        "transition_entrypoints": ["switch_conductor_stack", "quasistatic_stack_transition"],
        "supported_observables": [
            "conductor_results", "gap_enclosed_charges_c", "gap_linear_charge_densities_c_per_m",
            "gap_layer_fields", "dielectric_interfaces", "breakdown_violations",
            "capacitance_matrix_f", "capacitance_per_length_matrix_f_per_m",
            "field_energy_j", "field_energy_per_length_j_per_m",
            "region_at", "potential_at", "electric_field_at", "displacement_at",
            "switch_conductor_stack", "quasistatic_stack_transition", "max_safe_coaxial_voltage_v",
        ],
        "report_supported": True,
        "hard_limits": [
            "Fringe-free axisymmetric coaxial idealization of length length_m; requires d_outer_c_per_m2 == 0.",
            "Concentric radial dielectric layers only (axial partial-fill problems compose via parallel CoupledStackBlock entries in CapacitiveNetworkProblem).",
            "Charge-only stacks require balanced total charge and an explicit CylindricalVoltageReference.",
            "Active axial_line_charge_c_per_m requires a hollow innermost shell, leaves field_energy_j as None, and is refused in switching, quasistatic transitions, and CoupledStackBlock.",
        ],
        "supersedes_legacy": [],
    },
    {
        "family_id": "grounded_plane",
        "title": "Single infinite grounded conducting plane with 3D point charges",
        "when_to_use": "One infinite grounded conducting plane (any 3D normal/origin) with 1-N 3D point charges.",
        "keywords": ["plane", "grounded plane", "method of images", "image charge", "mirror", "force_energy"],
        "problem_types": ["ElectrostaticProblem"],
        "solve_entrypoints": ["GroundedPlaneBackend", "solve_model"],
        "transition_entrypoints": [],
        "supported_observables": ["potential_at", "electric_field_at", "surface_charge_density_at", "force_energy"],
        "report_supported": False,
        "hard_limits": [
            "Grounded plane only (nonzero FixedPotential on a single infinite plane is refused).",
            "All charges must lie strictly on one side of the plane; no dihedral wedges.",
        ],
        "supersedes_legacy": [],
    },
    {
        "family_id": "parallel_plates",
        "title": "Two facing infinite parallel plates with slab point charges",
        "when_to_use": "Two facing parallel conducting plates containing 0-N 3D point charges between them.",
        "keywords": ["parallel plates", "slab charge", "between plates", "image series", "force_energy"],
        "problem_types": ["ElectrostaticProblem"],
        "solve_entrypoints": ["ParallelPlateBackend", "solve_model"],
        "transition_entrypoints": [],
        "supported_observables": ["potential_at", "electric_field_at", "surface_charge_density_at", "force_energy"],
        "report_supported": False,
        "hard_limits": [
            "Admitted local V/E/sigma values are certified within 1% and sign-correct; uncertified lateral samples raise OutsideDomain.",
            "Infinite-plate total charge is None for nonzero plate voltage difference; equal-potential plates with interior charges report finite induced totals.",
        ],
        "supersedes_legacy": [],
    },
    {
        "family_id": "prescribed_field",
        "title": "Superposed prescribed nonresponding source fields",
        "when_to_use": (
            "Fixed nonresponding charge distributions (point, uniform field, sphere, shell, 3D ring, "
            "disk-axis, finite rod) composed via PrescribedField where domains overlap."
        ),
        "keywords": [
            "prescribed", "superposition", "uniform field", "ring", "disk", "rod", "volume sphere",
            "charged shell", "point charge", "nonresponding",
        ],
        "problem_types": ["PrescribedField"],
        "solve_entrypoints": ["PrescribedField.potential_at", "PrescribedField.electric_field_at"],
        "transition_entrypoints": [],
        "supported_observables": ["potential_at", "electric_field_at"],
        "report_supported": False,
        "hard_limits": [
            "No conductor back-reaction; never add separately solved responding-conductor solutions.",
            "UniformRingAxisField and UniformDiskAxisField are valid only on their symmetry axis; use UniformRingField for 3D off-axis ring queries.",
        ],
        "supersedes_legacy": [],
    },
    {
        "family_id": "particle_motion_and_gravity",
        "title": "1D/2D test-particle trajectories, gravity coupling, and 1D equilibria",
        "when_to_use": (
            "Real elapsed-time 1D/2D motion of one charged particle in a responding-conductor or prescribed field, "
            "optionally with collinear/coplanar UniformGravity, plus 1D gravity-coupled equilibrium & stability analysis (M45)."
        ),
        "keywords": [
            "motion", "trajectory", "dynamics", "gravity", "equilibrium", "stability", "oscillation",
            "shm", "particle", "1d", "2d", "events", "guard",
        ],
        "problem_types": ["Motion1DSpec", "Motion2DSpec", "TestChargeMotionSpec"],
        "solve_entrypoints": [
            "integrate_motion_1d", "integrate_motion_2d", "integrate_test_charge",
            "find_1d_equilibria", "solve_model",
        ],
        "transition_entrypoints": [],
        "supported_observables": [
            "samples", "events", "termination", "max_abs_energy_drift_j",
            "ConductingGravityEquilibrium",
        ],
        "report_supported": False,
        "hard_limits": [
            "Single moving charge only (no mutual N-body moving-charge dynamics).",
            "Refuses transverse/out-of-plane gravity and trajectories departing proved symmetry axes/planes.",
            "Surface/source guards terminate early cleanly; guard-terminated runs are not completed durations.",
        ],
        "supersedes_legacy": [],
    },
    {
        "family_id": "rigid_dipole",
        "title": "Finite rigid electric dipole U, F, torque, and fixed-axis rotational dynamics in prescribed fields",
        "when_to_use": (
            "Exact finite-pair external potential energy, net force, torque, or ideal-hinge fixed-axis "
            "angular motion of a rigid dipole in prescribed static fields."
        ),
        "keywords": ["dipole", "torque", "angular", "rotation", "dipole moment", "hinge"],
        "problem_types": ["DipoleModel", "DipoleMotionSpec"],
        "solve_entrypoints": ["observe_dipole", "integrate_dipole_motion", "solve_model"],
        "transition_entrypoints": [],
        "supported_observables": ["interaction_energy_j", "net_force_n", "torque_n_m", "samples", "termination"],
        "report_supported": False,
        "hard_limits": [
            "Prescribed nonresponding static fields only (no conductor back-reaction or free 3D rigid-body motion).",
            "Rotational dynamics requires an explicit physical pivot_m and refuses M27a static ring/disc sources.",
        ],
        "supersedes_legacy": [],
    },
    {
        "family_id": "parameter_sweep",
        "title": "Certified 1D parameter sweeps, root/threshold finding, and extremum refinement",
        "when_to_use": (
            "Sweep any scalar observable f(p) across a finite parameter interval [lo, hi] to locate "
            "threshold crossings / roots (e.g., E=0 neutral points, bridge balance, breakdown onset) "
            "and interior/boundary extrema while preserving domain and singularity refusals."
        ),
        "keywords": [
            "parameter sweep", "sweep", "extremum", "extrema", "maximum", "minimum",
            "optimize", "optimization", "root", "threshold", "crossing", "neutral point",
        ],
        "problem_types": ["ParameterSweepResult"],
        "solve_entrypoints": ["sweep_parameter"],
        "transition_entrypoints": [],
        "supported_observables": [
            "samples", "roots", "unresolved_sign_changes", "maximum", "minimum", "admitted_count", "refused_count",
        ],
        "report_supported": True,
        "hard_limits": [
            "1D scalar parameter sweeps only; never bridges roots, extrema, or plotted polylines across refused or singular points.",
            "Hidden singularities inside a refinement bracket abort that root cleanly; non-exact 1-ULP sign changes are promoted to roots only when both bracket residuals meet root_rtol * segment_scale and adjacent 1-ULP secants agree within 2.1x, with all other 1-ULP sign changes reported in unresolved_sign_changes.",
        ],
        "supersedes_legacy": [],
    },
)

_EXPLICITLY_UNSUPPORTED: tuple[str, ...] = (
    "Finite-resistance RC / RL / RLC continuous time-domain transients.",
    "Two or more non-concentric interacting responding conducting spheres, non-coaxial cylinders, or sphere-plus-plane image series.",
    "Off-axis infinite line charges inside or outside cylindrical conductors.",
    "Parallel side-by-side or partially inserted planar dielectric slabs with edge fringing.",
    "Constrained mechanical linkages (strings/pendulums, springs, pulleys, inclines, movable capacitor plates).",
    "N-body mutual moving-charge Coulomb dynamics and arbitrary irregular 3D conductor geometries.",
    "Local V/E inside a concentric spherical annulus containing an off-center point charge.",
)

_SIGN_AND_ENERGY_CONVENTIONS: dict[str, str] = {
    "units": "All public inputs and outputs use strict SI units (m, C, V, F, N, J, s, kg).",
    "field_potential": "E = -grad(V); conservative work by field on test charge q is q*(V_start - V_end).",
    "supply_work_and_heat": (
        "W_supply + W_external = delta_field_energy + energy_dissipated; ideal switching has "
        "W_external = 0 and energy_dissipated >= 0; reversible quasi-static transitions have "
        "energy_dissipated = None and energy_residual_j == 0."
    ),
    "source_charge_sign": "VoltageSourceResult.charge_delivered_c is signed conventional charge leaving the positive terminal.",
    "switch_transfer_sign": "switch_charge_transfers_c[switch_id] is signed conventional charge flowing from node_a to node_b (None if part of a loop).",
}

_LLM_GUIDE_TEXT = """# conductor_sim — LLM Golden-Path Authoring Guide

Use strict SI units (m, C, V, F, N, J, s, kg). Never superpose separately solved responding conductors.

## 1. Choose the Canonical Composable Family (Skip Legacy *Backend Classes)
1. Single sphere + 0-N spherical cavities + 3D charges + optional uniform E0:
   SphericalConductorProblem -> solve_model(p)  [or solve_spherical_conductor(p)]
2. Concentric spherical shells (1-N) + wires + layered dielectrics + switching:
   SphericalStackProblem -> solve_model(p), switch_conductor_stack(...), quasistatic_stack_transition(...)
3. Parallel plates (2-N) + wires + series dielectrics + switching:
   PlanarStackProblem -> solve_model(p), switch_conductor_stack(...), quasistatic_stack_transition(...)
4. Coaxial cylindrical shells (2-N) + radial dielectrics + breakdown + axial line charge + switching:
   CylindricalStackProblem -> solve_model(p), max_safe_coaxial_voltage_v(...), switch_conductor_stack(...), quasistatic_stack_transition(...)
5. Capacitor circuits + floating/grounded batteries + switches + breakdown + coupled planar/spherical/cylindrical stacks:
   CapacitiveNetworkProblem -> solve_model(p), equivalent_capacitance_f(...), max_safe_terminal_voltage_v(...),
   switch_capacitive_network(...), quasistatic_network_transition(...)
6. Grounded infinite plane or 2 facing parallel plates with slab point charges:
   ElectrostaticProblem -> solve_model(p)  [GroundedPlaneBackend / ParallelPlateBackend]
7. Fixed nonresponding sources (point, uniform, sphere, shell, 3D ring, disk-axis, rod):
   PrescribedField((...)) -> .potential_at(r), .electric_field_at(r)
8. 1D/2D single-particle dynamics & gravity-coupled 1D equilibria:
   Motion1DSpec / Motion2DSpec / TestChargeMotionSpec -> solve_model(spec); find_1d_equilibria(...)
9. Finite rigid electric dipole in prescribed static fields:
   DipoleModel / DipoleMotionSpec -> solve_model(spec)

## 2. Standard 3-Step Workflow
```python
from conductor_sim import (
    CapacitiveNetworkProblem, CapacitorBranch, VoltageSource,
    solve_model, summarize_result, export_html_report,
)

problem = CapacitiveNetworkProblem(
    capacitors=(CapacitorBranch("C1", "in", "gnd", 2e-6, breakdown_voltage_v=100.0),),
    sources=(VoltageSource("V", "in", "gnd", 50.0),),
    ground_nodes=("gnd",),
)
sol = solve_model(problem)              # exact/certified solver; refuses unsupported regimes explicitly
summary = summarize_result(sol)         # JSON-safe observables + conservation/breakdown invariants
export_html_report(sol, "report.html")  # offline HTML report (Canvas/HTML for spheres; JS-off HTML+SVG for planar/networks)
```

## 3. Sign & Verification Conventions
- E = -grad(V); check `summary["invariants"]` before reporting answers.
- W_supply + W_external = delta_field_energy + energy_dissipated (Thomson heat >= 0 for switching; 0 for quasi-static).
- Always check `breakdown_violations`, `termination == "duration"`, and `summary["limits"]`.

## 4. Refuse Honestly (Do Not Approximate Around These)
- Finite-resistance RC/RLC transients, 2+ non-concentric responding spheres, non-coaxial cylinders,
  off-axis line charges, parallel/partial planar dielectric slabs with fringing, strings/springs/pulleys/movable plates,
  N-body moving charges, irregular 3D conductors, and local V/E inside a charged concentric spherical annulus.
"""

_ELECTROSTATIC_ANALYTICAL_BACKENDS = (
    GroundedPlaneBackend,
    ParallelPlateBackend,
    ConcentricShellBackend,
    ImageChargeShellBackend,
    MultiImageShellBackend,
    NestedShellBackend,
    ExternalGroundedSphereBackend,
    ExternalIsolatedSphereBackend,
    ExternalMultiSphereBackend,
)

# Motion integrators displace the charge off center, so stationary-only ConcentricShellBackend
# must not shadow ImageChargeShellBackend / MultiImageShellBackend.
_MOTION_ANALYTICAL_BACKENDS = (
    GroundedPlaneBackend,
    ParallelPlateBackend,
    ImageChargeShellBackend,
    MultiImageShellBackend,
    NestedShellBackend,
    ExternalGroundedSphereBackend,
    ExternalIsolatedSphereBackend,
    ExternalMultiSphereBackend,
)

_ANALYTICAL_FIELD_SOLUTION_TYPES = (
    GroundedPlaneSolution,
    ParallelPlateSolution,
    ConcentricShellSolution,
    ImageChargeShellSolution,
    MultiImageShellSolution,
    NestedShellSolution,
    ExternalGroundedSphereSolution,
    ExternalIsolatedSphereSolution,
    ExternalMultiSphereSolution,
)


def describe_capabilities() -> dict[str, Any]:
    """Return a fresh, JSON-serializable catalog of canonical composable families and limits."""
    return {
        "schema": "conductor_sim.capabilities.v1",
        "units": "SI",
        "golden_path_verbs": list(__all__),
        "families": [deepcopy(entry) for entry in _CAPABILITY_FAMILIES],
        "explicitly_unsupported": list(_EXPLICITLY_UNSUPPORTED),
        "sign_and_energy_conventions": dict(_SIGN_AND_ENERGY_CONVENTIONS),
    }


_WORD_RE = re.compile(r"[a-z0-9]+")


def _norm_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith(("ches", "shes", "xes", "zes")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def _words(text: str) -> set[str]:
    out: set[str] = set()
    for tok in _WORD_RE.findall(text.lower()):
        out.add(tok)
        out.add(_norm_token(tok))
    return out


def find_capabilities(query: str) -> list[dict[str, Any]]:
    """Search canonical composable families by exact whole-word keyword/phrase relevance."""
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    raw = query.strip().lower()
    if not raw:
        return []
    tokens = _WORD_RE.findall(raw)
    if not tokens:
        return []

    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, entry in enumerate(_CAPABILITY_FAMILIES):
        w_id = _words(entry["family_id"])
        w_kw = _words(" ".join(entry["keywords"]))
        w_types = _words(" ".join(
            entry["problem_types"]
            + entry["solve_entrypoints"]
            + entry["transition_entrypoints"]
            + entry["supported_observables"]
            + entry["supersedes_legacy"]
        ))
        w_text = _words(f"{entry['title']} {entry['when_to_use']}")
        hay_phrases = {
            entry["family_id"].replace("_", " ").lower(),
            *(k.lower() for k in entry["keywords"]),
        }
        norm_raw = " ".join(_norm_token(t) for t in tokens)

        score = 0
        if raw in hay_phrases or norm_raw in hay_phrases:
            score += 10
        for raw_tok in tokens:
            tok = _norm_token(raw_tok)
            if raw_tok in w_id or tok in w_id:
                score += 4
            elif raw_tok in w_kw or tok in w_kw:
                score += 3
            elif raw_tok in w_types or tok in w_types:
                score += 2
            elif raw_tok in w_text or tok in w_text:
                score += 1
        if score > 0:
            scored.append((score, -idx, deepcopy(entry)))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored]


def llm_authoring_guide() -> str:
    """Return the compact LLM golden-path authoring primer."""
    return _LLM_GUIDE_TEXT


def _select_analytical_backend(problem: Any, *, for_motion: bool = False) -> Any:
    if type(problem) is not ElectrostaticProblem:
        raise UnsupportedProblem(
            f"expected an exact ElectrostaticProblem, got {type(problem).__name__!r}"
        )
    candidates = _MOTION_ANALYTICAL_BACKENDS if for_motion else _ELECTROSTATIC_ANALYTICAL_BACKENDS
    for backend_cls in candidates:
        backend = backend_cls()
        if backend.supports(problem):
            return backend
    raise UnsupportedProblem(
        "no qualified analytical backend supports this ElectrostaticProblem; "
        "for multi-cavity spheres, uniform fields, layered dielectrics, or circuits, "
        "author SphericalConductorProblem, SphericalStackProblem, PlanarStackProblem, "
        "or CapacitiveNetworkProblem directly"
    )


def solve_model(problem: Any) -> Any:
    """Dispatch a canonical problem specification to its qualified solver with strict type checks."""
    cls = type(problem)
    if cls is SphericalConductorProblem:
        return solve_spherical_conductor(problem)
    if cls is SphericalStackProblem:
        return solve_spherical_stack(problem)
    if cls is PlanarStackProblem:
        return solve_planar_stack(problem)
    if cls is CylindricalStackProblem:
        return solve_cylindrical_stack(problem)
    if cls is CapacitiveNetworkProblem:
        return solve_capacitive_network(problem)
    if cls is Motion1DSpec:
        return integrate_motion_1d(problem, _select_analytical_backend(problem.problem, for_motion=True))
    if cls is Motion2DSpec:
        return integrate_motion_2d(problem, _select_analytical_backend(problem.problem, for_motion=True))
    if cls is TestChargeMotionSpec:
        return integrate_test_charge(problem)
    if cls is DipoleModel:
        return observe_dipole(problem)
    if cls is DipoleMotionSpec:
        return integrate_dipole_motion(problem)
    if cls is ElectrostaticProblem:
        return _select_analytical_backend(problem).solve(problem)
    raise UnsupportedProblem(
        f"solve_model does not support {cls.__name__!r}; expected one of "
        "SphericalConductorProblem, SphericalStackProblem, PlanarStackProblem, "
        "CylindricalStackProblem, CapacitiveNetworkProblem, ElectrostaticProblem, "
        "Motion1DSpec, Motion2DSpec, TestChargeMotionSpec, DipoleModel, or DipoleMotionSpec"
    )


def _safe_optional(getter: Any, label: str, limits: list[str]) -> Any:
    try:
        return getter()
    except UnsupportedProblem as exc:
        limits.append(f"{label}: {exc}")
        return None


def _safe_fraction_float(value: Fraction, label: str, limits: list[str]) -> float | None:
    try:
        out = float(value)
    except OverflowError:
        limits.append(f"{label}: outside binary64 range")
        return None
    if not isfinite(out):
        limits.append(f"{label}: non-finite value omitted for strict JSON")
        return None
    return out


def _safe_finite_float(value: Any, label: str, limits: list[str]) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except OverflowError:
        limits.append(f"{label}: outside binary64 range")
        return None
    if not isfinite(out):
        limits.append(f"{label}: non-finite value omitted for strict JSON")
        return None
    return out


def _json_vec(vec: tuple[float, ...] | list[float]) -> list[float]:
    return [float(x) for x in vec]


def _base_summary(
    family: str,
    result: Any,
    observables: dict[str, Any],
    invariants: dict[str, Any],
    limits: list[str],
) -> dict[str, Any]:
    return {
        "schema": "conductor_sim.result_summary.v1",
        "family": family,
        "result_type": type(result).__name__,
        "units": "SI",
        "observables": observables,
        "invariants": invariants,
        "limits": limits,
    }


def _summarize_spherical_conductor(result: SphericalConductorSolution) -> dict[str, Any]:
    limits: list[str] = []
    inner_q = {k: float(v) for k, v in result.inner_surface_charge_c.items()}
    has_bg = result.problem.background_field is not None
    obs: dict[str, Any] = {
        "conductor_id": result.problem.conductor_id,
        "potential_v": float(result.potential_v),
        "net_charge_c": float(result.net_charge_c),
        "outer_surface_charge_c": float(result.outer_surface_charge_c),
        "inner_surface_charge_c": inner_q,
        "cavity_count": len(result.problem.cavities),
        "source_count": len(result.problem.sources),
        "background_field_v_per_m": (
            _json_vec(result.problem.background_field.electric_field_v_per_m) if has_bg else None
        ),
    }
    if has_bg:
        dipole = _safe_optional(
            lambda: result.background_induced_dipole_c_m, "background_induced_dipole_c_m", limits
        )
        obs["background_induced_dipole_c_m"] = _json_vec(dipole) if dipole is not None else None
        wall_force = _safe_optional(lambda: result.outer_wall_force_n, "outer_wall_force_n", limits)
        obs["outer_wall_force_n"] = _json_vec(wall_force) if wall_force is not None else None
    else:
        limits.append("background_induced_dipole_c_m and outer_wall_force_n require UniformBackgroundField.")

    inner_exact = sum(
        (-sum((s.charge_c for s in k.sites), Fraction())
         for r, k in result._kernels.items() if r.cavity_id is not None),
        Fraction(),
    )
    balance_exact = _RootSum(inner_exact)
    balance_exact.add_scaled(result._outer_charge, Fraction(1))
    balance_exact.add_scaled(result._net_charge, Fraction(-1))
    balance_c = _safe_optional(
        lambda: balance_exact.rounded("outer_plus_inner_minus_net_charge_c"),
        "outer_plus_inner_minus_net_charge_c",
        limits,
    )
    invariants = {
        "outer_plus_inner_minus_net_charge_c": balance_c,
        "background_field_present": has_bg,
    }
    return _base_summary("spherical_conductor", result, obs, invariants, limits)


def _summarize_spherical_stack(result: SphericalStackSolution) -> dict[str, Any]:
    limits: list[str] = []
    energy = _safe_optional(lambda: result.field_energy_j, "field_energy_j", limits)
    if result.has_active_sources:
        limits.append("field_energy_j is None because active point charges are present.")
    if any(result._annulus_sites):
        limits.append("Local V/E and visual sampling are refused inside charged concentric annuli.")

    conductors = [
        {
            "conductor_id": r.name,
            "potential_v": float(r.potential_v),
            "net_charge_c": float(r.net_charge_c),
            "inner_surface_charge_c": None if r.inner_surface_charge_c is None else float(r.inner_surface_charge_c),
            "outer_surface_charge_c": float(r.outer_surface_charge_c),
        }
        for r in result.conductor_results
    ]
    total_q = _safe_fraction_float(
        sum(result._state.charges, Fraction()),
        "total_conductor_charge_c",
        limits,
    )
    obs = {
        "conductors": conductors,
        "field_energy_j": None if energy is None else float(energy),
        "dielectric_interface_count": len(result.dielectric_interfaces),
        "has_active_sources": bool(result.has_active_sources),
    }
    invariants = {
        "conductor_count": len(conductors),
        "field_energy_defined": energy is not None,
        "total_conductor_charge_c": total_q,
    }
    return _base_summary("spherical_stack", result, obs, invariants, limits)


def _summarize_planar_stack(result: PlanarStackSolution) -> dict[str, Any]:
    limits = ["Fringe-free 1D parallel-plate idealization."]
    energy = _safe_optional(lambda: result.field_energy_j, "field_energy_j", limits)
    plates = [
        {
            "plate_id": r.plate_id,
            "potential_v": float(r.potential_v),
            "net_charge_c": float(r.net_charge_c),
            "left_face_charge_c": float(r.left_face_charge_c),
            "right_face_charge_c": float(r.right_face_charge_c),
            "left_sigma_c_per_m2": float(r.left_sigma_c_per_m2),
            "right_sigma_c_per_m2": float(r.right_sigma_c_per_m2),
        }
        for r in result.plate_results
    ]
    total_q = _safe_fraction_float(
        sum(result._state.charges, Fraction()),
        "total_plate_charge_c",
        limits,
    )
    obs = {
        "plates": plates,
        "gap_displacements_c_per_m2": [float(d) for d in result.gap_displacements_c_per_m2],
        "gap_fields_v_per_m": [None if e is None else float(e) for e in result.gap_fields_v_per_m],
        "dielectric_interface_count": len(result.dielectric_interfaces),
        "field_energy_j": None if energy is None else float(energy),
    }
    invariants = {
        "plate_count": len(plates),
        "total_plate_charge_c": total_q,
        "field_energy_defined": energy is not None,
    }
    return _base_summary("planar_stack", result, obs, invariants, limits)


def _summarize_cylindrical_stack(result: CylindricalStackSolution) -> dict[str, Any]:
    limits = ["Fringe-free axisymmetric coaxial cylindrical idealization with zero exterior displacement."]
    energy = _safe_optional(lambda: result.field_energy_j, "field_energy_j", limits)
    energy_per_l = _safe_optional(
        lambda: result.field_energy_per_length_j_per_m, "field_energy_per_length_j_per_m", limits
    )
    if result.has_axial_line_charge:
        limits.append("field_energy_j is None because an active axial line charge diverges logarithmically at r = 0.")
    conductors = [
        {
            "conductor_id": r.conductor_id,
            "potential_v": float(r.potential_v),
            "net_charge_c": float(r.net_charge_c),
            "linear_charge_density_c_per_m": float(r.linear_charge_density_c_per_m),
            "inner_face_charge_c": float(r.inner_face_charge_c),
            "outer_face_charge_c": float(r.outer_face_charge_c),
            "inner_sigma_c_per_m2": None if r.inner_sigma_c_per_m2 is None else float(r.inner_sigma_c_per_m2),
            "outer_sigma_c_per_m2": float(r.outer_sigma_c_per_m2),
        }
        for r in result.conductor_results
    ]
    total_q = _safe_fraction_float(
        sum(result._state.charges, Fraction()),
        "total_conductor_charge_c",
        limits,
    )
    obs = {
        "length_m": float(result.problem.length_m),
        "conductors": conductors,
        "gap_enclosed_charges_c": [float(q) for q in result.gap_enclosed_charges_c],
        "gap_linear_charge_densities_c_per_m": [float(lam) for lam in result.gap_linear_charge_densities_c_per_m],
        "gap_layer_max_fields_v_per_m": [float(lf.max_field_magnitude_v_per_m) for lf in result.gap_layer_fields],
        "dielectric_interface_count": len(result.dielectric_interfaces),
        "breakdown_violations": list(result.breakdown_violations),
        "has_axial_line_charge": bool(result.has_axial_line_charge),
        "field_energy_j": None if energy is None else float(energy),
        "field_energy_per_length_j_per_m": None if energy_per_l is None else float(energy_per_l),
    }
    invariants = {
        "conductor_count": len(conductors),
        "total_conductor_charge_c": total_q,
        "field_energy_defined": energy is not None,
        "all_within_breakdown_limits": len(result.breakdown_violations) == 0,
        "breakdown_violations": list(result.breakdown_violations),
    }
    return _base_summary("cylindrical_stack", result, obs, invariants, limits)


def _summarize_capacitive_network(result: CapacitiveNetworkSolution) -> dict[str, Any]:
    limits: list[str] = ["Ideal lumped zero-resistance equilibrium (no RC time transient)."]
    indeterminate_switches = [k for k, v in result.switch_charge_transfers_c.items() if v is None]
    if indeterminate_switches:
        limits.append(
            f"Switch charge transfers are physically indeterminate (loop) for: {', '.join(indeterminate_switches)}."
        )
    indeterminate_grounds = [k for k, v in result.ground_pin_transfers_c.items() if v is None]
    if indeterminate_grounds:
        limits.append(
            f"Ground-pin charge transfers are physically indeterminate (ground loop) for: {', '.join(indeterminate_grounds)}."
        )
    if result.initial_field_energy_j is None:
        limits.append(
            "initial_field_energy_j and energy_dissipated_j are None because raw node_initial_charges_c "
            "do not define a unique pre-connection electrostatic field energy."
        )
    obs = {
        "node_potentials_v": {k: float(v) for k, v in result.node_potentials_v.items()},
        "node_net_charges_c": {k: float(v) for k, v in result.node_net_charges_c.items()},
        "capacitors": [
            {
                "branch_id": r.branch_id,
                "node_a": r.node_a,
                "node_b": r.node_b,
                "voltage_v": float(r.voltage_v),
                "charge_c": float(r.charge_c),
                "energy_j": float(r.energy_j),
                "breakdown_margin_v": None if r.breakdown_margin_v is None else float(r.breakdown_margin_v),
                "exceeds_breakdown": bool(r.exceeds_breakdown),
            }
            for r in result.capacitor_results
        ],
        "sources": [
            {
                "source_id": s.source_id,
                "voltage_v": float(s.voltage_v),
                "charge_delivered_c": float(s.charge_delivered_c),
                "work_done_j": float(s.work_done_j),
            }
            for s in result.source_results
        ],
        "switch_charge_transfers_c": {
            k: None if v is None else float(v) for k, v in result.switch_charge_transfers_c.items()
        },
        "ground_pin_transfers_c": {
            k: None if v is None else float(v) for k, v in result.ground_pin_transfers_c.items()
        },
        "charge_delivered_to_ground_c": float(result.charge_delivered_to_ground_c),
        "coupled_stack_ids": list(result.stack_results.keys()),
        "initial_field_energy_j": (
            None if result.initial_field_energy_j is None else float(result.initial_field_energy_j)
        ),
        "final_field_energy_j": float(result.final_field_energy_j),
        "total_supply_work_j": float(result.total_supply_work_j),
        "energy_dissipated_j": None if result.energy_dissipated_j is None else float(result.energy_dissipated_j),
        "breakdown_violations": list(result.breakdown_violations),
    }
    if result._dissipated_energy_exact is not None and result._initial_energy_exact is not None:
        residual = _safe_fraction_float(
            result._total_supply_work_exact
            - (result._final_energy_exact - result._initial_energy_exact)
            - result._dissipated_energy_exact,
            "energy_balance_residual_j",
            limits,
        )
    else:
        residual = None
    invariants = {
        "all_within_breakdown_limits": len(result.breakdown_violations) == 0,
        "breakdown_violations": list(result.breakdown_violations),
        "dissipated_heat_nonnegative": (
            result.energy_dissipated_j is None or result.energy_dissipated_j >= 0.0
        ),
        "energy_balance_residual_j": residual,
    }
    return _base_summary("capacitive_network", result, obs, invariants, limits)


def _summarize_stack_transition(
    result: StackSwitchResult | QuasistaticTransitionResult,
) -> dict[str, Any]:
    after_cls = type(result.after)
    if after_cls is PlanarStackSolution:
        family = "planar_stack"
    elif after_cls is CylindricalStackSolution:
        family = "cylindrical_stack"
    else:
        family = "spherical_stack"
    is_qs = type(result) is QuasistaticTransitionResult
    limits: list[str] = []
    if is_qs:
        limits.append(result.idealization)
    else:
        limits.append("Static before/after ideal switch accounting (no finite-resistance transient).")

    obs: dict[str, Any] = {
        "delta_q_c": {k: float(v) for k, v in result.delta_q_c.items()},
        "charge_delivered_to_ground_c": float(result.charge_delivered_to_ground_c),
        "charge_delivered_to_fixed_potential_supplies_c": float(
            result.charge_delivered_to_fixed_potential_supplies_c
        ),
        "initial_field_energy_j": float(result.initial_field_energy_j),
        "final_field_energy_j": float(result.final_field_energy_j),
        "delta_field_energy_j": float(result.delta_field_energy_j),
        "supply_work_j": float(result.supply_work_j),
        "external_work_j": float(result.external_work_j),
        "energy_residual_j": float(result.energy_residual_j),
    }
    if is_qs:
        obs["electrostatic_work_on_agent_j"] = float(result.electrostatic_work_on_agent_j)
        invariants = {
            "reversible_energy_residual_j": float(result.energy_residual_j),
            "reversible_exact_zero_residual": result.energy_residual_j == 0.0,
        }
    else:
        invariants = {
            "energy_dissipated_j": float(result.energy_residual_j),
            "dissipated_heat_nonnegative": result.energy_residual_j >= 0.0,
        }
    return _base_summary(family, result, obs, invariants, limits)


def _summarize_network_transition(
    result: NetworkSwitchResult | NetworkQuasistaticResult,
) -> dict[str, Any]:
    is_qs = type(result) is NetworkQuasistaticResult
    limits: list[str] = [result.idealization] if is_qs else [
        "Static before/after ideal capacitive network switch (no RC transient)."
    ]
    indeterminate_switches = [k for k, v in result.switch_charge_transfers_c.items() if v is None]
    if indeterminate_switches:
        limits.append(
            f"Switch charge transfers are physically indeterminate (loop) for: {', '.join(indeterminate_switches)}."
        )
    indeterminate_grounds = [k for k, v in result.ground_pin_transfers_c.items() if v is None]
    if indeterminate_grounds:
        limits.append(
            f"Ground-pin charge transfers are physically indeterminate (ground loop) for: {', '.join(indeterminate_grounds)}."
        )
    obs: dict[str, Any] = {
        "node_delta_q_c": {k: float(v) for k, v in result.node_delta_q_c.items()},
        "switch_charge_transfers_c": {
            k: None if v is None else float(v) for k, v in result.switch_charge_transfers_c.items()
        },
        "ground_pin_transfers_c": {
            k: None if v is None else float(v) for k, v in result.ground_pin_transfers_c.items()
        },
        "charge_delivered_to_ground_c": float(result.charge_delivered_to_ground_c),
        "initial_field_energy_j": float(result.initial_field_energy_j),
        "final_field_energy_j": float(result.final_field_energy_j),
        "delta_field_energy_j": float(result.delta_field_energy_j),
        "total_supply_work_j": float(result.total_supply_work_j),
        "breakdown_violations": list(result.breakdown_violations),
    }
    if is_qs:
        obs["external_work_j"] = float(result.external_work_j)
        obs["electrostatic_work_on_agent_j"] = float(result.electrostatic_work_on_agent_j)
        obs["energy_residual_j"] = float(result.energy_residual_j)
        invariants = {
            "all_within_breakdown_limits": len(result.breakdown_violations) == 0,
            "breakdown_violations": list(result.breakdown_violations),
            "reversible_energy_residual_j": float(result.energy_residual_j),
            "reversible_exact_zero_residual": result.energy_residual_j == 0.0,
        }
    else:
        obs["energy_dissipated_j"] = float(result.energy_dissipated_j)
        invariants = {
            "all_within_breakdown_limits": len(result.breakdown_violations) == 0,
            "breakdown_violations": list(result.breakdown_violations),
            "energy_dissipated_j": float(result.energy_dissipated_j),
            "dissipated_heat_nonnegative": result.energy_dissipated_j >= 0.0,
        }
    return _base_summary("capacitive_network", result, obs, invariants, limits)


def _summarize_motion(
    result: Motion1DResult | Motion2DResult | TestChargeMotionResult | DipoleMotionResult,
) -> dict[str, Any]:
    cls = type(result)
    is_dipole = cls is DipoleMotionResult
    family = "rigid_dipole" if is_dipole else "particle_motion_and_gravity"
    completed = result.termination == "duration"
    limits: list[str] = []
    if not completed:
        limits.append(f"Trajectory terminated early ({result.termination!r}) before requested duration.")

    final_sample = result.samples[-1] if result.samples else None
    obs: dict[str, Any] = {
        "sample_count": len(result.samples),
        "termination": result.termination,
        "final_time_s": None if final_sample is None else float(final_sample.time_s),
    }
    if is_dipole:
        obs["final_angle_rad"] = None if final_sample is None else float(final_sample.angle_rad)
        obs["final_angular_velocity_rad_s"] = (
            None if final_sample is None else float(final_sample.angular_velocity_rad_s)
        )
        invariants = {
            "completed_requested_duration": completed,
            "sample_count": len(result.samples),
        }
    else:
        obs["event_count"] = len(result.events)
        obs["final_position_m"] = None if final_sample is None else _json_vec(final_sample.position_m)
        obs["max_abs_energy_drift_j"] = float(result.max_abs_energy_drift_j)
        invariants = {
            "completed_requested_duration": completed,
            "guard_terminated_early": not completed,
            "max_abs_energy_drift_j": float(result.max_abs_energy_drift_j),
        }
    return _base_summary(family, result, obs, invariants, limits)


def _summarize_equilibrium(result: ConductingGravityEquilibrium) -> dict[str, Any]:
    obs = {
        "position_m": _json_vec(result.position_m),
        "displacement_m": float(result.displacement_m),
        "electric_force_n": float(result.electric_force_n),
        "gravitational_force_n": float(result.gravitational_force_n),
        "net_force_n": float(result.net_force_n),
        "stiffness_n_per_m": float(result.stiffness_n_per_m),
        "stability": result.stability,
        "small_oscillation_angular_frequency_rad_s": (
            None
            if result.small_oscillation_angular_frequency_rad_s is None
            else float(result.small_oscillation_angular_frequency_rad_s)
        ),
        "electric_interaction_energy_j": float(result.electric_interaction_energy_j),
        "gravitational_potential_energy_j": float(result.gravitational_potential_energy_j),
        "total_potential_energy_j": float(result.total_potential_energy_j),
    }
    invariants = {
        "stability": result.stability,
        "net_force_residual_n": float(result.net_force_n),
    }
    return _base_summary("particle_motion_and_gravity", result, obs, invariants, [])


def _summarize_field_solution(result: Any) -> dict[str, Any]:
    limits: list[str] = []
    conds = []
    for c in result.conductor_results:
        conds.append({
            "conductor_id": c.name,
            "potential_v": _safe_finite_float(c.potential_v, f"{c.name}.potential_v", limits),
            "net_charge_c": _safe_finite_float(c.net_charge_c, f"{c.name}.net_charge_c", limits),
            "inner_surface_charge_c": _safe_finite_float(
                c.inner_surface_charge_c, f"{c.name}.inner_surface_charge_c", limits
            ),
            "outer_surface_charge_c": _safe_finite_float(
                c.outer_surface_charge_c, f"{c.name}.outer_surface_charge_c", limits
            ),
        })
    name = type(result).__name__
    if "Plane" in name:
        family = "grounded_plane"
    elif "ParallelPlate" in name:
        family = "parallel_plates"
        limits.append("Local V/E/sigma certified within 1% inside admitted slab region; uncertified points raise OutsideDomain.")
    else:
        family = "spherical_conductor"
        limits.append("Legacy FieldSolution backend; prefer SphericalConductorProblem or SphericalStackProblem for new models.")
    obs = {"conductors": conds}
    invariants = {"conductor_count": len(conds)}
    return _base_summary(family, result, obs, invariants, limits)


def _finite_float_strict(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UnsupportedProblem(f"{label} must be a finite real number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise UnsupportedProblem(f"{label} outside binary64 range") from exc
    if not isfinite(out):
        raise UnsupportedProblem(f"{label} must be finite")
    return out


def _finite_vec3_strict(value: Any, label: str) -> list[float]:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise UnsupportedProblem(f"{label} must be a 3-element vector")
    return [_finite_float_strict(x, label) for x in value]


def _summarize_dipole_observation(result: dict[str, Any]) -> dict[str, Any]:
    required = (
        "dipole_moment_c_m", "interaction_energy_j", "net_force_n", "torque_n_m",
        "positive_position_m", "negative_position_m", "torque_origin_m",
    )
    if not all(k in result for k in required):
        raise UnsupportedProblem("incomplete conductor_sim.dipole_observation.v1 record")
    _finite_vec3_strict(result["positive_position_m"], "positive_position_m")
    _finite_vec3_strict(result["negative_position_m"], "negative_position_m")
    limits: list[str] = ["Static configuration; no elapsed time or conductor back-reaction."]
    net_force = None if result["net_force_n"] is None else _finite_vec3_strict(result["net_force_n"], "net_force_n")
    torque = None if result["torque_n_m"] is None else _finite_vec3_strict(result["torque_n_m"], "torque_n_m")
    if (net_force is None) != (torque is None):
        raise UnsupportedProblem(
            "inconsistent conductor_sim.dipole_observation.v1: net_force_n and torque_n_m "
            "must either both be None or both be finite 3-vectors"
        )
    if net_force is None:
        limits.append("Endpoint electric field unavailable (singular surface/source point); net_force_n and torque_n_m are None.")
    obs = {
        "dipole_moment_c_m": _finite_vec3_strict(result["dipole_moment_c_m"], "dipole_moment_c_m"),
        "interaction_energy_j": _finite_float_strict(result["interaction_energy_j"], "interaction_energy_j"),
        "net_force_n": net_force,
        "torque_n_m": torque,
        "torque_origin_m": _finite_vec3_strict(result["torque_origin_m"], "torque_origin_m"),
    }
    invariants = {
        "endpoint_forces_defined": net_force is not None and torque is not None,
    }
    return {
        "schema": "conductor_sim.result_summary.v1",
        "family": "rigid_dipole",
        "result_type": "DipoleObservation",
        "units": "SI",
        "observables": obs,
        "invariants": invariants,
        "limits": limits,
    }


def _summarize_force_energy(result: ForceEnergyResult) -> dict[str, Any]:
    limits: list[str] = [
        f"Energy reference: {result.energy.reference}.",
        "Grouped active sites only; canceled zero-charge sites are omitted.",
    ]

    def _exact_vec_sum(vecs: tuple[tuple[float, ...], ...], label: str) -> list[float | None]:
        return [
            _safe_fraction_float(
                sum((Fraction(v[i]) for v in vecs), Fraction()),
                f"{label}[{i}]",
                limits,
            )
            for i in range(3)
        ]

    def _safe_force_vec(
        getter: Any, fallback_vecs: tuple[tuple[float, ...], ...], label: str
    ) -> list[float | None]:
        try:
            vec = getter()
            return [_safe_finite_float(x, f"{label}[{i}]", limits) for i, x in enumerate(vec)]
        except OverflowError:
            return _exact_vec_sum(fallback_vecs, label)

    charges = [
        {
            "charge_c": _safe_finite_float(c.source.charge_c, "charge_c", limits),
            "position_m": [_safe_finite_float(x, "position_m", limits) for x in c.source.position_m],
            "direct_force_n": [_safe_finite_float(x, "direct_force_n", limits) for x in c.direct_force_n],
            "induced_force_n": [_safe_finite_float(x, "induced_force_n", limits) for x in c.induced_force_n],
            "background_force_n": [_safe_finite_float(x, "background_force_n", limits) for x in c.background_force_n],
            "conductor_force_n": _safe_force_vec(
                lambda c=c: c.conductor_force_n, (c.induced_force_n, c.background_force_n), "conductor_force_n"
            ),
            "total_force_n": _safe_force_vec(
                lambda c=c: c.total_force_n,
                (c.direct_force_n, c.induced_force_n, c.background_force_n),
                "total_force_n",
            ),
        }
        for c in result.charges
    ]
    try:
        total_j = _safe_finite_float(result.energy.total_j, "energy.total_j", limits)
    except OverflowError:
        total_j = _safe_fraction_float(
            Fraction(result.energy.direct_j)
            + Fraction(result.energy.induced_j)
            + Fraction(result.energy.background_j),
            "energy.total_j",
            limits,
        )
    obs = {
        "method": result.method,
        "image_order": result.image_order,
        "charges": charges,
        "energy": {
            "direct_j": _safe_finite_float(result.energy.direct_j, "energy.direct_j", limits),
            "induced_j": _safe_finite_float(result.energy.induced_j, "energy.induced_j", limits),
            "background_j": _safe_finite_float(result.energy.background_j, "energy.background_j", limits),
            "total_j": total_j,
            "reference": result.energy.reference,
        },
    }
    invariants = {
        "active_site_count": len(charges),
        "total_energy_finite": total_j is not None,
    }
    m_words = _words(result.method)
    if "parallel" in m_words and "plate" in m_words:
        family = "parallel_plates"
    elif "grounded" in m_words and "plane" in m_words:
        family = "grounded_plane"
    elif m_words & {"sphere", "shell", "cavity", "kelvin", "spherical"}:
        family = "spherical_conductor"
    else:
        family = "force_energy"
    return _base_summary(family, result, obs, invariants, limits)


def _summarize_parameter_sweep(result: ParameterSweepResult) -> dict[str, Any]:
    limits: list[str] = []
    if result.refused_count > 0:
        limits.append(
            f"{result.refused_count} of {len(result.samples)} samples were explicitly refused; "
            "roots, extrema, and plotted curves never bridge across refused points."
        )
    if result.unresolved_sign_changes:
        limits.append(
            f"{len(result.unresolved_sign_changes)} 1-ULP sign change(s) did not satisfy the "
            "root residual/secant convergence criteria and were reported in unresolved_sign_changes."
        )
    obs = {
        "parameter_name": result.parameter_name,
        "parameter_unit": result.parameter_unit,
        "observable_name": result.observable_name,
        "observable_unit": result.observable_unit,
        "bounds": [float(result.bounds[0]), float(result.bounds[1])],
        "target": None if result.target is None else float(result.target),
        "admitted_count": result.admitted_count,
        "refused_count": result.refused_count,
        "maximum": None if result.maximum is None else {
            "parameter": float(result.maximum.parameter),
            "value": float(result.maximum.value),
            "interior": bool(result.maximum.interior),
        },
        "minimum": None if result.minimum is None else {
            "parameter": float(result.minimum.parameter),
            "value": float(result.minimum.value),
            "interior": bool(result.minimum.interior),
        },
        "roots": [
            {
                "parameter": float(r.parameter),
                "value": float(r.value),
                "residual": float(r.residual),
                "bracket": [float(r.bracket[0]), float(r.bracket[1])],
            }
            for r in result.roots
        ],
        "unresolved_sign_changes": [
            {
                "bracket": [float(u.bracket[0]), float(u.bracket[1])],
                "values": [float(u.values[0]), float(u.values[1])],
                "reason": u.reason,
            }
            for u in result.unresolved_sign_changes
        ],
    }
    invariants = {
        "sample_count": len(result.samples),
        "admitted_count": result.admitted_count,
        "refused_count": result.refused_count,
        "root_count": len(result.roots),
        "unresolved_sign_change_count": len(result.unresolved_sign_changes),
    }
    return _base_summary("parameter_sweep", result, obs, invariants, limits)


def summarize_result(result: Any) -> dict[str, Any]:
    """Convert any canonical solved state or transition into a JSON-serializable SI summary."""
    cls = type(result)
    if cls is dict and result.get("schema") == "conductor_sim.dipole_observation.v1":
        return _summarize_dipole_observation(result)
    if cls is SphericalConductorSolution:
        return _summarize_spherical_conductor(result)
    if cls is SphericalStackSolution:
        return _summarize_spherical_stack(result)
    if cls is PlanarStackSolution:
        return _summarize_planar_stack(result)
    if cls is CylindricalStackSolution:
        return _summarize_cylindrical_stack(result)
    if cls is CapacitiveNetworkSolution:
        return _summarize_capacitive_network(result)
    if cls in (StackSwitchResult, QuasistaticTransitionResult):
        return _summarize_stack_transition(result)
    if cls in (NetworkSwitchResult, NetworkQuasistaticResult):
        return _summarize_network_transition(result)
    if cls in (Motion1DResult, Motion2DResult, TestChargeMotionResult, DipoleMotionResult):
        return _summarize_motion(result)
    if cls is ConductingGravityEquilibrium:
        return _summarize_equilibrium(result)
    if cls is ForceEnergyResult:
        return _summarize_force_energy(result)
    if cls is ParameterSweepResult:
        return _summarize_parameter_sweep(result)
    if cls in _ANALYTICAL_FIELD_SOLUTION_TYPES:
        return _summarize_field_solution(result)
    raise UnsupportedProblem(
        f"summarize_result does not support {cls.__name__!r}; pass a canonical solution, "
        "transition, force-energy, parameter-sweep, motion, or equilibrium result"
    )


def _reject_unused_slice_options(
    family: str,
    plane: SliceSpec | None,
    resolution: int | None,
    line_steps: int | None,
    profile_samples: int | None,
) -> None:
    used = [
        name
        for name, val in (
            ("plane", plane),
            ("resolution", resolution),
            ("line_steps", line_steps),
            ("profile_samples", profile_samples),
        )
        if val is not None
    ]
    if used:
        raise UnsupportedProblem(
            f"render_html_report for {family} does not accept 2D slice options ({', '.join(used)})"
        )


def _reject_unused_planar_options(family: str, samples_per_layer: int | None) -> None:
    if samples_per_layer is not None:
        raise UnsupportedProblem(
            f"render_html_report for {family} does not accept samples_per_layer"
        )


def render_html_report(
    result: Any,
    *,
    title: str | None = None,
    plane: SliceSpec | None = None,
    resolution: int | None = None,
    line_steps: int | None = None,
    profile_samples: int | None = None,
    samples_per_layer: int | None = None,
) -> str:
    """Render a standalone offline HTML report for a supported composable solution or transition.

    Uses interactive Canvas/HTML for spherical slices and JS-off HTML+SVG for planar stacks
    and capacitive networks.
    """
    if title is not None:
        if not isinstance(title, str):
            raise TypeError("title must be a string or None")
        if not title.strip():
            raise ValueError("title must be a non-empty string")

    cls = type(result)
    if cls is SphericalConductorSolution:
        _reject_unused_planar_options("SphericalConductorSolution", samples_per_layer)
        kwargs: dict[str, Any] = {}
        if plane is not None:
            kwargs["plane"] = plane
        if resolution is not None:
            kwargs["resolution"] = resolution
        if line_steps is not None:
            kwargs["line_steps"] = line_steps
        if profile_samples is not None:
            kwargs["profile_samples"] = profile_samples
        bundle = sample_spherical_conductor_sweep(((result.problem.conductor_id, result),), **kwargs)
        return render_html(bundle, title=title or f"Spherical Conductor: {result.problem.conductor_id}")

    if cls is SphericalStackSolution:
        _reject_unused_planar_options("SphericalStackSolution", samples_per_layer)
        kwargs = {}
        if plane is not None:
            kwargs["plane"] = plane
        if resolution is not None:
            kwargs["resolution"] = resolution
        if line_steps is not None:
            kwargs["line_steps"] = line_steps
        if profile_samples is not None:
            kwargs["profile_samples"] = profile_samples
        bundle = sample_spherical_stack_sweep((("state", result),), **kwargs)
        return render_html(bundle, title=title or "Concentric Spherical Stack")

    if cls is PlanarStackSolution:
        _reject_unused_slice_options("PlanarStackSolution", plane, resolution, line_steps, profile_samples)
        rec = (
            sample_planar_stack_view(result)
            if samples_per_layer is None
            else sample_planar_stack_view(result, samples_per_layer=samples_per_layer)
        )
        return render_planar_stack_html(rec, title=title or "Planar Conductor Stack (1D)")

    if cls is CylindricalStackSolution:
        _reject_unused_slice_options("CylindricalStackSolution", plane, resolution, line_steps, profile_samples)
        rec = (
            sample_cylindrical_stack_view(result)
            if samples_per_layer is None
            else sample_cylindrical_stack_view(result, samples_per_layer=samples_per_layer)
        )
        return render_cylindrical_stack_html(rec, title=title or "Coaxial Cylindrical Conductor Stack")

    if cls in (StackSwitchResult, QuasistaticTransitionResult):
        if type(result.after) is PlanarStackSolution:
            _reject_unused_slice_options(cls.__name__, plane, resolution, line_steps, profile_samples)
            rec = (
                sample_planar_stack_view(result)
                if samples_per_layer is None
                else sample_planar_stack_view(result, samples_per_layer=samples_per_layer)
            )
            default_title = (
                "Planar Stack Quasi-Static Transition"
                if cls is QuasistaticTransitionResult
                else "Planar Stack Switch Transition"
            )
            return render_planar_stack_html(rec, title=title or default_title)
        if type(result.after) is CylindricalStackSolution:
            _reject_unused_slice_options(cls.__name__, plane, resolution, line_steps, profile_samples)
            rec = (
                sample_cylindrical_stack_view(result)
                if samples_per_layer is None
                else sample_cylindrical_stack_view(result, samples_per_layer=samples_per_layer)
            )
            default_title = (
                "Coaxial Cylindrical Stack Quasi-Static Transition"
                if cls is QuasistaticTransitionResult
                else "Coaxial Cylindrical Stack Switch Transition"
            )
            return render_cylindrical_stack_html(rec, title=title or default_title)
        if type(result.after) is SphericalStackSolution:
            _reject_unused_planar_options(cls.__name__, samples_per_layer)
            kwargs = {}
            if plane is not None:
                kwargs["plane"] = plane
            if resolution is not None:
                kwargs["resolution"] = resolution
            if line_steps is not None:
                kwargs["line_steps"] = line_steps
            if profile_samples is not None:
                kwargs["profile_samples"] = profile_samples
            bundle = sample_spherical_stack_sweep(result, **kwargs)
            default_title = (
                "Spherical Stack Quasi-Static Transition"
                if cls is QuasistaticTransitionResult
                else "Spherical Stack Switch Transition"
            )
            return render_html(bundle, title=title or default_title)

    if cls in (CapacitiveNetworkSolution, NetworkSwitchResult, NetworkQuasistaticResult):
        _reject_unused_slice_options(cls.__name__, plane, resolution, line_steps, profile_samples)
        _reject_unused_planar_options(cls.__name__, samples_per_layer)
        rec = sample_capacitive_network_view(result)
        return render_capacitive_network_html(rec, title=title or "Capacitive Network Report")

    if cls is ParameterSweepResult:
        _reject_unused_slice_options(cls.__name__, plane, resolution, line_steps, profile_samples)
        _reject_unused_planar_options(cls.__name__, samples_per_layer)
        return render_parameter_sweep_html(result, title=title)

    raise UnsupportedProblem(
        f"render_html_report does not support {cls.__name__!r}; supported types are "
        "SphericalConductorSolution, SphericalStackSolution, PlanarStackSolution, "
        "CylindricalStackSolution, StackSwitchResult, QuasistaticTransitionResult, "
        "CapacitiveNetworkSolution, NetworkSwitchResult, NetworkQuasistaticResult, "
        "and ParameterSweepResult"
    )


def export_html_report(
    result: Any,
    path: str | Path,
    *,
    title: str | None = None,
    plane: SliceSpec | None = None,
    resolution: int | None = None,
    line_steps: int | None = None,
    profile_samples: int | None = None,
    samples_per_layer: int | None = None,
) -> Path:
    """Render and write a standalone offline HTML report to disk (UTF-8)."""
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a str or Path")
    html = render_html_report(
        result,
        title=title,
        plane=plane,
        resolution=resolution,
        line_steps=line_steps,
        profile_samples=profile_samples,
        samples_per_layer=samples_per_layer,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
