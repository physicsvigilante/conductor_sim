"""Self-contained, JS-off-complete offline HTML+SVG reports for capacitive networks (M47)."""
from __future__ import annotations

from dataclasses import asdict
from html import escape
from itertools import islice
import json
from math import isfinite
import os
from pathlib import Path
import tempfile
from typing import Iterable

from .capacitive_network import (
    CapacitiveNetworkProblem,
    CapacitiveNetworkSolution,
    NetworkQuasistaticResult,
    NetworkSwitchResult,
    solve_capacitive_network,
)
from .planar_stack import PlanarStackSolution
from .solver import UnsupportedProblem

__all__ = [
    "sample_capacitive_network_view",
    "render_capacitive_network_html",
    "write_capacitive_network_html",
]


def _fmt(val: float | None, *, scale: float = 1.0) -> str:
    if val is None:
        return "n/a"
    if type(val) not in (int, float) or not isfinite(val):
        raise ValueError(f"expected finite numeric value, got {val!r}")
    v = float(val) * scale
    if not isfinite(v):
        raise ValueError(f"scaled numeric value is nonfinite: {v!r}")
    if abs(v) < 1e-300:
        return "0"
    return f"{v:.4g}"


def _escape_json_for_script(payload: dict) -> str:
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _state_record(label: str, sol: CapacitiveNetworkSolution) -> dict:
    prob = sol.problem
    stacks = []
    for blk in prob.blocks:
        bsol = sol.stack_results[blk.block_id]
        kind = "planar_stack" if isinstance(bsol, PlanarStackSolution) else "spherical_stack"
        stacks.append({
            "block_id": blk.block_id,
            "kind": kind,
            "terminal_nodes": dict(blk.terminal_nodes),
            "infinity_node": blk.infinity_node,
            "field_energy_j": bsol.field_energy_j,
            "dielectric_interface_count": len(bsol.dielectric_interfaces),
        })
    return {
        "label": label,
        "nodes": [
            {
                "node": n,
                "potential_v": sol.node_potentials_v[n],
                "net_charge_c": sol.node_net_charges_c[n],
                "grounded": n in prob.ground_nodes,
                "voltage_reference": n == prob.voltage_reference_node,
            }
            for n in prob.node_names
        ],
        "capacitors": [asdict(c) for c in sol.capacitor_results],
        "blocks": stacks,
        "sources": [asdict(s) for s in sol.source_results],
        "switches": [
            {**asdict(sw), "charge_transferred_c": sol.switch_charge_transfers_c[sw.switch_id]}
            for sw in prob.switches
        ],
        "ground_pin_transfers_c": dict(sol.ground_pin_transfers_c),
        "charge_delivered_to_ground_c": sol.charge_delivered_to_ground_c,
        "initial_field_energy_j": sol.initial_field_energy_j,
        "final_field_energy_j": sol.final_field_energy_j,
        "total_supply_work_j": sol.total_supply_work_j,
        "energy_dissipated_j": sol.energy_dissipated_j,
        "breakdown_violations": list(sol.breakdown_violations),
    }


def _transition_record(item: NetworkSwitchResult | NetworkQuasistaticResult) -> dict:
    is_qs = isinstance(item, NetworkQuasistaticResult)
    rec = {
        "kind": "quasistatic" if is_qs else "switch",
        "node_delta_q_c": dict(item.node_delta_q_c),
        "source_transfers": [asdict(s) for s in item.source_transfers],
        "switch_charge_transfers_c": dict(item.switch_charge_transfers_c),
        "ground_pin_transfers_c": dict(item.ground_pin_transfers_c),
        "charge_delivered_to_ground_c": item.charge_delivered_to_ground_c,
        "initial_field_energy_j": item.initial_field_energy_j,
        "final_field_energy_j": item.final_field_energy_j,
        "delta_field_energy_j": item.delta_field_energy_j,
        "total_supply_work_j": item.total_supply_work_j,
        "breakdown_violations": list(item.breakdown_violations),
    }
    if is_qs:
        rec["external_work_j"] = item.external_work_j
        rec["electrostatic_work_on_agent_j"] = item.electrostatic_work_on_agent_j
        rec["energy_residual_j"] = item.energy_residual_j
        rec["idealization"] = item.idealization
    else:
        rec["energy_dissipated_j"] = item.energy_dissipated_j
    return rec


def sample_capacitive_network_view(
    item: (
        CapacitiveNetworkProblem
        | CapacitiveNetworkSolution
        | NetworkSwitchResult
        | NetworkQuasistaticResult
        | Iterable[tuple[str, CapacitiveNetworkProblem | CapacitiveNetworkSolution]]
    ),
) -> dict:
    """Build a serializable ``conductor_sim.capacitive_network_view.v1`` report record."""
    transition = None
    if isinstance(item, CapacitiveNetworkProblem):
        resolved = [("State 1", solve_capacitive_network(item))]
    elif isinstance(item, CapacitiveNetworkSolution):
        resolved = [("State 1", item)]
    elif isinstance(item, (NetworkSwitchResult, NetworkQuasistaticResult)):
        resolved = [("Before", item.before), ("After", item.after)]
        transition = _transition_record(item)
    else:
        try:
            raw = list(islice(iter(item), 25))
        except TypeError as exc:
            raise UnsupportedProblem(
                "expected CapacitiveNetworkProblem, CapacitiveNetworkSolution, switch/quasistatic result, "
                "or sequence of (label, problem_or_solution) pairs"
            ) from exc
        if not 1 <= len(raw) <= 24:
            raise ValueError("capacitive network view needs 1 to 24 states")
        resolved = []
        for entry in raw:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("each state must be a (label, problem_or_solution) tuple")
            label, obj = entry
            if not isinstance(label, str) or not label.strip():
                raise ValueError("state label must be nonempty text")
            if isinstance(obj, CapacitiveNetworkProblem):
                resolved.append((label, solve_capacitive_network(obj)))
            elif isinstance(obj, CapacitiveNetworkSolution):
                resolved.append((label, obj))
            else:
                raise TypeError("expected CapacitiveNetworkProblem or CapacitiveNetworkSolution")

    record = {
        "schema": "conductor_sim.capacitive_network_view.v1",
        "units": {
            "capacitance": "F",
            "voltage": "V",
            "charge": "C",
            "energy": "J",
        },
        "states": [_state_record(label, sol) for label, sol in resolved],
        "transition": transition,
    }
    json.dumps(record, allow_nan=False)
    return record


def _energy_bar_svg(state: dict) -> str:
    items: list[tuple[str, float, str]] = []
    for cap in state["capacitors"]:
        raw_u = cap["energy_j"]
        if type(raw_u) not in (int, float) or not isfinite(raw_u):
            raise ValueError(f"expected finite numeric energy_j, got {raw_u!r}")
        items.append((str(cap["branch_id"]), float(raw_u), "#1f6f8b"))
    for blk in state["blocks"]:
        raw_u = blk["field_energy_j"]
        if raw_u is not None:
            if type(raw_u) not in (int, float) or not isfinite(raw_u):
                raise ValueError(f"expected finite numeric field_energy_j, got {raw_u!r}")
            items.append((str(blk["block_id"]), float(raw_u), "#2d8a6e"))
    if not items:
        return ""
    max_u = max((abs(v) for _, v, _ in items), default=0.0) or 1.0
    W = 720
    row_h = 26
    H = 32 + row_h * len(items)
    left, right = 130, W - 120
    parts = [
        f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Stored electrostatic energy by element">',
        f'<text x="{left}" y="16" class="lbl">Stored electrostatic energy U (J) by element</text>',
    ]
    for idx, (name, val, color) in enumerate(items):
        y = 24 + idx * row_h
        w = max(1.0, abs(val) / max_u * (right - left)) if val != 0.0 else 0.0
        parts.append(f'<text x="{left - 8}" y="{y + 15}" text-anchor="end" class="lbl">{escape(name)}</text>')
        parts.append(f'<rect x="{left}" y="{y + 3}" width="{right - left}" height="16" fill="#edf2f7" rx="3"/>')
        if w > 0.0:
            parts.append(f'<rect x="{left}" y="{y + 3}" width="{w:.2f}" height="16" fill="{color}" rx="3"/>')
        parts.append(f'<text x="{right + 8}" y="{y + 15}" class="muted">{_fmt(val)} J</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_capacitive_network_html(record: dict, *, title: str = "Capacitive Network Report") -> str:
    """Render a self-contained, JS-off-complete HTML5 + SVG report for a capacitive network."""
    if not isinstance(record, dict) or record.get("schema") != "conductor_sim.capacitive_network_view.v1":
        raise ValueError("expected a conductor_sim.capacitive_network_view.v1 record")
    escaped_json = _escape_json_for_script(record)

    sections: list[str] = []
    if record.get("transition") is not None:
        tr = record["transition"]
        kind = str(tr["kind"])
        extra_rows = (
            f"<tr><td>External work W_external</td><td>{_fmt(tr['external_work_j'])} J</td></tr>"
            f"<tr><td>Electrostatic work on agent</td><td>{_fmt(tr['electrostatic_work_on_agent_j'])} J</td></tr>"
            f"<tr><td>Energy residual</td><td>{_fmt(tr['energy_residual_j'])} J</td></tr>"
            f"<tr><td>Idealization</td><td>{escape(str(tr['idealization']))}</td></tr>"
            if kind == "quasistatic"
            else f"<tr><td>Heat dissipated ΔH</td><td>{_fmt(tr['energy_dissipated_j'])} J</td></tr>"
        )
        dq_rows = "".join(
            f"<tr><td>{escape(str(n))}</td><td>{_fmt(v, scale=1e6)} µC</td></tr>"
            for n, v in tr["node_delta_q_c"].items()
        )
        sections.append(f"""
<section class="card">
  <h2>Transition Ledger ({escape(kind)})</h2>
  <div class="grid2">
    <table>
      <thead><tr><th>Quantity</th><th>Value</th></tr></thead>
      <tbody>
        <tr><td>Initial field energy U_i</td><td>{_fmt(tr['initial_field_energy_j'])} J</td></tr>
        <tr><td>Final field energy U_f</td><td>{_fmt(tr['final_field_energy_j'])} J</td></tr>
        <tr><td>ΔU = U_f − U_i</td><td>{_fmt(tr['delta_field_energy_j'])} J</td></tr>
        <tr><td>Total battery work W_supply</td><td>{_fmt(tr['total_supply_work_j'])} J</td></tr>
        {extra_rows}
        <tr><td>Charge delivered to ground</td><td>{_fmt(tr['charge_delivered_to_ground_c'], scale=1e6)} µC</td></tr>
      </tbody>
    </table>
    <table>
      <thead><tr><th>Node</th><th>ΔQ (After − Before)</th></tr></thead>
      <tbody>{dq_rows}</tbody>
    </table>
  </div>
</section>""")

    for state in record["states"]:
        gnd_transfers = state.get("ground_pin_transfers_c", {})

        def _gnd_cell(node_info: dict) -> str:
            if not node_info["grounded"]:
                return "—"
            val = gnd_transfers.get(node_info["node"])
            return "indeterminate (merged)" if val is None else _fmt(val, scale=1e6)

        node_rows = "".join(
            f"<tr><td>{escape(str(n['node']))}</td><td>{_fmt(n['potential_v'])}</td>"
            f"<td>{_fmt(n['net_charge_c'], scale=1e6)}</td>"
            f"<td>{'ground' if n['grounded'] else ('gauge ref' if n['voltage_reference'] else 'floating')}</td>"
            f"<td>{_gnd_cell(n)}</td></tr>"
            for n in state["nodes"]
        )
        cap_rows = "".join(
            f"<tr class=\"{'warn' if c['exceeds_breakdown'] else ''}\">"
            f"<td>{escape(str(c['branch_id']))}</td>"
            f"<td>{escape(str(c['node_a']))} → {escape(str(c['node_b']))}</td>"
            f"<td>{_fmt(c['capacitance_f'], scale=1e6)}</td>"
            f"<td>{_fmt(c['voltage_v'])}</td>"
            f"<td>{_fmt(c['charge_c'], scale=1e6)}</td>"
            f"<td>{_fmt(c['energy_j'])}</td>"
            f"<td>{_fmt(c['breakdown_voltage_v'])}{' (EXCEEDED)' if c['exceeds_breakdown'] else ''}</td></tr>"
            for c in state["capacitors"]
        )
        cap_section = (
            f"""
  <h3>Capacitors</h3>
  <table>
    <thead><tr><th>ID</th><th>Nodes (a → b)</th><th>C (µF)</th><th>V_a − V_b (V)</th><th>Q_a (µC)</th><th>U (J)</th><th>V_max (V)</th></tr></thead>
    <tbody>{cap_rows}</tbody>
  </table>"""
            if state["capacitors"]
            else ""
        )
        blk_section = ""
        if state["blocks"]:
            blk_rows = "".join(
                f"<tr><td>{escape(str(b['block_id']))}</td><td>{escape(str(b['kind']))}</td>"
                f"<td>{escape(', '.join(f'{k}→{v}' for k, v in b['terminal_nodes'].items()))}</td>"
                f"<td>{escape(str(b['infinity_node'])) if b['infinity_node'] is not None else 'n/a'}</td>"
                f"<td>{_fmt(b['field_energy_j'])}</td></tr>"
                for b in state["blocks"]
            )
            blk_section = f"""
  <h3>Coupled Physical Stack Blocks</h3>
  <table>
    <thead><tr><th>Block ID</th><th>Type</th><th>Terminals</th><th>Infinity Node</th><th>U_block (J)</th></tr></thead>
    <tbody>{blk_rows}</tbody>
  </table>"""
        src_section = ""
        if state["sources"]:
            src_rows = "".join(
                f"<tr><td>{escape(str(s['source_id']))}</td>"
                f"<td>{escape(str(s['positive_node']))} (+) / {escape(str(s['negative_node']))} (−)</td>"
                f"<td>{_fmt(s['voltage_v'])}</td>"
                f"<td>{_fmt(s['charge_delivered_c'], scale=1e6)}</td>"
                f"<td>{_fmt(s['work_done_j'])}</td></tr>"
                for s in state["sources"]
            )
            src_section = f"""
  <h3>Ideal Voltage Sources</h3>
  <table>
    <thead><tr><th>ID</th><th>Terminals</th><th>V (V)</th><th>ΔQ delivered (µC)</th><th>W_battery (J)</th></tr></thead>
    <tbody>{src_rows}</tbody>
  </table>"""
        sw_section = ""
        if state["switches"]:
            sw_rows = "".join(
                f"<tr><td>{escape(str(sw['switch_id']))}</td>"
                f"<td>{escape(str(sw['node_a']))} → {escape(str(sw['node_b']))}</td>"
                f"<td>{'closed' if sw['closed'] else 'open'}</td>"
                f"<td>{'indeterminate (loop)' if sw.get('charge_transferred_c') is None else _fmt(sw.get('charge_transferred_c'), scale=1e6)}</td></tr>"
                for sw in state["switches"]
            )
            sw_section = f"""
  <h3>Ideal Switches</h3>
  <table>
    <thead><tr><th>ID</th><th>Terminals (a → b)</th><th>State</th><th>Charge a → b (µC)</th></tr></thead>
    <tbody>{sw_rows}</tbody>
  </table>"""
        sw_meta = (
            " · Switches: "
            + ", ".join(f"{sw['switch_id']}={'closed' if sw['closed'] else 'open'}" for sw in state["switches"])
            if state["switches"]
            else ""
        )
        warn_banner = (
            f"<p class=\"alert\">Dielectric breakdown exceeded on: {escape(', '.join(str(x) for x in state['breakdown_violations']))}</p>"
            if state["breakdown_violations"]
            else ""
        )
        sections.append(f"""
<section class="card">
  <h2>{escape(str(state['label']))}</h2>
  <p class="meta">Final field energy U = {_fmt(state['final_field_energy_j'])} J · Supply work W = {_fmt(state['total_supply_work_j'])} J · Dissipated ΔH = {_fmt(state['energy_dissipated_j'])} J{escape(sw_meta)}</p>
  {warn_banner}
  {_energy_bar_svg(state)}
  <h3>Nodes</h3>
  <table>
    <thead><tr><th>Node</th><th>V (V)</th><th>Net Charge (µC)</th><th>Role</th><th>To Ground (µC)</th></tr></thead>
    <tbody>{node_rows}</tbody>
  </table>
  {cap_section}
  {blk_section}
  {src_section}
  {sw_section}
</section>""")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title>
<style>
  body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;padding:24px;background:#f3f6fa;color:#172a3a}}
  main{{max-width:960px;margin:0 auto}}
  header{{margin-bottom:18px}}
  .kicker{{font-size:12px;font-weight:700;letter-spacing:.08em;color:#1f6f8b;text-transform:uppercase}}
  h1{{margin:4px 0 6px;font-size:24px}}
  h2{{margin:0 0 8px;font-size:19px}}
  h3{{margin:16px 0 6px;font-size:14px;color:#355066}}
  .sub,.meta{{margin:0 0 12px;color:#4d6478;font-size:13px}}
  .card{{background:#fff;border:1px solid #d5dfe8;border-radius:10px;padding:18px 20px;margin-bottom:18px;box-shadow:0 1px 3px rgba(16,39,58,.05)}}
  .chart{{width:100%;height:auto;display:block;margin:10px 0}}
  .lbl{{font-size:11px;fill:#223a4d;font-weight:600}}
  .muted{{font-size:10px;fill:#566c80}}
  table{{width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:10px}}
  th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid #e4ebf2}}
  th{{background:#f5f8fb;color:#2c4459;font-weight:600}}
  tr.warn td{{background:#fdecea;color:#8a1f11;font-weight:600}}
  .alert{{background:#fdecea;border:1px solid #f5c2c0;color:#8a1f11;padding:8px 12px;border-radius:6px;font-size:13px;font-weight:600}}
  .grid2{{display:grid;grid-template-columns:1.2fr 1fr;gap:16px}}
  @media(max-width:720px){{.grid2{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<main>
  <header>
    <div class="kicker">conductor_sim / exact rational capacitive network</div>
    <h1>{escape(title)}</h1>
    <p class="sub">Self-contained offline capacitive network equilibrium and switching ledger solved via exact rational Modified Nodal Analysis. Complete without JavaScript.</p>
  </header>
  {''.join(sections)}
</main>
<script id="capacitive-network-data" type="application/json">{escaped_json}</script>
</body>
</html>
"""


def write_capacitive_network_html(
    record: dict, path: str | Path, *, title: str = "Capacitive Network Report"
) -> Path:
    """Write a self-contained offline capacitive-network HTML+SVG file atomically."""
    dest = Path(path)
    text = render_capacitive_network_html(record, title=title)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=dest.name + ".", suffix=".tmp", dir=dest.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest
