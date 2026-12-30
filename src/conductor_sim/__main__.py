"""Command-line entry point for LLM and human discovery (`python -m conductor_sim`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .facade import describe_capabilities, find_capabilities, llm_authoring_guide


def _format_capabilities_text(families: list[dict], *, show_unsupported: bool = False) -> str:
    lines: list[str] = []
    for entry in families:
        lines.append(f"[{entry['family_id']}] {entry['title']}")
        lines.append(f"  Use when: {entry['when_to_use']}")
        lines.append(f"  Solve:    {', '.join(entry['solve_entrypoints'])}")
        if entry["transition_entrypoints"]:
            lines.append(f"  Transitions: {', '.join(entry['transition_entrypoints'])}")
        lines.append(f"  Report:   {'yes' if entry['report_supported'] else 'no'}")
        lines.append(f"  Limits:   {entry['hard_limits'][0]}")
    if show_unsupported:
        caps = describe_capabilities()
        lines.append("\nExplicitly unsupported (refuse honestly):")
        for item in caps["explicitly_unsupported"]:
            lines.append(f"  - {item}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the conductor_sim discovery CLI (`guide` or `capabilities`)."""
    parser = argparse.ArgumentParser(
        prog="python -m conductor_sim",
        description="LLM-first discovery CLI for conductor_sim composable electrostatics.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("guide", help="Print the compact LLM golden-path authoring primer.")

    cap_p = sub.add_parser(
        "capabilities",
        help="List or search canonical composable physics families and explicit limits.",
    )
    cap_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    cap_p.add_argument("--query", type=str, default=None, help="Filter families by keyword/phrase.")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "guide":
        sys.stdout.write(llm_authoring_guide().rstrip() + "\n")
        return 0

    if args.query is not None:
        matches = find_capabilities(args.query)
        if args.as_json:
            payload = {
                "schema": "conductor_sim.capabilities_query.v1",
                "query": args.query,
                "matches": matches,
            }
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        elif matches:
            sys.stdout.write(_format_capabilities_text(matches) + "\n")
        else:
            sys.stdout.write(f"No canonical family matched query {args.query!r}.\n")
        return 0

    caps = describe_capabilities()
    if args.as_json:
        sys.stdout.write(json.dumps(caps, indent=2) + "\n")
    else:
        sys.stdout.write(_format_capabilities_text(caps["families"], show_unsupported=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
