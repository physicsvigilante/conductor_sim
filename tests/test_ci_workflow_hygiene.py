"""Regression tests for GitHub Actions workflow caching, concurrency, and parallel pytest hygiene."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = ROOT / ".github" / "workflows"
WORKFLOWS = sorted(WORKFLOW_DIR.glob("*.yml"))


def test_pyproject_declares_xdist_in_test_extra_and_keeps_runtime_zero_dep():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r"^dependencies\s*=\s*\[\s*\]\s*$", text, re.M)
    m_test = re.search(r"^test\s*=\s*\[([^\]]+)\]\s*$", text, re.M)
    assert m_test is not None
    assert "pytest>=8" in m_test.group(1)
    assert "pytest-xdist>=3" in m_test.group(1)
    # Keep default local pytest addopts free of -n so environments without xdist still work
    m_addopts = re.search(r'^addopts\s*=\s*"([^"]*)"\s*$', text, re.M)
    assert m_addopts is not None
    assert "-n" not in m_addopts.group(1)


def test_all_workflow_names_are_unique():
    seen: dict[str, str] = {}
    for wf in WORKFLOWS:
        text = wf.read_text(encoding="utf-8")
        m = re.match(r"^name:\s*(.+)$", text, re.M)
        assert m is not None, wf.name
        name = m.group(1).strip()
        assert name not in seen, f"Duplicate workflow name {name!r} in {seen[name]} and {wf.name}"
        seen[name] = wf.name


_PRESERVED_CONCURRENCY: dict[str, tuple[str, str]] = {
    "m35a-scientific-regression.yml": (
        "m35a-science-${{ github.event.pull_request.number || github.run_id }}",
        "${{ github.event_name == 'pull_request' }}",
    ),
    "m35b-independent-sweep.yml": (
        "m35b-native-${{ github.event_name }}-${{ github.event.pull_request.number || github.run_id }}",
        "false",
    ),
    "post-m40b-audit.yml": (
        "post-m40b-audit-${{ github.event_name }}-${{ github.event.pull_request.number || github.run_id }}",
        "${{ github.event_name == 'pull_request' }}",
    ),
}

_STANDARD_CONCURRENCY = (
    "${{ github.workflow }}-${{ github.event_name }}-${{ github.event.pull_request.number || github.run_id }}",
    "${{ github.event_name == 'pull_request' }}",
)


@pytest.mark.parametrize("wf", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_concurrency_never_cancels_main(wf: Path):
    text = wf.read_text(encoding="utf-8")
    m = re.search(
        r"^concurrency:\n  group:\s*(.+)\n  cancel-in-progress:\s*(.+)$",
        text,
        re.M,
    )
    assert m is not None, f"{wf.name} is missing a top-level concurrency block"
    group_expr = m.group(1).strip()
    cancel_expr = m.group(2).strip()
    expected_group, expected_cancel = _PRESERVED_CONCURRENCY.get(wf.name, _STANDARD_CONCURRENCY)
    assert group_expr == expected_group, (
        f"{wf.name} concurrency group must isolate pushes from PRs: expected {expected_group!r}, got {group_expr!r}"
    )
    assert cancel_expr == expected_cancel, (
        f"{wf.name} cancel-in-progress mismatch: expected {expected_cancel!r}, got {cancel_expr!r}"
    )


@pytest.mark.parametrize("wf", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_enables_pip_cache_on_every_setup_python(wf: Path):
    text = wf.read_text(encoding="utf-8")
    lines = text.splitlines()
    found_setup = 0
    for idx, line in enumerate(lines):
        if re.search(r"uses:\s*actions/setup-python@v5\s*$", line):
            found_setup += 1
            block = "\n".join(lines[idx : idx + 8])
            assert "cache: 'pip'" in block or 'cache: "pip"' in block, (
                f"{wf.name}:{idx + 1} setup-python missing cache: 'pip'"
            )
            m_dep = re.search(r"cache-dependency-path:\s*(\S+)", block)
            assert m_dep is not None, f"{wf.name}:{idx + 1} missing cache-dependency-path"
            dep_path = m_dep.group(1).strip("'\"")
            if wf.name == "m35a-scientific-regression.yml":
                assert dep_path == "candidate/pyproject.toml"
            else:
                assert dep_path == "pyproject.toml"
                assert (ROOT / dep_path).exists()
    assert found_setup >= 1, f"{wf.name} has no actions/setup-python@v5 step"


@pytest.mark.parametrize(
    "wf",
    [p for p in WORKFLOWS if "playwright" in p.read_text(encoding="utf-8")],
    ids=lambda p: p.name,
)
def test_playwright_workflows_cache_chromium_and_preserve_deps(wf: Path):
    text = wf.read_text(encoding="utf-8")
    m_ver = re.search(r"playwright==([0-9.]+)", text)
    assert m_ver is not None, wf.name
    ver = m_ver.group(1)
    assert re.search(r"^\s+id:\s*playwright-cache\s*$", text, re.M), wf.name
    assert re.search(r"^\s+uses:\s*actions/cache@v4\s*$", text, re.M), wf.name
    assert re.search(r"^\s+path:\s*~/\.cache/ms-playwright\s*$", text, re.M), wf.name
    assert re.search(
        rf"^\s+key:\s*playwright-chromium-\$\{{\{{\s*runner\.os\s*\}}\}}-\$\{{\{{\s*runner\.arch\s*\}}\}}-{re.escape(ver)}\s*$",
        text,
        re.M,
    ), wf.name
    if wf.name == "legacy-source-viewers.yml" or "--with-deps" in text:
        assert re.search(
            r"^([ \t]+)if:\s*steps\.playwright-cache\.outputs\.cache-hit\s*!=\s*'true'\s*\n"
            r"\1run:\s*python -m playwright install --with-deps chromium\s*$",
            text,
            re.M,
        ), f"{wf.name} must install Chromium + OS deps on cache miss"
        assert re.search(
            r"^([ \t]+)if:\s*steps\.playwright-cache\.outputs\.cache-hit\s*==\s*'true'\s*\n"
            r"\1run:\s*python -m playwright install-deps chromium\s*$",
            text,
            re.M,
        ), f"{wf.name} must still install OS deps on cache hit"
    else:
        assert re.search(
            r"^([ \t]+)if:\s*steps\.playwright-cache\.outputs\.cache-hit\s*!=\s*'true'\s*\n"
            r"\1run:\s*python -m playwright install chromium\s*$",
            text,
            re.M,
        ), f"{wf.name} must gate playwright install chromium on cache miss"


def test_required_full_suite_workflows_use_parallel_xdist_and_preserve_job_ids():
    tests_yml = (WORKFLOW_DIR / "tests.yml").read_text(encoding="utf-8")
    assert "python:\n" in tests_yml
    assert "python-version: ['3.10','3.12']" in tests_yml
    assert "python -m pytest -n auto --dist loadscope\n" in tests_yml

    vis_yml = (WORKFLOW_DIR / "visualization.yml").read_text(encoding="utf-8")
    assert "visualization:\n" in vis_yml
    assert 'python -m pytest -n auto --dist loadscope -m "not femm5" -q --junitxml=review-artifacts/python.xml\n' in vis_yml
