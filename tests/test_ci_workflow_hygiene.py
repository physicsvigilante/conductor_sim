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


@pytest.mark.parametrize("wf", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_concurrency_never_cancels_main(wf: Path):
    text = wf.read_text(encoding="utf-8")
    m = re.search(
        r"^concurrency:\n  group:\s*(.+)\n  cancel-in-progress:\s*(.+)$",
        text,
        re.M,
    )
    assert m is not None, f"{wf.name} is missing a top-level concurrency block"
    cancel_expr = m.group(2).strip()
    assert cancel_expr in ("false", "${{ github.event_name == 'pull_request' }}"), (
        f"{wf.name} must only cancel in-progress runs on pull_request (or never), got {cancel_expr!r}"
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
    assert "uses: actions/cache@v4" in text, wf.name
    assert "path: ~/.cache/ms-playwright" in text, wf.name
    assert f"playwright-chromium-${{{{ runner.os }}}}-${{{{ runner.arch }}}}-{ver}" in text, wf.name
    assert "steps.playwright-cache.outputs.cache-hit != 'true'" in text, wf.name
    if "--with-deps" in text:
        assert "steps.playwright-cache.outputs.cache-hit == 'true'" in text, wf.name
        assert "python -m playwright install-deps chromium" in text, wf.name


def test_required_full_suite_workflows_use_parallel_xdist_and_preserve_job_ids():
    tests_yml = (WORKFLOW_DIR / "tests.yml").read_text(encoding="utf-8")
    assert "python:\n" in tests_yml
    assert "python-version: ['3.10','3.12']" in tests_yml
    assert "python -m pytest -n auto --dist loadscope\n" in tests_yml

    vis_yml = (WORKFLOW_DIR / "visualization.yml").read_text(encoding="utf-8")
    assert "visualization:\n" in vis_yml
    assert 'python -m pytest -n auto --dist loadscope -m "not femm5" -q --junitxml=review-artifacts/python.xml\n' in vis_yml
