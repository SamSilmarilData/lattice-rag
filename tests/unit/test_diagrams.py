"""Diagrams agree with each other, the Live Tier baseline and the PR gate.

Each diagram ships as four files (light/dark, html/svg) that are edited by hand, and D10
repeats gate numbers from eval_baseline.json and the lint job's tools. All of it drifts
silently without a check.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DIAGRAMS = ROOT / "docs" / "diagrams"
STEMS = sorted(
    {
        re.sub(r"-(light|dark)$", "", p.stem)
        for p in DIAGRAMS.glob("d*")
        if p.suffix in {".html", ".svg"}
    }
)
VARIANTS = [f"{theme}.{ext}" for theme in ("light", "dark") for ext in ("html", "svg")]


def _texts(path: Path, tag: str) -> list[str]:
    """The text of every `tag` element in the file's diagram, in document order."""
    # An html page can also hold small icon SVGs; the diagram is the largest one
    svg = max(re.findall(r"<svg\b.*?</svg>", path.read_text(encoding="utf-8"), re.S), key=len)
    elements = re.findall(rf"<{tag}\b[^>]*>(.*?)</{tag}>", svg, re.S)
    return [" ".join(html.unescape(re.sub(r"<[^>]+>", "", e)).split()) for e in elements]


def test_all_diagrams_are_found() -> None:
    assert len(STEMS) >= 10


@pytest.mark.parametrize("stem", STEMS)
def test_diagram_variants_carry_the_same_text(stem: str) -> None:
    labels = {v: _texts(DIAGRAMS / f"{stem}-{v}", "text") for v in VARIANTS}
    assert labels["light.svg"], "no labels found"
    for variant, found in labels.items():
        assert found == labels["light.svg"], f"{stem}-{variant} differs from {stem}-light.svg"

    # Light and dark may describe their theme, so descriptions only have to match per theme
    for theme in ("light", "dark"):
        assert _texts(DIAGRAMS / f"{stem}-{theme}.html", "desc") == _texts(
            DIAGRAMS / f"{stem}-{theme}.svg", "desc"
        )


@pytest.mark.parametrize("variant", VARIANTS)
def test_d10_shows_the_baseline_gate_numbers(variant: str) -> None:
    baseline = json.loads((ROOT / "eval_baseline.json").read_text(encoding="utf-8"))
    gate = baseline["gate_thresholds"]
    path = DIAGRAMS / f"d10-cicd-pipeline-{variant}"
    labels = " ".join(_texts(path, "text"))
    description = " ".join(_texts(path, "desc"))

    assert re.findall(r"tolerance (\d\.\d+)", labels) == [f"{gate['max_regression_delta']:.2f}"]
    assert re.findall(r"floor (\d\.\d+)", labels) == [f"{gate['min_query_floor']:.2f}"]
    assert re.findall(r"(\d\.\d+) tolerance", description) == [
        f"{gate['max_regression_delta']:.2f}"
    ]


@pytest.mark.parametrize("variant", VARIANTS)
def test_d10_shows_the_tools_the_lint_job_runs(variant: str) -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/eval-gate.yml").read_text("utf-8"))
    runs = [
        step["run"]
        for step in workflow["jobs"]["lint"]["steps"]
        if "run" in step and step["name"] != "Install Dependencies"
    ]
    tools = " · ".join(dict.fromkeys(run.split()[0] for run in runs))

    assert tools in _texts(DIAGRAMS / f"d10-cicd-pipeline-{variant}", "text")
