"""Reports as ``lattice-rag eval`` writes them, for tests that call the eval runner directly."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import msgspec

from lattice_rag.api.dtos import EvalRunResponse
from lattice_rag.eval.arms import shipped_arm


def as_shipped(reports: Sequence[EvalRunResponse], baseline: Path) -> list[EvalRunResponse]:
    """Say that ``reports`` ran with the shipped defaults, except those that say otherwise."""
    pinned = None
    if baseline.exists():
        pinned = json.loads(baseline.read_text()).get("pinned_model")
    return [
        r
        if r.arm is not None or r.pinned_model is None
        else msgspec.structs.replace(r, arm=shipped_arm(r.pinned_model, pinned))
        for r in reports
    ]
