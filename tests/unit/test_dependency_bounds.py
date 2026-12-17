"""Dependencies stay on the versions the measured baselines ran on (#68).

Unbounded minimums let CI and the Docker image install untested releases, which pushed
Hermetic recall below its floors. Lifting a bound is a deliberate step, measured in #60:
change the specifier in pyproject.toml and the matching entry in BOUNDS together.

Security floors keep vulnerable transitive releases out of a fresh install (#59).
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import NamedTuple

import pytest
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


class Bound(NamedTuple):
    measured: str  # the version the baseline ran on
    first_excluded: str  # the first untested release the bound must keep out


BOUNDS = {
    # Retrieval: the Hermetic floors in hermetic_thresholds.json were measured on these.
    "latticedb": Bound(measured="0.15.0", first_excluded="0.16.0"),
    "fastembed": Bound(measured="0.8.1", first_excluded="0.9.0"),
    # Generation: the Live Tier baseline ran on this major.
    "google-genai": Bound(measured="2.28.0", first_excluded="3.0.0"),
}


class SecurityFloor(NamedTuple):
    vulnerable: str  # the release pip-audit flagged
    fixed: str  # the first release without the advisories


SECURITY_FLOORS = {
    "filelock": SecurityFloor(vulnerable="4.0.11", fixed="4.3.0"),
    "pyasn1": SecurityFloor(vulnerable="0.6.4", fixed="0.6.5"),
    "certifi": SecurityFloor(vulnerable="2026.7.22", fixed="2026.10.18"),
    "setuptools": SecurityFloor(vulnerable="84.0.0", fixed="84.1.0"),
}


@pytest.fixture(scope="module")
def dependencies() -> dict[str, Requirement]:
    data = tomllib.loads(PYPROJECT.read_text())
    reqs = (Requirement(spec) for spec in data["project"]["dependencies"])
    return {req.name: req for req in reqs}


@pytest.mark.parametrize("name", sorted(BOUNDS))
def test_dependency_is_held_on_the_measured_version(
    name: str, dependencies: dict[str, Requirement]
) -> None:
    specifier = dependencies[name].specifier
    assert specifier.contains(BOUNDS[name].measured)
    assert not specifier.contains(BOUNDS[name].first_excluded)


@pytest.mark.parametrize("name", sorted(SECURITY_FLOORS))
def test_vulnerable_transitive_release_is_excluded(
    name: str, dependencies: dict[str, Requirement]
) -> None:
    assert name in dependencies, f"{name} has no security floor"
    specifier = dependencies[name].specifier
    assert not specifier.contains(SECURITY_FLOORS[name].vulnerable)
    assert specifier.contains(SECURITY_FLOORS[name].fixed)
