from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Give each unit test its own LatticeDB file.

    Without it, a test that boots the app opens the ``LATTICEDB_PATH`` from ``.env``, the
    developer's real database, and tests running in parallel fight over its lock. A test
    that sets ``LATTICEDB_PATH`` itself still wins: its ``setenv`` runs after this one.
    """
    monkeypatch.setenv("LATTICEDB_PATH", str(tmp_path / "unit.db"))
