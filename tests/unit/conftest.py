from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any

import pytest


def _is_this_machine(host: str | bytes | None) -> bool:
    name = host.decode() if isinstance(host, bytes) else host
    if name is None or name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


@contextmanager
def outside_network_refused() -> Iterator[None]:
    """Refuse name lookups and connections that leave the machine, then fail if any was tried.

    Refusing alone is not enough: the code under test may swallow the error, as the Model Pool
    does when it falls through to the FAQ. Not covered: subprocesses, native code that opens
    its own sockets, and datagrams sent without connecting.
    """
    refused: list[str] = []

    def refuse_outside(call: Callable[..., Any], host: str | bytes | None) -> None:
        if not _is_this_machine(host):
            refused.append(f"{call.__name__}({host!r})")
            raise ConnectionRefusedError(f"unit tests make no network connections: {host!r}")

    def guard_lookup(lookup: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(lookup)
        def guarded(host: str | bytes | None, *args: Any, **kwargs: Any) -> Any:
            refuse_outside(lookup, host)
            return lookup(host, *args, **kwargs)

        return guarded

    def guard_connect(connect: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(connect)
        def guarded(self: socket.socket, address: Any) -> Any:
            if self.family in (socket.AF_INET, socket.AF_INET6):
                refuse_outside(connect, address[0])
            return connect(self, address)

        return guarded

    with pytest.MonkeyPatch.context() as patch:
        for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
            patch.setattr(socket, name, guard_lookup(getattr(socket, name)))
        for name in ("connect", "connect_ex"):
            patch.setattr(socket.socket, name, guard_connect(getattr(socket.socket, name)))
        yield
    if refused:
        pytest.fail(
            f"tried to leave the machine: {', '.join(dict.fromkeys(refused))}. "
            "Unit tests make no network connections: pass a fake client or Model Pool",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def no_outside_network() -> Iterator[None]:
    """Fail any unit test that tries to reach another machine, in its fixtures or its body."""
    with outside_network_refused():
        yield


@pytest.fixture(autouse=True)
def isolated_storage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Give each unit test its own LatticeDB file and an in-process Redis.

    Without it, a test that boots the app uses the ``LATTICEDB_PATH`` and ``REDIS_URL`` from
    ``.env``: the developer's real database, whose lock parallel tests fight over, and their
    real Redis. A test that sets either itself still wins: its ``setenv`` runs after this one.
    """
    monkeypatch.setenv("LATTICEDB_PATH", str(tmp_path / "unit.db"))
    monkeypatch.setenv("REDIS_URL", "embedded")
