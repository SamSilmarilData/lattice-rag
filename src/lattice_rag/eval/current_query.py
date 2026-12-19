"""Which Gold Set query an eval is working on, for anything that labels its calls.

The eval runner sets it per query; an Eval Recording reads it to label its entries. It lives
apart from both so the runner, which Eval Jobs on the server also use, never imports the
recording.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar

_query_id: ContextVar[str | None] = ContextVar("eval_current_query_id", default=None)


@contextlib.contextmanager
def working_on(query_id: str) -> Iterator[None]:
    """Mark the calls made inside this block, in this task, as made for ``query_id``."""
    token = _query_id.set(query_id)
    try:
        yield
    finally:
        _query_id.reset(token)


def current_query_id() -> str | None:
    """The query the current task is working on; ``None`` outside an eval query."""
    return _query_id.get()
