"""Which Gold Set query and Sample an eval is working on, for anything that labels its calls.

The eval runner sets both per query; an Eval Recording reads them to key and label its
entries. It lives apart from both so the runner, which Eval Jobs on the server also use, never
imports the recording.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar

_query_id: ContextVar[str | None] = ContextVar("eval_current_query_id", default=None)
_sample: ContextVar[int] = ContextVar("eval_current_sample", default=0)


@contextlib.contextmanager
def working_on(query_id: str, sample: int = 0) -> Iterator[None]:
    """Mark the calls made inside this block, in this task, as made for ``query_id`` in
    ``sample``."""
    query_token = _query_id.set(query_id)
    sample_token = _sample.set(sample)
    try:
        yield
    finally:
        _sample.reset(sample_token)
        _query_id.reset(query_token)


def current_query_id() -> str | None:
    """The query the current task is working on; ``None`` outside an eval query."""
    return _query_id.get()


def current_sample() -> int:
    """The Sample the current task is drawing; 0 outside an eval query."""
    return _sample.get()
