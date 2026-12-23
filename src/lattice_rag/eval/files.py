"""Writing files so that they never exist half written."""

from __future__ import annotations

import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def staged(content: bytes, target: Path) -> Iterator[Path]:
    """A complete temporary file with ``content`` beside ``target``, for the caller to move there
    in one step (``os.replace``, or ``os.link`` to refuse a file that is there). It has the mode
    of the file it is to replace, and is removed at the end unless it was moved.

    Raises:
        OSError: It cannot be written.
    """
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as part:
        path = Path(part.name)
        try:
            part.write(content)
            part.close()
            # A temporary file is private to its owner
            path.chmod(stat.S_IMODE(target.stat().st_mode) if target.exists() else 0o644)
            yield path
        finally:
            path.unlink(missing_ok=True)
