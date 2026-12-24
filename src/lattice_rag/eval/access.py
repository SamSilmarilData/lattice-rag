"""Which recording an eval run uses, and which calls and keys it may use (#77).

``lattice-rag eval`` decides this before any paid call: a run that would need a key it does
not have is refused, not degraded.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from lattice_rag.eval.recording import EVERY_KIND, EvalRecording, new_recording_path
from lattice_rag.eval.runner import unresolved_lines
from lattice_rag.vocabulary import RecordKind

if TYPE_CHECKING:
    from lattice_rag.api.dtos import EvalRunResponse
    from lattice_rag.eval.gate import Baseline


class RunRefusedError(ValueError):
    """The run may not start: a missing key, or a recording it cannot use."""


class ReplayMode(StrEnum):
    """How a run uses its Eval Recording (``--replay``)."""

    AUTO = "auto"
    ONLY = "only"
    REFRESH = "refresh"


@dataclass(frozen=True)
class RunAccess:
    """The opened recording of a run, and the keys the environment lacks."""

    recording: EvalRecording
    missing_jev: list[str]
    missing_model: list[str]
    # Replay without calls first, to see whether the recording leaves anything to ask
    check_first: bool
    # Where estimates come from: the run's recording, or the one a planned refresh ignores
    history: EvalRecording

    async def evaluate(
        self, run: Callable[[], Awaitable[list[EvalRunResponse]]], say: Callable[[str], None]
    ) -> list[EvalRunResponse]:
        """``run()``, one report per Sample, after a pass without calls when a key is missing.

        Raises:
            RunRefusedError: The recording lacks a request that needs a missing key.
        """
        if not self.check_first:
            return await run()
        say(
            f"{', '.join(self.missing_jev + self.missing_model)} not set: replaying first, "
            "without calls, to see whether the recording leaves anything that needs it\n"
        )
        with self.recording.replay_only():
            replayed = await run()
        unresolved = [u for report in replayed for u in report.unresolved]
        if not unresolved:
            return replayed
        # Only a missing judgment is sure to need no answer: a new decision can change the
        # prompt, and finding out would already be a paid call. A new answer is judged anew
        only_judging = all(u.kind is RecordKind.JUDGMENT for u in unresolved)
        needed = self.missing_jev if only_judging else self.missing_jev + self.missing_model
        if needed:
            lines = [
                f"sample {report.sample}, {line}" if report.sample else line
                for report in replayed
                for line in unresolved_lines(report)
            ]
            raise _keys_missing(needed, "; ".join(["not recorded", *lines]))
        return await run()


def open_recording(
    path: Path,
    mode: ReplayMode,
    *,
    missing_jev: Iterable[str],
    missing_model: Iterable[str],
    now: datetime,
    planning: bool = False,
) -> RunAccess:
    """Open the recording a run in ``mode`` uses, allowing only the calls it has keys for.

    ``missing_jev`` and ``missing_model`` name the absent credentials of Jev and of the Pinned
    Eval Model. ``planning`` opens it for a run plan, which makes no calls and needs no keys.

    Raises:
        RunRefusedError: The mode needs a missing key or recording, or the file is malformed.
    """
    no_jev, no_model = list(missing_jev), list(missing_model)
    ignored = path
    if mode is ReplayMode.ONLY and not path.exists():
        raise RunRefusedError(f"There is no Eval Recording at {path} to replay.")
    if mode is ReplayMode.REFRESH:
        if (no_jev or no_model) and not planning:
            raise _keys_missing(no_jev + no_model, "--replay refresh asks for everything again")
        path = new_recording_path(path, now)
    # A kind without its key is never called, so a missing request of it is unresolved
    # instead of falling back to an unverified Route or unchecked Chunks
    may_call = frozenset[RecordKind]() if planning or mode is ReplayMode.ONLY else EVERY_KIND
    if no_jev:
        may_call &= {RecordKind.GENERATION}
    if no_model:
        may_call -= {RecordKind.GENERATION}
    try:
        recording = EvalRecording(path, may_call=may_call)
        history = recording
        if planning and mode is ReplayMode.REFRESH:
            history = EvalRecording(ignored, may_call=frozenset())
    except ValueError as e:
        raise RunRefusedError(str(e)) from e
    # Without every key, `auto` first has to see what the recording leaves to ask
    check_first = mode is ReplayMode.AUTO and bool(no_jev or no_model) and not planning
    if check_first and not len(recording):
        raise _keys_missing(no_jev + no_model, f"nothing is recorded in {path}")
    return RunAccess(recording, no_jev, no_model, check_first, history)


def missing_answers_warning(
    recording: EvalRecording,
    baseline: Baseline,
    kernel_class: str | None,
    query_ids: Iterable[str],
    samples: int,
    *,
    mode: ReplayMode,
    planning: bool,
) -> str | None:
    """What to tell the user when the recording lacks answers the baseline was measured from:
    the run would pay for them, and score new draws of queries that did not change.

    ``None`` when it lacks none, or when they are another model's than the run's.
    """
    sampled = baseline.sampled
    if sampled is None or baseline.pinned_model != sampled.pinned_model:
        return None
    # A class the baseline does not cover shares most requests with the measured one
    measured = next(iter(sampled.requests.values()), {})
    sent = sampled.requests.get(kernel_class or "", measured)
    keys = [k for q in query_ids if q in sent for k in sent[q].generation[:samples] if k]
    missing = sum(recording.lookup(k) is None for k in keys)
    if not missing:
        return None
    ref = sampled.recording
    how = (
        f"a copy of {ref.file}, the recording it was measured from"
        if ref.published is None
        else "a copy of what `lattice-rag fetch-recording` downloads"
    )
    if mode is ReplayMode.ONLY:
        effect = "This run makes no calls: a query that needs one of them stays unresolved."
    else:
        asks = "would ask" if planning else "asks"
        effect = (
            f"This run {asks} for them again, so queries that did not change can score otherwise. "
            "For fresh answers, ignore this."
        )
    return (
        f"Warning: {recording.path} lacks {missing} of the {len(keys)} answers the baseline was "
        f"measured from. {effect} To replay them, run on {how}."
    )


def _keys_missing(names: list[str], why: str) -> RunRefusedError:
    return RunRefusedError(
        f"This run needs {', '.join(names)}: {why}. Set it in the environment or .env (in "
        "CI, as a repository secret). Refusing to run a skipped or degraded evaluation."
    )
