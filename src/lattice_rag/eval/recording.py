"""Eval Recording: replay Jev's answers to requests an eval has already made (#75).

A recording is a JSON Lines file. Each line is one successful TypeSafe ``system_one`` call:
its key, the raw response and a few allowlisted fields. A request is replayed only when
everything sent is the same: the requested model, the full state and the full questions.
So editing a judge question, a Route criterion or a Chunk's text, or reordering the candidate
Chunks, misses the recording and asks Jev again, with no version number to bump.

Raw responses are stored, so thresholds, the contradiction veto and score normalization keep
running in the router, guardrail and judge, which never know they are being replayed. Only
``lattice-rag eval`` wires a recording in; the server never does.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from time import perf_counter
from typing import IO, Any, Protocol

import msgspec
import structlog
from pydantic import BaseModel
from typesafe_sdk import ChoiceAnswer, SystemOneResponse

from lattice_rag.eval.current_query import current_query_id

logger = structlog.get_logger(__name__)

# Bump when what a key covers changes; every older entry then misses
KEY_FORMAT = "1"
# Route and Noul entries are sample 0 until samples are drawn (#79)
SAMPLE = 0


class RecordKind(StrEnum):
    """Which caller's request an entry answers."""

    ROUTE = "route"
    NOUL = "noul"
    JUDGMENT = "judgment"


# Route and Noul decisions are redrawn per sample; judge noise is too small to sample
_SAMPLED = frozenset({RecordKind.ROUTE, RecordKind.NOUL})


class Entry(msgspec.Struct, kw_only=True, omit_defaults=True):
    """One recorded call. These fields are the allowlist: nothing else reaches the file."""

    key: str
    kind: RecordKind
    requested_model: str
    response_model: str
    response: dict[str, Any]
    usage: dict[str, int | None]
    time: str
    latency_ms: float
    sample: int | None = None
    query_id: str | None = None


class SystemOneClient(Protocol):
    """The part of ``AsyncTypeSafeClient`` the router, guardrail and judge use."""

    async def system_one(
        self, state: Any, questions: Mapping[str, Any], *, model: str | None = None
    ) -> SystemOneResponse: ...

    async def aclose(self) -> None: ...


def _wire(question: Any) -> Any:
    """A question as it is sent: SDK objects drop their unset fields, as on the wire."""
    return question.model_dump(mode="json") if isinstance(question, BaseModel) else question


def request_key(
    kind: RecordKind,
    model: str,
    state: Any,
    questions: Mapping[str, Any],
    sample: int | None,
) -> str:
    """SHA-256 over the canonical JSON of everything sent, prefixed with the key format."""
    request = {
        "kind": kind.value,
        "model": model,
        "state": state,
        "questions": {name: _wire(q) for name, q in questions.items()},
        "sample": sample,
    }
    canonical = msgspec.json.encode(request, order="sorted")
    return f"v{KEY_FORMAT}:{hashlib.sha256(canonical).hexdigest()}"


def answers_every_question(response: SystemOneResponse, questions: Mapping[str, Any]) -> bool:
    """Whether every question got an answer of its own type, and each Choice one of its labels.

    A response that fails this makes the router fall back to an unverified Route and the
    judge fail the query, so it is no result to replay. A Noul response missing a Chunk's
    answer is refused too, although the guardrail just drops that Chunk: replaying only
    complete responses keeps one rule for every kind.
    """
    for name, question in questions.items():
        wire = _wire(question)
        answer = response.answers.get(name)
        if answer is None or answer.type != wire.get("type"):
            return False
        # A choice is read as the router reads it: folded, against the labels as written
        if (
            isinstance(answer, ChoiceAnswer)
            and answer.choice.strip().lower() not in wire["criteria"]
        ):
            return False
    return True


class EvalRecording:
    """A recording on disk: look a request up, or record a successful response to it."""

    def __init__(self, path: str | Path) -> None:
        """Load ``path`` if it exists.

        Raises:
            ValueError: A line other than the last is not a valid entry. The file is left
                as it is: dropping a recorded call would pay for it again unnoticed.
        """
        self.path = Path(path)
        self._entries: dict[str, Entry] = {}
        self._file: IO[bytes] | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        decoder = msgspec.json.Decoder(Entry)
        lines = data.splitlines(keepends=True)
        offset = 0
        for number, line in enumerate(lines, start=1):
            if line.strip():
                try:
                    entry = decoder.decode(line)
                except msgspec.DecodeError as e:
                    if number < len(lines):
                        raise ValueError(
                            f"Eval Recording {self.path} is malformed at line {number}"
                        ) from e
                    # An interrupted write: drop it so the next entry starts a clean line
                    logger.warning("eval_recording_truncated_last_line", path=str(self.path))
                    with self.path.open("r+b") as f:
                        f.truncate(offset)
                    return
                # The first value recorded for a key wins
                self._entries.setdefault(entry.key, entry)
            offset += len(line)
        if data and not data.endswith(b"\n"):
            # A whole last entry without its newline: end the line before appending
            with self.path.open("ab") as f:
                f.write(b"\n")

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, key: str) -> Entry | None:
        """The recorded entry for ``key``, if any."""
        return self._entries.get(key)

    def record(self, entry: Entry) -> None:
        """Append ``entry`` and flush, unless its key already has a value (the first wins)."""
        if entry.key in self._entries:
            return
        self._entries[entry.key] = entry
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("ab")
        self._file.write(msgspec.json.encode(entry) + b"\n")
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def typesafe_client(
        self, client: SystemOneClient, kind: RecordKind, *, model: str
    ) -> RecordingTypeSafeClient:
        """A TypeSafe client for ``kind``'s caller that replays this recording before
        asking ``client``. ``model`` is the requested model, sent with every call."""
        return RecordingTypeSafeClient(self, client, kind, model=model)


class RecordingTypeSafeClient:
    """``system_one`` that answers from the recording, else asks Jev and records the answer.

    Failed calls raise as before and are not recorded, nor are responses that leave a
    question unanswered. Closing it closes the wrapped client.
    """

    def __init__(
        self,
        recording: EvalRecording,
        client: SystemOneClient,
        kind: RecordKind,
        *,
        model: str,
    ) -> None:
        self._recording = recording
        self._client = client
        self.kind = kind
        self.model = model
        self.sample = SAMPLE if kind in _SAMPLED else None

    async def system_one(
        self, state: Any, questions: Mapping[str, Any], *, model: str | None = None
    ) -> SystemOneResponse:
        requested = model or self.model
        key = request_key(self.kind, requested, state, questions, self.sample)
        recorded = self._recording.lookup(key)
        if recorded is not None:
            return _response_of(recorded)

        started = perf_counter()
        response = await self._client.system_one(state=state, questions=questions, model=requested)
        latency_ms = (perf_counter() - started) * 1000
        if not answers_every_question(response, questions):
            logger.warning("eval_recording_incomplete_response_not_recorded", kind=self.kind)
            return response
        self._recording.record(
            Entry(
                key=key,
                kind=self.kind,
                sample=self.sample,
                query_id=current_query_id(),
                requested_model=requested,
                response_model=response.model,
                response=response.model_dump(mode="json")["answers"],
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
                time=datetime.now(UTC).isoformat(timespec="seconds"),
                latency_ms=round(latency_ms, 1),
            )
        )
        return response

    async def aclose(self) -> None:
        await self._client.aclose()


def _response_of(entry: Entry) -> SystemOneResponse:
    body = {"model": entry.response_model, "usage": entry.usage, "answers": entry.response}
    return SystemOneResponse.model_validate_json(msgspec.json.encode(body))
