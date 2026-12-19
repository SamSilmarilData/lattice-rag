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

import contextlib
import hashlib
import time
from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import IO, Any, Protocol

import msgspec
import structlog
from pydantic import BaseModel
from typesafe_sdk import Choice, SystemOneResponse
from typesafe_sdk.constants import DEFAULT_MODEL, DEFAULT_MODEL_ENV

logger = structlog.get_logger(__name__)

# Bump when what a key covers changes; every older entry then misses
KEY_FORMAT = "1"
# Every Route and Noul entry is sample 0 until samples are drawn (#71 §4)
DEFAULT_SAMPLE = 0

# The Gold Set query whose calls are being made; set by the eval runner per query
_current_query_id: ContextVar[str | None] = ContextVar("eval_recording_query_id", default=None)


@contextlib.contextmanager
def query_scope(query_id: str) -> Iterator[None]:
    """Label the calls made inside this block, in this task, with ``query_id``."""
    token = _current_query_id.set(query_id)
    try:
        yield
    finally:
        _current_query_id.reset(token)


def requested_jev_model(environ: Mapping[str, str]) -> str:
    """The Jev model a client built without ``model=`` requests, resolved as the SDK does."""
    return environ.get(DEFAULT_MODEL_ENV, "").strip() or DEFAULT_MODEL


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

    A response that fails this makes its caller fall back (an unverified Route, a judge
    error), so it is not a result to replay.
    """
    for name, question in questions.items():
        wire = _wire(question)
        answer = response.answers.get(name)
        if answer is None or answer.type != wire.get("type"):
            return False
        if isinstance(question, Choice) or wire.get("type") == "choice":
            labels = {str(label).strip().lower() for label in wire.get("criteria", {})}
            if str(getattr(answer, "choice", "")).strip().lower() not in labels:
                return False
    return True


class EvalRecording:
    """A recording on disk: look a request up, or record a successful response to it."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._entries: dict[str, Entry] = {}
        self._file: IO[bytes] | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        good_end = 0
        lines = data.split(b"\n")
        decoder = msgspec.json.Decoder(Entry)
        for number, line in enumerate(lines, start=1):
            is_last = number == len(lines)
            if not line.strip():
                good_end += len(line) + (0 if is_last else 1)
                continue
            try:
                entry = decoder.decode(line)
            except msgspec.DecodeError as e:
                if is_last:
                    # An interrupted write: drop it so the next entry starts a clean line
                    logger.warning("eval_recording_truncated_last_line", path=str(self.path))
                    break
                raise ValueError(f"Eval Recording {self.path} is malformed at line {number}") from e
            # The first value recorded for a key wins
            self._entries.setdefault(entry.key, entry)
            good_end += len(line) + (0 if is_last else 1)
        if good_end < len(data):
            with self.path.open("r+b") as f:
                f.truncate(good_end)
        elif data and not data.endswith(b"\n"):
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
        self,
        client: SystemOneClient,
        kind: RecordKind,
        *,
        model: str,
        sample: int = DEFAULT_SAMPLE,
    ) -> RecordingTypeSafeClient:
        """A TypeSafe client for ``kind``'s caller that replays this recording before
        asking ``client``. ``model`` is the requested model, sent with every call."""
        return RecordingTypeSafeClient(self, client, kind, model=model, sample=sample)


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
        sample: int,
    ) -> None:
        self._recording = recording
        self._client = client
        self.kind = kind
        self.model = model
        self.sample = sample if kind in _SAMPLED else None

    async def system_one(
        self, state: Any, questions: Mapping[str, Any], *, model: str | None = None, **_: Any
    ) -> SystemOneResponse:
        requested = model or self.model
        key = request_key(self.kind, requested, state, questions, self.sample)
        recorded = self._recording.lookup(key)
        if recorded is not None:
            return _response_of(recorded)

        started = time.perf_counter()
        response = await self._client.system_one(state=state, questions=questions, model=requested)
        latency_ms = (time.perf_counter() - started) * 1000
        if not answers_every_question(response, questions):
            logger.warning("eval_recording_incomplete_response_not_recorded", kind=self.kind)
            return response
        dumped = response.model_dump(mode="json")
        self._recording.record(
            Entry(
                key=key,
                kind=self.kind,
                sample=self.sample,
                query_id=_current_query_id.get(),
                requested_model=requested,
                response_model=str(dumped.get("model", "")),
                response=dict(dumped.get("answers", {})),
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
