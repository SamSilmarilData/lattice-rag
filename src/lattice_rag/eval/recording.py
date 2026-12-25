"""Eval Recording: replay what Jev and the Pinned Eval Model answered to requests an eval
has already made (#75, #76).

A recording is a JSON Lines file. Each line is one successful call, either a TypeSafe
``system_one`` call or a generated answer: its key, the response and a few allowlisted fields.
A request is replayed only when everything sent is the same: for Jev the requested model, the
full state and the full questions; for an answer the provider, model, messages, answer budget
and every other parameter. So editing a prompt, a judge question, a Route criterion or a
Chunk's text, or reordering the candidate Chunks, misses the recording and asks again, with no
version number to bump. Each call is on disk before the next one starts, so a run that stops
early continues where it stopped when it is started again.

Raw Jev responses are stored, so thresholds, the contradiction veto and score normalization
keep running in the router, guardrail and judge, which never know they are being replayed.
Only ``lattice-rag eval`` wires a recording in; the server never does.
"""

from __future__ import annotations

import hashlib
from collections.abc import AsyncGenerator, Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import IO, Any, Protocol

import msgspec
import structlog
from pydantic import BaseModel
from typesafe_sdk import ChoiceAnswer, SystemOneResponse

from lattice_rag.eval.cost import TokenEstimator
from lattice_rag.eval.current_query import current_query_id, current_sample
from lattice_rag.eval.pinned_model import PinnedModel, current_watch
from lattice_rag.eval.plan import MissingDecision, RunPlan
from lattice_rag.generation.prompt import build_messages
from lattice_rag.generation.provider_call import RateLimit
from lattice_rag.generation.resilient_synthesizer import PoolMember, ProviderOutcome
from lattice_rag.token_usage import TokenUsage
from lattice_rag.vocabulary import GenerationProvider, RecordKind

logger = structlog.get_logger(__name__)

# Bump when what a key covers changes; every older entry then misses
KEY_FORMAT = "1"

# Jev decisions redrawn per sample, as every generated answer is; judge noise is too small to sample
_SAMPLED = frozenset({RecordKind.ROUTE, RecordKind.NOUL})


EVERY_KIND = frozenset(RecordKind)


class UnresolvedRequestError(RuntimeError):
    """A request is not recorded and may not be made, or its query already needed one like that."""

    def __init__(self, kind: RecordKind) -> None:
        super().__init__(f"{kind} request is not in the Eval Recording and may not be made")


class Entry(msgspec.Struct, kw_only=True, omit_defaults=True):
    """One recorded call. These fields are the allowlist: nothing else reaches the file."""

    key: str
    kind: RecordKind
    requested_model: str
    # None when a generation provider named no model in its response
    response_model: str | None
    # Jev's answers by question, or ``{"answer": text}`` for a generated answer
    response: dict[str, Any]
    # Tokens in the provider's terms; empty when it reported none
    usage: dict[str, int | None]
    time: str
    latency_ms: float
    sample: int | None = None
    query_id: str | None = None
    # Generated answers only: who answered, and everything the call sent
    provider: GenerationProvider | None = None
    request: dict[str, Any] | None = None
    finish_reason: str | None = None
    # Cut off by the answer budget. Users would get this answer too, so it is replayed
    truncated: bool = False
    rate_limit: RateLimit | None = None
    system_fingerprint: str | None = None


def new_recording_path(path: Path, now: datetime) -> Path:
    """Where a run that ignores ``path`` records: ``path`` itself if there is nothing there,
    else an unused name beside it, stamped with ``now``."""
    stem = f"{path.stem}-{now:%Y%m%dT%H%M%SZ}"
    fresh, n = path, 1
    while fresh.exists():
        fresh = path.with_name(f"{stem}{f'-{n}' if n > 1 else ''}{path.suffix}")
        n += 1
    return fresh


def lines_of(path: Path, sha256: str) -> int | None:
    """How many of the first lines of ``path`` are exactly the file that hashed to ``sha256``;
    ``None`` when it does not start with that file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for number, line in enumerate(f, start=1):
            digest.update(line)
            if digest.hexdigest() == sha256:
                return number
    return None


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
    """The key of a Jev request."""
    return _hashed(
        {
            "kind": kind.value,
            "model": model,
            "state": state,
            "questions": {name: _wire(q) for name, q in questions.items()},
            "sample": sample,
        }
    )


def generation_key(provider: GenerationProvider, request: Mapping[str, Any], sample: int) -> str:
    """The key of a generation request; ``request`` is everything its adapter sends."""
    return _hashed(
        {
            "kind": RecordKind.GENERATION.value,
            "provider": provider.value,
            "request": request,
            "sample": sample,
        }
    )


def prompt_key(
    query: str,
    context_chunks: list[dict[str, Any]],
    graph_context: dict[str, Any] | None,
    max_tokens: int | None,
) -> str:
    """A hash of what any model would be sent for this query, whichever provider it goes to."""
    messages = build_messages(query, context_chunks, graph_context)
    return _hashed({"system": messages.system, "user": messages.user, "max_tokens": max_tokens})


def _hashed(request: dict[str, Any]) -> str:
    """SHA-256 over the canonical JSON of everything sent, prefixed with the key format."""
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

    def __init__(self, path: str | Path, *, may_call: frozenset[RecordKind] = EVERY_KIND) -> None:
        """Load ``path`` if it exists.

        ``may_call`` holds the kinds of request that may be sent when they are not recorded;
        any other missing request is unresolved. A recording opened with none never writes.

        Raises:
            ValueError: A line other than the last is not a valid entry. The file is left
                as it is: dropping a recorded call would pay for it again unnoticed.
        """
        self.path = Path(path)
        self.may_call = may_call
        self.plan: RunPlan | None = None
        self._entries: dict[str, Entry] = {}
        # Keys the file holds two different responses to. :meth:`record` never writes a key
        # twice, so the file was put together from two, or two runs wrote to it at once
        self.contradicted: set[str] = set()
        self._file: IO[bytes] | None = None
        self._load()

    @classmethod
    def standing_in(cls, entries: Iterable[Entry]) -> EvalRecording:
        """A recording of ``entries`` in memory: it makes no calls and writes no file."""
        recording = cls(Path("(in memory)"), may_call=frozenset())
        recording._entries = {e.key: e for e in entries}
        return recording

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
                    if not self.may_call:
                        return
                    with self.path.open("r+b") as f:
                        f.truncate(offset)
                    return
                # The first value recorded for a key wins
                first = self._entries.setdefault(entry.key, entry)
                if first.response != entry.response:
                    self.contradicted.add(entry.key)
            offset += len(line)
        if data and not data.endswith(b"\n") and self.may_call:
            # A whole last entry without its newline: end the line before appending
            with self.path.open("ab") as f:
                f.write(b"\n")

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, key: str) -> Entry | None:
        """The recorded entry for ``key``, if any."""
        return self._entries.get(key)

    def entries(self, keys: Collection[str]) -> list[Entry]:
        """The recorded entries for ``keys``, in the order they were made."""
        return [entry for key, entry in self._entries.items() if key in keys]

    @contextmanager
    def replay_only(self) -> Iterator[None]:
        """Make no call inside this block, whatever ``may_call`` allows outside it."""
        allowed, self.may_call = self.may_call, frozenset()
        try:
            yield
        finally:
            self.may_call = allowed

    @contextmanager
    def planning(self, plan: RunPlan) -> Iterator[None]:
        """Make no call inside this block: ``plan`` notes each missing request and stands in
        for its response."""
        self.plan = plan
        try:
            with self.replay_only():
                yield
        finally:
            self.plan = None

    def replay(self, key: str, kind: RecordKind) -> Entry | None:
        """The recorded entry for ``key``, or ``None`` when the caller is to make the call.

        Raises:
            UnresolvedRequestError: The request is not recorded and ``kind`` may not be
                called. The running query's watch notes it, and every later request of that
                query raises too: it was built without the missing answer.
        """
        watch = current_watch()
        if watch is not None and watch.unresolved is not None:
            raise UnresolvedRequestError(watch.unresolved)
        recorded = self.lookup(key)
        if recorded is None and kind not in self.may_call:
            if watch is not None:
                watch.unresolved = kind
            raise UnresolvedRequestError(kind)
        return recorded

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
        self, client: SystemOneClient | None, kind: RecordKind, *, model: str
    ) -> RecordingTypeSafeClient:
        """A TypeSafe client for ``kind``'s caller that replays this recording before
        asking ``client``. ``model`` is the requested model, sent with every call. Without a
        ``client`` (no key), ``kind`` must be outside :attr:`may_call`."""
        return RecordingTypeSafeClient(self, client, kind, model=model)

    def pool_member(self, pinned: PinnedModel) -> PoolMember:
        """``pinned`` as the one Model Pool member, replaying this recording before asking it."""
        return PoolMember(pinned.provider, pinned.model, RecordingGenerationClient(self, pinned))

    def answered_queries(
        self, provider: GenerationProvider, model: str
    ) -> frozenset[tuple[int, str]]:
        """The Samples and Gold Set ids with a recorded answer from this model.

        Their prompts may have changed since, so they may, but need not, be asked again.
        """
        return frozenset(
            (e.sample or 0, e.query_id)
            for e in self._answers_of(provider, model)
            if e.query_id is not None
        )

    def _answers_of(self, provider: GenerationProvider, model: str) -> Iterator[Entry]:
        """The recorded answers from one model, in the order they were made."""
        return (
            e
            for e in self._entries.values()
            if (e.provider, e.requested_model) == (provider, model)
        )

    def token_estimator(self, provider: GenerationProvider, model: str) -> TokenEstimator:
        """An estimator fitted to what this recording's answers from the model cost."""
        return TokenEstimator(
            (e.request, msgspec.convert(e.usage, TokenUsage))
            for e in self._answers_of(provider, model)
            if e.request is not None
        )

    def requests_left(self, provider: GenerationProvider, model: str) -> tuple[int, str] | None:
        """How many requests the model's provider last said were left, and when it said so;
        ``None`` when no recorded answer says."""
        said = [
            (e.time, e.rate_limit.remaining_requests)
            for e in self._answers_of(provider, model)
            if e.rate_limit is not None and e.rate_limit.remaining_requests is not None
        ]
        if not said:
            return None
        # Entries are in the order they were made, so of two in one second the last is newer
        when, left = said[-1]
        return left, when


class RecordingTypeSafeClient:
    """``system_one`` that answers from the recording, else asks Jev and records the answer.

    Failed calls raise as before and are not recorded, nor are responses that leave a
    question unanswered. Closing it closes the wrapped client.
    """

    def __init__(
        self,
        recording: EvalRecording,
        client: SystemOneClient | None,
        kind: RecordKind,
        *,
        model: str,
    ) -> None:
        self._recording = recording
        self._client = client
        self.kind = kind
        self.model = model

    async def system_one(
        self, state: Any, questions: Mapping[str, Any], *, model: str | None = None
    ) -> SystemOneResponse:
        requested = model or self.model
        sample = current_sample() if self.kind in _SAMPLED else None
        key = request_key(self.kind, requested, state, questions, sample)
        plan = self._recording.plan
        if plan is not None and self._recording.lookup(key) is None:
            assumed = plan.decide(self.kind, questions)
            if assumed is not None:
                sent = {name: _wire(q) for name, q in questions.items()}
                query_id = current_query_id() or ""
                plan.note_decision(
                    MissingDecision(query_id, self.kind, key, requested, state, sent)
                )
                return assumed
        recorded = self._recording.replay(key, self.kind)
        if recorded is not None:
            self._used(key)
            return recorded_response(recorded)

        if self._client is None:
            raise UnresolvedRequestError(self.kind)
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
                sample=sample,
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
        self._used(key)
        return response

    def _used(self, key: str) -> None:
        """Tell the running query's watch which recorded judgment its scores come from, or
        which decision its prompt does."""
        if (watch := current_watch()) is None:
            return
        if self.kind is RecordKind.JUDGMENT:
            watch.judgment_key = key
        elif key not in watch.decision_keys:  # a retried query needs the same ones again
            watch.decision_keys.append(key)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()


class RecordingGenerationClient:
    """Provider-adapter shape that answers from the recording, else asks the Pinned Eval Model
    and records its answer.

    It wraps the pinned model from outside, so a replayed answer waits for no pacing. Failed
    calls raise as before and are not recorded, nor are answers without text: the Resilient
    Synthesizer counts both as failures, so neither is a result to replay.
    """

    def __init__(self, recording: EvalRecording, pinned: PinnedModel) -> None:
        self._recording = recording
        self._pinned = pinned

    async def synthesize(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        outcome: ProviderOutcome | None = None,
    ) -> str:
        """The recorded answer to this exact request, or a fresh one.

        ``outcome`` gets a fresh call's facts. A replayed answer reports there only whether
        it was cut off: it spent nothing, and what it saved goes to the pinned model's watch.
        """
        pinned = self._pinned
        outcome = outcome if outcome is not None else ProviderOutcome()
        request = pinned.client.generation_request(
            query, context_chunks, graph_context, max_tokens=max_tokens
        )
        sample = current_sample()
        key = generation_key(pinned.provider, request, sample)
        if (watch := current_watch()) is not None:
            watch.prompt_key = prompt_key(query, context_chunks, graph_context, max_tokens)
        plan = self._recording.plan
        if plan is not None and self._recording.lookup(key) is None:
            plan.note_request(key)
            return plan.answer(request)
        recorded = self._recording.replay(key, RecordKind.GENERATION)
        if recorded is not None:
            outcome.truncated = recorded.truncated
            saved = msgspec.convert(recorded.usage, TokenUsage) if recorded.usage else None
            pinned.answered(key, replayed=True, saved=saved)
            return str(recorded.response["answer"])

        answer = await pinned.synthesize(
            query, context_chunks, graph_context, max_tokens=max_tokens, outcome=outcome
        )
        if not answer.strip():
            return answer
        pinned.answered(key, replayed=False)
        self._recording.record(
            Entry(
                key=key,
                kind=RecordKind.GENERATION,
                sample=sample,
                query_id=current_query_id(),
                provider=pinned.provider,
                requested_model=pinned.model,
                response_model=outcome.response_model,
                request=request,
                response={"answer": answer},
                usage=msgspec.to_builtins(outcome.usage) if outcome.usage else {},
                finish_reason=outcome.finish_reason,
                truncated=outcome.truncated,
                rate_limit=outcome.rate_limit,
                system_fingerprint=outcome.system_fingerprint,
                time=datetime.now(UTC).isoformat(timespec="seconds"),
                latency_ms=round(pinned.last_latency_ms, 1),
            )
        )
        return answer

    async def stream(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        outcome: ProviderOutcome | None = None,
    ) -> AsyncGenerator[str, None]:
        """The whole answer as one chunk, as :meth:`PinnedModel.stream` gives it."""
        yield await self.synthesize(
            query, context_chunks, graph_context, max_tokens=max_tokens, outcome=outcome
        )


def recorded_response(entry: Entry) -> SystemOneResponse:
    """What Jev answered to a recorded Route, Noul or judgment request."""
    body = {"model": entry.response_model, "usage": entry.usage, "answers": entry.response}
    return SystemOneResponse.model_validate_json(msgspec.json.encode(body))
