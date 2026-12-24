"""Filling the Decision Ledger with the decisions Prompt Drift lacked, on any CPU (#84).

``lattice-rag drift --output`` lists every Route and Noul decision that a checkout needs and the
ledger lacks, as complete requests. This asks Jev for them, so the machine that needs them and
the one with the key can have different CPUs.

The list can come from a pull request, so from anyone, and it is asked with the maintainer's key.
Every request must therefore pass :func:`read_missing` before the first one is sent. What bounds
the cost is the size of the file. What it can do to the ledger is add entries nobody looks up:
an entry's key is the hash of what was really asked. The hash does not cover the order, so the
request must have the order that the router or guardrail gives it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import msgspec
from typesafe_sdk import TypeSafeBadRequestError, TypeSafeUnprocessableEntityError

from lattice_rag.eval.files import staged
from lattice_rag.eval.gate import load_baseline
from lattice_rag.eval.gold_set import GoldSet
from lattice_rag.eval.ledger import (
    DecisionLedger,
    LedgerEntry,
    LedgerError,
    ledger_beside,
    ledger_entry,
    load_ledger_of,
)
from lattice_rag.eval.recording import SystemOneClient, answers_every_question, request_key
from lattice_rag.routing.router import ROUTE_GUIDES
from lattice_rag.security import sanitize_error_detail
from lattice_rag.vocabulary import RecordKind, Route

# Three times what the Gold Set could need: 83 Route and 83 Noul requests with 12 Chunks each,
# all as long as the 12 longest, come to 1.4 MB. A token is at least one byte, so a full file is
# at most 4.2 million input tokens
MAX_BYTES: Final = 4 * 1024 * 1024


class FillError(ValueError):
    """The decisions cannot be filled in. Nothing was asked."""


class _IncompleteAnswerError(Exception):
    """Jev did not answer every question."""


# These say nothing about the next request, unlike a wrong key, a rate limit or an outage
_ABOUT_THE_REQUEST: Final = (
    _IncompleteAnswerError,
    TypeSafeBadRequestError,
    TypeSafeUnprocessableEntityError,
)


class _NoulQuestion(msgspec.Struct, frozen=True, forbid_unknown_fields=True, tag="noul"):
    """The guardrail's question about one Chunk, as it is sent."""

    instructions: str


class _RouteQuestion(msgspec.Struct, frozen=True, forbid_unknown_fields=True, tag="choice"):
    """The router's question, as it is sent."""

    instructions: str
    criteria: dict[Route, str]


class Request(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """A ``MissingDecision``, held to what the router and the guardrail send."""

    query_id: str
    kind: Literal["route", "noul"]
    key: str
    model: str
    state: dict[str, str]
    questions: dict[str, _NoulQuestion | _RouteQuestion]

    def wire_questions(self) -> dict[str, dict[str, object]]:
        """The questions as they are sent."""
        return {name: msgspec.to_builtins(q) for name, q in self.questions.items()}

    def problem(self, asked: str | None, model: str) -> str | None:
        """Why it is not a request to send, if so. ``asked`` is the Gold Set's text for its
        query, and ``model`` the Jev model of this checkout."""
        if asked is None or self.state.get("query") != asked:
            return "it is not about a query of this Gold Set"
        if self.model != model:
            return f"it asks another model than this checkout's {model}"
        texts = ["query"]
        shape: list[tuple[str, type]] = [("route", _RouteQuestion)]
        if self.kind == "noul":
            chunks = range(len(self.state) - 1)
            texts += [f"chunk_{i}" for i in chunks]
            shape = [(f"relevant_{i}", _NoulQuestion) for i in chunks]
        asks = [(name, type(q)) for name, q in self.questions.items()]
        routes = [
            list(q.criteria) for q in self.questions.values() if isinstance(q, _RouteQuestion)
        ]
        in_order = all(r == list(ROUTE_GUIDES) for r in routes)
        if not shape or list(self.state) != texts or asks != shape or not in_order:
            return f"its texts or questions, or their order, are not those of a {self.kind} request"
        kind = RecordKind(self.kind)
        # Both kinds are drawn per Sample, and the ledger holds Sample 0
        if self.key != request_key(kind, self.model, self.state, self.wire_questions(), 0):
            return "its key is not the hash of its content"
        return None


class _Result(msgspec.Struct, frozen=True):
    """The part of a ``DriftReport`` that filling reads."""

    missing: list[Request]


@dataclass(frozen=True)
class Filled:
    """What :func:`fill_ledger` did. ``failures`` says why decisions are left, if any are."""

    asked: int
    # Answered already, for code from before an accepted change
    reused: int
    left: int
    failures: tuple[str, ...] = ()


def read_missing(path: Path, gold_set: GoldSet, model: str) -> list[Request]:
    """The requests in the ``drift --output`` file at ``path``. Messages quote nothing from it
    unescaped, so it cannot write to the terminal either.

    Raises:
        FillError: It is too large, malformed, or holds a request that the router or guardrail
            would not send to ``model`` about a query of ``gold_set``.
    """
    with path.open("rb") as f:
        content = f.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise FillError(f"{path} is larger than {MAX_BYTES // 1024**2} MiB.")
    try:
        requests = msgspec.json.decode(content, type=_Result).missing
    except (msgspec.DecodeError, UnicodeDecodeError, RecursionError) as e:
        raise FillError(f"{path} is not a result of `lattice-rag drift`: {ascii(str(e))}") from e
    asked = {q.id: q.query for q in gold_set.queries}
    seen: set[tuple[str, str]] = set()
    for number, request in enumerate(requests, start=1):
        problem = request.problem(asked.get(request.query_id), model)
        if (request.query_id, request.kind) in seen:
            problem = problem or f"its query's {request.kind} decision is there twice"
        if problem:
            raise FillError(f"Request {number} in {path} is refused: {problem}. Nothing was asked.")
        seen.add((request.query_id, request.kind))
    return requests


async def fill_ledger(
    missing: list[Request], baseline_path: Path, client: SystemOneClient | None
) -> Filled:
    """Add Jev's decisions on ``missing`` to the Decision Ledger beside the baseline, marked as
    filled. A decision the ledger holds is not asked again. One that Jev cannot answer is left,
    and any other failure stops it; the answers so far are kept. ``client`` is ``None`` without a
    key.

    Raises:
        FillError: The baseline is not version 3, or there is something to ask and no key.
        BaselineError: The baseline or its ledger is malformed, or cannot be written.
    """
    baseline = load_baseline(baseline_path)
    if baseline.sampled is None:
        raise FillError(f"{baseline_path} is no version 3 baseline, so it has no Decision Ledger.")
    read_by_drift = load_ledger_of(baseline_path, baseline)
    held = DecisionLedger.load(ledger_beside(baseline_path))
    wanted = [r for r in missing if read_by_drift.lookup(r.key) is None]
    left_over = [e for r in wanted if (e := held.lookup(r.key)) is not None]
    to_ask = [r for r in wanted if held.lookup(r.key) is None]
    if to_ask and client is None:
        raise FillError(f"TYPESAFE_API_KEY is not set, and {len(to_ask)} decisions are missing.")

    filled = [msgspec.structs.replace(e, filled=True) for e in left_over]
    failures = []
    for request in to_ask:
        assert client is not None, "refused above"
        try:
            filled.append(await _ask(request, client))
        except Exception as e:
            # Escaped: the message could quote the request
            why = ascii(sanitize_error_detail(str(e)))
            failures.append(f"{request.query_id} ({request.kind}): {type(e).__name__}: {why}")
            if not isinstance(e, _ABOUT_THE_REQUEST):
                break
    if filled:
        _write(baseline_path, DecisionLedger(filled) | held)
    asked = len(filled) - len(left_over)
    return Filled(asked, len(left_over), len(to_ask) - asked, tuple(failures))


async def _ask(request: Request, client: SystemOneClient) -> LedgerEntry:
    questions = request.wire_questions()
    response = await client.system_one(
        state=request.state, questions=questions, model=request.model
    )
    if not answers_every_question(response, questions):
        raise _IncompleteAnswerError("Jev left a question unanswered")
    answers = response.model_dump(mode="json")["answers"]
    kind = RecordKind(request.kind)
    return ledger_entry(request.query_id, kind, request.key, answers, filled=True)


def _write(baseline_path: Path, ledger: DecisionLedger) -> None:
    target = ledger_beside(baseline_path).resolve()
    try:
        with staged(ledger.encoded(), target) as new:
            os.replace(new, target)
    except OSError as e:
        raise LedgerError(f"Cannot write {target} ({e}).") from e
