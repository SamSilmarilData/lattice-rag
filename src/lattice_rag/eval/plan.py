"""The run plan: the provider calls a Live Tier run would make, found without making any (#78).

Planning runs the real pipeline over the recording. Where a request is not recorded, the plan
notes it and goes on with an assumed response, so it also finds the calls that follow: an
unknown Route is taken as the Gold Set's Expected Route, and an unknown Noul decision as
keeping every candidate Chunk. Prompts built on an assumption are marked approximate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import msgspec
from typesafe_sdk import SystemOneResponse

from lattice_rag.eval.current_query import current_query_id, current_sample
from lattice_rag.vocabulary import RecordKind, Route

if TYPE_CHECKING:
    from lattice_rag.api.dtos import EvalRunResponse
    from lattice_rag.eval.cost import TokenEstimator

# In the order a query makes them
_KINDS: Final = (RecordKind.ROUTE, RecordKind.NOUL, RecordKind.GENERATION, RecordKind.JUDGMENT)
# Stands in for an answer nobody generated. It only has to be text: its judgment is never made
_NO_ANSWER: Final = "(not generated: this is a plan)"


class MissingDecision(msgspec.Struct, frozen=True):
    """A Route or Noul decision a planning pass needed and the recording lacks, with everything
    needed to ask Jev for it elsewhere."""

    query_id: str
    kind: RecordKind
    key: str
    model: str
    state: Any
    # As sent, by name
    questions: dict[str, Any]


class RunPlan:
    """Collects the missing requests of one planning pass, and assumes their responses."""

    def __init__(self, expected_routes: Mapping[str, Route], estimator: TokenEstimator) -> None:
        """``expected_routes`` maps each Gold Set id to its Expected Route."""
        self._expected_routes = expected_routes
        self._estimator = estimator
        self._missing: dict[RecordKind, list[str]] = {kind: [] for kind in _KINDS}
        # The missing Route and Noul decisions, in the order they were needed
        self.decisions: list[MissingDecision] = []
        # Query id -> the keys of its missing decisions and answers, in the order it needed them
        self.requests: dict[str, list[str]] = {}
        # Generation tokens of the missing answers
        self.tokens = 0
        # The most a missing answer could cost beyond its estimate. A run keeps that much free
        self._headroom = 0

    def missing(self) -> dict[RecordKind, list[str]]:
        """The query ids whose request of each kind is not recorded, each with its Sample after
        the first; no kind without one."""
        return {kind: ids for kind, ids in self._missing.items() if ids}

    @property
    def approximate_for(self) -> list[str]:
        """The queries whose prompt is unknown until Jev decides."""
        undecided = self._missing[RecordKind.ROUTE] + self._missing[RecordKind.NOUL]
        return list(dict.fromkeys(undecided))

    def decide(self, kind: RecordKind, questions: Mapping[str, Any]) -> SystemOneResponse | None:
        """Note a missing Jev request; the assumed response, or ``None`` for a judgment, which
        nothing follows."""
        query_id = self._note(kind)
        answers: dict[str, Any]
        if kind is RecordKind.ROUTE:
            route = self._expected_routes[query_id]
            choice = {"choice": route, "confidence": 1.0, "probabilities": {route: 1.0}}
            answers = {name: {"type": "choice", **choice} for name in questions}
        elif kind is RecordKind.NOUL:
            answers = {name: {"type": "noul", "noul": 1.0} for name in questions}
        else:
            return None
        usage = {"input_tokens": 0, "output_tokens": 0}
        return SystemOneResponse.model_validate(
            {"model": "assumed", "usage": usage, "answers": answers}
        )

    def answer(self, request: Mapping[str, Any]) -> str:
        """Note a missing answer and its estimated tokens; a stand-in for it."""
        self._note(RecordKind.GENERATION)
        expected = self._estimator.expected(request)
        self.tokens += expected
        self._headroom = max(self._headroom, self._estimator.at_most(request) - expected)
        return _NO_ANSWER

    def note_decision(self, decision: MissingDecision) -> None:
        """Keep a missing decision's whole request, for asking it elsewhere."""
        self.decisions.append(decision)
        self.note_request(decision.key)

    def note_request(self, key: str) -> None:
        """Keep the key of a request the running query needs and nothing has answered."""
        self.requests.setdefault(current_query_id() or "", []).append(key)

    def _note(self, kind: RecordKind) -> str:
        query_id = current_query_id()
        assert query_id is not None, "a plan is made inside an eval run"
        sample = current_sample()
        self._missing[kind].append(f"{query_id} (sample {sample})" if sample else query_id)
        return query_id

    def lines(
        self,
        reports: Sequence[EvalRunResponse],
        *,
        cap: int,
        requests_left: tuple[int, str] | None = None,
    ) -> list[str]:
        """The plan in words. ``reports`` is what the planning pass returned: a query that
        failed in one could not be planned. ``requests_left`` is what the provider last said."""
        lines = ["Calls a run would make (none was made):"]
        for kind in _KINDS:
            ids = self._missing[kind]
            lines.append(f"  {kind:<11} {len(ids):>3}{'  ' if ids else ''}{', '.join(ids)}")
        requests = len(self._missing[RecordKind.GENERATION])
        unknown = self.approximate_for
        label = "approximate" if unknown else "estimated"
        lines.append(f"Generation tokens: ~{self.tokens:,} ({label}) in {requests} requests")
        if unknown:
            lines.append(
                f"  Approximate because Jev has not decided the prompt of {len(unknown)} "
                "queries yet. Assumed: the Expected Route, and every candidate Chunk kept"
            )
        over = self.tokens + self._headroom > cap
        verdict = "over it: the run would probably stop early" if over else "enough"
        lines.append(f"Token cap: {cap:,} ({verdict})")
        if requests_left is not None:
            left, when = requests_left
            short = f": fewer than the {requests} this run needs" if left < requests else ""
            lines.append(f"Requests left when the provider last said: {left} (at {when}){short}")
        failed = [
            f"{r.query_id} ({r.error})" for p in reports for r in p.results if r.error is not None
        ]
        if failed:
            lines.append(f"Could not be planned: {', '.join(failed)}")
        return lines
