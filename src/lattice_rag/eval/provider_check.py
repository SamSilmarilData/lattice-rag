"""The weekly provider check: has Jev or the Pinned Eval Model changed under the same name (#88)?

Replayed results stay valid only while the providers would still answer alike. This asks both of
them a few of the baseline's recorded questions again and compares the answers.

Nothing is retrieved, so the CPU does not matter. The recording holds each generation request
whole. Of a Jev request it holds only the key, so the router, the guardrail and the judge build
it again from the Gold Set and the recorded prompt, and it counts only if its key is the recorded
one. A Noul request also needs the Chunks that Noul dropped, which no prompt holds; only queries
where it kept every candidate can be checked.
"""

from __future__ import annotations

import contextlib
import math
import statistics
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from typing import Any, Final, cast

from typesafe_sdk import SystemOneResponse

from lattice_rag.eval.comparison import mean_difference, query_difference, sample_noise
from lattice_rag.eval.gate import (
    METRICS,
    QueryRequests,
    SampledMeasurement,
    judged_scores,
    metrics_for_slice,
)
from lattice_rag.eval.gold_set import GoldQuery, GoldSet
from lattice_rag.eval.pinned_model import PinnedModel, RunStoppedError
from lattice_rag.eval.recording import (
    Entry,
    EvalRecording,
    SystemOneClient,
    answers_every_question,
    recorded_response,
    request_key,
)
from lattice_rag.eval.runner import INCOMPLETE_REASONS
from lattice_rag.eval.triage_gate import JevEvaluator
from lattice_rag.generation.prompt import evidence_texts
from lattice_rag.generation.resilient_synthesizer import ProviderOutcome
from lattice_rag.routing.guardrail import ContextGuardrail
from lattice_rag.routing.router import QueryRouter
from lattice_rag.security import sanitize_error_detail
from lattice_rag.vocabulary import RecordKind, Route

# How many queries to ask again, by the Route the baseline recorded
QUERIES: Final[dict[Route, int]] = {"hybrid": 8, "massive_context": 2}
# A score has shifted when it moved by more than this many expected standard errors. Ten scores
# are compared every week: 3 gives about one false alarm a year, and 2 gave at least 15 (#88)
SHIFT_LIMIT: Final = 3.0
# How much Jev's score of the same answer varies between requests. A baseline cannot say: it asks
# for each judgment once. From the first real check (one run, see #88): single changes in the
# four scores of 20 judgments had a standard deviation of 0.0095, which is 0.0067 per judgment
JUDGE_NOISE: Final = 0.007


class NothingToCheckError(ValueError):
    """No recorded query can be asked again."""


class _Canned:
    """A TypeSafe client that has one response ready and keeps the request it was given for."""

    def __init__(self, response: SystemOneResponse) -> None:
        self._response = response
        self.request: tuple[dict[str, str], Mapping[str, Any]] | None = None

    async def system_one(
        self, state: Any, questions: Mapping[str, Any], *, model: str | None = None
    ) -> SystemOneResponse:
        self.request = state, questions
        return self._response

    async def aclose(self) -> None: ...


@dataclass(frozen=True)
class _Question:
    """A recorded Jev request, whole again."""

    recorded: Entry
    state: dict[str, str]
    questions: Mapping[str, Any]

    async def ask(self, jev: SystemOneClient, **changed: str) -> SystemOneResponse:
        """Ask it again, with other texts where ``changed`` names them."""
        response = await jev.system_one(
            self.state | changed, self.questions, model=self.recorded.requested_model
        )
        if not answers_every_question(response, self.questions):
            raise RuntimeError("Jev left a question unanswered")
        return response


async def _rebuilt(entry: Entry, ask: Callable[[Any], Awaitable[object]]) -> _Question | None:
    """The request behind ``entry``, as ``ask`` makes it today; ``None`` if that is another."""
    client = _Canned(recorded_response(entry))
    with contextlib.suppress(KeyError):  # today's judge reads a score that was not asked for
        await ask(client)
    if client.request is None:
        return None
    state, questions = client.request
    key = request_key(entry.kind, entry.requested_model, state, questions, entry.sample)
    return _Question(entry, state, questions) if key == entry.key else None


@dataclass(frozen=True)
class CheckedQuery:
    """A query of the baseline whose every request can be made again."""

    item: GoldQuery
    chunks: list[dict[str, Any]]
    answer: Entry  # Sample 0's; the other Sample sent the same request
    # One of each per Sample. The Route and Noul requests are the same in every Sample
    judgments: list[_Question]
    routes: list[_Question]
    nouls: list[_Question]

    @property
    def route(self) -> Route:
        """The Route that Jev chose in Sample 0."""
        return _route_chosen(self.routes[0].recorded)

    def recorded_routes(self) -> list[float]:
        return [_route_score(recorded_response(r.recorded), self.route) for r in self.routes]

    def recorded_nouls(self) -> list[float]:
        return [_noul_score(recorded_response(n.recorded)) for n in self.nouls]

    async def scores(self, judgment: SystemOneResponse) -> dict[str, float]:
        """The metrics that ``judgment`` comes to, after the contradiction veto."""
        return judged_scores(await _judge(_Canned(judgment), self.item, self.chunks, ""))


async def _judge(client: Any, item: GoldQuery, chunks: list[dict[str, Any]], answer: str) -> Any:
    return await JevEvaluator(client=client).evaluate_query(
        query=item.query,
        retrieved_chunks=chunks,
        generated_answer=answer,
        ground_truth=item.reference_answer,
        metrics=metrics_for_slice(item.slice),
    )


def _route_chosen(decision: Entry) -> Route:
    return cast("Route", recorded_response(decision).choices["route"].choice)


def _route_score(response: SystemOneResponse, chosen: str) -> float:
    """How probable Jev finds the Route ``chosen``."""
    return response.choices["route"].probabilities.get(chosen, 0.0)


def _noul_score(response: SystemOneResponse) -> float:
    """How relevant Jev finds the candidate Chunks, on average."""
    return statistics.fmean(answer.noul for answer in response.nouls.values())


def _decisions(sent: QueryRequests, recording: EvalRecording) -> dict[RecordKind, list[Entry]]:
    """The Route and Noul decisions of a query, each with one entry per Sample. A kind that some
    Sample did not need is left out."""
    drawn = [{e.kind: e for e in recording.entries(keys)} for keys in sent.decisions]
    return {kind: [d[kind] for d in drawn] for kind in drawn[0] if all(kind in d for d in drawn)}


async def choose_queries(
    sampled: SampledMeasurement,
    known_good: Sequence[str],
    recording: EvalRecording,
    gold_set: GoldSet,
) -> list[CheckedQuery]:
    """The first Known-Good Queries of each Route in :data:`QUERIES`, in Gold Set order, whose
    Samples sent the same generation request and whose Jev requests can all be rebuilt. So they
    are the same ones every week, until the baseline or the questions change.

    Raises:
        NothingToCheckError: There is none.
    """
    # Any Kernel Class would do: the check sends what was recorded. The first is the measured one
    requests = next(iter(sampled.requests.values()))
    chosen: list[CheckedQuery] = []
    room = dict(QUERIES)
    for item in gold_set.queries:
        if item.id not in known_good or item.id not in requests:
            continue
        decisions = _decisions(requests[item.id], recording)
        if not {RecordKind.ROUTE, RecordKind.NOUL} <= decisions.keys():
            continue
        if not room.get(_route_chosen(decisions[RecordKind.ROUTE][0])):
            continue
        query = await _checkable(item, requests[item.id], decisions, recording)
        if query is not None:
            chosen.append(query)
            room[query.route] -= 1
    if not chosen:
        raise NothingToCheckError(
            "None of the baseline's Known-Good Queries can be asked again. If the prompts, the "
            "questions to Jev or the Gold Set changed, accept the change into the baseline first."
        )
    return chosen


async def _checkable(
    item: GoldQuery,
    sent: QueryRequests,
    decisions: Mapping[RecordKind, list[Entry]],
    recording: EvalRecording,
) -> CheckedQuery | None:
    answers = [recording.lookup(key) for key in sent.generation if key is not None]
    if len(answers) != len(sent.judgments) or answers[0] is None or answers[0].request is None:
        return None
    # The keys below prove that these Chunks are the evidence of every Sample, and all of Noul's
    # candidates
    texts = evidence_texts(_user_turn(answers[0].request))
    chunks: list[dict[str, Any]] = [{"text": text} for text in texts]
    routes = [
        await _rebuilt(entry, lambda jev: QueryRouter(jev).route_query(item.query))
        for entry in decisions[RecordKind.ROUTE]
    ]
    nouls = [
        await _rebuilt(
            entry, lambda jev: ContextGuardrail(ts_client=jev).filter_chunks(item.query, chunks)
        )
        for entry in decisions[RecordKind.NOUL]
    ]
    judgments = []
    for answer, key in zip(answers, sent.judgments, strict=True):
        judgment = recording.lookup(key)
        assert answer is not None and judgment is not None, "a baseline's recording holds them"
        judge = partial(_judge, item=item, chunks=chunks, answer=answer.response["answer"])
        judgments.append(await _rebuilt(judgment, judge))
    whole = [[q for q in asked if q is not None] for asked in (judgments, routes, nouls)]
    if any(len(asked) != len(sent.judgments) for asked in whole):
        return None
    return CheckedQuery(item, chunks, answers[0], *whole)


def _user_turn(request: Mapping[str, Any]) -> str:
    """The prompt's user turn, in Gemini's shape or the others'."""
    return str(request["contents"] if "contents" in request else request["messages"][-1]["content"])


@dataclass(frozen=True)
class DecisionNoise:
    """How much a Route's and a Noul decision's score vary between Samples, over the whole
    baseline."""

    route: float
    noul: float


def decision_noise(sampled: SampledMeasurement, recording: EvalRecording) -> DecisionNoise:
    """Measured on the baseline's Samples, which ask Jev for each decision anew."""
    routes, nouls = [], []
    for sent in next(iter(sampled.requests.values())).values():
        drawn = {
            kind: [recorded_response(e) for e in entries]
            for kind, entries in _decisions(sent, recording).items()
        }
        if RecordKind.ROUTE not in drawn:
            continue
        chosen = [r.choices["route"].choice for r in drawn[RecordKind.ROUTE]]
        routes.append([_route_score(r, chosen[0]) for r in drawn[RecordKind.ROUTE]])
        # Another Route has other candidate Chunks, so its Noul decision is another question
        if RecordKind.NOUL in drawn and len(set(chosen)) == 1:
            nouls.append([_noul_score(r) for r in drawn[RecordKind.NOUL]])
    return DecisionNoise(sample_noise(routes), sample_noise(nouls))


@dataclass(frozen=True)
class ScoreShift:
    """How far the mean of one score is from the recorded one."""

    score: str
    mean: float
    limit: float
    queries: int
    # What moved most, and how far: one contradiction veto can move the mean past the limit
    largest: tuple[str, float]
    # The standard deviation of the single changes, and what the noise makes it without a real
    # change. Shifts that cancel out show here, and so does a wrong noise figure
    spread: float
    expected_spread: float

    @property
    def beyond_limit(self) -> bool:
        # Rounded, so that floating-point dust is no shift where the noise is 0
        return round(abs(self.mean), 6) > self.limit


type Scores = dict[str, list[float]]


def _shift(score: str, recorded: Scores, now: Scores, noise: float) -> ScoreShift | None:
    found = mean_difference(recorded, recorded, now, recorded.keys(), noise)
    if found is None:
        return None
    moves = {q: query_difference(recorded[q], now[q]) for q in recorded if now.get(q)}
    largest = max(moves.items(), key=lambda move: abs(move[1]))
    limit = SHIFT_LIMIT * found.standard_error
    spread = statistics.stdev(moves.values()) if len(moves) > 1 else 0.0
    expected = found.standard_error * math.sqrt(found.queries)
    return ScoreShift(score, found.mean, limit, found.queries, largest, spread, expected)


def _metric(metric: str, scores: Mapping[str, Sequence[Mapping[str, float]]]) -> Scores:
    """One metric out of the scores of each query's judgments."""
    return {q: [s[metric] for s in drawn if metric in s] for q, drawn in scores.items()}


class Outcome(StrEnum):
    """What the check says about one provider."""

    UNCHANGED = "no change"
    MOVED = "moved"
    INCOMPLETE = "incomplete"


_UNNAMED: Final = "It no longer names its model in every response, so a new one could go unseen."


@dataclass
class ProviderResult:
    """What one provider answered, compared with the recording."""

    name: str
    # The models that its responses named: recorded, and now
    recorded_models: set[str]
    models: set[str] = field(default_factory=set)
    shifts: list[ScoreShift] = field(default_factory=list)
    # Why it was not asked everything, if so. Its scores are then not compared
    incomplete: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def renamed(self) -> bool:
        """Whether a response named a model that no recorded one did."""
        return bool(self.recorded_models and self.models - self.recorded_models)

    @property
    def outcome(self) -> Outcome:
        if self.renamed or any(s.beyond_limit for s in self.shifts):
            return Outcome.MOVED
        return Outcome.INCOMPLETE if self.incomplete else Outcome.UNCHANGED

    def saw(self, model: str | None) -> None:
        if model is not None:
            self.models.add(model)
        elif self.recorded_models and _UNNAMED not in self.notes:
            self.notes.append(_UNNAMED)


def _failure(error: Exception) -> str:
    """Why a provider was not asked everything, on one line of the report."""
    return " ".join(f"{type(error).__name__}: {sanitize_error_detail(str(error))}".split())


async def check_providers(
    queries: Sequence[CheckedQuery],
    sampled: SampledMeasurement,
    decisions: DecisionNoise,
    pinned: PinnedModel,
    jev: SystemOneClient,
) -> tuple[ProviderResult, ProviderResult]:
    """Ask Jev and the Pinned Eval Model again; the result for each, in that order."""
    judged, today = await _check_jev(queries, decisions, jev)
    if judged.incomplete:
        generated = _generation_result(queries, pinned)
        generated.incomplete = "not asked, because Jev could not judge its answers"
    else:
        generated = await _check_generation(queries, sampled.noise, today, pinned, jev)
    return judged, generated


async def _check_jev(
    queries: Sequence[CheckedQuery], noise: DecisionNoise, jev: SystemOneClient
) -> tuple[ProviderResult, dict[str, list[dict[str, float]]]]:
    """Jev's result, and what it says today of each query's recorded answers."""
    asked = [question for q in queries for question in (q.routes[0], q.nouls[0], *q.judgments)]
    models = {q.recorded.response_model for q in asked}
    result = ProviderResult("Jev", {m for m in models if m is not None})
    routes: Scores = {}
    nouls: Scores = {}
    recorded: dict[str, list[dict[str, float]]] = {}
    now: dict[str, list[dict[str, float]]] = {}

    async def ask(question: _Question) -> SystemOneResponse:
        response = await question.ask(jev)
        result.saw(response.model)
        return response

    try:
        for q in queries:
            routes[q.item.id] = [_route_score(await ask(q.routes[0]), q.route)]
            nouls[q.item.id] = [_noul_score(await ask(q.nouls[0]))]
            recorded[q.item.id] = [
                await q.scores(recorded_response(j.recorded)) for j in q.judgments
            ]
            now[q.item.id] = [await q.scores(await ask(j)) for j in q.judgments]
    except Exception as e:
        result.incomplete = _failure(e)
        return result, now

    def each(scores: Mapping[str, Sequence[dict[str, float]]]) -> dict[str, list[dict[str, float]]]:
        """Every judgment on its own: both of a query are asked again, once each."""
        return {f"{q}, Sample {k}": [s] for q, drawn in scores.items() for k, s in enumerate(drawn)}

    shifts = [
        _shift(metric, _metric(metric, each(recorded)), _metric(metric, each(now)), JUDGE_NOISE)
        for metric in METRICS
    ]
    recorded_routes = {q.item.id: q.recorded_routes() for q in queries}
    recorded_nouls = {q.item.id: q.recorded_nouls() for q in queries}
    shifts.append(_shift("route", recorded_routes, routes, noise.route))
    shifts.append(_shift("noul", recorded_nouls, nouls, noise.noul))
    result.shifts = [s for s in shifts if s is not None]
    return result, now


def _generation_result(queries: Sequence[CheckedQuery], pinned: PinnedModel) -> ProviderResult:
    models = {q.answer.response_model for q in queries}
    return ProviderResult(pinned.member.label, {m for m in models if m is not None})


async def _check_generation(
    queries: Sequence[CheckedQuery],
    noise: Mapping[str, float],
    recorded: Mapping[str, Sequence[Mapping[str, float]]],
    pinned: PinnedModel,
    jev: SystemOneClient,
) -> ProviderResult:
    """The pinned model's result. ``recorded`` is what Jev says today of the recorded answers, so
    that a change in Jev does not look like one in this model."""
    result = _generation_result(queries, pinned)
    fingerprints: set[str] = set()
    now: dict[str, list[dict[str, float]]] = {}
    try:
        for q in queries:
            # An adapter builds everything it sends here: this sends exactly what was recorded,
            # whatever prompt this checkout would build
            pinned.client.generation_request = lambda *_, q=q, **__: q.answer.request
            outcome = ProviderOutcome()
            answer = await pinned.synthesize(q.item.query, q.chunks, outcome=outcome)
            result.saw(outcome.response_model)
            if outcome.system_fingerprint is not None:
                fingerprints.add(outcome.system_fingerprint)
            if not answer.strip():
                raise RuntimeError(f"no answer text for {q.item.id}")
            now[q.item.id] = [await q.scores(await q.judgments[0].ask(jev, answer=answer))]
    except RunStoppedError:
        assert pinned.stopped_for is not None, "it stopped"
        result.incomplete = INCOMPLETE_REASONS[pinned.stopped_for]
    except Exception as e:
        result.incomplete = _failure(e)
    before = {q.answer.system_fingerprint for q in queries} - {None}
    if before and fingerprints - before:
        result.notes.append(
            f"The `system_fingerprint` changed, to {', '.join(sorted(fingerprints - before))}. "
            "That alone is no sign of another model."
        )
    if result.incomplete is None:
        shifts = [_shift(m, _metric(m, recorded), _metric(m, now), noise[m]) for m in noise]
        result.shifts = [s for s in shifts if s is not None]
    return result


def _by_route(queries: Sequence[CheckedQuery]) -> dict[Route, list[str]]:
    """The queries asked on each Route that should have some."""
    return {route: [q.item.id for q in queries if q.route == route] for route in QUERIES}


def overall(results: Sequence[ProviderResult], queries: Sequence[CheckedQuery]) -> Outcome:
    """The outcome of the whole check: a provider that moved outweighs one not fully asked. With
    no query on some Route, "no change" would claim too much."""
    outcomes = {r.outcome for r in results}
    if not all(_by_route(queries).values()):
        outcomes.add(Outcome.INCOMPLETE)
    order = (Outcome.MOVED, Outcome.INCOMPLETE, Outcome.UNCHANGED)
    return next(o for o in order if o in outcomes)


def _title(results: Sequence[ProviderResult], queries: Sequence[CheckedQuery]) -> str:
    worst = overall(results, queries)
    if worst is Outcome.UNCHANGED:
        return worst
    if who := " and ".join(r.name for r in results if r.outcome is worst):
        return f"{who} {worst}"
    unasked = " or ".join(route for route, asked in _by_route(queries).items() if not asked)
    return f"{worst}, no {unasked} query"


def report(results: Sequence[ProviderResult], queries: Sequence[CheckedQuery], tokens: int) -> str:
    """The check in Markdown, each provider on its own."""
    asked = [
        f"{route} {len(ids)} of {QUERIES[route]}" + (f" ({', '.join(ids)})" if ids else "")
        for route, ids in _by_route(queries).items()
    ]
    lines = [
        f"# Provider check: {_title(results, queries)}",
        "",
        f"Asked {len(queries)} of {sum(QUERIES.values())} queries: {', '.join(asked)}. "
        f"Generation tokens: {tokens:,}.",
    ]
    for r in results:
        lines += ["", f"## {r.name}: {r.outcome}", ""]
        if r.incomplete:
            lines.append(f"- **Not finished**: {r.incomplete}. Its scores are not compared.")
        if r.models:
            lines.append(
                f"- **Model named**: {_names(r.models)} (recorded: {_names(r.recorded_models)})"
            )
        lines += [f"- {note}" for note in r.notes]
        if r.shifts:
            lines += [
                "",
                "| Score | Shift of the mean | Limit | Compared | Spread of single changes "
                "(expected) | Largest single change |",
                "| :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        for s in r.shifts:
            mark = " **beyond the limit**" if s.beyond_limit else ""
            lines.append(
                f"| {s.score} | {s.mean:+z.4f}{mark} | ±{s.limit:.4f} | {s.queries} | "
                f"{s.spread:.4f} ({s.expected_spread:.4f}) | "
                f"{s.largest[0]}: {s.largest[1]:+z.4f} |"
            )
    if overall(results, queries) is not Outcome.UNCHANGED:
        lines += [
            "",
            'What to do: `docs/production-readiness.md`, "The weekly provider check".',
        ]
    return "\n".join(lines) + "\n"


def _names(models: set[str]) -> str:
    return ", ".join(f"`{m}`" for m in sorted(models)) or "none"
