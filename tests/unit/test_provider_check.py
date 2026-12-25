"""The weekly provider check (#88): the seams are the `check-providers` command, over fake Jev,
Groq and GitHub, and what the workflow file promises.

The baseline and its recording are made by the eval runner of test_answer_replay.py and published
by the real command, so the check reads what a real run leaves behind.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from click.testing import CliRunner, Result

from lattice_rag import cli, provider_check_command
from lattice_rag.eval import pinned_model, provider_check, publishing
from lattice_rag.eval import runner as runner_module
from lattice_rag.eval.gate import SampledMeasurement, load_baseline
from lattice_rag.eval.gold_set import load_gold_set
from lattice_rag.eval.recording import EvalRecording
from lattice_rag.generation import groq_synthesizer
from lattice_rag.vocabulary import RecordKind
from tests.unit.github_fake import TOKEN
from tests.unit.test_answer_replay import GROQ_KEY, FakeGroq, Jev, Run, _answers
from tests.unit.test_publish_recording import Workspace

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.usefixtures("small_gold_sets")


def keep_every_chunk(answers: dict[str, Any]) -> None:
    """Every candidate is relevant, and no answer contradicts its context."""
    for name, answer in answers.items():
        if answer["type"] == "noul":
            answer["noul"] = 0.1 if name == "contradiction" else 0.9


class Today(Jev):
    """Jev as it was recorded, except for ``model`` and what ``lowered`` takes off its scores."""

    model = "jev-2026-12"

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.lowered: Callable[[dict[str, str]], float] = lambda _: 0.0
        self.reply = self._reply

    def _reply(self, answers: dict[str, Any]) -> None:
        keep_every_chunk(answers)
        for answer in answers.values():
            if answer["type"] == "score":
                answer["score"] -= self.lowered(self.calls[-1]["state"])

    async def system_one(self, state: Any, questions: Any, **kwargs: Any) -> Any:
        response = await super().system_one(state, questions, **kwargs)
        return response.model_copy(update={"model": self.model})


class Measured(Workspace):
    """A checkout whose version 3 baseline was measured from two Samples of ``first``."""

    async def record(self) -> None:
        run = Run(self.recording, "first")
        run.jev[RecordKind.JUDGMENT].reply = keep_every_chunk
        self.reports = await run.evaluate_samples((self.dataset, self.baseline), 2)


class Providers:
    """Today's Jev and Groq, which answer as they did when the baseline was recorded."""

    def __init__(self, work: Measured, patch: pytest.MonkeyPatch) -> None:
        self.work = work
        self.groq = FakeGroq("first")
        self.jev = Today("first")
        self.summary = work.baseline.with_name("summary.md")

        adapter = groq_synthesizer.GroqSynthesizer

        def over_fake_http(**options: Any) -> Any:
            return adapter(**options, transport=httpx.MockTransport(self.groq))

        patch.setattr(groq_synthesizer, "GroqSynthesizer", over_fake_http)
        patch.setattr("typesafe_sdk.AsyncTypeSafeClient", lambda **_: self.jev)
        patch.setitem(pinned_model.FIXED_PACE_SECONDS, "groq", 0.0)
        # The test data has no query on massive_context
        patch.setattr(provider_check, "QUERIES", {"hybrid": 3})
        patch.setenv("GROQ_API_KEY", GROQ_KEY)
        patch.setenv("TYPESAFE_API_KEY", "ts_test")

    def edit_baseline(self, change: Callable[[dict[str, Any]], object]) -> None:
        data = json.loads(self.work.baseline.read_text())
        change(data)
        self.work.baseline.write_text(json.dumps(data))

    def check(self) -> Result:
        options = ["--baseline", self.work.baseline, "--dataset", self.work.dataset]
        options += ["--summary", self.summary]
        return CliRunner().invoke(cli.main, ["check-providers", *map(str, options)])


@pytest.fixture
async def providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Providers:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner_module, "detect_kernel_class", lambda: "arm")
    work = Measured(tmp_path, monkeypatch)
    monkeypatch.setattr(publishing, "http_client", work.github.client)
    monkeypatch.setenv("GH_TOKEN", TOKEN)
    await work.record()
    assert work.measure(work.reports, work.recording).exit_code == 0
    assert work.publish().exit_code == 0
    return Providers(work, monkeypatch)


def test_unchanged_providers_are_asked_the_recorded_questions_and_stay_green(providers):
    done = providers.check()

    assert done.exit_code == 0, done.output
    assert "# Provider check: no change" in done.output
    assert providers.summary.read_text() in done.output
    recorded = [e["request"] for e in _answers(providers.work.recording) if e["sample"] == 0]
    assert providers.groq.bodies == recorded
    # Per query: its Route, its Noul request, both Samples' judgments and the new answer's
    assert len(providers.jev.calls) == 3 * 5


def outcomes(done: Result) -> dict[str, str]:
    """What the report says about each provider: ``{"Jev": "moved", "groq": "no change"}``."""
    return {
        name.split(":")[0]: said for name, said in re.findall(r"^## (.+): (.+)$", done.output, re.M)
    }


# --- what turns it red ---


def test_an_answer_from_a_model_of_another_name_turns_it_red(providers):
    class Renamed(FakeGroq):
        async def __call__(self, request: httpx.Request) -> httpx.Response:
            body = json.loads((await super().__call__(request)).content)
            return httpx.Response(200, json=body | {"model": "qwen/qwen3.8-27b-0002"})

    providers.groq = Renamed("first")

    done = providers.check()

    assert done.exit_code == 1, done.output
    assert outcomes(done) == {"Jev": "no change", "groq": "moved"}
    assert "`qwen/qwen3.8-27b-0002` (recorded: `qwen/qwen3.8-27b-0001`)" in done.output


def test_a_jev_of_another_name_turns_it_red(providers):
    providers.jev.model = "jev-2027-01"

    done = providers.check()

    assert done.exit_code == 1, done.output
    assert outcomes(done) == {"Jev": "moved", "groq": "no change"}


def test_worse_answers_under_the_same_name_turn_only_generation_red(providers):
    providers.groq = FakeGroq("worse")
    providers.jev.lowered = lambda s: 2.0 if s.get("answer", "").startswith("worse") else 0.0

    done = providers.check()

    assert done.exit_code == 1, done.output
    assert outcomes(done) == {"Jev": "no change", "groq": "moved"}
    assert "# Provider check: groq:qwen/qwen3.8-27b moved" in done.output


@pytest.mark.parametrize(
    ("off", "said"), [(0.048, "no change"), (0.050, "moved"), (-0.050, "moved")]
)
def test_jev_moved_when_its_scores_shift_by_more_than_three_standard_errors(providers, off, said):
    """Six judgments, each score one asked against one recorded, noise 0.007: the limit is
    3 x 0.007 x sqrt(2 / 6) = 0.0121. A score of 0 to 4 counts a quarter: 0.0120 and 0.0125.
    Higher scores are a change of model as much as lower ones.
    The generated answers are compared under today's Jev, so they did not move."""
    providers.jev.lowered = lambda _: off

    done = providers.check()

    assert "±0.0121" in done.output
    assert outcomes(done) == {"Jev": said, "groq": "no change"}


@pytest.mark.parametrize(("off", "said"), [(0.42, "no change"), (0.43, "moved")])
def test_the_model_moved_when_its_scores_shift_by_more_than_three_standard_errors(
    providers, off, said
):
    """Three queries, one new answer against two recorded ones, noise 0.05: the limit is
    3 x 0.05 x sqrt(1.5 / 3) = 0.1061. The shifts are 0.1050 and 0.1075."""
    providers.edit_baseline(
        lambda b: b["sampled"].update(noise=dict.fromkeys(b["sampled"]["noise"], 0.05))
    )
    providers.groq = FakeGroq("worse")

    def reply(answers: dict[str, Any]) -> None:
        keep_every_chunk(answers)
        worse = providers.jev.calls[-1]["state"].get("answer", "").startswith("worse")
        for answer in answers.values():
            if answer["type"] == "score":
                answer["score"] = 3.0 - (off if worse else 0.0)

    providers.jev.reply = reply

    done = providers.check()

    assert "±0.1061" in done.output
    assert outcomes(done)["groq"] == said


def test_each_metric_of_the_model_has_the_limit_of_its_own_noise(providers):
    """As above, 3 x noise x sqrt(1.5 / 3)."""
    noise = {"faithfulness": 0.05, "answer_relevance": 0.10, "answer_correctness": 0.15}
    providers.edit_baseline(lambda b: b["sampled"]["noise"].update(noise))

    done = providers.check()

    generated = done.output.partition("## groq")[2]
    limits = dict(re.findall(r"^\| (\w+) \|.*?±([\d.]+) \|", generated, re.M))
    assert {m: limits[m] for m in noise} == {
        "faithfulness": "0.1061",
        "answer_relevance": "0.2121",
        "answer_correctness": "0.3182",
    }


def test_shifts_that_cancel_out_show_in_the_spread(providers):
    """Six judgments moved by 0.05 each, half of them up. The mean stays, so nothing is red, but
    single changes should vary by only 0.007 x sqrt(2) = 0.0099."""

    def lowered(state: dict[str, str]) -> float:
        # Per query: its Route, its Noul request, then the two judgments
        up = len(providers.jev.calls) % 2
        return (0.2 if up else -0.2) if "answer" in state else 0.0

    providers.jev.lowered = lowered

    done = providers.check()

    row = next(x for x in done.output.splitlines() if x.startswith("| faithfulness"))
    assert "+0.0000" in row
    assert "0.0548 (0.0099)" in row


@pytest.mark.parametrize(("kind", "answer"), [("relevant_", "noul"), ("route", "probabilities")])
def test_a_shift_in_routes_or_noul_decisions_turns_jev_red(providers, kind, answer):
    def reply(answers: dict[str, Any]) -> None:
        keep_every_chunk(answers)
        for name, given in answers.items():
            if name.startswith(kind):
                given[answer] = 0.7 if answer == "noul" else {"hybrid": 0.7}

    providers.jev.reply = reply

    done = providers.check()

    assert done.exit_code == 1, done.output
    assert outcomes(done) == {"Jev": "moved", "groq": "no change"}


def test_a_changed_system_fingerprint_alone_is_reported_and_stays_green(providers):
    class Refitted(FakeGroq):
        async def __call__(self, request: httpx.Request) -> httpx.Response:
            body = json.loads((await super().__call__(request)).content)
            return httpx.Response(200, json=body | {"system_fingerprint": "fp_2"})

    providers.groq = Refitted("first")

    done = providers.check()

    assert done.exit_code == 0, done.output
    assert "`system_fingerprint` changed, to fp_2" in done.output


def test_a_provider_that_stops_naming_its_model_is_reported(providers):
    providers.groq = FakeGroq("first", *[{"without": ["model"]}] * 3)

    done = providers.check()

    assert done.exit_code == 0, done.output
    assert "no longer names its model" in done.output


# --- what leaves it incomplete ---


def refusal(seconds: int = 3600) -> httpx.Response:
    return httpx.Response(429, headers={"retry-after": str(seconds)}, json={"error": {}})


def test_a_daily_limit_is_incomplete_and_no_drift(providers):
    """Whatever the answers before it scored."""
    providers.groq = FakeGroq("worse", {}, refusal())
    providers.jev.lowered = lambda s: 2.0 if s.get("answer", "").startswith("worse") else 0.0

    done = providers.check()

    assert done.exit_code == 3, done.output
    assert outcomes(done) == {"Jev": "no change", "groq": "incomplete"}
    assert "daily limit" in done.output


def test_another_name_seen_before_the_limit_still_counts(providers):
    class Renamed(FakeGroq):
        async def __call__(self, request: httpx.Request) -> httpx.Response:
            response = await super().__call__(request)
            if response.status_code != 200:
                return response
            return httpx.Response(200, json=json.loads(response.content) | {"model": "other"})

    providers.groq = Renamed("first", {}, refusal())

    done = providers.check()

    assert done.exit_code == 1, done.output
    assert outcomes(done)["groq"] == "moved"


def test_a_provider_that_moved_outweighs_one_not_fully_asked(providers):
    providers.jev.model = "jev-2027-01"
    providers.groq = FakeGroq("first", refusal())

    done = providers.check()

    assert done.exit_code == 1, done.output
    assert outcomes(done) == {"Jev": "moved", "groq": "incomplete"}
    assert "# Provider check: Jev moved" in done.output


def test_when_jev_cannot_answer_no_generation_is_paid_for(providers):
    providers.jev.fail = RuntimeError("rate limit exceeded for Bearer hidden-key")

    done = providers.check()

    assert done.exit_code == 3, done.output
    assert outcomes(done) == {"Jev": "incomplete", "groq": "incomplete"}
    assert providers.groq.bodies == []
    for shown in (done.output, providers.summary.read_text()):
        assert "rate limit exceeded" in shown
        assert "hidden-key" not in shown


def test_a_jev_answer_without_every_question_is_incomplete(providers):
    def reply(answers: dict[str, Any]) -> None:
        keep_every_chunk(answers)
        answers.pop("relevant_1", None)

    providers.jev.reply = reply

    done = providers.check()

    assert done.exit_code == 3, done.output
    assert outcomes(done)["Jev"] == "incomplete"


def test_a_route_without_any_query_leaves_the_check_incomplete(providers, monkeypatch):
    monkeypatch.setattr(provider_check, "QUERIES", {"hybrid": 3, "massive_context": 2})

    done = providers.check()

    assert done.exit_code == 3, done.output
    assert "# Provider check: incomplete, no massive_context query" in done.output
    assert "Asked 3 of 5 queries: hybrid 3 of 3 (q1, q2, q3), massive_context 0 of 2" in done.output
    assert outcomes(done) == {"Jev": "no change", "groq": "no change"}


def test_the_token_cap_stops_it_before_the_call_that_could_exceed_it(providers, monkeypatch):
    monkeypatch.setattr(provider_check_command, "TOKEN_CAP", 800)

    done = providers.check()

    assert done.exit_code == 3, done.output
    assert "token cap" in done.output
    assert len(providers.groq.bodies) == 2


def test_an_answer_without_text_is_incomplete(providers):
    providers.groq = FakeGroq("first", {"text": " "})

    done = providers.check()

    assert done.exit_code == 3, done.output
    assert "no answer text for q1" in done.output


# --- what it needs, and what it leaves alone ---


def test_a_version_2_baseline_stays_green_and_nothing_is_asked(providers, monkeypatch):
    committed = (ROOT / "tests" / "unit" / "baseline_v2.json").read_text()
    providers.work.baseline.write_text(committed)
    monkeypatch.setenv("TYPESAFE_API_KEY", "")

    done = providers.check()

    assert done.exit_code == 0, done.output
    assert "# Provider check: nothing to check yet" in providers.summary.read_text()
    assert providers.jev.calls == providers.groq.bodies == []


def test_a_version_3_baseline_without_a_published_recording_is_refused(providers):
    """Green would hide that the check stopped working when a publishing step was missed."""
    providers.edit_baseline(lambda b: b["sampled"]["recording"].pop("published"))

    done = providers.check()

    assert done.exit_code == 2, done.output
    assert "publish-recording" in done.output
    assert "commit" in done.output
    assert providers.jev.calls == providers.groq.bodies == []


@pytest.mark.parametrize("name", ["TYPESAFE_API_KEY", "GROQ_API_KEY"])
def test_a_missing_key_is_refused_before_anything_is_asked(providers, monkeypatch, name):
    monkeypatch.setenv(name, "")

    done = providers.check()

    assert done.exit_code == 2
    assert name in done.output
    assert providers.jev.calls == providers.groq.bodies == []


def test_it_changes_no_file_and_nothing_on_github(providers):
    folder = providers.work.baseline.parent
    before = {p: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    providers.work.github.requests.clear()
    providers.jev.model = "jev-2027-01"

    providers.check()

    after = {p: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    assert {p for p in after if after[p] != before.get(p)} == {providers.summary}
    assert before.keys() <= after.keys()
    assert {r.method for r in providers.work.github.requests} == {"GET"}


# --- which queries it asks ---


def test_only_known_good_queries_are_asked(providers):
    providers.edit_baseline(lambda b: b.update(known_good=["q2", "hi"]))

    done = providers.check()

    assert done.exit_code == 0, done.output
    assert providers.groq.questions == ["q2"]
    assert "Asked 1 of 3 queries: hybrid 1 of 3 (q2)" in done.output


def test_at_most_the_wanted_number_of_each_route_is_asked(providers, monkeypatch):
    monkeypatch.setitem(provider_check.QUERIES, "hybrid", 2)

    providers.check()

    assert providers.groq.questions == ["q1", "q2"]


def test_a_query_whose_samples_sent_different_prompts_is_not_asked(providers):
    """Here Sample 1's entry of q1 names q2's request."""

    def mix_up(baseline: dict[str, Any]) -> None:
        [sent] = baseline["sampled"]["requests"].values()
        sent["q1"]["generation"][1] = sent["q2"]["generation"][1]

    providers.edit_baseline(mix_up)

    providers.check()

    assert providers.groq.questions == ["q2", "q3"]


def test_questions_that_changed_since_the_baseline_are_refused(providers):
    """Its hashes no longer match, so no answer can be compared."""
    data = json.loads(providers.work.dataset.read_text())
    for query in data["queries"]:
        query["reference_answer"] = "Something else."
    providers.work.dataset.write_text(json.dumps(data))

    done = providers.check()

    assert done.exit_code == 2
    assert "accept the change into the baseline first" in done.output
    assert providers.jev.calls == providers.groq.bodies == []


def sampled_of(providers: Providers) -> SampledMeasurement:
    sampled = load_baseline(providers.work.baseline).sampled
    assert sampled is not None
    return sampled


async def choose(providers: Providers) -> list[str]:
    chosen = await provider_check.choose_queries(
        sampled_of(providers),
        load_baseline(providers.work.baseline).known_good or [],
        EvalRecording(providers.work.recording, may_call=frozenset()),
        load_gold_set(providers.work.dataset),
    )
    return [q.item.id for q in chosen]


def rewrite_recording(providers: Providers, change: Callable[[dict[str, Any]], object]) -> None:
    entries = [json.loads(line) for line in providers.work.recording.read_text().splitlines()]
    for entry in entries:
        change(entry)
    providers.work.recording.write_text("".join(json.dumps(e) + "\n" for e in entries))


async def test_a_query_with_a_chunk_that_noul_dropped_is_not_chosen(providers):
    """Its Noul request held a text that no recorded prompt has."""

    def drop_one(entry: dict[str, Any]) -> None:
        if entry["kind"] == "generation" and entry["query_id"] == "q2":
            user = entry["request"]["messages"][1]
            user["content"] = re.sub(
                r'<chunk index="2".*?</chunk>\n', "", user["content"], flags=re.S
            )

    rewrite_recording(providers, drop_one)

    assert await choose(providers) == ["q1", "q3"]


@pytest.mark.parametrize("kind", ["route", "noul"])
async def test_the_requests_of_every_sample_must_be_the_rebuilt_ones(providers, kind):
    """Sample 1 of q2 asked another Jev model, so its answer cannot stand for this question."""

    def other_model(entry: dict[str, Any]) -> None:
        if (entry["query_id"], entry["kind"], entry.get("sample")) == ("q2", kind, 1):
            entry["requested_model"] = "jev-other"

    rewrite_recording(providers, other_model)

    assert await choose(providers) == ["q1", "q3"]


async def test_prompts_recorded_in_geminis_shape_are_read_too(providers):
    def as_gemini(entry: dict[str, Any]) -> None:
        if entry["kind"] == "generation":
            system, user = (m["content"] for m in entry["request"]["messages"])
            config = {"system_instruction": system, "max_output_tokens": 512}
            entry["request"] = {"model": "gemini", "contents": user, "config": config}

    rewrite_recording(providers, as_gemini)

    assert await choose(providers) == ["q1", "q2", "q3"]


# --- how much Route and Noul decisions vary ---


def test_decision_noise_is_the_spread_between_samples_on_one_route(providers):
    """Sample 1 of q1 gives the Route 0.1 less, and its Chunks 0.2 less: over three queries that
    is sqrt(0.005 / 3) and sqrt(0.02 / 3). Once q1 changed its Route there, its Noul decision was
    about other Chunks and does not count."""
    second_route = "hybrid"

    def vary(entry: dict[str, Any]) -> None:
        if (entry["query_id"], entry.get("sample")) != ("q1", 1):
            return
        if entry["kind"] == "noul":
            for answer in entry["response"].values():
                answer["noul"] = 0.7
        elif entry["kind"] == "route":
            route = entry["response"]["route"]
            route["probabilities"] = {"hybrid": 0.8, "massive_context": 0.2}
            route["choice"] = second_route

    def noise() -> provider_check.DecisionNoise:
        rewrite_recording(providers, vary)
        recording = EvalRecording(providers.work.recording, may_call=frozenset())
        return provider_check.decision_noise(sampled_of(providers), recording)

    same_route = noise()
    assert same_route.route == pytest.approx(0.0408, abs=1e-4)
    assert same_route.noul == pytest.approx(0.0816, abs=1e-4)
    second_route = "massive_context"
    assert noise().noul == 0.0


def test_routes_and_noul_decisions_have_their_own_limits(providers, monkeypatch):
    """3 x noise x sqrt(1.5 / 3): one new decision against two recorded ones, for 3 queries."""
    noise = provider_check.DecisionNoise(route=0.01, noul=0.02)
    monkeypatch.setattr(provider_check, "decision_noise", lambda *_: noise)

    done = providers.check()

    assert re.search(r"^\| route \|.*±0\.0212 \|", done.output, re.M), done.output
    assert re.search(r"^\| noul \|.*±0\.0424 \|", done.output, re.M)


# --- the workflow file ---


@pytest.fixture(scope="module")
def workflow() -> dict[Any, Any]:
    text = (ROOT / ".github/workflows/provider-check.yml").read_text(encoding="utf-8")
    parsed: dict[Any, Any] = yaml.safe_load(text)
    return parsed


def test_it_runs_weekly_and_never_beside_a_live_tier_run(workflow):
    triggers = workflow[True]  # YAML 1.1 reads the key `on` as true

    assert set(triggers) == {"schedule", "workflow_dispatch"}
    [schedule] = triggers["schedule"]
    assert re.fullmatch(r"\d+ \d+ \* \* [0-6]", schedule["cron"])
    live_tier = yaml.safe_load((ROOT / ".github/workflows/live-tier.yml").read_text())
    assert workflow["concurrency"] == live_tier["concurrency"]
    # Otherwise a run that starts to wait cancels the one that already waits
    assert workflow["concurrency"]["queue"] == "max"


def test_it_can_only_read_and_its_actions_are_pinned(workflow):
    [job] = workflow["jobs"].values()

    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in job
    assert job["timeout-minutes"] <= 30
    for step in job["steps"]:
        assert "${{" not in step.get("run", ""), step["name"]
        if "uses" in step:
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"]), step["uses"]
        if step.get("uses", "").startswith("actions/checkout@"):
            assert step["with"]["persist-credentials"] is False


def test_it_runs_the_check_with_the_secrets_it_needs(workflow):
    [job] = workflow["jobs"].values()
    [step] = [s for s in job["steps"] if "check-providers" in s.get("run", "")]

    assert step["run"] == 'lattice-rag check-providers --summary "$GITHUB_STEP_SUMMARY"'
    assert {"TYPESAFE_API_KEY", "GEMINI_API_KEY"} <= set(step["env"])
