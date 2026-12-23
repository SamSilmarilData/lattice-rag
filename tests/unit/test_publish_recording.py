"""Publishing a baseline's Eval Recording as a release asset, and fetching it (#81).

The seams are the ``publish-recording`` and ``fetch-recording`` commands over a fake GitHub HTTP
API, with the recording made by the eval runner of test_answer_replay.py.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shlex
import stat
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import msgspec
import pytest
from click.testing import CliRunner, Result

from lattice_rag import cli
from lattice_rag.eval import publishing
from lattice_rag.eval import runner as runner_module
from lattice_rag.eval.gate import load_baseline
from lattice_rag.eval.gold_set import gold_set_sha256, load_gold_set
from lattice_rag.security import SECRET_SHAPES, secrets_in
from tests.unit.arm_helpers import as_shipped
from tests.unit.github_fake import TOKEN, FakeGitHub
from tests.unit.test_answer_replay import CHUNKS, Run, _calls, _outcome, write_files

pytestmark = pytest.mark.usefixtures("small_gold_sets")

ROOT = Path(__file__).resolve().parents[2]
TAG = "eval-baseline-3.0.0"


class Workspace:
    """A checkout with a version 3 baseline measured from a recording, and a fake GitHub."""

    def __init__(self, folder: Path, patch: pytest.MonkeyPatch) -> None:
        self.github = FakeGitHub()
        self.recording = folder / "working.jsonl"
        self.dataset, self.baseline = write_files(folder, greeting=True)
        self.report = folder / "run.json"
        self.reports: list[Any] = []
        self.patch = patch

    async def record(self) -> None:
        # A working recording also holds what the baseline does not need: requests of older
        # code, and further Samples
        old = {**CHUNKS, "q2": "Fact 2, as it was."}
        await Run(self.recording, "older", chunks=old).evaluate((self.dataset, self.baseline))
        run = Run(self.recording, "first")
        reports = await run.evaluate_samples((self.dataset, self.baseline), 3)
        self.reports = reports[:2]

    def invoke(self, command: str, *args: Any) -> Result:
        options = [command, *map(str, args), "--baseline", str(self.baseline)]
        return CliRunner().invoke(cli.main, options)

    def measure(self, reports: list[Any], recording: Path, *more: str) -> Result:
        self.report.write_bytes(msgspec.json.encode(as_shipped(reports, self.baseline)))
        data = ["--recording", recording, "--dataset", self.dataset]
        return self.invoke("measure-baseline", self.report, *data, *more)

    def publish(self, recording: Path | None = None) -> Result:
        named = ["--recording", recording or self.recording, "--dataset", self.dataset]
        return self.invoke("publish-recording", *named)

    def fetch(self, *args: Any) -> Result:
        return self.invoke("fetch-recording", *args)

    @property
    def ref(self) -> Any:
        sampled = load_baseline(self.baseline).sampled
        assert sampled is not None
        return sampled.recording


@pytest.fixture
async def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner_module, "detect_kernel_class", lambda: "arm")
    work = Workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(publishing, "http_client", work.github.client)
    monkeypatch.setenv("GH_TOKEN", TOKEN)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    await work.record()
    measured = work.measure(work.reports, work.recording)
    assert measured.exit_code == 0, measured.output
    return work


async def test_a_published_recording_is_fetched_and_replays_the_baselines_scores(
    work, tmp_path, monkeypatch
):
    done = work.publish()
    assert done.exit_code == 0, done.output

    [release] = work.github.published()
    assert release["tag_name"] == TAG
    assert (release["prerelease"], release["make_latest"]) == (True, "false")
    published = work.ref.published
    [asset] = release["assets"]
    content = work.github.files[release["id"], asset["name"]]
    digest = hashlib.sha256(content).hexdigest()
    assert (published.tag, published.asset, published.sha256) == (TAG, asset["name"], digest)
    assert digest[:16] in asset["name"]
    assert work.ref.sha256 == hashlib.sha256(gzip.decompress(content)).hexdigest()

    # A clean clone: the committed baseline, no recording, no token
    work.recording.unlink()
    monkeypatch.delenv("GH_TOKEN")
    work.github.requests.clear()
    fetched = work.fetch()
    assert fetched.exit_code == 0, fetched.output
    assert not any("authorization" in r.headers for r in work.github.requests)

    replay = Run(tmp_path / work.ref.file, "never asked", may_call=frozenset())
    again = await replay.evaluate_samples((work.dataset, work.baseline), 2)
    assert _calls(replay) == 0
    assert [_outcome(r) for r in again] == [_outcome(r) for r in work.reports]
    assert [r.passed_gate for r in again] == [True, True]
    sampled = load_baseline(work.baseline).sampled
    assert sampled is not None
    for k, report in enumerate(again):
        for r in report.results:
            stored = {m: scores[k] for m, scores in sampled.queries[r.query_id].items()}
            assert stored == {m: getattr(r, m) for m in stored}
            assert r.changed is False


def _lines(work: Workspace, release: int) -> bytes:
    [content] = [c for (number, _), c in work.github.files.items() if number == release]
    return gzip.decompress(content)


def _tamper(work: Workspace, old: str, new: str) -> None:
    """Change the recording before its baseline is measured, so their hashes agree."""
    text = work.recording.read_text()
    assert old in text
    work.recording.write_text(text.replace(old, new))
    assert work.measure(work.reports, work.recording).exit_code == 0


# --- What is published ----------------------------------------------------------------------


async def test_the_asset_holds_only_what_the_baseline_needs(work):
    """Per Sample, q1 to q3 each need a Route, a Noul decision, an answer and a judgment, and
    the greeting one judgment, which both Samples share."""
    _tamper(work, '{"key":', '{"note":"not a field of an entry","key":')

    done = work.publish()

    assert done.exit_code == 0, done.output
    entries = [json.loads(line) for line in _lines(work, 1).splitlines()]
    kinds = Counter((e["kind"], e.get("sample")) for e in entries)
    each = {(kind, k): 3 for kind in ("route", "noul", "generation") for k in (0, 1)}
    assert kinds == {**each, ("judgment", None): 7}
    assert "as it was" not in _lines(work, 1).decode()
    assert not any("note" in e for e in entries)
    recorded = len(work.recording.read_text().splitlines())
    assert f"{len(entries)} entries" in done.output
    assert f"({recorded - len(entries)} entries the baseline does not need" in done.output


def _refused(work: Workspace, done: Result, why: str) -> None:
    assert done.exit_code == 1
    assert why in done.output
    assert work.github.writes == []
    assert work.ref.published is None


async def test_only_the_recording_the_baseline_was_measured_from_is_published(work, tmp_path):
    other = tmp_path / "other.jsonl"
    other.write_text(work.recording.read_text().split("\n", 1)[1])

    _refused(work, work.publish(other), "is not the Eval Recording the baseline was measured from")


async def test_a_recording_that_lacks_a_needed_request_is_refused(work):
    """The baseline names a key its file does not hold, as after a bad merge."""
    text = work.baseline.read_text()
    sampled = load_baseline(work.baseline).sampled
    assert sampled is not None
    [route, *_] = sampled.requests["arm"]["q1"].decisions[1]
    work.baseline.write_text(text.replace(route, "v1:unknown"))

    _refused(work, work.publish(), "lacks 1 of the 25 requests the baseline needs")


async def test_another_gold_set_than_the_baselines_is_refused(work):
    work.dataset.write_text(work.dataset.read_text().replace("A greeting.", "Hi."))

    _refused(work, work.publish(), "not the Gold Set the baseline was measured on")


async def test_a_version_that_makes_no_tag_is_refused(work):
    work.baseline.write_text(work.baseline.read_text().replace('"3.0.0"', '"3.0/../x"', 1))

    _refused(work, work.publish(), "cannot be used in a tag")


async def test_a_version_2_baseline_has_nothing_to_publish_or_fetch(work, tmp_path):
    folder = tmp_path / "old"
    folder.mkdir()
    _, work.baseline = write_files(folder)

    for done in (work.publish(), work.fetch()):
        assert done.exit_code == 1
        assert "only a version 3 baseline has an Eval Recording" in done.output
    assert work.github.requests == []


async def test_a_recording_that_was_added_to_can_still_be_published(work, tmp_path):
    """The confirming Sample was drawn on the measured file itself instead of on a copy. The
    message gives the command that gets that file back, into a file of its own: an earlier copy
    can hold Samples paid for since."""
    folder = tmp_path / "my runs $HOME; x"
    folder.mkdir()
    work.recording = work.recording.rename(folder / work.recording.name)
    earlier = folder / "working.measured.jsonl"
    earlier.write_text("paid for\n")
    measured = work.recording.read_bytes()
    more = Run(work.recording, "confirm")
    await more.evaluate_samples((work.dataset, work.baseline), 4)
    assert work.recording.read_bytes().startswith(measured)
    before = work.baseline.read_bytes()

    done = work.publish()

    assert done.exit_code == 1
    assert work.github.requests == []
    assert work.baseline.read_bytes() == before
    [command] = [line for line in done.output.splitlines() if line.strip().startswith("head ")]
    subprocess.run(command, shell=True, check=True, cwd=tmp_path)
    assert earlier.read_text() == "paid for\n"
    [copy] = set(folder.iterdir()) - {earlier, work.recording}
    assert copy.read_bytes() == measured
    assert f"--recording {shlex.quote(str(copy))}" in done.output
    assert work.publish(copy).exit_code == 0


async def test_a_recording_that_is_another_one_has_no_such_way_back(work):
    _tamper(work, ANSWER, "another answer")
    work.recording.write_bytes(work.recording.read_bytes().replace(b"another answer", b"edited"))

    done = work.publish()

    assert done.exit_code == 1
    assert "is not the Eval Recording the baseline was measured from" in done.output
    assert "head -n" not in done.output


# --- Secrets --------------------------------------------------------------------------------

ANSWER = "older on q1"


RANDOM = "Ab1" * 12
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJzYW0ifQ.c2ln"
NAMED = "a value named as a secret"
# What a recording could hold, and what the refusal calls it
SECRETS = [
    # In the file this one follows the letter n of an escaped line break
    ("\\nsk-" + RANDOM, "an sk- API key"),
    ("gsk_" + RANDOM, "a Groq API key"),
    ("AIza" + RANDOM, "a Google API key"),
    ("AQ." + RANDOM, "a Google API key"),
    ("cfut_" + RANDOM, "a Cloudflare token"),
    ("cfat_" + RANDOM, "a Cloudflare token"),
    ("cfk_" + RANDOM, "a Cloudflare token"),
    ("ghp_" + RANDOM, "a GitHub token"),
    ("github_pat_" + RANDOM, "a GitHub token"),
    ("hf_" + RANDOM, "a Hugging Face token"),
    ("AKIA" + "ABCD2345" * 2, "an AWS access key"),
    (JWT, "a JSON Web Token"),
    ("-----BEGIN RSA PRIVATE" + " KEY-----", "a private key"),
    ("Bearer " + RANDOM, "a bearer token"),
    ("Authorization: Basic c2FtOmh1bnRlcjI=", "a password for basic authentication"),
    ("redis://default:hunter22@cache.internal", "a password in a URL"),
    ("GROQ_API_KEY=" + RANDOM, NAMED),
    ("TYPESAFE_API_KEY=" + "abcdef" * 6, NAMED),
    ("x-api-key: " + RANDOM, NAMED),
    ('{\\"api_key\\": \\"' + RANDOM + '\\"}', NAMED),
    ("?token=" + RANDOM, NAMED),
    ("**api_key**: `" + RANDOM + "`", NAMED),
    ("The secret = " + "abcDEF" * 6 + ".", NAMED),
    ("CLOUDFLARE_ACCOUNT_ID=" + "0a1b2c3d" * 4, NAMED),
]


def test_every_shape_of_secret_is_tried_below():
    assert {kind for _, kind in SECRETS} == set(SECRET_SHAPES)


@pytest.mark.parametrize(("secret", "kind"), SECRETS)
async def test_a_recording_that_holds_a_secret_is_not_published(work, secret, kind):
    _tamper(work, ANSWER, secret)

    done = work.publish()

    _refused(work, done, f"generation of q1, response: {kind}")
    assert RANDOM not in done.output and "hunter22" not in done.output
    assert work.github.requests == []


@pytest.mark.parametrize(
    "text",
    [
        "This is risk-free-and-task-based-work-for-everyone.",
        "Basic responsibilities: password: required, api_key=config.typesafe_api_key.get_value()",
        "Authorization: Basic is not used; token: Optional[str]",
    ],
)
async def test_ordinary_text_about_secrets_is_published(work, text):
    _tamper(work, ANSWER, text)

    done = work.publish()

    assert done.exit_code == 0, done.output


async def test_a_name_and_its_value_are_read_together(work):
    """A key whose shape is unknown, in a structure and not in one text."""
    _tamper(work, '"response":{"answer":', f'"response":{{"x-api-key":"{RANDOM}","answer":')

    _refused(work, work.publish(), f"generation of q1, response: {NAMED}")


async def test_a_secret_in_the_query_id_is_not_shown(work):
    secret = "gsk_" + RANDOM
    _tamper(work, '"query_id":"q1"', f'"query_id":"{secret}"')

    done = work.publish()

    _refused(work, done, "of an unknown query, query_id: a Groq API key")
    assert secret not in done.output


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("TYPESAFE_API_KEY", "plain-looking"),
        ("GROQ_API_KEY", "plain-looking"),
        ("GEMINI_API_KEY", "plain-looking"),
        ("CLOUDFLARE_API_TOKEN", "plain-looking"),
        ("CLOUDFLARE_ACCOUNT_ID", "plain-looking"),
        ("ADMIN_API_KEY", "plain-looking"),
        ("REDIS_URL", "redis://default:plain-looking@cache.internal:6379"),
        # GH_TOKEN is the one used to publish
        ("GITHUB_TOKEN", "plain-looking"),
    ],
)
async def test_this_machines_own_credentials_are_found_whatever_they_look_like(
    work, monkeypatch, name, value
):
    monkeypatch.setenv(name, value)
    _tamper(work, ANSWER, "so plain-looking a word")

    done = work.publish()

    _refused(work, done, "generation of q1, response: one of this machine's own credentials")
    assert "plain-looking" not in done.output


async def test_the_token_it_publishes_with_is_searched_for(work):
    _tamper(work, ANSWER, f"so {TOKEN} a word")

    _refused(work, work.publish(), "one of this machine's own credentials")


@pytest.mark.parametrize("written", ["plain/looking", "plain%2Flooking"])
async def test_a_redis_password_is_found_quoted_or_not(work, monkeypatch, written):
    monkeypatch.setenv("REDIS_URL", "redis://:plain%2Flooking@cache.internal")
    _tamper(work, ANSWER, f"so {written} a word")

    _refused(work, work.publish(), "one of this machine's own credentials")


async def test_a_placeholder_credential_is_not_searched_for(work, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    _tamper(work, ANSWER, "a fake answer")

    assert work.publish().exit_code == 0


async def test_a_secret_used_as_a_name_is_found_and_not_shown(work):
    secret = "gsk_" + "Ab1" * 12
    _tamper(work, '"response":{"answer":"older on q1', f'"response":{{"{secret}":1,"answer":"')

    done = work.publish()

    _refused(work, done, "generation of q1, response: a Groq API key")
    assert secret not in done.output


async def test_an_example_from_the_public_gold_set_is_no_secret(work):
    """The corpus documents what gets redacted, and every prompt quotes the corpus."""
    example = "redis://:secret@host"
    text = work.dataset.read_text()
    work.dataset.write_text(text.replace("LatticeDB is embedded.", f"Use {example}. {{}}", 1))
    text = work.dataset.read_text().replace("{}", "LatticeDB is embedded.")
    work.dataset.write_text(text)
    sha = gold_set_sha256(load_gold_set(work.dataset))
    work.reports = [msgspec.structs.replace(r, gold_set_sha256=sha) for r in work.reports]
    _tamper(work, ANSWER, f"Set {example} and risk-free-returns-for-everyone.")

    done = work.publish()

    assert done.exit_code == 0, done.output


def test_the_gold_set_itself_passes_the_scan_only_as_public_text():
    """Were the committed Gold Set to hold an example the scan did not know as public, no
    baseline could be published."""
    text = (ROOT / "eval_dataset.json").read_text()

    assert secrets_in(text, known=[]) != []
    assert secrets_in(text, known=[], public=text) == []


@pytest.mark.parametrize("written", ["api_key='{}'", "token: {}.", "api_key: `{}`"])
def test_a_public_example_may_get_another_name(written):
    """An answer can call the corpus's example something else; another value is still a secret."""
    public = (ROOT / "eval_dataset.json").read_text()
    example = "sk-live_9876543210abcdef"
    assert example in public

    assert secrets_in(written.format(example), known=[], public=public) == []
    assert secrets_in(written.format(RANDOM), known=[], public=public) == [NAMED]


# --- One release per baseline ---------------------------------------------------------------


@pytest.mark.parametrize("state", ["published", "draft", "git tag"])
async def test_a_tag_that_exists_is_refused_and_left_alone(work, state):
    github = work.github
    if state == "git tag":
        github.tags.add(TAG)
    else:
        github.releases[1] = {"id": 1, "tag_name": TAG, "draft": state == "draft", "assets": []}
        # Far enough back for GitHub to list it on a later page
        for n in range(2, 103):
            github.releases[n] = {"id": n, "tag_name": f"v{n}", "draft": False}
    before = json.dumps(github.releases)

    _refused(work, work.publish(), f"{TAG} already exists on GitHub")

    assert json.dumps(github.releases) == before


async def test_a_baseline_is_published_once(work):
    assert work.publish().exit_code == 0
    work.github.requests.clear()

    again = work.publish()

    assert again.exit_code == 1
    assert f"already published as {TAG}" in again.output
    assert work.github.requests == []


async def test_two_publishers_of_one_tag_do_not_share_a_release(work):
    """The other one published between this one's check and its last step."""

    def overtake(request: httpx.Request) -> None:
        if request.method == "PATCH":
            work.github.releases[99] = {"id": 99, "tag_name": TAG, "draft": False, "assets": []}

    work.github.intercept = overtake

    done = work.publish()

    assert done.exit_code == 1
    assert "already_exists" in done.output
    assert list(work.github.releases) == [99]
    assert work.ref.published is None


async def test_measuring_again_after_publishing_makes_a_version_of_its_own(work):
    assert work.measure(work.reports, work.recording).exit_code == 0
    assert load_baseline(work.baseline).version == "3.0.0"
    assert work.publish().exit_code == 0

    assert work.measure(work.reports, work.recording).exit_code == 0

    assert load_baseline(work.baseline).version == "3.1.0"
    assert work.ref.published is None
    assert work.publish().exit_code == 0
    tags = [r["tag_name"] for r in work.github.published()]
    assert tags == [TAG, "eval-baseline-3.1.0"]


# --- When GitHub fails ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "host", "why"),
    [
        ("POST", "uploads.github.com", "GitHub answered 502"),
        ("PATCH", "api.github.com", "GitHub answered 502"),
    ],
)
async def test_a_failed_publish_leaves_no_release_behind(work, method, host, why):
    work.github.intercept = lambda r: (
        httpx.Response(502, text="Bad gateway")
        if (r.method, r.url.host) == (method, host)
        else None
    )

    done = work.publish()

    assert done.exit_code == 1
    assert why in done.output
    assert (work.github.releases, work.github.tags) == ({}, set())
    assert work.ref.published is None


async def test_a_file_changed_on_the_way_is_not_made_public(work):
    def corrupt(request: httpx.Request) -> httpx.Response | None:
        if request.url.host != "uploads.github.com":
            return None
        return httpx.Response(201, json={"digest": "sha256:other"})

    work.github.intercept = corrupt

    done = work.publish()

    assert done.exit_code == 1
    assert "stored another file" in done.output
    assert work.github.releases == {}


async def test_a_release_whose_state_is_unknown_is_named(work):
    """The connection is lost while publishing: the release may be public, so nobody deletes it."""

    def lose_connection(request: httpx.Request) -> None:
        if request.method == "PATCH":
            work.github.releases[1]["draft"] = False
            raise httpx.ConnectError("connection lost")

    work.github.intercept = lose_connection

    done = work.publish()

    assert done.exit_code == 1
    assert "(id 1) may still be there" in done.output
    assert "connection lost" in done.output
    assert list(work.github.releases) == [1]
    assert work.ref.published is None


async def test_a_refused_token_is_reported_without_it(work, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "ghp_" + "Wrong1" * 6)

    done = work.publish()

    _refused(work, done, "GitHub answered 401")
    assert "Wrong1" not in done.output


@pytest.mark.parametrize(("code", "expected"), [(0, 0), (1, 1)])
async def test_the_github_clis_token_is_the_fallback(work, tmp_path, monkeypatch, code, expected):
    monkeypatch.delenv("GH_TOKEN")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir()
    gh.write_text(f'#!/bin/sh\n[ "$*" = "auth token" ] && echo {TOKEN}\nexit {code}\n')
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{gh.parent}:/bin:/usr/bin")

    done = work.publish()

    assert done.exit_code == expected, done.output
    if expected:
        assert "set GH_TOKEN or run `gh auth login`" in done.output


def _after_publishing(work: Workspace, action: Any) -> None:
    """Do ``action`` just after the release went public, before the command goes on."""
    answer = work.github.__call__

    def then(request: httpx.Request) -> httpx.Response:
        response = answer(request)
        if request.method == "PATCH":
            action()
        return response

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(then), follow_redirects=True)

    work.patch.setattr(publishing, "http_client", client)


def _reference_to_paste(output: str) -> Any:
    return json.loads(output[output.index("{") : output.rindex("}") + 1])


async def test_a_baseline_changed_during_the_upload_is_kept(work):
    changed = work.baseline.read_text().replace('"3.0.0"', '"3.0.1"', 1)
    _after_publishing(work, lambda: work.baseline.write_text(changed))

    done = work.publish()

    assert done.exit_code == 1
    assert f"{TAG} is public" in done.output
    assert work.baseline.read_text() == changed
    [asset] = work.github.published()[0]["assets"]
    assert _reference_to_paste(done.output)["published"]["asset"] == asset["name"]


async def test_a_baseline_that_cannot_be_written_stays_whole(work):
    before = work.baseline.read_text()

    def full(*_: Any) -> None:
        raise OSError(28, "No space left on device")

    _after_publishing(work, lambda: work.patch.setattr(os, "replace", full))

    done = work.publish()

    assert done.exit_code == 1
    assert f"{TAG} is public" in done.output
    assert "No space left on device" in done.output
    assert work.baseline.read_text() == before
    # Pasting what it printed completes the publish
    data = json.loads(before)
    data["sampled"]["recording"] = _reference_to_paste(done.output)
    work.baseline.write_text(json.dumps(data))
    assert work.fetch().exit_code == 0


async def test_publishing_keeps_the_baselines_file_mode(work):
    work.baseline.chmod(0o644)

    assert work.publish().exit_code == 0

    assert stat.S_IMODE(work.baseline.stat().st_mode) == 0o644


def _timeout() -> httpx.Response:
    raise httpx.ReadTimeout("timed out")


def _interrupt() -> httpx.Response:
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (_timeout, "timed out"),
        (_interrupt, "KeyboardInterrupt"),
        (lambda: httpx.Response(502, text="Bad gateway"), "GitHub answered 502"),
        (lambda: httpx.Response(201, text="<html>"), "no JSON"),
    ],
)
async def test_a_draft_whose_creation_got_no_answer_is_mentioned(work, answer, why):
    """GitHub may have made it. It has no id here, and another publisher's draft can have the
    same tag, so it is not deleted."""

    def lose_answer(request: httpx.Request) -> httpx.Response | None:
        if (request.method, request.url.host) != ("POST", "api.github.com"):
            return None
        body = json.loads(request.content)
        work.github.releases[1] = {"id": 1, "assets": [], **body}
        return answer()  # type: ignore[no-any-return]

    work.github.intercept = lose_answer

    done = work.publish()

    assert done.exit_code == 1
    assert why in done.output
    assert f"a draft of {TAG} may exist" in " ".join(done.output.split())
    assert list(work.github.releases) == [1]


async def test_an_upload_answered_without_json_is_cleaned_up(work):
    work.github.intercept = lambda r: (
        httpx.Response(201, text="<html>") if r.url.host == "uploads.github.com" else None
    )

    done = work.publish()

    assert done.exit_code == 1
    assert "no JSON" in done.output
    assert work.github.releases == {}


# --- Fetching -------------------------------------------------------------------------------


async def test_fetching_again_only_checks_the_file(work, tmp_path):
    work.publish()
    target = tmp_path / "mine.jsonl"
    assert "fetched and verified" in work.fetch("--output", target).output
    work.github.requests.clear()

    again = work.fetch("--output", target)

    assert again.exit_code == 0
    assert "already here, verified" in again.output
    assert work.github.requests == []


async def test_a_file_that_is_not_the_recording_is_never_replaced(work, tmp_path):
    work.publish()
    target = tmp_path / work.ref.file
    target.write_text("my own work\n")

    done = work.fetch()

    assert done.exit_code == 1
    assert "is not the baseline's recording" in done.output
    assert target.read_text() == "my own work\n"


async def test_a_file_that_appears_during_the_download_is_kept(work, tmp_path):
    work.publish()
    target = tmp_path / work.ref.file

    def appear(request: httpx.Request) -> None:
        if request.url.host == "cdn.example":
            target.write_text("my own work\n")

    work.github.intercept = appear

    done = work.fetch()

    assert done.exit_code == 1
    assert "File exists" in done.output
    assert target.read_text() == "my own work\n"


async def test_a_folder_with_the_recordings_name_is_no_recording(work, tmp_path):
    work.publish()
    (tmp_path / work.ref.file).mkdir()

    done = work.fetch()

    assert done.exit_code == 1
    assert "is not the baseline's recording" in done.output


async def test_a_damaged_archive_the_baseline_names_is_an_error(work):
    work.publish()
    [key] = work.github.files
    content = work.github.files[key]
    damaged = content[:10] + b"\xff" * 20 + content[30:]
    work.github.files[key] = damaged
    text = work.baseline.read_text()
    digest = hashlib.sha256(damaged).hexdigest()
    work.baseline.write_text(text.replace(work.ref.published.sha256, digest))

    done = work.fetch()

    assert done.exit_code == 1
    assert "is not a compressed recording" in done.output


def _missing(work: Workspace) -> None:
    work.github.files.clear()


def _altered(work: Workspace) -> None:
    [key] = work.github.files
    altered = _lines(work, 1).replace(b"older on q1", b"other on q1")
    assert altered != _lines(work, 1)
    work.github.files[key] = gzip.compress(altered, mtime=0)


def _unreachable(work: Workspace) -> None:
    def fail(request: httpx.Request) -> None:
        raise httpx.ConnectError("no route to host")

    work.github.intercept = fail


@pytest.mark.parametrize(
    ("damage", "why"),
    [
        (_missing, "GitHub answered 404"),
        (_altered, "It was altered or damaged"),
        (_unreachable, "no route to host"),
    ],
)
async def test_a_missing_or_altered_asset_is_an_error_and_writes_nothing(
    work, tmp_path, damage, why
):
    work.publish()
    damage(work)
    before = sorted(tmp_path.iterdir())

    done = work.fetch()

    assert done.exit_code == 1
    assert why in done.output
    assert sorted(tmp_path.iterdir()) == before


async def test_an_asset_with_another_recording_inside_is_refused(work, tmp_path):
    """The baseline's two hashes disagree, as after a bad merge."""
    work.publish()
    work.baseline.write_text(work.baseline.read_text().replace(work.ref.sha256, "0" * 64))

    done = work.fetch()

    assert done.exit_code == 1
    assert "does not hold the recording the baseline names" in done.output
    assert not (tmp_path / work.ref.file).exists()


async def test_a_recording_that_was_never_published_says_so(work):
    done = work.fetch()

    assert done.exit_code == 1
    assert "is not published" in done.output


async def test_a_reference_cannot_name_a_path(work, tmp_path):
    """The baseline comes from a pull request, and its names become a URL and a file."""
    work.publish()
    work.baseline.write_text(work.baseline.read_text().replace(work.ref.file, "../escaped.jsonl"))
    work.github.requests.clear()

    done = work.fetch()

    assert done.exit_code == 1
    assert "is malformed" in done.output
    assert work.github.requests == []


async def test_a_folder_that_does_not_exist_is_reported(work, tmp_path):
    work.publish()

    done = work.fetch("--output", tmp_path / "nowhere" / "r.jsonl")

    assert done.exit_code == 1
    assert "cannot be written" in done.output


# --- A Kernel Class added after publishing --------------------------------------------------


async def test_a_kernel_class_is_added_on_top_of_the_fetched_recording(work, tmp_path, monkeypatch):
    """The baseline names the trimmed file from then on, so the new run starts from that one,
    not from the working recording it was trimmed from."""
    files = work.dataset, work.baseline
    work.publish()
    first = _lines(work, 1)
    copy = tmp_path / "avx2.jsonl"
    assert work.fetch("--output", copy).exit_code == 0
    monkeypatch.setattr(runner_module, "detect_kernel_class", lambda: "avx2")
    chunks = {**CHUNKS, "q2": "Fact 2, on avx2."}

    async def run_on_avx2(recording: Path) -> list[Any]:
        run = Run(recording, "avx2", chunks=chunks)
        report = await run.evaluate(files)
        assert run.groq.questions == ["q2"]
        return [report]

    reports = await run_on_avx2(work.recording)
    wrong = work.measure(reports, work.recording, "--add-kernel-class")
    assert wrong.exit_code == 1
    assert "lattice-rag fetch-recording" in wrong.output

    reports = await run_on_avx2(copy)
    added = work.measure(reports, copy, "--add-kernel-class")
    assert added.exit_code == 0, added.output
    assert load_baseline(work.baseline).version == "3.1.0"
    assert work.ref.published is None

    assert work.publish(copy).exit_code == 0
    assert _lines(work, 2).startswith(first)
    fetched = tmp_path / "again.jsonl"
    assert work.fetch("--output", fetched).exit_code == 0
    replay = Run(fetched, "never asked", chunks=chunks, may_call=frozenset())
    [again] = await replay.evaluate_samples(files, 1)
    assert _outcome(again) == _outcome(reports[0])
    assert again.passed_gate is True
