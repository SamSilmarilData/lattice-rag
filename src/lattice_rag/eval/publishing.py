"""Publishing a baseline's Eval Recording as a GitHub release asset, and fetching it (#81).

Each published version 3 baseline has one pre-release, tagged ``eval-baseline-<version>``, with
one asset: the entries that baseline needs, compressed. The baseline stores the tag, the asset's
name and its SHA-256, and also the name and SHA-256 of the file inside, so a fetched recording
can be told from any other, and a later Kernel Class can be added on top of it.

Publishing is deliberate: nothing else calls it, it needs a token, and it never replaces a
release. Fetching needs no credentials.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import httpx
import msgspec

from lattice_rag.eval.gate import (
    Baseline,
    PublishedAsset,
    RecordingRef,
    SampledMeasurement,
    load_baseline,
)
from lattice_rag.eval.gold_set import GoldSet, gold_set_sha256
from lattice_rag.eval.recording import Entry, EvalRecording, lines_of
from lattice_rag.security import SecretStr, sanitize_error_detail, secrets_in

REPOSITORY: Final = "SamSilmarilData/lattice-rag"
TAG_PREFIX: Final = "eval-baseline-"

# A version with a minor to raise once it is published (``measurement.next_version``)
_VERSION = re.compile(r"\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?")
# What GitHub, a URL and a file name all take as it is
_PLAIN_NAME = re.compile(r"[0-9A-Za-z][0-9A-Za-z._-]*")
_PAGE = 100


class PublishError(ValueError):
    """The recording may not be published, or GitHub refused it."""


class _UnclearError(PublishError):
    """GitHub gave no usable answer, so it may or may not have done what was asked."""


class FetchError(ValueError):
    """The baseline's recording could not be fetched as the baseline describes it."""


@dataclass(frozen=True)
class PreparedRecording:
    """A baseline's recording, ready to upload."""

    reference: RecordingRef
    published: PublishedAsset
    content: bytes  # compressed
    entries: int  # how many it holds
    dropped: int  # entries of the working recording the baseline does not need


def http_client() -> httpx.Client:
    """The client for every request here. It carries no credentials of its own."""
    return httpx.Client(timeout=120, follow_redirects=True)


def needed_keys(sampled: SampledMeasurement) -> frozenset[str]:
    """Every Eval Recording key a replay of the baseline's Samples asks for, on any of its
    Kernel Classes."""
    return frozenset(
        key
        for sent in sampled.requests.values()
        for query in sent.values()
        for key in (*query.generation, *query.judgments, *(k for d in query.decisions for k in d))
        if key is not None
    )


def prepare_recording(
    baseline: Baseline, recording_path: Path, gold_set: GoldSet, credentials: Iterable[str]
) -> PreparedRecording:
    """Check that ``recording_path`` is the baseline's recording and safe to publish, and trim
    and compress it.

    Entries keep their order, so a recording that continues a published one also starts with
    it after trimming.

    Raises:
        PublishError: The baseline is published already or has no usable version, the file is not
            the one it was measured from, or an entry seems to hold a secret. ``credentials``
            are this machine's own; none may appear anywhere.
    """
    sampled = _sampled(baseline, PublishError)
    published = sampled.recording.published
    if published is not None:
        raise PublishError(f"The baseline's recording is already published as {published.tag}.")
    if not _VERSION.fullmatch(baseline.version):
        raise PublishError(f"The baseline version {baseline.version!r} cannot be used in a tag.")
    name = f"{TAG_PREFIX}{baseline.version}"
    if gold_set_sha256(gold_set) != sampled.gold_set_sha256:
        raise PublishError("This is not the Gold Set the baseline was measured on.")
    if _sha256(recording_path.read_bytes()) != sampled.recording.sha256:
        if (measured := lines_of(recording_path, sampled.recording.sha256)) is not None:
            copy = recording_path.with_suffix(".measured.jsonl")
            raise PublishError(
                f"{recording_path} was added to since the baseline was measured from it. Its first "
                f"{measured} lines are what was measured. Copy them out:\n"
                f"  {shlex.join(['head', '-n', str(measured), str(recording_path)])} > "
                f"{shlex.quote(str(copy))}\n"
                f"and publish that file, with --recording {shlex.quote(str(copy))}"
            )
        raise PublishError(
            f"{recording_path} is not the Eval Recording the baseline was measured from "
            f"({sampled.recording.file}, SHA-256 {sampled.recording.sha256}), or has changed since."
        )
    recording = EvalRecording(recording_path, may_call=frozenset())
    needed = needed_keys(sampled)
    entries = recording.entries(needed)
    if len(entries) < len(needed):
        raise PublishError(
            f"{recording_path} lacks {len(needed) - len(entries)} of the {len(needed)} requests "
            "the baseline needs."
        )
    _refuse_secrets(entries, gold_set, credentials)

    # Encoded again, not copied: only the fields of an entry can reach the file
    lines = b"".join(msgspec.json.encode(e) + b"\n" for e in entries)
    content = gzip.compress(lines, mtime=0)
    digest = _sha256(content)
    asset = PublishedAsset(tag=name, asset=f"{name}-{digest[:16]}.jsonl.gz", sha256=digest)
    return PreparedRecording(
        reference=RecordingRef(file=f"{name}.jsonl", sha256=_sha256(lines), published=asset),
        published=asset,
        content=content,
        entries=len(entries),
        dropped=len(recording) - len(entries),
    )


def publish_recording(
    baseline_path: Path,
    recording_path: Path,
    gold_set: GoldSet,
    *,
    token: SecretStr,
    credentials: Iterable[str],
) -> PreparedRecording:
    """Publish the baseline's recording and store where it is in the baseline file.

    From then on the baseline refers to the published file, not to ``recording_path``.

    Raises:
        PublishError: See :func:`prepare_recording`; or the baseline's tag is taken, or GitHub
            failed. The baseline file is left as it was, and so is any other release. When the
            release did become public, the message says so and holds the reference to add.
        BaselineError: The baseline cannot be read.
    """
    baseline = load_baseline(baseline_path)
    before = baseline_path.read_bytes()
    prepared = prepare_recording(
        baseline, recording_path, gold_set, [*credentials, token.get_secret_value(), *_env_tokens()]
    )
    if not os.access(baseline_path, os.W_OK):
        raise PublishError(f"{baseline_path} cannot be written.")
    with http_client() as client:
        _Releases(client, token).publish(prepared, _notes(baseline, prepared))
    _store(baseline_path, before, prepared)
    return prepared


def fetch_recording(baseline_path: Path, target: Path | None = None) -> tuple[Path, bool]:
    """Download the baseline's recording to ``target``, by default under its own name in the
    current folder, and check it against the baseline.

    Returns:
        The file, and whether it was downloaded: one that is already there is only checked.

    Raises:
        FetchError: The recording is not published, cannot be downloaded or is not the one the
            baseline names, or ``target`` holds something else. No file is written or changed.
        BaselineError: The baseline cannot be read.
    """
    ref = _sampled(load_baseline(baseline_path), FetchError).recording
    if ref.published is None:
        raise FetchError(
            f"The recording of {baseline_path} ({ref.file}) is not published: only the machine it "
            "was measured on has it."
        )
    if not all(map(_PLAIN_NAME.fullmatch, (ref.file, ref.published.tag, ref.published.asset))):
        raise FetchError(f"The recording reference in {baseline_path} is malformed.")
    target = target or Path(ref.file)
    if target.exists():
        if not target.is_file() or _sha256(target.read_bytes()) != ref.sha256:
            raise FetchError(
                f"{target} exists and is not the baseline's recording, or has changed since. Move "
                "it away or name another file with --output."
            )
        return target, False
    with http_client() as client:
        lines = _verified(_download(client, ref.published), ref, ref.published)
    try:
        _write_whole(target, lines)
    except OSError as e:
        raise FetchError(f"{target} cannot be written: {e.strerror}") from e
    return target, True


def _store(baseline_path: Path, before: bytes, prepared: PreparedRecording) -> None:
    """Name the published recording in the baseline, which held ``before`` when it was prepared.

    Raises:
        PublishError: The baseline has changed since, or cannot be written. It is left as it is.
    """
    reference = msgspec.to_builtins(prepared.reference)
    try:
        if baseline_path.read_bytes() != before:
            raise OSError("it was changed during the upload")
        data = json.loads(before)
        data["sampled"]["recording"] = reference
        text = json.dumps(data, indent=2) + "\n"
        # The file itself, not a link to it
        _write_whole(baseline_path.resolve(), text.encode(), replace=True)
    except OSError as e:
        raise PublishError(
            f"{prepared.published.tag} is public, but {baseline_path} does not name it: "
            f"{e.strerror or e}. If the baseline is still the one this recording belongs to, "
            f'set its "sampled.recording" to:\n{json.dumps(reference, indent=2)}'
        ) from e


def _env_tokens() -> list[str]:
    return [token for name in ("GH_TOKEN", "GITHUB_TOKEN") if (token := os.environ.get(name))]


def github_token() -> SecretStr:
    """The token to publish with: ``GH_TOKEN``, ``GITHUB_TOKEN``, or the GitHub CLI's own.

    Raises:
        PublishError: There is none.
    """
    token = next(iter(_env_tokens()), "")
    if not token:
        try:
            said = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
            token = said.stdout.strip() if said.returncode == 0 else ""
        except OSError:
            token = ""
    if not token:
        raise PublishError(
            "Publishing needs a GitHub token that may write releases: set GH_TOKEN or run "
            "`gh auth login`."
        )
    return SecretStr(token)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_whole(target: Path, data: bytes, *, replace: bool = False) -> None:
    """Write ``target`` so that it never exists half written.

    Raises:
        OSError: It cannot be written, or exists and is not to be replaced.
    """
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as part:
        try:
            part.write(data)
            part.close()
            if replace:
                shutil.copymode(target, part.name)
                os.replace(part.name, target)
            else:
                os.link(part.name, target)  # refuses a file that is there, unlike a rename
        finally:
            Path(part.name).unlink(missing_ok=True)


def _sampled(baseline: Baseline, error: type[ValueError]) -> SampledMeasurement:
    if baseline.sampled is None:
        raise error(
            f"The baseline is version {baseline.version}: only a version 3 baseline has an Eval "
            "Recording. Measure one with `lattice-rag measure-baseline`."
        )
    return baseline.sampled


def _notes(baseline: Baseline, prepared: PreparedRecording) -> str:
    return (
        f"The Eval Recording behind eval baseline {baseline.version}: {prepared.entries} recorded "
        f"provider responses, with answers from `{baseline.pinned_label()}`. This is not a "
        "release of the software.\n\n"
        "From a checkout whose `eval_baseline.json` names it, `lattice-rag fetch-recording` "
        "downloads and verifies it, without credentials.\n\n"
        f"SHA-256 of the asset: `{prepared.published.sha256}`"
    )


def _refuse_secrets(
    entries: Iterable[Entry], gold_set: GoldSet, credentials: Iterable[str]
) -> None:
    """Refuse entries that hold one of ``credentials`` or something shaped like a secret.

    The Gold Set is public and part of every prompt, so a secret-shaped example quoted from it
    is no leak; one of ``credentials`` always is. Credentials under eight characters are not
    looked for: they are placeholders, and ordinary text holds them.

    The message quotes nothing from the recording but the ids of Gold Set queries.
    """
    known = [c for c in credentials if len(c) >= 8]
    ids = {q.id for q in gold_set.queries}
    public = "\n".join(text for _, text in _texts(msgspec.to_builtins(gold_set)))
    found: list[str] = []
    for entry in entries:
        query = entry.query_id if entry.query_id in ids else "an unknown query"
        for where, text in _texts(msgspec.to_builtins(entry)):
            kinds = secrets_in(text, known=known, public=public)
            found += [f"{entry.kind} of {query}, {where}: {kind}" for kind in kinds]
    if found:
        raise PublishError(
            "Nothing was published: the recording seems to hold secrets.\n  "
            + "\n  ".join(dict.fromkeys(found))
        )


def _texts(value: Any, field: str = "") -> Iterator[tuple[str, str]]:
    """Every string in ``value`` with the top-level field it is in: names too, and each value
    also behind its name, as a setting is written. Not the whole path: a name further in can
    itself be the secret."""
    if isinstance(value, str):
        yield field, value
    elif isinstance(value, dict):
        for name, inner in value.items():
            yield field or name, name
            if isinstance(inner, str):
                yield field or name, f"{name}: {inner}"
            yield from _texts(inner, field or name)
    elif isinstance(value, list):
        for inner in value:
            yield from _texts(inner, field)


def _download(client: httpx.Client, published: PublishedAsset) -> bytes:
    url = f"https://github.com/{REPOSITORY}/releases/download/{published.tag}/{published.asset}"
    try:
        response = client.get(url)
    except httpx.HTTPError as e:
        raise FetchError(f"Could not download {url}: {sanitize_error_detail(str(e))}") from e
    if response.status_code != 200:
        raise FetchError(f"Could not download {url}: GitHub answered {response.status_code}")
    return response.content


def _verified(content: bytes, ref: RecordingRef, published: PublishedAsset) -> bytes:
    """The recording inside ``content``, decompressed only once it is known to be the asset."""
    actual = _sha256(content)
    if actual != published.sha256:
        raise FetchError(
            f"{published.asset} is not the file the baseline names: its SHA-256 is {actual}, not "
            f"{published.sha256}. It was altered or damaged, so nothing was written."
        )
    try:
        lines = gzip.decompress(content)
    except (OSError, EOFError, zlib.error) as e:
        raise FetchError(f"{published.asset} is not a compressed recording.") from e
    if _sha256(lines) != ref.sha256:
        raise FetchError(f"{published.asset} does not hold the recording the baseline names.")
    return lines


def _named(error: BaseException) -> str:
    """What went wrong; an interruption has no text of its own."""
    return str(error) or type(error).__name__


class _Releases:
    """The repository's releases, through GitHub's REST API."""

    def __init__(self, client: httpx.Client, token: SecretStr) -> None:
        self._client = client
        self._token = token

    def publish(self, prepared: PreparedRecording, notes: str) -> None:
        """Create the pre-release: as a draft, then its asset, then public.

        Raises:
            PublishError: The tag is taken, or a call failed. The draft is deleted again.
        """
        tag = prepared.published.tag
        self._refuse_taken(tag)
        flags = {"prerelease": True, "make_latest": "false"}
        body = {"tag_name": tag, "name": f"Recording of {tag}", "body": notes}
        try:
            release = self._json("POST", "/releases", json={**body, **flags, "draft": True})
        except (_UnclearError, KeyboardInterrupt) as e:
            # Not looked up by its tag and deleted: that could be another publisher's draft
            raise PublishError(
                f"{_named(e)}. Nothing is public, but a draft of {tag} may exist: look for it "
                f"under https://github.com/{REPOSITORY}/releases and delete it if it is yours."
            ) from e
        number = release["id"]
        try:
            uploaded = self._json(
                "POST",
                f"/releases/{number}/assets",
                host="uploads",
                params={"name": prepared.published.asset},
                content=prepared.content,
                headers={"Content-Type": "application/gzip"},
            )
            if uploaded.get("digest") not in (None, f"sha256:{prepared.published.sha256}"):
                raise PublishError("GitHub stored another file than the one sent.")
            self._call("PATCH", f"/releases/{number}", json={**flags, "draft": False})
        except BaseException as e:
            self._clean_up(number, tag, e)
            raise

    def _refuse_taken(self, tag: str) -> None:
        """Refuse a tag that has a release, a draft or a git tag already."""
        taken = self._call("GET", f"/git/ref/tags/{tag}", expected=(200, 404)).status_code == 200
        page = 1
        while not taken:
            listed = {"per_page": _PAGE, "page": page}
            releases = self._json("GET", "/releases", params=listed)
            taken = any(r["tag_name"] == tag for r in releases)
            if len(releases) < _PAGE:
                break
            page += 1
        if taken:
            raise PublishError(
                f"{tag} already exists on GitHub, perhaps as a draft, and is never overwritten. "
                "If it belongs to another baseline, give this one a version of its own."
            )

    def _clean_up(self, number: int, tag: str, cause: BaseException) -> None:
        """Delete the release this call made, unless it went public after all."""
        try:
            if self._json("GET", f"/releases/{number}")["draft"]:
                self._call("DELETE", f"/releases/{number}", expected=(204,))
                return
        except PublishError:
            pass  # Reported below: nobody knows what state it is in
        raise PublishError(
            f"Publishing {tag} failed halfway ({_named(cause)}), and its release "
            f"(id {number}) may still be there. Look at it on GitHub and delete it before trying "
            "again."
        ) from cause

    def _json(self, method: str, path: str, **request: Any) -> Any:
        response = self._call(method, path, **request)
        try:
            return response.json()
        except ValueError as e:
            raise _UnclearError(f"GitHub's answer to {method} {path} is no JSON") from e

    def _call(
        self,
        method: str,
        path: str,
        *,
        host: str = "api",
        expected: tuple[int, ...] = (200, 201),
        headers: dict[str, str] | None = None,
        **request: Any,
    ) -> httpx.Response:
        sent = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Authorization": f"Bearer {self._token.get_secret_value()}",
            **(headers or {}),
        }
        url = f"https://{host}.github.com/repos/{REPOSITORY}{path}"
        try:
            response = self._client.request(method, url, headers=sent, **request)
        except httpx.HTTPError as e:
            detail = sanitize_error_detail(str(e))
            raise _UnclearError(f"GitHub could not be reached: {detail}") from e
        if response.status_code not in expected:
            detail = sanitize_error_detail(response.text[:300])
            error = _UnclearError if response.status_code >= 500 else PublishError
            raise error(f"GitHub answered {response.status_code} to {method} {path}: {detail}")
        return response
