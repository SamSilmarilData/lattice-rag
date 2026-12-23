"""An in-memory GitHub: the parts of its releases API that publishing and fetching use."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import Any

import httpx

TOKEN = "ghp_fakeTokenOfTheFakeGitHub0000000000"
REPO = "SamSilmarilData/lattice-rag"


class FakeGitHub:
    """Releases by id, as GitHub keeps them. Rules it enforces, because the code relies on them:

    - only the token's owner sees drafts or writes; anyone downloads from a published release
    - publishing a draft creates its git tag, and is refused when the tag has a release already
    - a published release is immutable: it takes no assets
    """

    def __init__(self) -> None:
        self.releases: dict[int, dict[str, Any]] = {}
        self.tags: set[str] = set()
        self.files: dict[tuple[int, str], bytes] = {}
        self.requests: list[httpx.Request] = []
        # Called before a request is answered; may return a response or raise instead
        self.intercept: Callable[[httpx.Request], httpx.Response | None] = lambda _: None

    @property
    def writes(self) -> list[str]:
        return [r.method for r in self.requests if r.method != "GET"]

    def published(self) -> list[dict[str, Any]]:
        return [r for r in self.releases.values() if not r["draft"]]

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self), follow_redirects=True)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        instead = self.intercept(request)
        if instead is not None:
            return instead
        path = request.url.path
        if request.url.host == "github.com":
            return self._download(path)
        if request.url.host == "cdn.example":
            release, name = path.strip("/").split("/", 1)
            return httpx.Response(200, content=self.files[int(release), name])
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"message": "Bad credentials"})
        assert path.startswith(f"/repos/{REPO}/")
        path = path.removeprefix(f"/repos/{REPO}")
        if request.url.host == "uploads.github.com":
            return self._upload(int(path.split("/")[2]), request)
        assert request.url.host == "api.github.com"
        if tag := re.fullmatch(r"/git/ref/tags/(.+)", path):
            return httpx.Response(200 if tag[1] in self.tags else 404, json={"message": "-"})
        if path == "/releases" and request.method == "GET":
            size, page = (int(request.url.params[k]) for k in ("per_page", "page"))
            newest = list(self.releases.values())[::-1]
            return httpx.Response(200, json=newest[(page - 1) * size : page * size])
        if path == "/releases" and request.method == "POST":
            number = max(self.releases, default=0) + 1
            release = {"id": number, "draft": False, "prerelease": False, "make_latest": "true"}
            release |= {"assets": [], **json.loads(request.content)}
            self.releases[number] = release
            return httpx.Response(201, json=release)
        number = int(path.split("/")[2])
        if number not in self.releases:
            return httpx.Response(404, json={"message": "Not Found"})
        release = self.releases[number]
        if request.method == "DELETE":
            del self.releases[number]
            return httpx.Response(204)
        if request.method == "PATCH":
            changes = json.loads(request.content)
            if release["draft"] and changes.get("draft") is False:
                if any(r["tag_name"] == release["tag_name"] for r in self.published()):
                    return httpx.Response(422, json={"message": "tag_name already_exists"})
                self.tags.add(release["tag_name"])
            release |= changes
        return httpx.Response(200, json=release)

    def _upload(self, number: int, request: httpx.Request) -> httpx.Response:
        release = self.releases[number]
        if not release["draft"]:
            return httpx.Response(422, json={"message": "Cannot upload to immutable release"})
        name = request.url.params["name"]
        self.files[number, name] = request.content
        digest = f"sha256:{hashlib.sha256(request.content).hexdigest()}"
        asset = {"name": name, "digest": digest, "state": "uploaded"}
        release["assets"].append(asset)
        return httpx.Response(201, json=asset)

    def _download(self, path: str) -> httpx.Response:
        """As github.com does: a redirect to storage on another host."""
        tag, name = path.removeprefix(f"/{REPO}/releases/download/").split("/")
        for release in self.published():
            if release["tag_name"] == tag and (release["id"], name) in self.files:
                location = f"https://cdn.example/{release['id']}/{name}"
                return httpx.Response(302, headers={"location": location})
        return httpx.Response(404, text="Not Found")
