"""Run the real `lattice-rag eval` offline: fake Jev and Pinned Eval Model, real everything else.

For checking a change to the eval command, runner or recording without spending quota. The local
models, retrieval, the recording on disk and the gate are real; Jev and the pinned model give
made-up answers that depend only on the request, and any other network connection is refused. The
scores mean nothing, so the gate usually fails (exit 1).

    python scripts/fake_eval.py --recording <scratch>/r.jsonl                 # fill a recording
    python scripts/fake_eval.py --recording <scratch>/r.jsonl --replay only   # replay it
    python scripts/fake_eval.py --full --recording <scratch>/r.jsonl          # the whole Gold Set

Every other option goes to `lattice-rag eval`. Without ``--full`` or ``--dataset`` the run uses
the first 10 factoid queries and one chitchat query, with only the Documents they need. Provider
keys that are not set in the environment get a fake value, whatever .env holds; set one to
nothing (``GEMINI_API_KEY= python scripts/fake_eval.py ...``) to run without it.

``--recording`` is required, so made-up answers never reach your working Eval Recording. Needs
the local models in their cache: `lattice-rag hermetic` downloads them.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lattice_rag.eval.gold_set import GoldSet

ROOT = Path(__file__).resolve().parent.parent
# `lattice-rag eval`'s default --recording
WORKING_RECORDING = "eval_recording.jsonl"
KEYS = (
    "TYPESAFE_API_KEY",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "CLOUDFLARE_API_TOKEN",
    "CLOUDFLARE_ACCOUNT_ID",
)


def small_gold_set(gold_set: GoldSet) -> GoldSet:
    """The smallest valid part of ``gold_set``: one full Slice, one chitchat query, and the
    Documents that hold their Gold Passages and expected entities."""
    import msgspec

    from lattice_rag.eval.gold_set import MIN_SLICE_QUERIES, find_problems

    queries = [q for q in gold_set.queries if q.slice == "factoid"][:MIN_SLICE_QUERIES]
    queries += [q for q in gold_set.queries if q.slice == "chitchat"][:1]
    cited = {p.document_id for q in queries for p in q.gold_passages}
    small = msgspec.structs.replace(
        gold_set, queries=queries, corpus=[d for d in gold_set.corpus if d.document_id in cited]
    )
    for doc in gold_set.corpus:
        problems = find_problems(small)
        if not problems:
            break
        with_doc = msgspec.structs.replace(small, corpus=[*small.corpus, doc])
        if doc.document_id not in cited and len(find_problems(with_doc)) < len(problems):
            small = with_doc
    return small


def _draw(*parts: Any) -> float:
    """A number in [0, 1) that depends only on ``parts``."""
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()
    return int.from_bytes(digest[:4]) / 2**32


class FakeJev:
    """Stands in for ``AsyncTypeSafeClient``."""

    def __init__(self, **_: Any) -> None: ...

    async def system_one(self, state: Any, questions: Any, **_: Any) -> Any:
        from typesafe_sdk import Choice, Noul, SystemOneResponse

        answers: dict[str, Any] = {}
        for name, question in questions.items():
            draw = round(_draw(state, name), 3)
            if isinstance(question, Choice):
                chosen = {"choice": "hybrid", "confidence": 0.9, "probabilities": {"hybrid": 0.9}}
                answers[name] = {"type": "choice", **chosen}
            elif isinstance(question, Noul):
                # The judge's one Noul is its contradiction veto; the guardrail's keep Chunks
                answers[name] = {"type": "noul", "noul": 0.1 if name == "contradiction" else draw}
            else:
                legend = {str(i): c for i, c in enumerate(question.criteria)}
                score = {"score": 2 + 2 * draw, "confidence": 0.8, "legend": legend}
                answers[name] = {"type": "score", **score, "probabilities": {"0": 1.0}}
        usage = {"input_tokens": 50, "output_tokens": 2}
        body = {"model": "fake-jev", "usage": usage, "answers": answers}
        return SystemOneResponse.model_validate_json(json.dumps(body))

    async def aclose(self) -> None: ...


def _fake_answers(build: Callable[..., Any]) -> Callable[..., Any]:
    """An adapter builder whose adapters build real requests and make up the answers."""

    def built(*args: Any) -> Any:
        from lattice_rag.token_usage import TokenUsage

        adapter = build(*args)

        async def synthesize(query: str, *_: Any, outcome: Any = None, **__: Any) -> str:
            if outcome is not None:
                outcome.usage = TokenUsage(prompt=100, completion=20, total=120)
                outcome.finish_reason = "stop"
            return f"Made-up answer to: {query} [Chunk 1]"

        adapter.synthesize = synthesize
        return adapter

    return built


def _refuse_connections() -> None:
    connect = socket.socket.connect

    def local_only(self: socket.socket, address: Any) -> None:
        if self.family != socket.AF_UNIX:
            raise ConnectionRefusedError("fake_eval.py makes no network connections")
        connect(self, address)

    socket.socket.connect = local_only  # type: ignore[method-assign, assignment]


def main(args: list[str]) -> None:
    if "--help" in args or not any(a.split("=")[0] == "--recording" for a in args):
        sys.exit(__doc__)
    if any(Path(a.split("=")[-1]).name == WORKING_RECORDING for a in args):
        sys.exit(f"{WORKING_RECORDING} is the working Eval Recording: name another file")
    for name in KEYS:
        os.environ.setdefault(name, "fake")
    _refuse_connections()

    # Before anything imports the client by name
    import typesafe_sdk

    typesafe_sdk.AsyncTypeSafeClient = FakeJev  # type: ignore[assignment, misc]

    import msgspec

    from lattice_rag import cli
    from lattice_rag.eval import pinned_model
    from lattice_rag.eval.gold_set import load_gold_set
    from lattice_rag.generation import model_pool

    for provider, build in model_pool.ADAPTERS.items():
        model_pool.ADAPTERS[provider] = _fake_answers(build)
        pinned_model.FIXED_PACE_SECONDS[provider] = 0.0

    with tempfile.TemporaryDirectory() as folder:
        if "--full" in args:
            args = [a for a in args if a != "--full"]
        elif not any(a.split("=")[0] == "--dataset" for a in args):
            small = Path(folder) / "small_gold_set.json"
            gold_set = small_gold_set(load_gold_set(ROOT / "eval_dataset.json"))
            small.write_bytes(msgspec.json.encode(gold_set))
            args = [*args, "--dataset", str(small)]
        cli.main(["eval", *args])


if __name__ == "__main__":
    # Run this checkout's code, also from a worktree
    sys.path.insert(0, str(ROOT / "src"))
    main(sys.argv[1:])
