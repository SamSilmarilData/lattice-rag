"""Check the eval report's token usage against what one provider really sent.

Runs the first few Gold Set queries through the Live Tier with a single Model Pool member,
records the ``usage`` in each raw provider response, and compares the sum with the report.
Prints the rate-limit header names the provider sent, never their values or other headers.

Spends real quota: one generation call per query (more on a refusal) and the Jev calls of
the judge. Needs the provider's key and TYPESAFE_API_KEY in the environment or .env. Works
on a copy of the database, so a running server is not disturbed.

    python scripts/sample_provider_usage.py gemini:gemini-3.5-flash-lite --queries 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

PROVIDER_HOSTS = ("generativelanguage.googleapis.com", "api.groq.com", "api.cloudflare.com")


def _wire_total(body: dict[str, Any]) -> int:
    usage = body.get("usage") or body.get("usageMetadata") or {}
    return int(usage.get("total_tokens") or usage.get("totalTokenCount") or 0)


async def sample(member: str, queries: int) -> int:
    from lattice_rag.cli import _build_harness, _close_harness
    from lattice_rag.eval import EvalRunner, JevEvaluator
    from lattice_rag.eval.runner import token_summary

    responses: list[tuple[int, int]] = []
    header_names: set[str] = set()
    send = httpx.AsyncClient.send

    async def recording_send(self: httpx.AsyncClient, request: httpx.Request, **kw: Any) -> Any:
        response = await send(self, request, **kw)
        if request.url.host in PROVIDER_HOSTS and not kw.get("stream"):
            body = json.loads(await response.aread())
            responses.append((response.status_code, _wire_total(body)))
            header_names.update(
                h for h in response.headers if "ratelimit" in h or h == "retry-after"
            )
        return response

    httpx.AsyncClient.send = recording_send  # type: ignore[method-assign]
    harness = await _build_harness()
    judge = JevEvaluator(api_key=harness["config"].typesafe_api_key)
    try:
        report = await EvalRunner(
            orchestrator=harness["orchestrator"],
            evaluator=judge,
            embedding_service=harness["embed_svc"],
        ).run_evaluation(limit=queries)
    finally:
        await judge.close()
        await _close_harness(harness)
        httpx.AsyncClient.send = send  # type: ignore[method-assign]

    total, per_model = token_summary(report)
    wire = sum(tokens for _, tokens in responses)
    reported = report.total_usage.total if report.total_usage else 0
    print(f"Report: {total}", *per_model, sep="\n  ")
    print(f"Provider responses: {[status for status, _ in responses]}, usage sum {wire:,}")
    print(f"Rate-limit headers sent: {sorted(header_names) or 'none'}")
    print("MATCH" if wire == reported else f"MISMATCH: report {reported:,}, provider {wire:,}")
    return 0 if wire == reported else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("member", help="one Model Pool member, as in LLM_POOL")
    parser.add_argument("--queries", type=int, default=4, help="Gold Set queries to run")
    args = parser.parse_args()
    from dotenv import load_dotenv

    load_dotenv()  # before reading LATTICEDB_PATH, as the app would
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(os.environ.get("LATTICEDB_PATH", "data/lattice_rag.db"))
        copy = Path(scratch) / source.name
        shutil.copy(source, copy)
        os.environ["LATTICEDB_PATH"] = str(copy)
        os.environ["LLM_POOL"] = args.member
        return asyncio.run(sample(args.member, args.queries))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.exit(main())
