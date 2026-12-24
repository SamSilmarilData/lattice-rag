"""Decision Ledger: the Route and Noul decisions of a baseline's Sample 0, committed (#82), and
those filled in since for Prompt Drift (#84).

It lies beside the baseline file and lets Prompt Drift (``eval/drift.py``) rebuild each query's
prompt without keys. One JSON object per line, sorted by query id, kind and key, so that most
merge conflicts resolve by keeping both sides:

```
{"query_id": "q1", "kind": "noul", "key": "v1:<sha256>", "answers": {"relevant_0": 0.8}}
{"query_id": "q1", "kind": "route", "key": "v1:<sha256>", "answers":
    {"route": {"choice": "hybrid", "confidence": 0.9, "probabilities": {"hybrid": 0.9}}}}
```

``key`` is the request's Eval Recording key, a hash of everything sent. The file never holds
the query or a Chunk's text. An entry from ``lattice-rag fill-ledger`` also has
``"filled": true``. Only tooling writes the file: that command, ``measure-baseline``,
``accept-baseline`` and ``prune-ledger``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Any, Final, Literal

import msgspec

from lattice_rag.eval.gate import Baseline, BaselineError, QueryRequests
from lattice_rag.eval.recording import EvalRecording
from lattice_rag.vocabulary import RecordKind, Route

LEDGER_FILE: Final = "decision_ledger.jsonl"

Probability = Annotated[float, msgspec.Meta(ge=0, le=1)]


class LedgerError(BaselineError):
    """The Decision Ledger is missing or malformed, or does not belong to its baseline."""


class RouteAnswer(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The Route Jev chose."""

    choice: Route
    confidence: Probability
    probabilities: dict[str, Probability]


class LedgerEntry(msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True):
    """One decision. These fields are the allowlist: nothing else reaches the file."""

    query_id: str
    kind: Literal["route", "noul"]
    key: str
    # By question name: a Noul question's probability, or the Route chosen
    answers: dict[str, Probability | RouteAnswer]
    # Asked for Prompt Drift (#84), not measured with a baseline
    filled: bool = False

    def is_consistent(self) -> bool:
        """Whether it holds answers, and only of the type its kind gives."""
        wanted = RouteAnswer if self.kind == "route" else float
        return bool(self.answers) and all(isinstance(a, wanted) for a in self.answers.values())


def ledger_beside(baseline: Path) -> Path:
    """Where the Decision Ledger of the baseline file ``baseline`` is."""
    return baseline.with_name(LEDGER_FILE)


def decisions_used(baseline: Baseline) -> set[str]:
    """The keys of the Sample 0 decisions that some Kernel Class of ``baseline`` uses."""
    classes = baseline.sampled.requests.values() if baseline.sampled else ()
    return {key for sent in classes for query in sent.values() for key in query.decisions[0]}


def load_ledger_of(path: Path, baseline: Baseline) -> DecisionLedger:
    """The decisions that Prompt Drift goes by: those that ``baseline``, which was read from
    ``path``, uses on some Kernel Class, and those filled in since. The ledger beside it may hold
    more, left by a change that replaced them, until ``lattice-rag prune-ledger`` removes them;
    they are left out here, so that they do not answer for the code from before that change. A
    version 2 baseline needs no ledger, but one that is there must be valid.

    Raises:
        LedgerError: It is missing or malformed, or lacks a decision the baseline's Sample 0
            used on some Kernel Class.
    """
    beside = ledger_beside(path)
    if baseline.sampled is None:
        return DecisionLedger.load(beside) if beside.exists() else DecisionLedger()
    ledger = DecisionLedger.load(beside)
    needed = decisions_used(baseline)
    # A filled answer is another draw than the one behind the baseline's prompt
    if missing := sum((e := ledger.lookup(key)) is None or e.filled for key in needed):
        raise LedgerError(
            f"The Decision Ledger {beside} lacks {missing} of the {len(needed)} decisions behind "
            f"{path.name}: restore both files from the same measurement."
        )
    return DecisionLedger(e for e in ledger.entries() if e.key in needed or e.filled)


class DecisionLedger:
    """Recorded decisions by request key."""

    def __init__(self, entries: Iterable[LedgerEntry] = ()) -> None:
        """Hold ``entries``; of two with the same key, the first is kept."""
        self._entries: dict[str, LedgerEntry] = {}
        for entry in entries:
            self._entries.setdefault(entry.key, entry)

    @classmethod
    def load(cls, path: Path) -> DecisionLedger:
        """Read the ledger at ``path``. The order of its lines does not matter, and a line may
        be there twice, as after a merge. So may a request that two branches filled, or that one
        filled and one measured: a measured answer is kept over a filled one, else the first.

        Raises:
            LedgerError: There is no such file, or a line is not a valid entry or gives
                another measured answer to an earlier line's request.
        """
        if not path.is_file():
            raise LedgerError(f"There is no Decision Ledger at {path}")
        decoder = msgspec.json.Decoder(LedgerEntry)
        ledger = cls()
        for number, line in enumerate(path.read_bytes().splitlines(), start=1):
            where = f"The Decision Ledger {path} is malformed at line {number}"
            try:
                entry = decoder.decode(line)
            except (msgspec.DecodeError, UnicodeDecodeError) as e:
                raise LedgerError(f"{where}: {e}") from e
            if not entry.is_consistent():
                raise LedgerError(f"{where}: its answers are not those of a {entry.kind} request")
            first = ledger._entries.setdefault(entry.key, entry)
            if first.filled and not entry.filled:
                ledger._entries[entry.key] = entry
            elif first != entry and not entry.filled:
                raise LedgerError(f"{where}: another line answers the same request differently")
        return ledger

    @classmethod
    def of_sample_0(
        cls, requests: Mapping[str, QueryRequests], recording: EvalRecording
    ) -> DecisionLedger:
        """The decisions one Kernel Class needed in Sample 0. ``recording`` holds them all."""
        return cls(
            _from_recording(query_id, key, recording)
            for query_id, sent in requests.items()
            for key in sent.decisions[0]
        )

    def __len__(self) -> int:
        return len(self._entries)

    def __or__(self, other: DecisionLedger) -> DecisionLedger:
        """Both ledgers' decisions; this one's answer to a request they share."""
        return DecisionLedger([*self._entries.values(), *other._entries.values()])

    def lookup(self, key: str) -> LedgerEntry | None:
        """The recorded decision for the request ``key``, if any."""
        return self._entries.get(key)

    def entries(self) -> list[LedgerEntry]:
        """Every decision, in the order of the file."""
        return sorted(self._entries.values(), key=lambda e: (e.query_id, e.kind, e.key))

    def encoded(self) -> bytes:
        """The content of the ledger's file."""
        return b"".join(msgspec.json.encode(e) + b"\n" for e in self.entries())


def ledger_entry(
    query_id: str,
    kind: RecordKind,
    key: str,
    answers: Mapping[str, dict[str, Any]],
    *,
    filled: bool = False,
) -> LedgerEntry:
    """The entry for one Route or Noul request, from Jev's ``answers`` as it sent them."""
    kept = {name: _answer(kind, a) for name, a in answers.items()}
    fields = {"query_id": query_id, "kind": kind.value, "key": key, "answers": kept}
    return msgspec.convert(fields | {"filled": filled}, LedgerEntry)


def _from_recording(query_id: str, key: str, recording: EvalRecording) -> LedgerEntry:
    entry = recording.lookup(key)
    if entry is None or entry.kind not in (RecordKind.ROUTE, RecordKind.NOUL):
        raise LedgerError(f"The Eval Recording {recording.path} holds no decision {key}")
    return ledger_entry(query_id, entry.kind, key, entry.response)


def _answer(kind: RecordKind, recorded: dict[str, Any]) -> float | dict[str, Any]:
    """A recorded answer without its type tag. A Noul answer is one number."""
    if kind is RecordKind.NOUL:
        return float(recorded["noul"])
    kept = {name: recorded[name] for name in RouteAnswer.__struct_fields__}
    return kept | {"choice": recorded["choice"].strip().lower()}  # as the router reads it
