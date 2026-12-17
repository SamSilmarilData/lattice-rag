"""Unit tests for entity extraction (ONNX GLiNER) and relation triples."""

from __future__ import annotations

from typing import Any

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from lattice_rag.storage.extract import ENTITY_TYPES, EntityExtractor

LOW, HIGH, HIGHER = -5.0, 1.0, 3.0


class FakeSession:
    """Scores the given (first word, last word, entity type) spans; every other span is LOW."""

    def __init__(self, *spans: tuple[int, int, str, float]) -> None:
        self.spans = spans
        self.feed: dict[str, np.ndarray] = {}

    def run(self, _outputs: None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.feed = feed
        words = int(feed["text_lengths"][0, 0])
        logits = np.full((1, words, 12, len(ENTITY_TYPES)), LOW, dtype=np.float32)
        for first, last, entity_type, score in self.spans:
            logits[0, first, last - first, ENTITY_TYPES.index(entity_type)] = score
        return [logits, np.empty(0)]  # the export has a second output


def _extractor(*spans: tuple[int, int, str, float]) -> tuple[EntityExtractor, FakeSession]:
    session = FakeSession(*spans)
    tokenizer: Any = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    return EntityExtractor(session=session, tokenizer=tokenizer), session


def test_entities_keep_their_original_text_and_type():
    text = "We pair  LatticeDB with Reciprocal Rank  Fusion."
    extractor, _ = _extractor((2, 2, "database", HIGH), (4, 6, "algorithm", HIGH))

    entities = extractor.extract_entities(text)

    assert [(e.name, e.entity_type) for e in entities] == [
        ("LatticeDB", "database"),
        ("Reciprocal Rank Fusion", "algorithm"),
    ]


def test_overlapping_spans_keep_only_the_best_scored():
    extractor, _ = _extractor(
        (0, 1, "concept", HIGH), (1, 2, "technology", HIGHER), (3, 3, "person", HIGH)
    )

    entities = extractor.extract_entities("fast vector search Ada")

    assert [e.name for e in entities] == ["vector search", "Ada"]


def test_a_repeated_entity_is_returned_once_per_text():
    extractor, _ = _extractor((0, 0, "database", HIGH), (2, 2, "database", HIGH))

    batch = extractor.extract_entities_batch(["HNSW and HNSW", "HNSW or HNSW"])

    assert [[e.name for e in entities] for entities in batch] == [["HNSW"], ["HNSW"]]


def test_spans_running_past_the_text_are_ignored():
    extractor, _ = _extractor((1, 4, "concept", HIGHER))

    assert extractor.extract_entities("two words") == []


def test_text_without_words_never_reaches_the_model():
    extractor, session = _extractor()

    assert extractor.extract_entities_batch(["", "  \n"]) == [[], []]
    assert session.feed == {}


def test_only_the_first_token_of_each_text_word_is_marked():
    extractor, session = _extractor()

    extractor.extract_entities("one two")

    # The prompt (a marker and a label per entity type, then a separator) is not text
    prompt = 2 * len(ENTITY_TYPES) + 1
    assert session.feed["words_mask"].tolist() == [[0] * prompt + [1, 2]]


def test_entities_in_one_sentence_become_a_typed_relation():
    extractor, _ = _extractor((0, 0, "database", HIGH), (3, 3, "technology", HIGH))
    text = "LatticeDB integrates with FastEmbed."

    triples = extractor.extract_triples(text, extractor.extract_entities(text))

    assert [(t.source_name, t.target_name) for t in triples] == [("LatticeDB", "FastEmbed")]
    assert "DATABASE_TECHNOLOGY" in triples[0].relation_type


def test_extract_triples_ignores_substring_matches():
    """An entity named "DB" must not co-occur with a sentence that only mentions "LatticeDB"."""
    from lattice_rag.storage.db import EntityData

    extractor = EntityExtractor()
    entities = [
        EntityData(name="LatticeDB", entity_type="database"),
        EntityData(name="DB", entity_type="concept"),
        EntityData(name="HNSW", entity_type="algorithm"),
    ]
    triples = extractor.extract_triples("LatticeDB uses HNSW.", entities)

    pairs = {(t.source_name, t.target_name) for t in triples}
    assert pairs == {("LatticeDB", "HNSW")}


def test_extract_triples_matches_names_with_symbols():
    """Whole-token matching still works for names like C++ that end in non-word characters."""
    from lattice_rag.storage.db import EntityData

    extractor = EntityExtractor()
    entities = [
        EntityData(name="C++", entity_type="technology"),
        EntityData(name="ONNX", entity_type="technology"),
    ]
    triples = extractor.extract_triples("ONNX runtime is written in C++.", entities)
    assert {(t.source_name, t.target_name) for t in triples} == {("C++", "ONNX")}
