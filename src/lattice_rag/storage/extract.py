"""Entity extraction with an INT8 ONNX GLiNER, and relation triples by co-occurrence."""

from __future__ import annotations

import re
from typing import Any, Final

import numpy as np

from lattice_rag.onnx_model import load_onnx_model
from lattice_rag.storage.db import EntityData, RelationData

# Pinned so a seed is reproducible
GLINER_REPO: Final = "onnx-community/gliner_small-v2.1"
GLINER_REVISION: Final = "8142fb00740ccea973e64b1272949ff48653df5e"
# INT8 scores run lower than the FP32 model's, whose usual cutoff is 0.5. At 0.2 the INT8 model
# finds 32 of the Gold Set's 52 expected entities; at 0.25 it finds 23.
GLINER_THRESHOLD: Final = 0.2

ENTITY_TYPES: Final = (
    "person",
    "organization",
    "technology",
    "concept",
    "algorithm",
    "database",
    "protocol",
)

# Simple sentence boundary regex — avoids requiring nltk as a dependency.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
# The word splitter and limits GLiNER was trained with
_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")
_MAX_WORDS = 384
_MAX_SPAN_WORDS = 12


class EntityExtractor:
    """Local entity and relation triple extractor; the model loads on first use."""

    def __init__(self, session: Any = None, tokenizer: Any = None) -> None:
        self._session = session
        self._tokenizer = tokenizer

    def extract_entities_batch(self, texts: list[str]) -> list[list[EntityData]]:
        """Extract each text's distinct entities, in order of appearance."""
        # One text per run: padding a batch to its longest text costs more than it saves on CPU
        return [self.extract_entities(text) for text in texts]

    def extract_entities(self, text: str) -> list[EntityData]:
        """Extract the distinct entities of one text, in order of appearance."""
        words = list(_WORD.finditer(text))[:_MAX_WORDS]
        if not words:
            return []
        first, last, scores = self._score_spans([w.group() for w in words])

        # Best score first; a span that overlaps an accepted one is dropped
        accepted: list[tuple[int, int, str]] = []
        spans, types = np.nonzero(scores > GLINER_THRESHOLD)
        for i in np.argsort(-scores[spans, types], kind="stable"):
            start, end = int(first[spans[i]]), int(last[spans[i]])
            if all(end < s or start > e for s, e, _ in accepted):
                accepted.append((start, end, ENTITY_TYPES[types[i]]))

        entities: dict[str, EntityData] = {}
        for start, end, entity_type in sorted(accepted):
            name = " ".join(text[words[start].start() : words[end].end()].split())
            entities.setdefault(name, EntityData(name=name, entity_type=entity_type))
        return list(entities.values())

    def _score_spans(self, words: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every span's first word, last word and probability per entity type."""
        if self._session is None or self._tokenizer is None:
            self._session, self._tokenizer = load_onnx_model(
                GLINER_REPO, "onnx/model_int8.onnx", GLINER_REVISION
            )
        prompt = [token for t in ENTITY_TYPES for token in ("<<ENT>>", t)] + ["<<SEP>>"]
        encoded = self._tokenizer.encode(prompt + words, is_pretokenized=True)

        # Number each text word on its first token; prompt, special and later tokens stay 0
        words_mask = [0] * len(encoded.ids)
        previous = None
        for i, word in enumerate(encoded.word_ids):
            if word is not None and word != previous and word >= len(prompt):
                words_mask[i] = word - len(prompt) + 1
            previous = word

        first = np.repeat(np.arange(len(words)), _MAX_SPAN_WORDS)
        last = first + np.tile(np.arange(_MAX_SPAN_WORDS), len(words))
        inside = last < len(words)
        logits = self._session.run(
            None,
            {
                "input_ids": np.array([encoded.ids], dtype=np.int64),
                "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
                "words_mask": np.array([words_mask], dtype=np.int64),
                "text_lengths": np.array([[len(words)]], dtype=np.int64),
                "span_idx": np.stack([first, last], axis=1)[None].astype(np.int64),
                "span_mask": inside[None],
            },
        )[0]
        scores = 1 / (1 + np.exp(-logits.reshape(-1, len(ENTITY_TYPES))))
        return first[inside], last[inside], scores[inside]

    def extract_triples(
        self,
        text: str,
        entities: list[EntityData],
    ) -> list[RelationData]:
        """Derive relation triples via sentence-level co-occurrence with word-boundary matching.

        If two entities appear in the same sentence, they are linked with a
        semantic relation encoding both entity types. Substring false-positives
        are prevented using regex word-boundary anchors.
        """
        sentences = _SENTENCE_SPLIT.split(text) if text else []

        relations: list[RelationData] = []
        seen_triples: set[tuple[str, str, str]] = set()

        for sentence in sentences:
            # Word boundary matching to prevent single-letter or substring false positives
            present = [
                e
                for e in entities
                if re.search(r"(?<!\w)" + re.escape(e.name) + r"(?!\w)", sentence, re.IGNORECASE)
            ]
            for i, ent1 in enumerate(present):
                for ent2 in present[i + 1 :]:
                    # Build descriptive typed relationship
                    rel_type = f"CO_OCCURS_IN_{ent1.entity_type.upper()}_{ent2.entity_type.upper()}"
                    triple_key = (ent1.name, ent2.name, rel_type)
                    if triple_key not in seen_triples:
                        seen_triples.add(triple_key)
                        relations.append(
                            RelationData(
                                source_name=ent1.name,
                                target_name=ent2.name,
                                relation_type=rel_type,
                            )
                        )
        return relations
