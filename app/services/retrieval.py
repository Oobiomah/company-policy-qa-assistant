"""In-memory BM25 retrieval over numbered policy sections."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
import math
import re

from app.services.policy_ingestion import PolicyDocument, PolicySection, load_policy_documents

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)
_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "she",
        "should",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "they",
        "this",
        "those",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)
_BM25_K1 = 1.5
_BM25_B = 0.75


@dataclass(frozen=True, slots=True)
class RetrievedSection:
    doc_id: str
    section: str
    heading: str
    source_text: str
    score: float


@dataclass(frozen=True, slots=True)
class _IndexedSection:
    result: RetrievedSection
    term_frequencies: Counter[str]
    token_count: int


class BM25Retriever:
    """Rank policy sections lexically while retaining their citation source."""

    def __init__(
        self,
        documents: Iterable[PolicyDocument] | None = None,
    ) -> None:
        policy_documents = (
            tuple(documents) if documents is not None else load_policy_documents()
        )
        if not policy_documents:
            raise ValueError("At least one policy document is required")

        self._sections: list[_IndexedSection] = []
        document_frequencies: Counter[str] = Counter()

        for document in policy_documents:
            for section in document.sections:
                tokens = _tokenize(_searchable_text(document, section))
                self._sections.append(
                    _IndexedSection(
                        result=RetrievedSection(
                            doc_id=document.doc_id,
                            section=section.number,
                            heading=section.heading,
                            source_text=section.source_text,
                            score=0.0,
                        ),
                        term_frequencies=Counter(tokens),
                        token_count=len(tokens),
                    )
                )
                document_frequencies.update(set(tokens))

        if not self._sections:
            raise ValueError("Policy documents contain no numbered sections")

        self._document_frequencies = document_frequencies
        self._average_document_length = sum(
            section.token_count for section in self._sections
        ) / len(self._sections)

    @property
    def section_count(self) -> int:
        """Return the number of indexed policy sections."""
        return len(self._sections)

    def retrieve(self, query: str, top_k: int = 3) -> tuple[RetrievedSection, ...]:
        """Return up to top_k positive-scoring sections in deterministic order."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        query_tokens = tuple(dict.fromkeys(_tokenize(query)))
        if not query_tokens:
            return ()

        ranked: list[RetrievedSection] = []
        corpus_size = len(self._sections)

        for indexed_section in self._sections:
            score = 0.0
            for token in query_tokens:
                term_frequency = indexed_section.term_frequencies.get(token, 0)
                document_frequency = self._document_frequencies.get(token, 0)
                if term_frequency == 0 or document_frequency == 0:
                    continue

                inverse_document_frequency = math.log(
                    1
                    + (corpus_size - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                length_normalization = _BM25_K1 * (
                    1
                    - _BM25_B
                    + _BM25_B
                    * indexed_section.token_count
                    / self._average_document_length
                )
                score += (
                    inverse_document_frequency
                    * term_frequency
                    * (_BM25_K1 + 1)
                    / (term_frequency + length_normalization)
                )

            if score > 0:
                result = indexed_section.result
                ranked.append(
                    RetrievedSection(
                        doc_id=result.doc_id,
                        section=result.section,
                        heading=result.heading,
                        source_text=result.source_text,
                        score=score,
                    )
                )

        ranked.sort(key=lambda result: (-result.score, result.doc_id, int(result.section)))
        return tuple(ranked[:top_k])


def _tokenize(text: str) -> tuple[str, ...]:
    return tuple(
        token
        for token in _TOKEN_PATTERN.findall(text.casefold())
        if token not in _STOP_WORDS
    )


def _searchable_text(document: PolicyDocument, section: PolicySection) -> str:
    heading_line = f"## {section.number}. {section.heading}"
    if section.source_text.startswith(heading_line):
        body = section.source_text[len(heading_line) :]
    else:
        body = section.source_text
    return f"{document.title} {section.heading} {body}"
