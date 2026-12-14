"""Tests for BM25 policy section retrieval."""

from pathlib import Path

import pytest

from app.services.policy_ingestion import (
    PolicyDocument,
    PolicyMetadata,
    PolicySection,
    load_policy_documents,
)
from app.services.retrieval import BM25Retriever

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _document(doc_id: str, title: str, sections: tuple[PolicySection, ...]) -> PolicyDocument:
    return PolicyDocument(
        doc_id=doc_id,
        title=title,
        metadata=PolicyMetadata(),
        preamble="",
        sections=sections,
    )


def _section(number: str, heading: str, body: str) -> PolicySection:
    return PolicySection(
        number=number,
        heading=heading,
        source_text=f"## {number}. {heading}\n{body}",
    )


def test_indexes_all_48_supplied_sections() -> None:
    retriever = BM25Retriever(
        load_policy_documents(PROJECT_ROOT / "data" / "policies")
    )

    assert retriever.section_count == 48


def test_ranks_relevant_section_and_preserves_citation_metadata_and_source() -> None:
    source_text = (
        "## 2. Annual leave entitlement\n"
        "- Full-time employees receive **20 working days** of paid annual leave.\n"
    )
    relevant = PolicySection(
        number="2",
        heading="Annual leave entitlement",
        source_text=source_text,
    )
    documents = (
        _document("leave_policy", "Annual Leave Policy", (relevant,)),
        _document(
            "travel_policy",
            "Business Travel Policy",
            (
                _section(
                    "1",
                    "Booking travel",
                    "Annual booking schedules include flight approval.",
                ),
            ),
        ),
    )
    retriever = BM25Retriever(documents)

    results = retriever.retrieve("annual leave entitlement", top_k=2)

    assert results[0].doc_id == "leave_policy"
    assert results[0].section == "2"
    assert results[0].heading == "Annual leave entitlement"
    assert results[0].source_text == source_text
    assert results[0].score > results[1].score


def test_retrieves_multiple_relevant_sections() -> None:
    documents = (
        _document(
            "travel_policy",
            "Business Travel Policy",
            (
                _section("2", "International travel", "Request international trips in advance."),
                _section("4", "Hotel accommodation", "Hotel accommodation has a nightly limit."),
            ),
        ),
        _document(
            "expense_policy",
            "Expense Reimbursement Policy",
            (
                _section(
                    "3",
                    "Claim approvals",
                    "Expense claims need manager approval for reimbursement.",
                ),
            ),
        ),
    )
    retriever = BM25Retriever(documents)

    results = retriever.retrieve(
        "international travel hotel accommodation expense claims approval", top_k=3
    )

    assert {(result.doc_id, result.section) for result in results} == {
        ("travel_policy", "2"),
        ("travel_policy", "4"),
        ("expense_policy", "3"),
    }


@pytest.mark.parametrize("query", ["", " ", "\n\t"])
def test_empty_or_whitespace_query_returns_no_results(query: str) -> None:
    retriever = BM25Retriever(
        load_policy_documents(PROJECT_ROOT / "data" / "policies")
    )

    assert retriever.retrieve(query) == ()


def test_query_with_no_matching_vocabulary_returns_no_results() -> None:
    retriever = BM25Retriever(
        load_policy_documents(PROJECT_ROOT / "data" / "policies")
    )

    assert retriever.retrieve("quasar xenolith") == ()


def test_ranking_is_deterministic_for_equal_scores() -> None:
    sections = (_section("1", "Shared topic", "Common matching words."),)
    retriever = BM25Retriever(
        (
            _document("z_policy", "Common Policy", sections),
            _document("a_policy", "Common Policy", sections),
        )
    )

    first = retriever.retrieve("common matching", top_k=2)
    second = retriever.retrieve("common matching", top_k=2)

    assert first == second
    assert [result.doc_id for result in first] == ["a_policy", "z_policy"]


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, None])
def test_invalid_top_k_raises_value_error(top_k: object) -> None:
    retriever = BM25Retriever(
        load_policy_documents(PROJECT_ROOT / "data" / "policies")
    )

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        retriever.retrieve("annual leave", top_k=top_k)  # type: ignore[arg-type]
