"""Tests for Markdown policy ingestion."""

from pathlib import Path

import pytest

from app.services.policy_ingestion import (
    PolicyDocumentError,
    PolicyMetadata,
    load_policy_documents,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_DOCUMENTS = {
    "01_annual_leave_policy": (
        "Annual Leave Policy",
        [
            ("1", "Purpose"),
            ("2", "Eligibility"),
            ("3", "Entitlement"),
            ("4", "Requesting leave"),
            ("5", "Carrying over leave"),
            ("6", "Leaving the company"),
        ],
    ),
    "02_sick_leave_policy": (
        "Sick Leave Policy",
        [
            ("1", "Entitlement"),
            ("2", "Reporting absence"),
            ("3", "Medical certificate"),
            ("4", "Extended illness"),
            ("5", "Confidentiality"),
        ],
    ),
    "03_remote_and_hybrid_work_policy": (
        "Remote and Hybrid Work Policy",
        [
            ("1", "Hybrid working model"),
            ("2", "Fully remote periods"),
            ("3", "Home working allowance"),
            ("4", "Security when working remotely"),
        ],
    ),
    "04_business_travel_policy": (
        "Business Travel Policy",
        [
            ("1", "Approval"),
            ("2", "Booking"),
            ("3", "Class of travel"),
            ("4", "Accommodation"),
            ("5", "Per diem (daily allowance)"),
            ("6", "Claims"),
        ],
    ),
    "05_expense_reimbursement_policy": (
        "Expense Reimbursement Policy",
        [
            ("1", "General rule"),
            ("2", "Submitting claims"),
            ("3", "Approvals"),
            ("4", "Payment"),
            ("5", "Limits and exclusions"),
        ],
    ),
    "06_it_equipment_and_security_policy": (
        "IT Equipment and Security Policy",
        [
            ("1", "Equipment"),
            ("2", "Loss or theft"),
            ("3", "Passwords and access"),
            ("4", "Removable media"),
            ("5", "Software"),
        ],
    ),
    "07_learning_and_development_policy": (
        "Learning and Development Policy",
        [
            ("1", "Annual budget"),
            ("2", "Approval"),
            ("3", "Study leave"),
            ("4", "Repayment"),
        ],
    ),
    "08_parental_leave_policy": (
        "Parental Leave Policy",
        [
            ("1", "Maternity leave"),
            ("2", "Paternity leave"),
            ("3", "Adoption leave"),
            ("4", "Notice"),
            ("5", "Return to work"),
        ],
    ),
    "09_code_of_conduct_gifts_policy": (
        "Code of Conduct: Gifts and Hospitality",
        [
            ("1", "Principle"),
            ("2", "Gifts"),
            ("3", "Hospitality"),
            ("4", "Reporting concerns"),
        ],
    ),
    "10_working_hours_and_overtime_policy": (
        "Working Hours and Overtime Policy",
        [
            ("1", "Working week"),
            ("2", "Core hours"),
            ("3", "Overtime"),
            ("4", "Weekend work"),
        ],
    ),
}

POLICY_PREAMBLE = (
    "> FICTIONAL DOCUMENT — created for a recruitment assessment. Kestrel Nova Ltd is not a real company.\n"
    "\n"
    "# Example Policy\n"
    "**Kestrel Nova Ltd · Policy EX-01 · Version 1.2 · Effective 1 January 2026 · Owner: People & Culture**\n"
    "\n"
)


def test_loads_all_supplied_policies_with_ids_titles_and_sections() -> None:
    documents = load_policy_documents(PROJECT_ROOT / "data" / "policies")

    assert len(documents) == 10
    assert {document.doc_id for document in documents} == set(EXPECTED_DOCUMENTS)
    for document in documents:
        expected_title, expected_sections = EXPECTED_DOCUMENTS[document.doc_id]
        assert document.title == expected_title
        assert [
            (section.number, section.heading) for section in document.sections
        ] == expected_sections
        assert document.metadata.policy_code
        assert document.metadata.version
        assert document.metadata.effective_date
        assert document.metadata.owner

        source_path = PROJECT_ROOT / "data" / "policies" / f"{document.doc_id}.md"
        with source_path.open("r", encoding="utf-8", newline="") as source_file:
            original_text = source_file.read()
        assert document.preamble + "".join(
            section.source_text for section in document.sections
        ) == original_text


def test_preserves_preamble_metadata_and_original_section_markdown(
    tmp_path: Path,
) -> None:
    source_text = (
        POLICY_PREAMBLE
        + "## 1. Overview\n"
        + "Introductory text.\n"
        + "\n"
        + "## 2. Rules\n"
        + "- Preserve **bold** emphasis.\n"
        + "- Preserve the second bullet.\n"
    )
    (tmp_path / "example_policy.md").write_bytes(source_text.encode("utf-8"))

    document = load_policy_documents(tmp_path)[0]

    assert document.doc_id == "example_policy"
    assert document.preamble == POLICY_PREAMBLE
    assert document.metadata == PolicyMetadata(
        policy_code="EX-01",
        version="1.2",
        effective_date="1 January 2026",
        owner="People & Culture",
    )
    assert document.sections[0].source_text == (
        "## 1. Overview\nIntroductory text.\n\n"
    )
    assert document.sections[1].source_text == (
        "## 2. Rules\n"
        "- Preserve **bold** emphasis.\n"
        "- Preserve the second bullet.\n"
    )


def test_default_directory_is_independent_of_current_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    documents = load_policy_documents()

    assert len(documents) == 10


def test_missing_policy_directory_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Policy directory does not exist"):
        load_policy_documents(tmp_path / "missing")


def test_empty_policy_directory_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No Markdown policy documents found"):
        load_policy_documents(tmp_path)


@pytest.mark.parametrize(
    "source_text",
    [
        "# Example Policy\n\n## Overview\nNo numbered heading.\n",
        "# Example Policy\n\n## 2. Gap\nNo section one.\n",
        "## 1. Missing title\nNo document title.\n",
    ],
)
def test_malformed_policy_raises_policy_document_error(
    tmp_path: Path, source_text: str
) -> None:
    (tmp_path / "malformed.md").write_text(source_text, encoding="utf-8")

    with pytest.raises(PolicyDocumentError):
        load_policy_documents(tmp_path)
