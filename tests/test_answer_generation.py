"""Tests for grounded answer generation and the /ask endpoint."""

import json
import logging
import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from app.api import routes
from app.main import app
from app.services import answer_generation
from app.services.answer_generation import (
    AnswerCitation,
    AnswerGenerationError,
    GeneratedAnswer,
    generate_answer,
)
from app.services.diagnostics import log_sanitized_exception
from app.services.retrieval import RetrievedSection

QUESTION = "How many days of annual leave do I get?"
FIRST_PASSAGE = RetrievedSection(
    doc_id="01_annual_leave_policy",
    section="3",
    heading="Entitlement",
    source_text=(
        "## 3. Entitlement\n"
        "- Full-time employees receive **20 working days** of paid annual leave.\n"
    ),
    score=8.5,
)
SECOND_PASSAGE = RetrievedSection(
    doc_id="08_parental_leave_policy",
    section="2",
    heading="Paternity leave",
    source_text="## 2. Paternity leave\nPartners receive 10 working days at full pay.\n",
    score=4.2,
)


class _FakeResponse:
    def __init__(self, text: str | None) -> None:
        self.text = text


class _FakeModels:
    def __init__(self, text: str | None = None, error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.call: dict[str, object] | None = None
        self.client_options: dict[str, object] | None = None

    def generate_content(self, **kwargs: object) -> _FakeResponse:
        self.call = kwargs
        if self.error is not None:
            raise self.error
        return _FakeResponse(self.text)


class _FakeClient:
    def __init__(self, models: _FakeModels) -> None:
        self.models = models

    def __enter__(self) -> _FakeClient:
        return self

    def __exit__(self, *args: object) -> None:
        assert len(args) == 3
        return None


def _mock_provider(
    monkeypatch: pytest.MonkeyPatch,
    text: str | None = None,
    error: Exception | None = None,
) -> _FakeModels:
    models = _FakeModels(text=text, error=error)
    client = _FakeClient(models)
    monkeypatch.setattr(answer_generation, "GEMINI_API_KEY", "test-key")

    def create_client(**kwargs: object) -> _FakeClient:
        models.client_options = kwargs
        return client

    monkeypatch.setattr(answer_generation.genai, "Client", create_client)
    return models


def _model_json(
    *,
    supported: bool = True,
    answer: str = "Full-time employees receive 20 working days of annual leave.",
    evidence: list[dict[str, str]] | None = None,
) -> str:
    if evidence is None:
        evidence = [
            {
                "evidence_id": "E1",
                "quote": "Full-time employees receive **20 working days** of paid annual leave.",
            }
        ]
    return json.dumps(
        {"supported": supported, "answer": answer, "evidence": evidence}
    )


def test_gemini_model_defaults_to_flash_lite() -> None:
    environment = os.environ.copy()
    environment.pop("GEMINI_MODEL", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import dotenv; "
                "dotenv.load_dotenv = lambda *args, **kwargs: None; "
                "from app.config import GEMINI_MODEL; "
                "print(GEMINI_MODEL)"
            ),
        ],
        check=True,
        capture_output=True,
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        text=True,
    )

    assert result.stdout.strip() == "gemini-3.5-flash-lite"


def test_generates_answer_with_one_verified_citation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = _mock_provider(monkeypatch, _model_json())

    result = generate_answer(QUESTION, (FIRST_PASSAGE,))

    assert result.answered is True
    assert result.answer == "Full-time employees receive 20 working days of annual leave."
    assert result.citations == (
        AnswerCitation(
            doc_id="01_annual_leave_policy",
            section="3",
            quote="Full-time employees receive **20 working days** of paid annual leave.",
        ),
    )
    assert models.call is not None
    assert models.call["model"] == answer_generation.GEMINI_MODEL
    assert models.call["config"].response_mime_type == "application/json"
    assert models.call["config"].response_json_schema == (
        answer_generation._ModelAnswer.model_json_schema()
    )
    assert models.call["config"].response_schema is None
    assert (
        models.call["config"].thinking_config.thinking_level
        is answer_generation.types.ThinkingLevel.LOW
    )
    assert models.client_options is not None
    assert models.client_options["vertexai"] is False
    assert models.client_options["http_options"].timeout == 45_000


def test_request_passes_generated_json_schema_to_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = _mock_provider(monkeypatch, _model_json())

    answer_generation._request_model("inspection-only")

    assert models.call is not None
    config = models.call["config"]
    assert config.response_json_schema == (
        answer_generation._ModelAnswer.model_json_schema()
    )
    assert config.response_schema is None


def test_generates_answer_with_citations_from_multiple_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response_text = _model_json(
        answer="The annual leave rule is separate from the paternity leave entitlement.",
        evidence=[
            {
                "evidence_id": "E1",
                "quote": "Full-time employees receive **20 working days** of paid annual leave.",
            },
            {
                "evidence_id": "E2",
                "quote": "Partners receive 10 working days at full pay.",
            },
        ],
    )
    _mock_provider(monkeypatch, response_text)

    result = generate_answer(QUESTION, (FIRST_PASSAGE, SECOND_PASSAGE))

    assert result.answered is True
    assert [citation.doc_id for citation in result.citations] == [
        "01_annual_leave_policy",
        "08_parental_leave_policy",
    ]
    assert [citation.section for citation in result.citations] == ["3", "2"]


def test_unsupported_output_returns_exact_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_provider(monkeypatch, _model_json(supported=False, answer="", evidence=[]))

    result = generate_answer("What is not in the policies?", (FIRST_PASSAGE,))

    assert result.answered is False
    assert result.answer == answer_generation.REFUSAL_TEXT
    assert result.citations == ()


@pytest.mark.parametrize(
    "evidence",
    [
        [{"evidence_id": "E99", "quote": "A made-up passage."}],
        [{"evidence_id": "E1", "quote": "A quote not found in the passage."}],
    ],
)
def test_unverified_evidence_returns_refusal(
    monkeypatch: pytest.MonkeyPatch, evidence: list[dict[str, str]]
) -> None:
    _mock_provider(monkeypatch, _model_json(evidence=evidence))

    result = generate_answer(QUESTION, (FIRST_PASSAGE,))

    assert result.answered is False
    assert result.answer == answer_generation.REFUSAL_TEXT
    assert result.citations == ()


@pytest.mark.parametrize(
    "response_text",
    [
        None,
        "",
        "not valid JSON",
        '{"supported": true, "answer": "Answer without evidence", "evidence": []}',
        '{"supported": true, "answer": "Answer", "evidence": [], "extra": true}',
        '{"supported": "yes", "answer": "Answer", "evidence": []}',
    ],
)
def test_empty_malformed_or_invalid_model_output_returns_refusal(
    monkeypatch: pytest.MonkeyPatch, response_text: str | None
) -> None:
    _mock_provider(monkeypatch, response_text)

    result = generate_answer(QUESTION, (FIRST_PASSAGE,))

    assert result.answered is False
    assert result.answer == answer_generation.REFUSAL_TEXT
    assert result.citations == ()


def test_missing_api_key_is_an_internal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(answer_generation, "GEMINI_API_KEY", None)

    with pytest.raises(AnswerGenerationError, match="API key is not configured"):
        generate_answer(QUESTION, (FIRST_PASSAGE,))


def test_provider_timeout_is_an_internal_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _mock_provider(monkeypatch, error=TimeoutError("sensitive provider message"))

    with pytest.raises(AnswerGenerationError, match="provider request failed"):
        generate_answer(QUESTION, (FIRST_PASSAGE,))

    assert "TimeoutError" in caplog.text
    assert "sensitive provider message" not in caplog.text


def test_sanitized_diagnostics_include_safe_status_without_exception_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider_error = RuntimeError("api-key=do-not-log")
    provider_error.code = 503
    provider_error.status = "UNAVAILABLE"
    wrapped_error = AnswerGenerationError("wrapped message=do-not-log")
    wrapped_error.__cause__ = provider_error

    with caplog.at_level(logging.ERROR):
        log_sanitized_exception(
            logging.getLogger("test.diagnostics"),
            "provider failure",
            wrapped_error,
        )

    assert "AnswerGenerationError->RuntimeError" in caplog.text
    assert "provider_http_status=503" in caplog.text
    assert "provider_error_category=UNAVAILABLE" in caplog.text
    assert "do-not-log" not in caplog.text


class _StubRetriever:
    def __init__(self, passages: tuple[RetrievedSection, ...]) -> None:
        self.passages = passages
        self.question: str | None = None
        self.top_k: int | None = None

    def retrieve(self, question: str, top_k: int) -> tuple[RetrievedSection, ...]:
        self.question = question
        self.top_k = top_k
        return self.passages


def test_ask_echoes_question_exactly_and_uses_top_ten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_question = "  How much paternity leave do I get?  "
    retriever = _StubRetriever((FIRST_PASSAGE,))
    generated = GeneratedAnswer(
        answered=True,
        answer="20 working days.",
        citations=(
            AnswerCitation(
                doc_id=FIRST_PASSAGE.doc_id,
                section=FIRST_PASSAGE.section,
                quote="Full-time employees receive **20 working days** of paid annual leave.",
            ),
        ),
    )
    monkeypatch.setattr(routes, "retriever", retriever)

    def fake_generate(question: str, passages: tuple[RetrievedSection, ...]) -> GeneratedAnswer:
        assert question == original_question
        assert passages == (FIRST_PASSAGE,)
        return generated

    monkeypatch.setattr(routes, "generate_answer", fake_generate)

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": original_question})

    assert response.status_code == 200
    assert response.json() == {
        "question": original_question,
        "answered": True,
        "answer": "20 working days.",
        "citations": [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "3",
                "quote": "Full-time employees receive **20 working days** of paid annual leave.",
            }
        ],
    }
    assert retriever.question == original_question
    assert retriever.top_k == 10


def test_ask_returns_exact_refusal_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(routes, "retriever", _StubRetriever((FIRST_PASSAGE,)))

    def fake_refusal(
        question: str, passages: tuple[RetrievedSection, ...]
    ) -> GeneratedAnswer:
        assert question == QUESTION
        assert passages == (FIRST_PASSAGE,)
        return GeneratedAnswer(
            answered=False,
            answer=answer_generation.REFUSAL_TEXT,
            citations=(),
        )

    monkeypatch.setattr(
        routes,
        "generate_answer",
        fake_refusal,
    )

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 200
    assert response.json() == {
        "question": QUESTION,
        "answered": False,
        "answer": "The policy documents do not contain information about this.",
        "citations": [],
    }


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": " \t\n "},
        {"question": "x" * 1001},
        {"question": 123},
        {"question": "valid", "unexpected": True},
    ],
)
def test_invalid_ask_requests_use_contract_error_shape(payload: object) -> None:
    with TestClient(app) as client:
        response = client.post("/ask", json=payload)

    assert response.status_code == 422
    assert response.json() == {"error": "Invalid request"}


def test_missing_api_key_returns_contract_internal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        routes, "retriever", _StubRetriever((FIRST_PASSAGE,))
    )
    monkeypatch.setattr(answer_generation, "GEMINI_API_KEY", None)

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 500
    assert response.json() == {"error": "Internal server error"}


def test_provider_failure_returns_contract_internal_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _mock_provider(monkeypatch, error=TimeoutError("sensitive timeout text"))
    monkeypatch.setattr(
        routes, "retriever", _StubRetriever((FIRST_PASSAGE,))
    )

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 500
    assert response.json() == {"error": "Internal server error"}
    assert "AnswerGenerationError->TimeoutError" in caplog.text
    assert "sensitive timeout text" not in caplog.text
