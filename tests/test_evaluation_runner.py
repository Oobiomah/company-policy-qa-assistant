"""Tests for the local-only assessment response collector."""

import csv
import io
import json
import urllib.error
from pathlib import Path

import pytest

from evaluation import run_evaluation as runner


class _FakeResponse:
    def __init__(self, status: int, body: dict[str, object]) -> None:
        self.status = status
        self._body = json.dumps(body).encode("utf-8")

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        assert len(args) == 3
        return None

    def read(self) -> bytes:
        return self._body


def _api_response(question: str, *, answered: bool = True) -> dict[str, object]:
    return {
        "question": question,
        "answered": answered,
        "answer": "Mock response for manual review.",
        "citations": (
            [
                {
                    "doc_id": "04_business_travel_policy",
                    "section": "4",
                    "quote": "A verified quote.",
                },
                {
                    "doc_id": "05_expense_reimbursement_policy",
                    "section": "3",
                    "quote": "Another verified quote.",
                },
            ]
            if answered
            else []
        ),
    }


def test_collects_all_questions_without_automatically_grading(
    monkeypatch, tmp_path: Path
) -> None:
    questions_path = runner.QUESTIONS_PATH
    results_path = tmp_path / "results.csv"
    calls: list[tuple[str, str]] = []

    def fake_urlopen(request, timeout: float) -> _FakeResponse:
        assert timeout == runner.REQUEST_TIMEOUT_SECONDS
        question = json.loads(request.data)["question"]
        calls.append((request.full_url, question))
        assert request.get_method() == "POST"
        assert timeout == runner.REQUEST_TIMEOUT_SECONDS
        answered = len(calls) != 2
        return _FakeResponse(200, _api_response(question, answered=answered))

    monkeypatch.setattr(runner.urllib.request, "urlopen", fake_urlopen)

    results = runner.run_evaluation(questions_path, results_path)

    with questions_path.open(newline="", encoding="utf-8") as file:
        source_questions = list(csv.DictReader(file))
    with results_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    assert reader.fieldnames == runner.RESULT_COLUMNS
    assert len(calls) == len(results) == len(rows) == 15
    assert [row["id"] for row in rows] == [row["id"] for row in source_questions]
    assert [row["question"] for row in rows] == [
        row["question"] for row in source_questions
    ]
    assert all(url == runner.API_URL for url, _ in calls)
    assert all(row["outcome"] == "" for row in rows)
    assert all("PENDING_MANUAL_REVIEW" in row["notes"] for row in rows)
    assert all("HTTP_STATUS=200" in row["notes"] for row in rows)
    assert rows[0]["citations"] == (
        "04_business_travel_policy#4;05_expense_reimbursement_policy#3"
    )
    assert rows[1]["answered"] == "false"
    assert rows[1]["citations"] == ""


def test_non_200_response_is_recorded_as_pending_not_refusal(
    monkeypatch, tmp_path: Path
) -> None:
    questions_path = tmp_path / "questions.csv"
    questions_path.write_text("id,question\n99,Test question?\n", encoding="utf-8")
    results_path = tmp_path / "results.csv"

    def fake_urlopen(request, timeout: float) -> _FakeResponse:
        assert timeout == runner.REQUEST_TIMEOUT_SECONDS
        raise urllib.error.HTTPError(
            request.full_url,
            500,
            "Internal Server Error",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"Internal server error"}'),
        )

    monkeypatch.setattr(runner.urllib.request, "urlopen", fake_urlopen)

    results = runner.run_evaluation(questions_path, results_path)

    assert results == [
        {
            "id": "99",
            "question": "Test question?",
            "answered": "",
            "answer": "",
            "citations": "",
            "outcome": "",
            "notes": (
                "PENDING_MANUAL_REVIEW; HTTP_STATUS=500; NON_200_RESPONSE"
            ),
        }
    ]


def test_targeted_retry_updates_only_requested_rows(
    monkeypatch, tmp_path: Path
) -> None:
    questions_path = tmp_path / "questions.csv"
    questions_path.write_text(
        "id,question\n1,Original question one?\n2,Keep this question?\n"
        "14,Original question fourteen?\n",
        encoding="utf-8",
    )
    results_path = tmp_path / "results.csv"
    original_rows = [
        {
            "id": "1",
            "question": "Original question one?",
            "answered": "",
            "answer": "",
            "citations": "",
            "outcome": "",
            "notes": "PENDING_MANUAL_REVIEW; HTTP_STATUS=500; NON_200_RESPONSE",
        },
        {
            "id": "2",
            "question": "Keep this question?",
            "answered": "true",
            "answer": "Previously collected response.",
            "citations": "01_annual_leave_policy#3",
            "outcome": "correct",
            "notes": "Reviewed against policy.",
        },
        {
            "id": "14",
            "question": "Original question fourteen?",
            "answered": "",
            "answer": "",
            "citations": "",
            "outcome": "",
            "notes": "PENDING_MANUAL_REVIEW; HTTP_STATUS=500; NON_200_RESPONSE",
        },
    ]
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=runner.RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(original_rows)

    calls: list[str] = []

    def fake_urlopen(request, timeout: float) -> _FakeResponse:
        assert timeout == runner.REQUEST_TIMEOUT_SECONDS
        question = json.loads(request.data)["question"]
        calls.append(question)
        return _FakeResponse(200, _api_response(question))

    monkeypatch.setattr(runner.urllib.request, "urlopen", fake_urlopen)

    updated = runner.run_evaluation(
        questions_path, results_path, ids=["1", "14"]
    )

    with results_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        final_rows = list(reader)

    assert reader.fieldnames == runner.RESULT_COLUMNS
    assert calls == ["Original question one?", "Original question fourteen?"]
    assert [row["id"] for row in final_rows] == ["1", "2", "14"]
    assert final_rows[1] == original_rows[1]
    assert [row["question"] for row in final_rows] == [
        row["question"] for row in original_rows
    ]
    assert [row["id"] for row in updated] == ["1", "14"]
    assert all(row["outcome"] == "" for row in (final_rows[0], final_rows[2]))
    assert all(
        "PENDING_MANUAL_REVIEW" in row["notes"]
        for row in (final_rows[0], final_rows[2])
    )


@pytest.mark.parametrize(
    ("with_results", "existing_ids", "error", "message"),
    [
        (False, [], FileNotFoundError, "Existing results file not found"),
        (
            True,
            ["1"],
            ValueError,
            "missing from existing results: 14",
        ),
    ],
)
def test_targeted_retry_fails_before_request_if_results_are_unavailable(
    monkeypatch,
    tmp_path: Path,
    with_results: bool,
    existing_ids: list[str],
    error: type[Exception],
    message: str,
) -> None:
    questions_path = tmp_path / "questions.csv"
    questions_path.write_text(
        "id,question\n1,Question one?\n14,Question fourteen?\n",
        encoding="utf-8",
    )
    results_path = tmp_path / "results.csv"
    if with_results:
        with results_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=runner.RESULT_COLUMNS)
            writer.writeheader()
            writer.writerows(
                {
                    "id": question_id,
                    "question": f"Question {question_id}?",
                    "answered": "",
                    "answer": "",
                    "citations": "",
                    "outcome": "",
                    "notes": "",
                }
                for question_id in existing_ids
            )

    def unexpected_request(request, timeout: float) -> _FakeResponse:
        assert request.full_url == runner.API_URL
        assert timeout == runner.REQUEST_TIMEOUT_SECONDS
        pytest.fail("No request should be sent before results validation")

    monkeypatch.setattr(
        runner.urllib.request, "urlopen", unexpected_request
    )

    with pytest.raises(error, match=message):
        runner.run_evaluation(questions_path, results_path, ids=["14"])


def test_command_line_accepts_selected_ids(
    monkeypatch, capsys: pytest.CaptureFixture[str]
) -> None:
    called: dict[str, object] = {}

    def fake_run_evaluation(**kwargs: object) -> list[dict[str, str]]:
        called.update(kwargs)
        return []

    monkeypatch.setattr(runner, "run_evaluation", fake_run_evaluation)

    runner.main(["--ids", "1", "14"])

    assert called == {"ids": ["1", "14"]}
    assert "Updated 0 API response(s)" in capsys.readouterr().out
