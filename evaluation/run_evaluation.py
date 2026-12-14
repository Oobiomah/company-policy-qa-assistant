"""Collect local API responses for manual policy-evidence evaluation."""

import argparse
import csv
import json
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "http://127.0.0.1:8000/ask"
REQUEST_TIMEOUT_SECONDS = 65
RESULT_COLUMNS = [
    "id",
    "question",
    "answered",
    "answer",
    "citations",
    "outcome",
    "notes",
]
QUESTION_COLUMNS = ["id", "question"]
PENDING_REVIEW = "PENDING_MANUAL_REVIEW"
QUESTIONS_PATH = Path(__file__).with_name("test_questions.csv")
RESULTS_PATH = Path(__file__).with_name("results.csv")


def _read_questions(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != QUESTION_COLUMNS:
            raise ValueError(
                f"Expected question CSV columns: {', '.join(QUESTION_COLUMNS)}"
            )

        questions: list[dict[str, str]] = []
        for row in reader:
            question_id = row.get("id")
            question = row.get("question")
            if not question_id or question is None or not question.strip():
                raise ValueError("Question CSV contains an empty id or question")
            questions.append({"id": question_id, "question": question})

    if not questions:
        raise ValueError("Question CSV contains no questions")
    return questions


def _read_results(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != RESULT_COLUMNS:
            raise ValueError(
                f"Expected results CSV columns: {', '.join(RESULT_COLUMNS)}"
            )

        results: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        for row in reader:
            if None in row:
                raise ValueError("Results CSV contains an invalid row")
            result: dict[str, str] = {}
            for column in RESULT_COLUMNS:
                value = row.get(column)
                if value is None:
                    raise ValueError("Results CSV contains an invalid row")
                result[column] = value
            if not result["id"] or result["id"] in seen_ids:
                raise ValueError("Results CSV contains an empty or duplicate id")
            seen_ids.add(result["id"])
            results.append(result)
    return results


def _post_question(question: str) -> tuple[int | None, bytes | None, str | None]:
    request = urllib.request.Request(
        API_URL,
        data=json.dumps({"question": question}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            request, timeout=REQUEST_TIMEOUT_SECONDS
        ) as response:
            return response.status, response.read(), None
    except urllib.error.HTTPError as error:
        status = error.code
        error.close()
        return status, None, None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return None, None, type(error).__name__


def _citation_ids(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None

    citation_ids: list[str] = []
    for citation in value:
        if not isinstance(citation, dict) or set(citation) != {
            "doc_id",
            "section",
            "quote",
        }:
            return None
        doc_id = citation.get("doc_id")
        section = citation.get("section")
        quote = citation.get("quote")
        if not all(isinstance(item, str) for item in (doc_id, section, quote)):
            return None
        citation_ids.append(f"{doc_id}#{section}")
    return citation_ids


def _result_row(
    question_row: dict[str, str],
    status: int | None,
    body: bytes | None,
    request_error: str | None,
) -> dict[str, str]:
    result = {
        "id": question_row["id"],
        "question": question_row["question"],
        "answered": "",
        "answer": "",
        "citations": "",
        "outcome": "",
        "notes": "",
    }

    notes = [PENDING_REVIEW]
    if status is None:
        notes.extend(("HTTP_STATUS=unavailable", f"REQUEST_ERROR={request_error}"))
        result["notes"] = "; ".join(notes)
        return result

    notes.append(f"HTTP_STATUS={status}")
    if status != 200:
        notes.append("NON_200_RESPONSE")
        result["notes"] = "; ".join(notes)
        return result

    try:
        payload = json.loads(body) if body is not None else None
    except (json.JSONDecodeError, UnicodeDecodeError):
        payload = None

    if not isinstance(payload, dict):
        notes.append("INVALID_RESPONSE_BODY")
        result["notes"] = "; ".join(notes)
        return result

    echoed_question = payload.get("question")
    answered = payload.get("answered")
    answer = payload.get("answer")
    citations = _citation_ids(payload.get("citations"))
    if (
        set(payload) != {"question", "answered", "answer", "citations"}
        or not isinstance(echoed_question, str)
        or type(answered) is not bool
        or not isinstance(answer, str)
        or citations is None
    ):
        notes.append("INVALID_RESPONSE_SHAPE")
        result["notes"] = "; ".join(notes)
        return result

    if echoed_question != question_row["question"]:
        notes.append("API_QUESTION_MISMATCH")
    if answered and not citations:
        notes.append("ANSWERED_WITHOUT_CITATIONS")
    if not answered and citations:
        notes.append("REFUSAL_WITH_CITATIONS")

    result["answered"] = str(answered).lower()
    result["answer"] = answer
    result["citations"] = ";".join(citations)
    result["notes"] = "; ".join(notes)
    return result


def run_evaluation(
    questions_path: Path = QUESTIONS_PATH,
    results_path: Path = RESULTS_PATH,
    ids: list[str] | None = None,
) -> list[dict[str, str]]:
    """Call the local API and write or update rows pending manual review."""
    questions = _read_questions(questions_path)
    existing_results: list[dict[str, str]] | None = None

    if ids is None:
        selected_questions = questions
    else:
        if not ids:
            raise ValueError("At least one question id must be supplied")
        if len(set(ids)) != len(ids):
            raise ValueError("Question ids must not be repeated")

        questions_by_id = {question["id"]: question for question in questions}
        unknown_ids = [question_id for question_id in ids if question_id not in questions_by_id]
        if unknown_ids:
            raise ValueError(f"Unknown question id(s): {', '.join(unknown_ids)}")
        if not results_path.is_file():
            raise FileNotFoundError(
                f"Existing results file not found: {results_path}"
            )

        existing_results = _read_results(results_path)
        existing_ids = {result["id"] for result in existing_results}
        missing_ids = [question_id for question_id in ids if question_id not in existing_ids]
        if missing_ids:
            raise ValueError(
                "Requested question id(s) missing from existing results: "
                f"{', '.join(missing_ids)}"
            )
        selected_ids = set(ids)
        selected_questions = [
            question for question in questions if question["id"] in selected_ids
        ]

    updated_results: list[dict[str, str]] = []
    for question_row in selected_questions:
        status, body, request_error = _post_question(question_row["question"])
        updated_results.append(_result_row(question_row, status, body, request_error))

    if existing_results is None:
        output_results = updated_results
    else:
        replacements = {result["id"]: result for result in updated_results}
        output_results = [
            replacements.get(result["id"], result) for result in existing_results
        ]

    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(output_results)
    return updated_results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ids",
        nargs="+",
        metavar="ID",
        help="retry only these question IDs in the existing results file",
    )
    args = parser.parse_args(argv)
    try:
        results = run_evaluation(ids=args.ids)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(
        f"Updated {len(results)} API response(s) in {RESULTS_PATH}. "
        "Review policy evidence and fill each outcome before submission."
    )


if __name__ == "__main__":
    main()
