"""HTTP routes for the application."""

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.api.schemas import (
    AskRequest,
    AskResponse,
    CitationResponse,
    HealthResponse,
)
from app.services.answer_generation import generate_answer
from app.services.diagnostics import log_sanitized_exception
from app.services.retrieval import BM25Retriever

logger = logging.getLogger(__name__)

router = APIRouter()
retriever = BM25Retriever()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse | JSONResponse:
    try:
        passages = retriever.retrieve(request.question, top_k=10)
        generated = generate_answer(request.question, passages)
    except Exception as error:
        log_sanitized_exception(logger, "POST /ask failed", error)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error"},
        )

    return AskResponse(
        question=request.question,
        answered=generated.answered,
        answer=generated.answer,
        citations=[
            CitationResponse(
                doc_id=citation.doc_id,
                section=citation.section,
                quote=citation.quote,
            )
            for citation in generated.citations
        ],
    )
