"""Sanitized exception diagnostics for application logs."""

import logging

_PROVIDER_ERROR_CATEGORIES = frozenset(
    {
        "ABORTED",
        "ALREADY_EXISTS",
        "CANCELLED",
        "DATA_LOSS",
        "DEADLINE_EXCEEDED",
        "FAILED_PRECONDITION",
        "INTERNAL",
        "INVALID_ARGUMENT",
        "NOT_FOUND",
        "OUT_OF_RANGE",
        "PERMISSION_DENIED",
        "RESOURCE_EXHAUSTED",
        "UNAUTHENTICATED",
        "UNAVAILABLE",
        "UNKNOWN",
    }
)


def log_sanitized_exception(
    logger: logging.Logger,
    event: str,
    error: Exception,
) -> None:
    """Log exception types and allowlisted provider metadata, never messages."""
    chain: list[Exception] = []
    current: Exception | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        chain.append(current)
        seen.add(id(current))
        current = current.__cause__ or current.__context__

    exception_types = "->".join(type(item).__name__ for item in chain)
    http_status = _provider_http_status(chain)
    error_category = _provider_error_category(chain)
    logger.error(
        "%s exception_types=%s provider_http_status=%s provider_error_category=%s",
        event,
        exception_types,
        http_status if http_status is not None else "unavailable",
        error_category if error_category is not None else "unavailable",
    )


def _provider_http_status(chain: list[Exception]) -> int | None:
    for error in chain:
        attributes = vars(error)
        for name in ("status_code", "code"):
            value = attributes.get(name)
            if type(value) is int and 100 <= value <= 599:
                return value
    return None


def _provider_error_category(chain: list[Exception]) -> str | None:
    for error in chain:
        attributes = vars(error)
        for name in ("status", "category"):
            value = attributes.get(name)
            if isinstance(value, str) and value in _PROVIDER_ERROR_CATEGORIES:
                return value
    return None
