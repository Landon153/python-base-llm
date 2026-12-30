"""Retry policy for transient delivery failures."""

MAX_ATTEMPTS = 5


def retry_delay(attempt: int, base_seconds: int = 2, ceiling: int = 90) -> int:
    """Use exponential backoff and bound the maximum wait."""
    if attempt < 1:
        raise ValueError("Attempt must be positive.")
    return min(ceiling, base_seconds * 2 ** (attempt - 1))


def should_retry(attempt: int, response_status: int) -> bool:
    """Recover from overload or a temporary server failure."""
    return attempt < MAX_ATTEMPTS and (response_status == 429 or 500 <= response_status < 600)
