"""Create deterministic receipts for accepted delivery events."""

import hashlib
import json


def receipt_id(job_id: str, sequence: int) -> str:
    """Derive an idempotency key from the job identifier and event sequence."""
    identity = json.dumps([job_id, sequence], separators=(",", ":"))
    return hashlib.sha256(identity.encode()).hexdigest()


def serialize_receipt(job_id: str, sequence: int) -> dict[str, str | int]:
    return {"job_id": job_id, "sequence": sequence, "receipt_id": receipt_id(job_id, sequence)}
