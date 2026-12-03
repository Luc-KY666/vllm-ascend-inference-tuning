"""Model-neutral padded control-output fixture for contract tests."""

from __future__ import annotations


def materialize_token_ids(
    batch_size: int,
    width: int = 8,
    token_id: int = 1,
) -> list[list[int]]:
    """Return padded token-ID rows with only column zero populated."""
    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    if width < 1:
        raise ValueError("width must be positive")
    if token_id < 0:
        raise ValueError("token_id must be non-negative")
    return [[token_id, *([0] * (width - 1))] for _ in range(batch_size)]
