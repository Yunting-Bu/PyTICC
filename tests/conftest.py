"""Project-wide pytest limits."""

import pytest

_MAX_TEST_ITEMS = 100


def pytest_collection_finish(session: pytest.Session) -> None:
    """Reject a default test suite that grows beyond the project limit."""
    if len(session.items) > _MAX_TEST_ITEMS:
        raise pytest.UsageError(
            f"PyTICC test suite contains {len(session.items)} items; consolidate it to at most {_MAX_TEST_ITEMS}"
        )
