"""Command-line options every test suite here shares; pytest reads them only from the root."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-integration",
        action="store_true",
        help="fail, instead of skipping, the integration tests whose Postgres, Redis or "
        "gateway is unreachable (CI sets it)",
    )
