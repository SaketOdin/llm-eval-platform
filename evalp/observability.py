"""Structured logging and Prometheus metrics."""

from __future__ import annotations

import logging
import sys

import structlog
from prometheus_client import Counter, Histogram

REQUESTS = Counter("evalp_http_requests_total", "HTTP requests", ["route", "method", "status"])
REQUEST_LATENCY = Histogram("evalp_http_request_seconds", "HTTP request latency", ["route"])
RUNS = Counter("evalp_runs_total", "Eval runs", ["suite", "status"])
ITEMS = Counter("evalp_items_total", "Evaluated items", ["suite", "outcome", "cached"])
RETRIES = Counter("evalp_target_retries_total", "Target retries", ["suite"])
TARGET_LATENCY = Histogram(
    "evalp_target_seconds", "System-under-test latency", ["suite"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
)
COST = Counter("evalp_cost_usd_total", "Estimated API spend", ["suite", "kind"])
PRIMARY_SCORE = Histogram(
    "evalp_primary_score", "Primary metric per completed run", ["suite"],
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)


class _StderrLogger:
    """Writes to whatever ``sys.stderr`` is *now* (not at configure time), so
    logs never pollute CLI stdout (JSON output) and survive stream swaps."""

    def msg(self, message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    log = debug = info = warning = warn = error = critical = exception = fatal = msg


def _stderr_factory(*_: object) -> _StderrLogger:
    return _StderrLogger()


def configure_logging(env: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    renderer = (
        structlog.processors.JSONRenderer()
        if env == "prod"
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        logger_factory=_stderr_factory,
    )
