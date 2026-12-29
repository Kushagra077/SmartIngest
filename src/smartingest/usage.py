"""Token, cost and latency tracking for one document's model calls.

``run_pipeline`` opens a tracker; every Gemini call made while it is open adds one
entry. A context variable carries it, so parallel jobs never mix their numbers.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from smartingest.models import Usage

# USD per 1M tokens (input, output) on the paid tier, from
# https://ai.google.dev/gemini-api/docs/pricing, checked 2026-12-29. The 3.6 and
# 3.8 Flash prices are the ones that apply from 2027-01-01.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.8-flash": (1.50, 7.50),
}


class Pacer:
    """Hands out evenly spaced start times, shared by all threads."""

    def __init__(self, per_minute: int) -> None:
        self._gap = 60 / per_minute if per_minute else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if not self._gap:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self._gap
        time.sleep(start - now)
        if (usage := _current.get()) is not None:
            usage.paced_seconds += start - now


_current: ContextVar[Usage | None] = ContextVar("smartingest_usage", default=None)


@contextmanager
def track_usage() -> Iterator[Usage]:
    """Collect the usage of every model call made inside the block."""
    usage = Usage()
    token = _current.set(usage)
    started = time.perf_counter()
    try:
        yield usage
    finally:
        usage.seconds = round(time.perf_counter() - started - usage.paced_seconds, 2)
        usage.paced_seconds = round(usage.paced_seconds, 2)
        _current.reset(token)


def record_call(model: str, response: object) -> None:
    """Add one successful model call to the open tracker, if there is one."""
    usage = _current.get()
    if usage is None:
        return
    meta = getattr(response, "usage_metadata", None)
    tokens_in = getattr(meta, "prompt_token_count", None) or 0
    # Thinking tokens are billed as output.
    tokens_out = (getattr(meta, "candidates_token_count", None) or 0) + (
        getattr(meta, "thoughts_token_count", None) or 0
    )
    usage.calls += 1
    usage.input_tokens += tokens_in
    usage.output_tokens += tokens_out
    usage.models[model] = usage.models.get(model, 0) + 1
    price = PRICES.get(model)
    if price is None:
        usage.cost_usd = None  # a total that leaves out a call would mislead
    elif usage.cost_usd is not None:
        usage.cost_usd += (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000
