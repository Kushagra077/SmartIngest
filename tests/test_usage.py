"""Tests for per-document token, cost and latency tracking."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from smartingest.config import Settings
from smartingest.usage import PRICES, Pacer, record_call, timed_step, track_usage


def _reply(tokens_in, tokens_out, thoughts=None):
    meta = SimpleNamespace(
        prompt_token_count=tokens_in,
        candidates_token_count=tokens_out,
        thoughts_token_count=thoughts,
    )
    return SimpleNamespace(usage_metadata=meta)


def test_adds_up_calls_and_prices_thinking_as_output():
    with track_usage() as usage:
        record_call("gemini-3.5-flash-lite", _reply(1_000_000, 0))
        record_call("gemini-3.5-flash-lite", _reply(0, 600_000, thoughts=400_000))
    assert usage.calls == 2
    assert usage.output_tokens == 1_000_000
    assert usage.cost_usd == pytest.approx(0.30 + 2.50)
    assert usage.models == {"gemini-3.5-flash-lite": 2}


def test_unknown_price_gives_no_cost_instead_of_a_wrong_one():
    with track_usage() as usage:
        record_call("brand-new-model", _reply(10, 10))
        record_call("gemini-3.5-flash-lite", _reply(10, 10))
    assert usage.cost_usd is None
    assert usage.input_tokens == 20


def test_parallel_documents_do_not_mix():
    def run(tokens):
        with track_usage() as usage:
            for _ in range(50):
                record_call("gemini-3.5-flash-lite", _reply(tokens, 0))
        return usage.input_tokens

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(run, [1, 2, 3, 4])) == [50, 100, 150, 200]


def test_no_tracker_open_is_fine():
    record_call("gemini-3.5-flash-lite", _reply(1, 1))


def test_every_default_model_has_a_price(monkeypatch):
    for name in ("GEMINI_MODEL", "GEMINI_MODEL_FALLBACKS"):
        monkeypatch.delenv(name, raising=False)
    assert set(Settings(_env_file=None).gemini_model_chain) <= set(PRICES)


def test_pacer_spaces_calls_and_the_wait_is_not_counted_as_latency():
    pacer = Pacer(per_minute=1200)  # one every 0.05 s
    started = time.monotonic()
    with track_usage() as usage:
        for _ in range(5):
            pacer.wait()
    elapsed = time.monotonic() - started
    assert elapsed >= 0.2
    assert usage.paced_seconds == pytest.approx(0.2, abs=0.05)
    assert usage.seconds < 0.1


def test_step_times_add_up_over_retries_and_leave_out_pacing():
    pacer = Pacer(per_minute=600)  # one every 0.1 s
    with track_usage() as usage:
        for _ in range(2):
            with timed_step("extract"):
                pacer.wait()
                time.sleep(0.02)
    assert usage.paced_seconds > 0.05
    assert usage.step_seconds["extract"] == pytest.approx(0.04, abs=0.03)
