"""Unit tests for benchmark telemetry, Groq token accounting, and latency stats."""

from __future__ import annotations

from types import SimpleNamespace

from benchmarks.telemetry import (
    GroqUsageTracker,
    compute_latency_stats,
    track_operation,
)


class _DummyExtractor:
    def __init__(self, responses: list[object]) -> None:
        self._settings = SimpleNamespace(groq_model="openai/gpt-oss-120b")
        self._responses = list(responses)
        self._client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )
        )

    def _get_client(self):
        return self._client

    def _create(self, **kwargs):
        return self._responses.pop(0)


def test_groq_usage_tracker_records_usage_and_missing_usage_without_zero_coercion() -> None:
    resp_with_usage = SimpleNamespace(
        model="openai/gpt-oss-120b",
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=45, total_tokens=165),
    )
    resp_missing_usage = SimpleNamespace(
        model="openai/gpt-oss-120b",
        usage=None,
    )
    extractor = _DummyExtractor([resp_with_usage, resp_missing_usage])
    tracker = GroqUsageTracker()
    tracker.attach(extractor)

    client = extractor._get_client()
    with track_operation("scenario_a", "A_01"):
        client.chat.completions.create(model="openai/gpt-oss-120b", messages=[])
    with track_operation("scenario_b", "B_01"):
        client.chat.completions.create(model="openai/gpt-oss-120b", messages=[])

    summary = tracker.summarize_by_scenario()
    assert summary["scenario_a"]["llm_calls"] == 1
    assert summary["scenario_a"]["calls_with_provider_usage"] == 1
    assert summary["scenario_a"]["total_tokens"] == 165

    assert summary["scenario_b"]["llm_calls"] == 1
    assert summary["scenario_b"]["calls_missing_provider_usage"] == 1
    assert summary["scenario_b"]["total_tokens"] is None


def test_compute_latency_stats_percentiles() -> None:
    stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
    assert stats["count"] == 10
    assert stats["mean_ms"] == 55.0
    assert stats["p50_ms"] == 55.0
    assert stats["p95_ms"] == 100.0
    assert stats["min_ms"] == 10.0
    assert stats["max_ms"] == 100.0


def test_warmup_separation_and_http_429_failure_tracking() -> None:
    class _RateLimitError(RuntimeError):
        def __init__(self, msg: str, status_code: int) -> None:
            super().__init__(msg)
            self.status_code = status_code

    warmup_resp = SimpleNamespace(
        model="openai/gpt-oss-120b",
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120),
    )
    measured_resp = SimpleNamespace(
        model="openai/gpt-oss-120b",
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=50, total_tokens=250),
    )
    extractor = _DummyExtractor([warmup_resp, measured_resp])
    tracker = GroqUsageTracker()
    tracker.attach(extractor)

    client = extractor._get_client()
    orig_create = client.chat.completions.create

    with track_operation("scenario_c_retrieval", "C_warmup", is_warmup=True):
        orig_create(model="openai/gpt-oss-120b", messages=[])

    with track_operation("scenario_c_retrieval", "C_01", is_warmup=False):
        orig_create(model="openai/gpt-oss-120b", messages=[])

    # Simulate an HTTP 429 failure on C_02
    extractor._responses.append(_RateLimitError("429 TPD limit reached", 429))

    def _raise_next(**kwargs):
        item = extractor._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    # Replace underlying _create on dummy by swapping _responses behavior
    extractor._create = _raise_next
    try:
        with track_operation("scenario_c_retrieval", "C_02", is_warmup=False):
            # Trigger via a fresh extractor whose _create raises 429
            err_extractor = _DummyExtractor([])
            err_extractor._create = lambda **kw: (_ for _ in ()).throw(_RateLimitError("429 TPD limit reached", 429))
            err_extractor._client = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=err_extractor._create))
            )
            tracker.attach(err_extractor)
            err_extractor._get_client().chat.completions.create(model="openai/gpt-oss-120b", messages=[])
    except _RateLimitError:
        pass

    split = tracker.summarize_warmup_vs_measured()
    assert split["warmup"]["total_tokens"] == 120
    assert split["measured"]["successful_calls"] == 1
    assert split["measured"]["failed_calls"] == 1
    assert split["measured"]["total_tokens"] == 250
    assert split["measured"]["failed_details"][0]["http_status_code"] == 429
