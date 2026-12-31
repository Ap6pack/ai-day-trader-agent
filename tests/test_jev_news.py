from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx2
import pytest
from typesafe_sdk import TypeSafeClient

from trader import jev_news

NOW = datetime(2026, 9, 25, 15, 0, tzinfo=timezone.utc)


def _iso(hours_ago: float) -> str:
    return (NOW - timedelta(hours=hours_ago)).isoformat().replace("+00:00", "Z")


def _answers(relevant: float, direction: float, materiality: float, event: str) -> dict:
    return {
        "relevant": {"type": "noul", "noul": relevant},
        "direction": {
            "type": "score",
            "score": direction,
            "confidence": 0.9,
            "legend": {str(i): level for i, level in enumerate(jev_news.DIRECTION_LEVELS)},
            "probabilities": {"0": 0.0, "1": 0.0, "2": 0.1, "3": 0.2, "4": 0.7},
        },
        "materiality": {
            "type": "score",
            "score": materiality,
            "confidence": 0.8,
            "legend": {str(i): level for i, level in enumerate(jev_news.MATERIALITY_LEVELS)},
            "probabilities": {"0": 0.0, "1": 0.1, "2": 0.2, "3": 0.7},
        },
        "event_type": {
            "type": "choice",
            "choice": event,
            "confidence": 0.85,
            "probabilities": {event: 0.85, "none": 0.15},
        },
    }


@pytest.fixture
def fake_jev(monkeypatch):
    """Serve canned Jev answers keyed by headline through the real SDK client."""
    answers_by_headline: dict[str, dict] = {}
    requests: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        requests.append(body)
        headline = body["state"]["article"]["headline"]
        return httpx2.Response(
            200,
            json={
                "model": "jev-latest",
                "usage": {"input_tokens": 10, "output_tokens": 4},
                "answers": answers_by_headline[headline],
            },
        )

    # From Python 3.14 the SDK compresses requests (zstd), and the handler above reads plain JSON.
    client = TypeSafeClient(api_key="test-key", transport=httpx2.MockTransport(handler), compression=False)
    monkeypatch.setattr(jev_news, "_client", client)
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    jev_news.clear_cache()
    yield answers_by_headline, requests
    jev_news.clear_cache()
    client.close()


def test_analyze_news_sends_typed_questions_and_aggregates(fake_jev):
    answers, requests = fake_jev
    answers["Acme beats earnings, raises guidance"] = _answers(0.97, 3.8, 2.9, "earnings")
    answers["10 stocks to watch this week"] = _answers(0.1, 2.0, 0.2, "none")
    articles = [
        {"title": "Acme beats earnings, raises guidance", "url": "https://x/1", "publishedAt": _iso(1)},
        {"title": "10 stocks to watch this week", "url": "https://x/2", "publishedAt": _iso(2)},
    ]

    result = jev_news.analyze_news("ACME", articles, now=NOW)

    assert result["provider"] == "typesafe"
    assert result["category"] == "positive"
    assert 0.5 < result["score"] <= 1.0
    assert "earnings" in result["rationale"]
    assert len(result["articles"]) == 2

    sent = requests[0]
    assert sent["model"] == "jev-latest"
    assert sent["state"]["symbol"] == "ACME"
    assert {q["type"] for q in sent["questions"].values()} == {"noul", "score", "choice"}


def test_irrelevant_or_routine_news_stays_neutral(fake_jev):
    answers, _ = fake_jev
    answers["Market wrap: stocks drift"] = _answers(0.2, 3.0, 0.3, "macro_sector")
    result = jev_news.analyze_news(
        "ACME", [{"title": "Market wrap: stocks drift", "url": "https://x/3"}]
    )
    assert result["category"] == "neutral"
    assert abs(result["score"]) < 0.15


def test_judgments_are_cached_across_polls(fake_jev):
    answers, requests = fake_jev
    answers["Acme recalls flagship product"] = _answers(0.95, 0.4, 2.5, "product")
    articles = [{"title": "Acme recalls flagship product", "url": "https://x/4"}]

    first = jev_news.analyze_news("ACME", articles)
    second = jev_news.analyze_news("ACME", articles)

    assert len(requests) == 1
    assert first["score"] == second["score"] < 0


def test_recency_decay_discounts_stale_news():
    fresh = {"relevance": 1.0, "materiality": 1.0, "direction_confidence": 1.0,
             "direction": 1.0, "event_type": "earnings", "headline": "fresh",
             "published_at": _iso(0)}
    stale = dict(fresh, headline="stale", direction=-1.0, published_at=_iso(24))
    result = jev_news.aggregate_judgments([fresh, stale], now=NOW)
    assert result["score"] > 0.5


def test_judge_headline_returns_direction_probability_mass(fake_jev):
    # The canned direction probabilities put 0.9 on levels 3-4 and 0.0 on 0-1; the
    # news bot trades on these, so check they survive the SDK's parsing.
    answers, requests = fake_jev
    answers["Acme wins major contract"] = _answers(0.95, 3.6, 2.5, "product")
    judgment = jev_news.judge_headline("ACME", {"title": "Acme wins major contract", "url": "https://x/9"})
    assert judgment["p_bullish"] == pytest.approx(0.9)
    assert judgment["p_bearish"] == pytest.approx(0.0)
    assert len(requests) == 1


def test_model_is_pinned_unless_configured(monkeypatch):
    monkeypatch.delenv("TYPESAFE_MODEL", raising=False)
    assert jev_news.model_name() == jev_news.DEFAULT_MODEL
    assert jev_news.DEFAULT_MODEL not in ("jev-latest", "jev-preview")
    monkeypatch.setenv("TYPESAFE_MODEL", "jev-1.14.0")
    assert jev_news.model_name() == "jev-1.14.0"


def test_judgment_records_the_model_that_answered(fake_jev):
    answers, _ = fake_jev
    answers["Acme deal"] = _answers(0.95, 3.6, 2.5, "product")
    assert jev_news.judge_headline("ACME", {"title": "Acme deal", "id": 1})["model"] == "jev-latest"


def test_stories_sharing_a_url_are_judged_separately(fake_jev):
    answers, requests = fake_jev
    answers["Acme wins"] = _answers(0.95, 3.6, 2.5, "product")
    answers["Acme sued"] = _answers(0.95, 0.2, 2.5, "regulatory_legal")
    page = "https://x/stock/ACME/news"
    for extra in ({}, {"id": True}):
        jev_news.clear_cache()
        requests.clear()
        for i, title in enumerate(("Acme wins", "Acme sued"), start=1):
            article = {"title": title, "url": page, **({"id": i} if extra else {})}
            assert jev_news.judge_headline("ACME", article)["headline"] == title
        assert len(requests) == 2
