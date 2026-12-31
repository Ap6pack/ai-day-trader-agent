from __future__ import annotations

from datetime import datetime, timezone

import pytest
import requests

from trader import news_sources as news_fetcher


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


ALPACA_ITEM = {
    "id": 1,
    "headline": "Acme &amp; Co beats estimates",
    "summary": "<p>Revenue up 20%.</p>",
    "created_at": "2026-09-28T13:05:00Z",
    "url": "https://example.com/acme",
    "source": "benzinga",
    "symbols": ["ACME"],
}


@pytest.fixture
def alpaca_keys(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "key-id")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
    monkeypatch.setenv("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets/")
    monkeypatch.setenv("NEWS_API_KEY", "newsapi-key")


def test_alpaca_news_request_and_normalization(alpaca_keys, monkeypatch):
    calls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        calls.append((url, headers, params))
        return FakeResponse({"news": [ALPACA_ITEM], "next_page_token": None})

    monkeypatch.setattr(news_fetcher.requests, "get", fake_get)

    since = datetime(2026, 9, 28, 9, 0, tzinfo=timezone.utc)
    articles = news_fetcher.get_alpaca_news("ACME", since=since)

    url, headers, params = calls[0]
    assert url == "https://data.alpaca.markets/v1beta1/news"
    assert headers == {"APCA-API-KEY-ID": "key-id", "APCA-API-SECRET-KEY": "secret"}
    assert params == {"symbols": "ACME", "start": "2026-09-28T09:00:00Z", "limit": 50, "sort": "desc"}

    assert articles == [{
        "id": 1,
        "title": "Acme & Co beats estimates",
        "description": "Revenue up 20%.",
        "url": "https://example.com/acme",
        "publishedAt": "2026-09-28T13:05:00Z",
        "source": {"name": "benzinga"},
        "symbols": ["ACME"],
        "provider": "alpaca",
    }]


def test_get_news_articles_prefers_alpaca(alpaca_keys, monkeypatch):
    def fake_get(url, **kwargs):
        assert "alpaca" in url, "NewsAPI should not be called when Alpaca returns news"
        return FakeResponse({"news": [ALPACA_ITEM]})

    monkeypatch.setattr(news_fetcher.requests, "get", fake_get)
    articles = news_fetcher.get_news_articles("ACME")
    assert [a["provider"] for a in articles] == ["alpaca"]


@pytest.mark.parametrize("alpaca_response", [
    FakeResponse({"news": []}),
    FakeResponse({"message": "forbidden"}, status=403),
])
def test_get_news_articles_falls_back_to_newsapi(alpaca_keys, monkeypatch, alpaca_response):
    newsapi_article = {"title": "Acme headline", "url": "https://n/1"}

    def fake_get(url, **kwargs):
        if "alpaca" in url:
            return alpaca_response
        return FakeResponse({"articles": [newsapi_article]})

    monkeypatch.setattr(news_fetcher.requests, "get", fake_get)
    assert news_fetcher.get_news_articles("ACME") == [newsapi_article]


def test_get_news_articles_uses_newsapi_without_alpaca_keys(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.setenv("NEWS_API_KEY", "newsapi-key")

    def fake_get(url, **kwargs):
        assert "newsapi.org" in url
        return FakeResponse({"articles": [{"title": "t"}]})

    monkeypatch.setattr(news_fetcher.requests, "get", fake_get)
    assert news_fetcher.get_news_articles("ACME") == [{"title": "t"}]


@pytest.fixture
def newsapi(monkeypatch):
    """NewsAPI alone, answering with `status`. The list holds each request as `requests` would send it."""
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.setenv("NEWS_API_KEY", "newsapi-key")
    sent, answer = [], {"status": 200}

    def get(url, params=None, headers=None, timeout=None):
        sent.append(requests.Request("GET", url, params=params, headers=headers).prepare())
        response = requests.Response()
        response.status_code, response.url, response.reason = answer["status"], sent[-1].url, "Too Many Requests"
        response._content = b'{"articles": []}'
        return response
    monkeypatch.setattr(news_fetcher.requests, "get", get)
    return sent, answer


@pytest.mark.parametrize("status", [200, 429, 500])
def test_the_newsapi_key_is_never_in_the_address_or_the_log(newsapi, caplog, status):
    sent, answer = newsapi
    answer["status"] = status
    news_fetcher.get_news_articles("ACME")
    assert sent[0].headers["X-Api-Key"] == "newsapi-key"
    assert "newsapi-key" not in sent[0].url and "newsapi-key" not in caplog.text


def test_a_used_up_newsapi_plan_is_not_asked_again_for_an_hour(newsapi, caplog, monkeypatch):
    sent, answer = newsapi
    clock = {"now": 50_000.0}
    monkeypatch.setattr(news_fetcher.time, "monotonic", lambda: clock["now"])
    answer["status"] = 429
    for symbol in ("ACME", "NVDA", "AMD"):
        assert news_fetcher.get_news_articles(symbol) == []
    assert len(sent) == 1 and caplog.text.count("Not asking again for an hour") == 1
    clock["now"] += 3601
    answer["status"] = 200
    news_fetcher.get_news_articles("ACME")
    assert len(sent) == 2
