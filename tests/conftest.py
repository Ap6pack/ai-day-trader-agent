"""Shared by every test."""

import pytest

from trader import logs, news_sources


@pytest.fixture(autouse=True)
def private_data_files(tmp_path, monkeypatch):
    """No test reads or writes the project's data/ (journal, live buy record) or logs/ folder."""
    monkeypatch.setenv("TRADER_JOURNAL_PATH", str(tmp_path / "data" / "journal.db"))
    monkeypatch.setenv("TRADER_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(news_sources, "_newsapi_again_at", 0.0)
    yield
    logs.close()
