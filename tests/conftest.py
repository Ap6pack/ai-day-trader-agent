"""Shared by every test."""

import pytest


@pytest.fixture(autouse=True)
def private_data_files(tmp_path, monkeypatch):
    """No test reads or writes the project's data/ folder (journal, live buy record)."""
    monkeypatch.setenv("TRADER_JOURNAL_PATH", str(tmp_path / "data" / "journal.db"))
