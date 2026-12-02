"""Wording guard for the human-readable docs (claims audit v5): no unqualified throughput-gain words, slow-link
results always labelled as simulated, and the 4-12 % figure always labelled as KV-slot bytes."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", ROOT / "evidence/PROVENANCE.md", *sorted((ROOT / "docs").glob("*.md"))]
BANNED = re.compile(r"\bfaster\b|speed-?up|zero[- ]cost|first to quantify", re.I)


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_no_banned_words(path):
    text = path.read_text()
    assert not BANNED.search(text), BANNED.search(text).group(0)


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_slow_link_is_labelled_simulated(path):
    text = " ".join(path.read_text().split())          # join wrapped lines
    for m in re.finditer(r"slow link", text, re.I):
        window = text[max(0, m.start() - 40):m.end()]
        assert re.search(r"simulated|not a real|real slow link", window, re.I), window


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_4_to_12_percent_is_kv_slot_bytes(path):
    text = " ".join(path.read_text().split())
    for m in re.finditer(r"4–12 %", text):
        window = text[max(0, m.start() - 120):m.end() + 120]
        assert "KV-slot bytes" in window, window
