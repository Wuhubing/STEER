"""Every file in evidence/ matches evidence/MANIFEST.json (sha256 of the stored file and of the published content,
decompressed for .gz copies); verbatim files keep the original e70636c hash; redacted files differ from the original
only by the recorded placeholders; no file is missing or unlisted; and no GPU UUID or personal path is left."""
import gzip
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "evidence"
MANIFEST = json.loads((EVIDENCE / "MANIFEST.json").read_text())
ENTRIES = MANIFEST["files"]
NOT_LISTED = {"MANIFEST.json", "PROVENANCE.md"}
GPU_UUID = re.compile(rb"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
PERSONAL_PATH = re.compile(rb"/(?:data|home|Users)/[A-Za-z][\w.-]*")
LOCAL_RULES = ROOT / "tools" / "redactions.local.json"


def content(e):
    stored = (EVIDENCE / e["path"]).read_bytes()
    return gzip.decompress(stored) if e["stored_as"].startswith("gzip(") else stored


def test_manifest_header():
    assert MANIFEST["schema"] == "steer-evidence-manifest/2"
    assert MANIFEST["origin_commit"].startswith(MANIFEST["origin_commit_short"]) and len(MANIFEST["origin_commit"]) == 40
    assert len({e["path"] for e in ENTRIES}) == len(ENTRIES)


@pytest.mark.parametrize("e", ENTRIES, ids=[e["path"] for e in ENTRIES])
def test_file_sha256(e):
    stored = (EVIDENCE / e["path"]).read_bytes()
    assert hashlib.sha256(stored).hexdigest() == e["stored_sha256"] and len(stored) == e["stored_bytes"]
    raw = content(e)
    assert hashlib.sha256(raw).hexdigest() == e["sha256"] and len(raw) == e["bytes"]
    assert e["origin_commit"] == MANIFEST["origin_commit"]
    if "redactions" in e:
        assert e["stored_as"] in ("redacted", "gzip(redacted)")
        assert e["sha256"] != e["origin_sha256"]
        for placeholder, n in e["redactions"].items():
            assert re.fullmatch(r"\[[a-z0-9-]+\]", placeholder)
            assert raw.count(placeholder.encode()) >= n
    else:
        assert e["stored_as"] in ("verbatim", "gzip(original)")
        assert e["sha256"] == e["origin_sha256"] and e["bytes"] == e["origin_bytes"]


def test_no_unlisted_files():
    on_disk = {p.relative_to(EVIDENCE).as_posix() for p in EVIDENCE.rglob("*") if p.is_file()}
    listed = {e["path"] for e in ENTRIES}
    assert on_disk - NOT_LISTED == listed


@pytest.mark.parametrize("e", ENTRIES, ids=[e["path"] for e in ENTRIES])
def test_no_gpu_uuid_or_personal_path_left(e):
    raw = content(e)
    assert not GPU_UUID.search(raw)
    assert not PERSONAL_PATH.search(raw)


def test_no_redacted_literal_left_anywhere():
    """With the maintainer's local (gitignored) rules file, no literal value appears in evidence/ or in any tracked
    text file. Skipped where the file does not exist (e.g. a public clone)."""
    if not LOCAL_RULES.exists():
        pytest.skip("local redaction rules not present")
    rules = json.loads(LOCAL_RULES.read_text())
    literals = [k.encode() for k in (*rules["tokens"], *rules["gpu_uuids"])]
    files = [p for p in EVIDENCE.rglob("*") if p.is_file()]
    files += [p for p in ROOT.glob("**/*") if p.is_file() and p.suffix in (".py", ".md", ".toml", ".txt", ".json")
              and ".venv" not in p.parts and ".git" not in p.parts and p != LOCAL_RULES]
    for p in files:
        b = p.read_bytes()
        if p.suffix == ".gz":
            b = gzip.decompress(b)
        for lit in literals:
            assert lit not in b, f"{p.relative_to(ROOT)} still contains a redacted value"
