"""Tests for document extraction: valid, malformed, empty, oversized, scanned."""

import asyncio
import io
import os
import sys

import pytest

# Ensure backend imports resolve.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.extractor import (
    extract_text_from_upload,
    ExtractionResult,
    extract_text_from_pdf,
    extract_text_from_docx,
)


def _run(coro):
    return asyncio.run(coro)


class _FakeUploadFile:
    """Minimal stand-in for Starlette UploadFile used by extract_text_from_upload."""

    def __init__(self, filename: str, content: bytes, content_type: str | None = None):
        self.filename = filename
        self._content = content
        self.content_type = content_type

    async def read(self, n: int = -1) -> bytes:
        return self._content


def _make_file(filename: str, content: bytes, content_type: str | None = None) -> _FakeUploadFile:
    return _FakeUploadFile(filename, content, content_type)


# ---------------------------------------------------------------------------
# Valid documents
# ---------------------------------------------------------------------------

def test_valid_txt_extraction():
    file = _make_file("resume.txt", b"John Doe\nPython Developer\nSkills: Python, SQL", "text/plain")
    result = _run(extract_text_from_upload(file))
    assert isinstance(result, ExtractionResult)
    assert "John Doe" in result.text
    assert "Python Developer" in result.text
    assert result.filename == "resume.txt"
    assert result.is_scanned_pdf is False
    assert result.warnings == []


def test_valid_md_extraction():
    file = _make_file("resume.md", b"# Jane Doe\n\n## Skills\n- Python\n- SQL", "text/markdown")
    result = _run(extract_text_from_upload(file))
    assert "Jane Doe" in result.text
    assert "Python" in result.text
    assert result.filename == "resume.md"


def test_valid_pdf_with_no_text_flagged():
    # A minimal valid PDF structure with no extractable text content.
    # The API should reject scanned/no-text PDFs with a 422.
    minimal_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]>>endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
        b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n178\n%%EOF\n"
    )
    file = _make_file("resume.pdf", minimal_pdf, "application/pdf")
    with pytest.raises(Exception) as exc_info:
        _run(extract_text_from_upload(file))
    assert exc_info.value.status_code == 422
    assert "scanned" in exc_info.value.detail.lower() or "no extractable" in exc_info.value.detail.lower()


# ---------------------------------------------------------------------------
# Corrupted / malformed documents
# ---------------------------------------------------------------------------

def test_corrupted_pdf_rejected():
    file = _make_file("broken.pdf", b"not a real pdf file at all", "application/pdf")
    with pytest.raises(Exception) as exc_info:
        _run(extract_text_from_upload(file))
    assert exc_info.value.status_code == 400


def test_binary_masquerading_as_text_rejected():
    file = _make_file("x.txt", b"abc\x00def", "text/plain")
    with pytest.raises(Exception) as exc_info:
        _run(extract_text_from_upload(file))
    assert exc_info.value.status_code == 400


# ---------------------------------------------------------------------------
# Empty files
# ---------------------------------------------------------------------------

def test_empty_file_rejected():
    file = _make_file("empty.txt", b"", "text/plain")
    with pytest.raises(Exception) as exc_info:
        _run(extract_text_from_upload(file))
    assert exc_info.value.status_code == 400


# ---------------------------------------------------------------------------
# Oversized uploads
# ---------------------------------------------------------------------------

def test_oversized_upload_rejected():
    from backend.config import settings

    oversized = b"x" * (settings.max_upload_bytes + 1)
    file = _make_file("big.txt", oversized, "text/plain")
    with pytest.raises(Exception) as exc_info:
        _run(extract_text_from_upload(file))
    assert exc_info.value.status_code == 413


# ---------------------------------------------------------------------------
# Unsupported formats
# ---------------------------------------------------------------------------

def test_unsupported_extension_rejected():
    file = _make_file("x.exe", b"MZbinary", "application/octet-stream")
    with pytest.raises(Exception) as exc_info:
        _run(extract_text_from_upload(file))
    assert exc_info.value.status_code == 400


# ---------------------------------------------------------------------------
# Backward-compatible tuple unpacking
# ---------------------------------------------------------------------------

def test_tuple_unpacking_still_works():
    file = _make_file("resume.txt", b"Simple resume text here.", "text/plain")
    text, filename = _run(extract_text_from_upload(file))  # noqa: F841
    assert text == "Simple resume text here."
    assert filename == "resume.txt"


# ---------------------------------------------------------------------------
# Non-UTF-8 text handling
# ---------------------------------------------------------------------------

def test_latin1_text_decoded_with_warning():
    content = "Caf\xe9 resume".encode("latin-1")
    file = _make_file("resume.txt", content, "text/plain")
    result = _run(extract_text_from_upload(file))
    assert "Caf" in result.text
    assert any("utf" in w.lower() for w in result.warnings)
