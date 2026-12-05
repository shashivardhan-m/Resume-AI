"""
Document text extraction and validation.

Security controls:
- Extension allow-list AND magic-byte (file signature) verification.
- Declared MIME type checked against an allow-list when provided.
- Upload size enforced from validated settings.
- Encrypted / malformed documents rejected with generic 4xx messages.
- Uploaded bytes are only parsed in-memory; nothing is ever executed.
- Scanned PDFs (valid structure, no extractable text) are reported as
  unsupported rather than silently returning empty text or pretending OCR works.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import List, Tuple

from fastapi import UploadFile, HTTPException

from backend.config import settings

logger = logging.getLogger("resume_ai.extractor")

try:
    import pdfplumber
except Exception:  # pragma: no cover - optional dependency
    pdfplumber = None

try:
    import pypdf as pdf_module
except ImportError:
    try:
        import PyPDF2 as pdf_module
    except ImportError:
        pdf_module = None

from docx import Document

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
ALLOWED_MIME = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "text/markdown",
    "application/octet-stream",  # some clients send this for txt/docx
    "application/x-pdf",
}
_PDF_MAGIC = b"%PDF-"
_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


def _ext_of(filename: str) -> str:
    return "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


@dataclass
class ExtractionResult:
    """Result of document extraction.

    Supports two-tuple unpacking (``text, filename = result``) for backward
    compatibility with existing call sites, while also exposing warnings and
    scanned-PDF detection.
    """

    text: str
    filename: str
    warnings: List[str] = field(default_factory=list)
    is_scanned_pdf: bool = False

    def __iter__(self):
        yield self.text
        yield self.filename


def validate_file(file: UploadFile) -> str:
    """Validate extension and (when present) declared MIME type."""
    filename = file.filename or "resume.pdf"
    ext = _ext_of(filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Allowed formats: PDF, DOCX, TXT.",
        )
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type and content_type not in ALLOWED_MIME:
        raise HTTPException(status_code=400, detail="Unsupported content type.")
    return ext


def _verify_signature(ext: str, content: bytes) -> None:
    """Verify magic bytes match the claimed extension."""
    if ext == ".pdf":
        if not content.startswith(_PDF_MAGIC):
            raise HTTPException(status_code=400, detail="File content is not a valid PDF.")
    elif ext == ".docx":
        if not content.startswith(_ZIP_MAGICS):
            raise HTTPException(status_code=400, detail="File content is not a valid DOCX.")
    elif ext in {".txt", ".md"}:
        # Reject binary payloads masquerading as text.
        if b"\x00" in content[:4096]:
            raise HTTPException(status_code=400, detail="File content is not valid text.")


def _count_pdf_pages(content_bytes: bytes) -> int:
    """Return the number of pages in a PDF, or 0 if it cannot be determined."""
    if pdfplumber is not None:
        try:
            with pdfplumber.open(io.BytesIO(content_bytes)) as pdf:
                return len(pdf.pages)
        except Exception:
            pass
    if pdf_module is not None:
        try:
            reader = pdf_module.PdfReader(io.BytesIO(content_bytes))
            return len(reader.pages)
        except Exception:
            pass
    return 0


def extract_text_from_pdf(content_bytes: bytes) -> Tuple[str, bool, List[str]]:
    """Extract text from PDF bytes.

    Returns:
        (text, is_scanned, warnings)
        - text: extracted plain text (may be empty for scanned PDFs)
        - is_scanned: True if the PDF has pages but no extractable text
        - warnings: human-readable extraction warnings
    """
    warnings: List[str] = []
    text_chunks: List[str] = []
    pages_with_text = 0
    total_pages = 0

    if pdfplumber is not None:
        try:
            with pdfplumber.open(io.BytesIO(content_bytes)) as pdf:
                total_pages = len(pdf.pages)
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        pages_with_text += 1
                        text_chunks.append(page_text.strip())
            if text_chunks:
                return "\n\n".join(text_chunks), False, warnings
        except Exception as e:  # noqa: BLE001
            logger.warning("pdfplumber failed: %s", type(e).__name__)
            if "password" in str(e).lower() or "encrypt" in str(e).lower():
                raise HTTPException(status_code=422, detail="Password-protected PDFs are not supported.")
            warnings.append("Primary PDF parser could not read the document; trying fallback parser.")

    if pdf_module:
        try:
            reader = pdf_module.PdfReader(io.BytesIO(content_bytes))
            if getattr(reader, "is_encrypted", False):
                raise HTTPException(status_code=422, detail="Password-protected PDFs are not supported.")
            if total_pages == 0:
                total_pages = len(reader.pages)
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    pages_with_text += 1
                    text_chunks.append(t.strip())
            if text_chunks:
                return "\n\n".join(text_chunks), False, warnings
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            logger.warning("pypdf failed: %s", type(e).__name__)
            warnings.append("Fallback PDF parser could not read the document.")

    # No text extracted from any parser.
    if total_pages > 0 and pages_with_text == 0:
        warnings.append(
            "No extractable text found. This appears to be a scanned PDF (image-only). "
            "OCR is not supported; upload a text-based PDF or paste the resume text instead."
        )
        return "", True, warnings

    if total_pages == 0:
        warnings.append("PDF structure could not be parsed. The file may be malformed or corrupted.")

    return "", False, warnings


def extract_text_from_docx(content_bytes: bytes) -> Tuple[str, List[str]]:
    """Extract text from DOCX bytes.

    Returns:
        (text, warnings)
    """
    warnings: List[str] = []
    try:
        doc = Document(io.BytesIO(content_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        return "\n\n".join(paragraphs), warnings
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        logger.warning("docx parse failed: %s", type(e).__name__)
        raise HTTPException(status_code=422, detail="Could not read this DOCX. It may be malformed or password-protected.")


async def extract_text_from_upload(file: UploadFile) -> ExtractionResult:
    """Read, validate, and extract cleaned plain text from an UploadFile.

    Returns an :class:`ExtractionResult` that supports two-tuple unpacking
    (``text, filename = await extract_text_from_upload(file)``) for backward
    compatibility, plus ``.warnings`` and ``.is_scanned_pdf`` attributes.
    """
    ext = validate_file(file)
    content = await file.read(settings.max_upload_bytes + 1)

    if len(content) > settings.max_upload_bytes:
        logger.warning("upload rejected too_large filename=%s", file.filename)
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb}MB.",
        )

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    _verify_signature(ext, content)

    warnings: List[str] = []
    is_scanned_pdf = False

    if ext == ".pdf":
        extracted_text, is_scanned_pdf, pdf_warnings = extract_text_from_pdf(content)
        warnings.extend(pdf_warnings)
    elif ext == ".docx":
        extracted_text, docx_warnings = extract_text_from_docx(content)
        warnings.extend(docx_warnings)
    elif ext in {".txt", ".md"}:
        try:
            extracted_text = content.decode("utf-8")
        except UnicodeDecodeError:
            extracted_text = content.decode("latin-1", errors="replace")
            warnings.append("File contained non-UTF-8 bytes; decoded with replacement characters.")
    else:
        extracted_text = ""

    cleaned = extracted_text.strip()
    if not cleaned:
        if is_scanned_pdf:
            raise HTTPException(
                status_code=422,
                detail="No extractable text found. This appears to be a scanned PDF (image-only). "
                       "OCR is not supported. Upload a text-based PDF or paste the resume text instead.",
            )
        raise HTTPException(
            status_code=422,
            detail="Could not extract any readable text. The document may be empty, corrupted, or scanned.",
        )

    if len(cleaned) < 20 and ext == ".pdf":
        warnings.append("Very little text was extracted; the document may be partially image-based.")

    return ExtractionResult(
        text=cleaned,
        filename=file.filename or "uploaded_resume",
        warnings=warnings,
        is_scanned_pdf=is_scanned_pdf,
    )
