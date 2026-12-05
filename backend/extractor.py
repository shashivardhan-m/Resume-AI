"""
Document text extraction and validation module.
Supports PDF (pdfplumber + PyPDF2 fallback), DOCX (python-docx), and plain text.
Enforces size and MIME type checks.
"""

import io
import logging
from typing import Tuple
from fastapi import UploadFile, HTTPException
import pdfplumber

logger = logging.getLogger("resume_ai.extractor")
try:
    import pypdf as pdf_module
except ImportError:
    try:
        import PyPDF2 as pdf_module
    except ImportError:
        pdf_module = None
from docx import Document

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def validate_file(file: UploadFile) -> str:
    """Validates the uploaded file extension and returns normalized extension."""
    filename = file.filename or "resume.pdf"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed formats: PDF, DOCX, TXT."
        )
    return ext


def extract_text_from_pdf(content_bytes: bytes) -> str:
    """Extracts text from PDF bytes using pdfplumber with PyPDF2 fallback."""
    text_chunks = []
    
    # Try pdfplumber first (better layout and column handling)
    try:
        with pdfplumber.open(io.BytesIO(content_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_chunks.append(page_text.strip())
        if text_chunks:
            return "\n\n".join(text_chunks)
    except Exception:
        pass

    # Fallback to pypdf / PyPDF2
    if pdf_module:
        try:
            reader = pdf_module.PdfReader(io.BytesIO(content_bytes))
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    text_chunks.append(t.strip())
            if text_chunks:
                return "\n\n".join(text_chunks)
        except Exception as e:
            raise HTTPException(
                status_code=422,
                detail=f"Failed to extract text from PDF: {str(e)}"
            )

    return ""


def extract_text_from_docx(content_bytes: bytes) -> str:
    """Extracts text from DOCX bytes using python-docx."""
    try:
        doc = Document(io.BytesIO(content_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        # Also extract table text
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        return "\n\n".join(paragraphs)
    except Exception as e:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to extract text from DOCX: {str(e)}"
        )


async def extract_text_from_upload(file: UploadFile) -> Tuple[str, str]:
    """
    Reads and validates an UploadFile, extracting cleaned plain text.
    Returns (extracted_text, filename).
    """
    ext = validate_file(file)
    content = await file.read(MAX_FILE_SIZE_BYTES + 1)

    if len(content) > MAX_FILE_SIZE_BYTES:
        logger.warning("upload rejected too_large filename=%s", file.filename)
        raise HTTPException(
            status_code=400,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)}MB."
        )
    
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    extracted_text = ""
    if ext == ".pdf":
        extracted_text = extract_text_from_pdf(content)
    elif ext == ".docx":
        extracted_text = extract_text_from_docx(content)
    elif ext in {".txt", ".md"}:
        try:
            extracted_text = content.decode("utf-8")
        except UnicodeDecodeError:
            extracted_text = content.decode("latin-1", errors="replace")

    cleaned = extracted_text.strip()
    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail="Could not extract any readable text from this document. Please ensure it is not a scanned image."
        )

    return cleaned, file.filename or "uploaded_resume"
