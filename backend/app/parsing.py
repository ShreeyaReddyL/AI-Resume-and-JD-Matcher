"""Resume text extraction for plain text and PDF uploads."""

from io import BytesIO
from pathlib import PurePath


class ResumeParsingError(ValueError):
    """Raised when an uploaded resume cannot be read as useful text."""


def extract_resume_text(filename: str, content: bytes) -> str:
    """Return normalized text from a .txt or .pdf resume.

    Args:
        filename: Original upload filename; extension determines the format.
        content: Raw uploaded file bytes.

    Raises:
        ResumeParsingError: For empty, unsupported, corrupt, or textless files.
    """
    if not content:
        raise ResumeParsingError("The uploaded file is empty.")

    extension = PurePath(filename or "").suffix.lower()
    if extension in {".txt", ".text"}:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ResumeParsingError("The text file must use UTF-8 encoding.") from exc
    elif extension == ".pdf":
        text = _extract_pdf_text(content)
    else:
        raise ResumeParsingError("Unsupported file type. Upload a PDF or UTF-8 text file.")

    normalized = "\n".join(line.strip() for line in text.splitlines()).strip()
    if not normalized:
        raise ResumeParsingError("No readable text was found in the uploaded file.")
    return normalized


def _extract_pdf_text(content: bytes) -> str:
    """Extract page text from PDF bytes using pypdf."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(content), strict=False)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError as exc:
        raise ResumeParsingError("PDF support is unavailable; install the pypdf dependency.") from exc
    except Exception as exc:
        raise ResumeParsingError("The PDF is invalid or could not be read.") from exc
