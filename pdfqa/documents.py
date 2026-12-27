"""Read a PDF and split it into overlapping passages."""
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PyPdfError


class DocumentError(ValueError):
    """The PDF cannot be used. The message is safe to show to the user."""


@dataclass(frozen=True)
class Passage:
    page: int
    text: str


def split_text(text, page, size=100, overlap=25):
    """Overlap keeps a sentence whole in at least one passage at most boundaries."""
    words = text.split()
    passages = []
    for start in range(0, len(words), size - overlap):
        passages.append(Passage(page, " ".join(words[start : start + size])))
        if start + size >= len(words):
            break
    return passages


def read_pdf(source):
    """Accept a path or an open binary file."""
    try:
        reader = PdfReader(source)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("This PDF needs a password.")
        passages = []
        for number, page in enumerate(reader.pages, start=1):
            passages.extend(split_text(page.extract_text() or "", number))
    except PyPdfError as error:
        raise DocumentError("This file could not be read as a PDF.") from error
    if not passages:
        raise DocumentError("No text was found. A scanned PDF needs OCR first.")
    return passages
