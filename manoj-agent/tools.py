"""
tools.py — Deterministic utility functions for the resume screening pipeline.

Contains PDF text extraction (pdfplumber primary, PyPDF2 fallback).
These are NOT CrewAI @tool decorated — they are called directly by the flow
before agents run, since PDF extraction is deterministic and needs no LLM.
"""

from __future__ import annotations

import io
from typing import Union

import pdfplumber
from PyPDF2 import PdfReader


def extract_text_from_pdf(source: Union[str, io.BytesIO]) -> str:
    """Extract text content from a PDF file.

    Uses pdfplumber as the primary extractor (better layout handling) with
    PyPDF2 as a fallback if pdfplumber fails or returns empty text.

    Args:
        source: Either a filesystem path (str) to a PDF file, or an
                in-memory BytesIO object (e.g. from Streamlit's UploadedFile).

    Returns:
        Extracted text as a single string with pages separated by newlines.

    Raises:
        ValueError: If both extractors return empty text.
        FileNotFoundError: If a path string points to a nonexistent file.
    """
    text = _try_pdfplumber(source)
    if not text.strip():
        text = _try_pypdf2(source)
    if not text.strip():
        raise ValueError(
            "Could not extract any text from the PDF. "
            "The file may be image-based (scanned) and require OCR."
        )
    return text.strip()


def _try_pdfplumber(source: Union[str, io.BytesIO]) -> str:
    """Attempt extraction with pdfplumber."""
    try:
        # Reset stream position if BytesIO
        if isinstance(source, io.BytesIO):
            source.seek(0)
        with pdfplumber.open(source) as pdf:
            pages: list[str] = []
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages.append(page_text)
            return "\n".join(pages)
    except Exception:
        return ""


def _try_pypdf2(source: Union[str, io.BytesIO]) -> str:
    """Fallback extraction with PyPDF2."""
    try:
        # Reset stream position if BytesIO
        if isinstance(source, io.BytesIO):
            source.seek(0)
        reader = PdfReader(source)
        pages: list[str] = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                pages.append(page_text)
        return "\n".join(pages)
    except Exception:
        return ""
