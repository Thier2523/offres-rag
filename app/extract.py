"""Text extraction from downloaded files (PDF with poppler's pdftotext, DOCX with the stdlib)."""
from __future__ import annotations

import html
import logging
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

log = logging.getLogger(__name__)


def _find_pdftotext() -> str | None:
    candidates = [
        os.environ.get("PDFTOTEXT"),
        shutil.which("pdftotext"),
        r"C:\Program Files\Git\mingw64\bin\pdftotext.exe",  # shipped with Git for Windows
        r"C:\Program Files\poppler\Library\bin\pdftotext.exe",
    ]
    return next((c for c in candidates if c and Path(c).exists()), None)


PDFTOTEXT = _find_pdftotext()


def _pdf_text(path: Path) -> str:
    if not PDFTOTEXT:
        raise RuntimeError("pdftotext not found (install poppler-utils).")
    out = subprocess.run([PDFTOTEXT, "-enc", "UTF-8", str(path), "-"], capture_output=True, timeout=120)
    return out.stdout.decode("utf-8", errors="replace")


def _docx_text(path: Path) -> str:
    # A .docx is a zip archive; the body is in word/document.xml.
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", errors="replace")
    xml = xml.replace("</w:p>", "\n").replace("<w:tab/>", " ").replace("<w:br/>", "\n")
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def extract_text(path: Path, ext: str) -> str:
    try:
        if ext == ".pdf":
            return _pdf_text(path)
        if ext == ".docx":
            return _docx_text(path)
        if ext in {".txt", ".md", ".url"}:
            return path.read_text(encoding="utf-8", errors="replace")
        if ext in {".html", ".htm"}:
            raw = path.read_text(encoding="utf-8", errors="replace")
            raw = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", raw, flags=re.IGNORECASE)
            return html.unescape(re.sub(r"<[^>]+>", " ", raw))
        return ""  # images: no OCR yet
    except Exception as e:  # noqa: BLE001 - one bad file must not stop the sync
        log.warning("cannot extract %s: %s", path.name, e)
        return ""


def clean_text(text: str) -> str:
    text = text.replace("\r", "").replace("\f", "\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
