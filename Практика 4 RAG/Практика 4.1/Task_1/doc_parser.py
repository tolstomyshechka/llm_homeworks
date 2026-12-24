from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from docx import Document
from pypdf import PdfReader

DocType = Literal["pdf", "docx", "txt"]


@dataclass
class LoadedDocument:
    path: str
    doc_type: DocType
    text: str
    pages_or_sections: int
    tables_extracted: int = 0


def _load_pdf(path: Path) -> tuple[str, int, int]:
    reader = PdfReader(str(path))
    pages_text: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        pages_text.append(f"\n\n[PAGE {idx}]\n{raw}")
    return "\n".join(pages_text), len(reader.pages), 0


def _load_docx(path: Path) -> tuple[str, int, int]:
    doc = Document(str(path))
    parts: list[str] = []

    for p in doc.paragraphs:
        text = p.text.strip()
        if text:
            parts.append(text)

    tables_count = 0
    for t_idx, table in enumerate(doc.tables, start=1):
        tables_count += 1
        rows_repr: list[str] = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            rows_repr.append(" | ".join(cells))
        if rows_repr:
            parts.append(f"\n[TABLE {t_idx}]\n" + "\n".join(rows_repr))

    sections = max(1, len(doc.sections))
    return "\n\n".join(parts), sections, tables_count


def _load_txt(path: Path) -> tuple[str, int, int]:
    for encoding in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
        try:
            content = path.read_text(encoding=encoding)
            return content, 1, 0
        except UnicodeDecodeError:
            continue
    content = path.read_text(encoding="utf-8", errors="replace")
    return content, 1, 0


def clean_text(text: str) -> str:
    if not text:
        return ""

    # 1. Unicode-нормализация и удаление zero-width / управляющих символов (кроме \n и \t)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "").replace("\ufffd", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)

    # 2. Нормализация переносов строк
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 3. Склейка разрывов слов по переносу строки (работает для латиницы и кириллицы)
    text = re.sub(r"([A-Za-zА-Яа-яЁё]{2,})-\s*\n\s*([A-Za-zА-Яа-яЁё]{2,})", r"\1\2", text)

    # 4. Схлопывание одиночных переносов внутри абзацев, сохранение абзацных разрывов
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # 5. Удаление лишних пробелов и табуляций
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)

    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    if not text:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start += step

    return chunks


def load_document(
    path: str | Path,
    *,
    clean: bool = True,
    chunk_size: int | None = None,
    overlap: int = 150,
) -> tuple[LoadedDocument, list[str] | None]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    ext = p.suffix.lower()
    if ext == ".pdf":
        raw_text, sections, tables = _load_pdf(p)
        doc_type: DocType = "pdf"
    elif ext == ".docx":
        raw_text, sections, tables = _load_docx(p)
        doc_type = "docx"
    elif ext in {".txt", ".md", ".log"}:
        raw_text, sections, tables = _load_txt(p)
        doc_type = "txt"
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    final_text = clean_text(raw_text) if clean else raw_text
    doc = LoadedDocument(
        path=str(p),
        doc_type=doc_type,
        text=final_text,
        pages_or_sections=sections,
        tables_extracted=tables,
    )

    chunks = chunk_text(final_text, chunk_size=chunk_size, overlap=overlap) if chunk_size else None
    return doc, chunks