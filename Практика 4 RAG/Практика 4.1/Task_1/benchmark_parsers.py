from __future__ import annotations

import csv
import time
from pathlib import Path

from doc_parser import load_document


def parse_with_unstructured(path: Path) -> str:
    # Оставляем только для офлайн-сравнения со старой версией пайплайна
    from unstructured.partition.auto import partition

    elements = partition(filename=str(path))
    return "\n\n".join(getattr(el, "text", "") for el in elements if getattr(el, "text", ""))


def run_benchmark(files: list[Path], out_csv: Path = Path("parser_benchmark.csv")) -> list[dict]:
    rows: list[dict] = []

    for f in files:
        # Собственный парсер
        t0 = time.perf_counter()
        doc, chunks = load_document(f, clean=True, chunk_size=800, overlap=150)
        custom_time = time.perf_counter() - t0

        row = {
            "file": f.name,
            "type": f.suffix.lower(),
            "custom_sec": round(custom_time, 4),
            "custom_chars": len(doc.text),
            "custom_chunks": len(chunks or []),
            "custom_tables": doc.tables_extracted,
            "unstructured_sec": "",
            "unstructured_chars": "",
            "char_diff_pct": "",
        }

        try:
            t1 = time.perf_counter()
            u_text = parse_with_unstructured(f)
            u_time = time.perf_counter() - t1
            row["unstructured_sec"] = round(u_time, 4)
            row["unstructured_chars"] = len(u_text)
            if len(u_text) > 0:
                row["char_diff_pct"] = round((len(doc.text) - len(u_text)) / len(u_text) * 100, 1)
        except Exception as exc:
            row["unstructured_sec"] = f"ERR: {type(exc).__name__}"

        rows.append(row)

    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows


if __name__ == "__main__":
    test_files = [
        Path("samples/pdf_text.pdf"),
        Path("samples/pdf_tables.pdf"),
        Path("samples/pdf_scan.pdf"),
        Path("samples/doc_1.docx"),
        Path("samples/doc_2.docx"),
        Path("samples/notes.txt"),
    ]
    existing = [p for p in test_files if p.exists()]
    results = run_benchmark(existing)
    for r in results:
        print(r)