import csv
import time
from pathlib import Path

from doc_parser import load_document

samples_dir = Path("samples")
files = sorted(
    p for p in samples_dir.iterdir()
    if p.is_file() and p.suffix.lower() in {".pdf", ".docx", ".txt", ".md"}
)

rows = []
for f in files:
    t0 = time.perf_counter()
    doc, chunks = load_document(f, clean=True, chunk_size=800, overlap=150)
    elapsed = round(time.perf_counter() - t0, 4)

    row = {
        "file": f.name,
        "type": doc.doc_type,
        "sec": elapsed,
        "chars": len(doc.text),
        "chunks": len(chunks or []),
        "tables": doc.tables_extracted,
    }
    rows.append(row)
    preview = doc.text[:140].replace("\n", " ")
    print(f"{f.name:22} | {elapsed:6.4f}s | {len(doc.text):7d} chars | chunks={len(chunks or []):3d} | tables={doc.tables_extracted}")
    print(f"  preview: {preview!r}")

with Path("parser_benchmark.csv").open("w", newline="", encoding="utf-8") as fp:
    writer = csv.DictWriter(fp, fieldnames=["file", "type", "sec", "chars", "chunks", "tables"])
    writer.writeheader()
    writer.writerows(rows)