import csv
import time
from pathlib import Path

from unstructured.partition.auto import partition

samples_dir = Path("samples")
files = sorted(
    p for p in samples_dir.iterdir()
    if p.is_file() and p.suffix.lower() in {".pdf", ".docx", ".txt", ".md"}
)

rows = []
for f in files:
    t0 = time.perf_counter()
    try:
        elements = partition(filename=str(f))
        text = "\n\n".join(
            getattr(el, "text", "").strip()
            for el in elements
            if getattr(el, "text", "").strip()
        )
        tables = sum(1 for el in elements if getattr(el, "category", "") == "Table")
        elapsed = round(time.perf_counter() - t0, 4)
        rows.append({
            "file": f.name,
            "u_sec": elapsed,
            "u_chars": len(text),
            "u_elements": len(elements),
            "u_tables": tables,
            "status": "ok",
        })
        print(f"{f.name:22} | {elapsed:7.4f}s | {len(text):7d} chars | tables={tables}")
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 4)
        rows.append({
            "file": f.name,
            "u_sec": elapsed,
            "u_chars": 0,
            "u_elements": 0,
            "u_tables": 0,
            "status": f"ERR: {type(exc).__name__}",
        })
        print(f"{f.name:22} | ERR: {exc}")

with Path("unstructured_benchmark.csv").open("w", newline="", encoding="utf-8") as fp:
    writer = csv.DictWriter(
        fp, fieldnames=["file", "u_sec", "u_chars", "u_elements", "u_tables", "status"]
    )
    writer.writeheader()
    writer.writerows(rows)