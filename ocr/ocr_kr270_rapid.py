# -*- coding: utf-8 -*-
"""OCR the scanned guideline via RapidOCR (PP-OCR models on ONNX, no paddle).
Alternative to ocr_kr270.py when PaddlePaddle fails on the platform.
Output goes directly to the segments directory (treated as clean corpus data)."""

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import KR270_PDF as PDF, SEGMENTS_DIR, LOG_DIR

KR_META = {
    "doc_id": "kr270", "kr_id": "270_2",
    "title": "Тиреотоксикоз с диффузным зобом (болезнь Грейвса), узловым/многоузловым зобом",
    "age_category": "взрослые", "placed": "2025-06-20", "source": "ocr",
}

RE_HEADING = re.compile(
    r"^\s*(?:(?:\d{1,2}\.){1,3}\d{0,2}\s+\S"
    r"|(?:ГЛАВА|Глава)\s+\d"
    r"|(?:ПРИЛОЖЕНИЕ|Приложение)\s+[А-ЯA-Zа-я\d]"
    r"|(?:ТЕРМИНЫ И ОПРЕДЕЛЕНИЯ|СПИСОК СОКРАЩЕНИЙ|ВВЕДЕНИЕ|ЗАКЛЮЧЕНИЕ|СПИСОК ЛИТЕРАТУРЫ))"
)
RE_PAGE_NUM = re.compile(r"^\s*\d{1,4}\s*$")


def make_ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def parse_pages(spec: str, total: int) -> list[int]:
    if not spec:
        return list(range(1, total + 1))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [p for p in out if 1 <= p <= total]


def ocr_pages(pages: list[int], dpi: int, tmp_dir: Path):
    ocr = make_ocr()
    print("RapidOCR (ONNX, no paddle)")
    doc = pymupdf.open(PDF)
    all_lines = []
    t0 = time.time()
    for n, pno in enumerate(pages, 1):
        page = doc[pno - 1]
        pix = page.get_pixmap(dpi=dpi)
        img_path = tmp_dir / f"_page_{pno:03d}.png"
        pix.save(str(img_path))

        result, _ = ocr(str(img_path))
        lines = []
        for item in result or []:
            bbox, text, conf = item
            text = str(text).strip()
            if not text or RE_PAGE_NUM.match(text):
                continue
            lines.append({"page": pno, "text": text, "conf": round(float(conf), 3),
                          "y": min(p[1] for p in bbox), "x": min(p[0] for p in bbox)})
        lines.sort(key=lambda l: (l["y"], l["x"]))
        all_lines.extend(lines)
        img_path.unlink()
        elapsed = time.time() - t0
        print(f"[{n}/{len(pages)}] page {pno}: {len(lines)} lines, "
              f"avg_conf={sum(l['conf'] for l in lines)/max(1,len(lines)):.2f}, "
              f"{elapsed:.0f}s elapsed")
    doc.close()
    return all_lines


def lines_to_segments(all_lines, max_chars=2500):
    segments = []
    buf, buf_pages, section = [], set(), "(document start)"

    def flush():
        nonlocal buf, buf_pages
        if not buf:
            return
        text = "\n".join(buf).strip()
        if len(text) >= 80:
            segments.append({"section": section, "pages": sorted(buf_pages), "text": text})
        buf, buf_pages = [], set()

    prev_y, prev_page = None, None
    for l in all_lines:
        if prev_page == l["page"] and prev_y is not None and l["y"] - prev_y > 40:
            buf.append("")
        prev_y, prev_page = l["y"], l["page"]

        if RE_HEADING.match(l["text"]) and len(l["text"]) < 160:
            flush()
            section = l["text"]
            buf, buf_pages = [l["text"]], {l["page"]}
            continue
        buf.append(l["text"])
        buf_pages.add(l["page"])
        if sum(len(x) + 1 for x in buf) > max_chars:
            flush()
    flush()
    return segments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF)
    total = doc.page_count
    doc.close()
    pages = parse_pages(args.pages, total)
    print(f"PDF: {total} pages, OCR target: {len(pages)} (dpi={args.dpi})")

    with tempfile.TemporaryDirectory() as tmp:
        all_lines = ocr_pages(pages, args.dpi, Path(tmp))

    (LOG_DIR / "kr270_ocr_raw.json").write_text(
        json.dumps(all_lines, ensure_ascii=False, indent=1), encoding="utf-8")

    segments = lines_to_segments(all_lines)
    rows = []
    for i, seg in enumerate(segments):
        rows.append({
            "segment_id": f"kr270_s{i:04d}",
            **KR_META,
            "section": seg["section"], "pages": seg["pages"],
            "n_chars": len(seg["text"]), "text": seg["text"],
        })

    if args.pages:
        out_path = LOG_DIR / "kr270_partial.jsonl"
        print("WARNING: partial run (--pages) - writing to logs/, not to the corpus")
    else:
        out_path = SEGMENTS_DIR / "kr270.jsonl"

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_chars = sum(r["n_chars"] for r in rows)
    avg_conf = sum(l["conf"] for l in all_lines) / max(1, len(all_lines))
    print(f"\nTotal: {len(all_lines)} lines, {len(rows)} segments, "
          f"{total_chars} chars, avg_conf={avg_conf:.3f}")
    print(f"Segments: {out_path}")
    if not args.pages:
        print("Next: python rag/build_index.py (full reindex)")


if __name__ == "__main__":
    main()
