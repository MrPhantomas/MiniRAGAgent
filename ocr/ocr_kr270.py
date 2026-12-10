# -*- coding: utf-8 -*-
"""OCR a scanned guideline PDF (no text layer) into RAG-compatible segments.
Output goes directly to the segments directory (treated as clean corpus data).
Works around PaddlePaddle 3.x Windows bug (PIR + oneDNN) via env flags set
before importing paddle; falls back to the 2.x API when needed.
Alternative engine without paddle: ocr_kr270_rapid.py (ONNX)."""

import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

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
    from paddleocr import PaddleOCR
    try:
        return PaddleOCR(lang="ru", use_textline_orientation=True,
                         use_doc_orientation_classify=False,
                         use_doc_unwarping=False,
                         enable_mkldnn=False), "v3"
    except (ValueError, TypeError):
        try:
            return PaddleOCR(lang="ru", use_textline_orientation=True,
                             use_doc_orientation_classify=False,
                             use_doc_unwarping=False), "v3"
        except (ValueError, TypeError):
            return PaddleOCR(lang="ru", use_angle_cls=True), "v2"


def ocr_image(ocr, api_ver: str, img_path: Path):
    lines = []
    if api_ver == "v3":
        results = ocr.predict(str(img_path))
        for res in results:
            texts = res.get("rec_texts", [])
            scores = res.get("rec_scores", [])
            polys = res.get("rec_polys", res.get("dt_polys", []))
            for i, text in enumerate(texts):
                conf = float(scores[i]) if i < len(scores) else 0.0
                y = x = 0.0
                if i < len(polys):
                    poly = polys[i]
                    try:
                        y = float(min(p[1] for p in poly))
                        x = float(min(p[0] for p in poly))
                    except (TypeError, IndexError):
                        pass
                lines.append({"text": str(text), "conf": conf, "y": y, "x": x})
    else:
        result = ocr.ocr(str(img_path), cls=True)
        for block in result or []:
            for item in block or []:
                bbox, (text, conf) = item
                lines.append({"text": str(text), "conf": float(conf),
                              "y": min(p[1] for p in bbox), "x": min(p[0] for p in bbox)})
    return lines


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
    ocr, api_ver = make_ocr()
    print(f"PaddleOCR API: {api_ver}")
    doc = pymupdf.open(PDF)
    all_lines = []
    t0 = time.time()
    for n, pno in enumerate(pages, 1):
        page = doc[pno - 1]
        pix = page.get_pixmap(dpi=dpi)
        img_path = tmp_dir / f"_page_{pno:03d}.png"
        pix.save(str(img_path))
        raw = ocr_image(ocr, api_ver, img_path)
        lines = []
        for l in raw:
            text = l["text"].strip()
            if not text or RE_PAGE_NUM.match(text):
                continue
            lines.append({"page": pno, "text": text, "conf": round(l["conf"], 3),
                          "y": l["y"], "x": l["x"]})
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
    print(f"Raw lines: {LOG_DIR / 'kr270_ocr_raw.json'}")
    if not args.pages:
        print("Next: python rag/build_index.py (full reindex)")


if __name__ == "__main__":
    main()
