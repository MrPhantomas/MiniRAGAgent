# -*- coding: utf-8 -*-
"""Parse clinical guideline PDFs into structure-aware segments (jsonl)."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SOURCE_PDFS, SEGMENTS_DIR

KR_META = {
    "669":  {"title": "Железодефицитная анемия",                    "kr_id": "669_2", "age": "взрослые, дети", "placed": "2024-10-23"},
    "290":  {"title": "Сахарный диабет 2 типа у взрослых",          "kr_id": "290_2", "age": "взрослые",       "placed": "2022-07-12"},
    "531":  {"title": "Гипотиреоз",                                 "kr_id": "531_4", "age": "взрослые",       "placed": "2024-09-18"},
    "270":  {"title": "Тиреотоксикоз с диффузным зобом (болезнь Грейвса), узловым/многоузловым зобом",
             "kr_id": "270_2", "age": "взрослые", "placed": "2025-06-20"},
    "469":  {"title": "Хроническая болезнь почек (ХБП)",            "kr_id": "469_3", "age": "взрослые",       "placed": "2024-11-19"},
    "752":  {"title": "Нарушения липидного обмена",                 "kr_id": "752_1", "age": "взрослые",       "placed": "2023-02-14"},
    "936":  {"title": "Идиопатическая подагра",                     "kr_id": "936_1", "age": "взрослые",       "placed": "2025-08-19"},
    "62":   {"title": "Артериальная гипертензия у взрослых",        "kr_id": "62_3",  "age": "взрослые",       "placed": "2024-10-03"},
    "382":  {"title": "Фибрилляция и трепетание предсердий",        "kr_id": "382_2", "age": "взрослые",       "placed": "2025-09-26"},
    "295":  {"title": "Мигрень",                                    "kr_id": "295_4", "age": "взрослые",       "placed": "2024-10-25"},
    "359":  {"title": "Бронхиальная астма",                         "kr_id": "359_3", "age": "взрослые, дети", "placed": "2024-11-15"},
    "277":  {"title": "Язвенная болезнь",                           "kr_id": "277_2", "age": "взрослые",       "placed": "2025-01-13"},
    "1021": {"title": "Кариес зубов",                               "kr_id": "1021_1","age": "взрослые",       "placed": "2026-01-22"},
    "1034": {"title": "Травма зубов",                               "kr_id": "1034_1","age": "взрослые",       "placed": "2026-05-08"},
}

RE_HEADING = re.compile(
    r"^\s*(?:"
    r"(?:\d{1,2}\.){1,3}\d{0,2}\s+\S"
    r"|(?:ГЛАВА|Глава)\s+\d"
    r"|(?:ПРИЛОЖЕНИЕ|Приложение)\s+[А-ЯA-Zа-я\d]"
    r"|(?:ТЕРМИНЫ И ОПРЕДЕЛЕНИЯ|СОДЕРЖАНИЕ|СПИСОК СОКРАЩЕНИЙ|ВВЕДЕНИЕ|ЗАКЛЮЧЕНИЕ"
    r"|СПИСОК ЛИТЕРАТУРЫ|КРИТЕРИИ ОЦЕНКИ КАЧЕСТВА)"
    r")"
)
RE_PAGE_NUM = re.compile(r"^\s*\d{1,4}\s*$")
RE_BOILERPLATE = re.compile(
    r"(министерств\w* здравоохранения|одобрено|утверждено|научно-практическ\w* совет"
    r"|страница \d+|стр\. \d+ из \d+|©|все права защищены)",
    re.IGNORECASE,
)


def norm_line(s: str) -> str:
    s = s.replace("\u00ad", "")
    s = s.replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def is_noise(line: str, repeated: Counter, n_pages: int) -> bool:
    if not line:
        return True
    if RE_PAGE_NUM.match(line):
        return True
    if len(line) < 4:
        return True
    if RE_BOILERPLATE.search(line):
        return True
    if n_pages >= 5 and repeated[line] > max(3, n_pages * 0.4):
        return True
    return False


def extract_lines(doc):
    pages_lines = []
    repeated = Counter()
    for pno, page in enumerate(doc, start=1):
        text = page.get_text("text", sort=True)
        lines = [norm_line(x) for x in text.splitlines()]
        lines = [x for x in lines if x]
        pages_lines.append((pno, lines))
        repeated.update(set(lines))
    return pages_lines, repeated


def merge_hyphenation(lines):
    out = []
    for ln in lines:
        if out and out[-1].endswith("-") and ln[:1].islower():
            out[-1] = out[-1][:-1] + ln
        else:
            out.append(ln)
    return out


def split_segments(pages_lines, repeated, n_pages, max_chars):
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

    for pno, lines in pages_lines:
        lines = merge_hyphenation(lines)
        for ln in lines:
            if is_noise(ln, repeated, n_pages):
                continue
            if RE_HEADING.match(ln) and len(ln) < 160:
                flush()
                section = ln
                buf, buf_pages = [ln], {pno}
                continue
            buf.append(ln)
            buf_pages.add(pno)
            if sum(len(x) + 1 for x in buf) > max_chars:
                flush()
    flush()
    return segments


def parse_pdf(path: Path, max_chars: int):
    m = re.search(r"КР\s*(\d+)", path.stem)
    if not m:
        raise ValueError(f"No document ID in file name: {path.name}")
    doc_id = m.group(1)
    meta = KR_META.get(doc_id, {"title": path.stem, "kr_id": doc_id, "age": "unknown", "placed": None})

    doc = pymupdf.open(path)
    n_pages = doc.page_count
    pages_lines, repeated = extract_lines(doc)
    total_chars = sum(len(l) for _, ls in pages_lines for l in ls)
    segments = split_segments(pages_lines, repeated, n_pages, max_chars)
    doc.close()

    rows = []
    for i, seg in enumerate(segments):
        rows.append({
            "segment_id": f"kr{doc_id}_s{i:04d}",
            "doc_id": f"kr{doc_id}",
            "kr_id": meta["kr_id"],
            "title": meta["title"],
            "age_category": meta["age"],
            "placed": meta["placed"],
            "section": seg["section"],
            "pages": seg["pages"],
            "n_chars": len(seg["text"]),
            "text": seg["text"],
        })

    stats = {
        "file": path.name,
        "doc_id": f"kr{doc_id}",
        "title": meta["title"],
        "pages": n_pages,
        "raw_chars": total_chars,
        "segments": len(rows),
        "segment_chars_avg": round(sum(r["n_chars"] for r in rows) / max(1, len(rows))),
        "chars_per_page": round(total_chars / max(1, n_pages)),
        "suspected_scan": total_chars / max(1, n_pages) < 100,
    }
    return rows, stats


def main():
    ap = argparse.ArgumentParser(description="Parse guideline PDFs into segments (jsonl)")
    ap.add_argument("--raw", default=None, help="override source PDF directory")
    ap.add_argument("--out", default=None, help="override output directory")
    ap.add_argument("--max-chars", type=int, default=2500)
    args = ap.parse_args()

    raw_dir = Path(args.raw).resolve() if args.raw else SOURCE_PDFS
    out_dir = Path(args.out).resolve() if args.out else SEGMENTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDF files found in {raw_dir}", file=sys.stderr)
        sys.exit(1)

    manifest = []
    for path in pdfs:
        try:
            rows, stats = parse_pdf(path, args.max_chars)
        except Exception as e:
            print(f"[FAIL] {path.name}: {e}", file=sys.stderr)
            manifest.append({"file": path.name, "error": str(e)})
            continue

        out_path = out_dir / f"{stats['doc_id']}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        flag = "  <-- SUSPECTED SCAN, OCR required" if stats["suspected_scan"] else ""
        print(f"[OK] {path.name:16s} pages={stats['pages']:4d} "
              f"segments={stats['segments']:4d} avg_chars={stats['segment_chars_avg']:5d}{flag}")
        manifest.append(stats)

    (out_dir / "_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone. Segments: {out_dir}\nManifest: {out_dir / '_manifest.json'}")


if __name__ == "__main__":
    main()
