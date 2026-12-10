# -*- coding: utf-8 -*-
"""Chunking + bge-m3 embeddings + FAISS + BM25 tokens + gold mapping."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SEGMENTS_DIR, INDEX_DIR, QUESTIONS_PATH

EXCLUDE_DOCS = set()

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

RE_TOC_LINE = re.compile(r"\.{5,}\s*\d+\s*$")
RE_BIB_ENTRY = re.compile(r"^\s*\d{1,3}\.\s+[A-ZА-Я][a-zа-я]+\s+[A-ZА-Я]")
RE_DOI_PMID = re.compile(r"(doi:\s*10\.|PMID:|https?://)", re.I)
RE_JOURNAL_CITE = re.compile(r"\b(19|20)\d{2}\s*;\s*\d+\s*\(\d+\)\s*:\s*[a-zA-Z]?\d+")
RE_BIB_JOURNAL_RU = re.compile(
    r"^\s*\d{1,3}\.\s+(Российский|Российская|Рациональная|Клиническая|Международный|"
    r"Национальное|Вестник|Журнал|Архив|Терапевтический)", re.I)
RE_LATIN_HEAVY = re.compile(r"[A-Za-z]")

GOLD_SEGMENT_IDS = set()


def is_junk_segment(seg: dict) -> bool:
    if seg["segment_id"] in GOLD_SEGMENT_IDS:
        return False
    text, section = seg["text"], seg.get("section", "")
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return True
    toc = sum(1 for l in lines if RE_TOC_LINE.search(l))
    if toc >= max(2, len(lines) * 0.4):
        return True
    sec_low = section.lower()
    if any(x in sec_low for x in ("список литературы", "состав рабочей группы",
                                  "конфликт интересов", "оглавление")):
        return True
    if RE_JOURNAL_CITE.search(section) or RE_BIB_JOURNAL_RU.match(section):
        return True
    bib = sum(1 for l in lines if RE_BIB_ENTRY.match(l))
    bib_ru = sum(1 for l in lines if RE_BIB_JOURNAL_RU.match(l))
    doi = len(RE_DOI_PMID.findall(text))
    journal = len(RE_JOURNAL_CITE.findall(text))
    if journal >= 2 or (journal >= 1 and (doi >= 1 or bib + bib_ru >= 1)):
        return True
    if bib + bib_ru >= 2 or (bib >= 1 and doi >= 1):
        return True
    latin = len(RE_LATIN_HEAVY.findall(text))
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", text))
    if latin > cyrillic * 2 and latin > 100:
        return True
    if seg.get("n_chars", len(text)) < 120:
        return True
    return False


SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " "]


def split_recursive(text: str, size: int) -> list[str]:
    if len(text) <= size:
        return [text]
    for sep in SEPARATORS:
        parts = text.split(sep)
        if len(parts) > 1:
            out, buf = [], ""
            for p in parts:
                cand = (buf + sep + p) if buf else p
                if len(cand) <= size:
                    buf = cand
                else:
                    if buf:
                        out.append(buf)
                    if len(p) > size:
                        out.extend(split_recursive(p, size))
                        buf = ""
                    else:
                        buf = p
            if buf:
                out.append(buf)
            return out
    return [text[i:i + size] for i in range(0, len(text), size)]


def add_overlap(pieces: list[str], overlap: int) -> list[str]:
    out = []
    for i, p in enumerate(pieces):
        if i > 0 and overlap > 0:
            tail = pieces[i - 1][-overlap:]
            sp = tail.find(" ")
            if sp != -1:
                tail = tail[sp + 1:]
            p = tail + " " + p
        out.append(p)
    return out


def chunk_segment(seg: dict) -> list[dict]:
    pieces = split_recursive(seg["text"], CHUNK_SIZE)
    pieces = add_overlap(pieces, CHUNK_OVERLAP)
    chunks = []
    for i, piece in enumerate(pieces):
        chunks.append({
            "chunk_id": f"{seg['segment_id']}_c{i:02d}",
            "segment_id": seg["segment_id"],
            "doc_id": seg["doc_id"],
            "kr_id": seg.get("kr_id"),
            "title": seg.get("title"),
            "age_category": seg.get("age_category"),
            "placed": seg.get("placed"),
            "section": seg.get("section"),
            "pages": seg.get("pages"),
            "n_chars": len(piece),
            "text": piece,
        })
    return chunks


def tokenize(s: str) -> list[str]:
    return re.findall(r"[а-яёa-z0-9][а-яёa-z0-9\.\-/]*", s.lower())


def main():
    global GOLD_SEGMENT_IDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-embeddings", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    if QUESTIONS_PATH.exists():
        for l in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                GOLD_SEGMENT_IDS.update(json.loads(l).get("gold_segment_ids", []))
        print(f"Protected gold segments: {len(GOLD_SEGMENT_IDS)}")

    chunks, n_seg, n_junk = [], 0, 0
    for path in sorted(SEGMENTS_DIR.glob("kr*.jsonl")):
        if path.stem in EXCLUDE_DOCS:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            seg = json.loads(line)
            n_seg += 1
            if is_junk_segment(seg):
                n_junk += 1
                continue
            chunks.extend(chunk_segment(seg))

    print(f"Segments: {n_seg}, junk filtered: {n_junk}, chunks: {len(chunks)}")
    lens = [c["n_chars"] for c in chunks]
    print(f"Chunk length: avg={sum(lens)//len(lens)}, min={min(lens)}, max={max(lens)}")

    with (INDEX_DIR / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    emb_path = INDEX_DIR / "embeddings.npy"
    if args.reuse_embeddings and emb_path.exists():
        emb = np.load(emb_path)
        assert emb.shape[0] == len(chunks), "Chunks changed - recompute embeddings (drop --reuse-embeddings)"
        print(f"Embeddings loaded from disk: {emb.shape}")
    else:
        from sentence_transformers import SentenceTransformer
        device = args.device or ("cuda" if _cuda_available() else "cpu")
        print(f"Loading {args.model} on {device}...")
        model = SentenceTransformer(args.model, device=device)
        t0 = time.time()
        emb = model.encode(
            [c["text"] for c in chunks],
            normalize_embeddings=True,
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype("float32")
        print(f"Embeddings: {emb.shape}, {time.time()-t0:.0f}s")
        np.save(emb_path, emb)

    import faiss
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    print(f"FAISS IndexFlatIP: {index.ntotal} vectors, dim={emb.shape[1]}")

    (INDEX_DIR / "bm25_tokens.json").write_text(
        json.dumps([tokenize(c["text"]) for c in chunks], ensure_ascii=False),
        encoding="utf-8")
    print("BM25 tokens saved")

    meta = {
        "model": args.model,
        "dim": int(emb.shape[1]),
        "n_chunks": len(chunks),
        "chunk_size_chars": CHUNK_SIZE,
        "chunk_overlap_chars": CHUNK_OVERLAP,
        "excluded_docs": sorted(EXCLUDE_DOCS),
        "junk_segments_filtered": n_junk,
        "index_type": "IndexFlatIP",
        "filter_version": "v2_journal_cite",
    }
    (INDEX_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                         encoding="utf-8")

    if QUESTIONS_PATH.exists():
        seg2chunks = {}
        for c in chunks:
            seg2chunks.setdefault(c["segment_id"], []).append(c["chunk_id"])
        rows = [json.loads(l) for l in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        n_mapped, n_lost = 0, []
        for r in rows:
            gold_chunks = []
            for sid in r.get("gold_segment_ids", []):
                cids = seg2chunks.get(sid)
                if cids:
                    gold_chunks.extend(cids)
                elif r["type"] != "out_of_corpus":
                    n_lost.append((r["qid"], sid))
            r["gold_chunk_ids"] = gold_chunks
            if gold_chunks or r["type"] == "out_of_corpus":
                n_mapped += 1
        with QUESTIONS_PATH.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nEval: {n_mapped}/{len(rows)} questions mapped to gold_chunk_ids")
        if n_lost:
            print("WARNING: gold segments missing from index:")
            for qid, sid in n_lost:
                print(f"  {qid}: {sid}")
    else:
        print("\nquestions.jsonl not found - run build_eval.py first")

    print(f"\nDone. Index: {INDEX_DIR}")


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    main()
