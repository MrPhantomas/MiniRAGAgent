# -*- coding: utf-8 -*-
"""Merge validated eval question files into a single questions.jsonl."""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EVAL_DIR, QUESTIONS_PATH

SOURCES = [
    "questions_reviewed.jsonl",
    "questions_additional.jsonl",
    "questions_manual_resolved.jsonl",
    "questions_hard005_resolved.jsonl",
    "questions_final_checks.jsonl",
    "questions_kr62_verified.jsonl",
]

REQUIRED = ["qid", "question", "ground_truth", "gold_segment_ids", "type"]


def main():
    merged = {}
    stats = Counter()
    problems = []

    for name in SOURCES:
        path = EVAL_DIR / name
        if not path.exists():
            print(f"[skip] {name} - file not found")
            continue
        for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"{name}:{ln} - invalid JSON: {e}")
                continue
            stats["total"] += 1
            if not row.get("verified"):
                stats["skipped_unverified"] += 1
                continue
            missing = [k for k in REQUIRED if k not in row]
            if missing:
                problems.append(f"{name}:{ln} {row.get('qid')} - missing fields {missing}")
                continue
            if row["type"] == "out_of_corpus":
                if row["gold_segment_ids"]:
                    problems.append(f"{row['qid']}: out_of_corpus with non-empty gold - review")
            else:
                if not row["gold_segment_ids"]:
                    problems.append(f"{row['qid']}: non-ooc without gold_segment_ids - skipped")
                    stats["skipped_no_gold"] += 1
                    continue
            qid = row["qid"]
            if qid in merged:
                stats["overwritten"] += 1
            row["_source"] = name
            merged[qid] = row

    out_rows = []
    for qid, row in sorted(merged.items()):
        out_rows.append({
            "qid": qid,
            "question": row["question"],
            "ground_truth": row["ground_truth"],
            "answer_span": row.get("answer_span", ""),
            "gold_segment_ids": row["gold_segment_ids"],
            "gold_chunk_ids": [],
            "gold_doc": row.get("gold_doc"),
            "type": row["type"],
            "section": row.get("section", ""),
        })

    with QUESTIONS_PATH.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_type = Counter(r["type"] for r in out_rows)
    by_doc = Counter(r["gold_doc"] for r in out_rows if r["gold_doc"])
    print(f"\nTOTAL: {len(out_rows)} questions -> {QUESTIONS_PATH}")
    print("By type:", dict(by_type))
    print("By document:", dict(by_doc))
    print(f"Merge stats: {dict(stats)}")
    if problems:
        print("\nPROBLEMS (review manually):")
        for p in problems:
            print("  -", p)
    else:
        print("No problems.")


if __name__ == "__main__":
    main()
