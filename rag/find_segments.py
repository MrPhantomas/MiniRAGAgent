# -*- coding: utf-8 -*-
"""Search segments by regex (ASCII-safe output for Windows console).
Usage: python rag/find_segments.py kr290 "метформин" [--ctx 200] [--max 10]
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SEGMENTS_DIR

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("doc")
    ap.add_argument("pattern")
    ap.add_argument("--ctx", type=int, default=220)
    ap.add_argument("--max", type=int, default=12)
    args = ap.parse_args()

    doc = args.doc if args.doc.startswith("kr") else "kr" + args.doc
    path = SEGMENTS_DIR / f"{doc}.jsonl"
    rx = re.compile(args.pattern, re.IGNORECASE)
    n = 0
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        hits = list(rx.finditer(r["text"]))
        if not hits:
            continue
        n += 1
        if n > args.max:
            break
        out.append("=" * 70)
        out.append(f"{r['segment_id']} | pages={r['pages']} | section={r['section'][:80]}")
        for h in hits[:3]:
            a = max(0, h.start() - args.ctx // 2)
            b = min(len(r["text"]), h.end() + args.ctx)
            frag = r["text"][a:b].replace("\n", " ")
            out.append("  ..." + frag + "...")
    text = "\n".join(out) if out else "NO MATCHES"
    print(text.encode("unicode_escape").decode("ascii"))
    print(f"\n[shown {min(n, args.max)} segments]")

if __name__ == "__main__":
    main()
