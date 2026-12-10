# -*- coding: utf-8 -*-
"""Generate eval question candidates via LLM. Manual review is REQUIRED:
set verified=true only after checking the quote against the source segment."""

import argparse
import json
import random
import re
import sys
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SEGMENTS_DIR, EVAL_DIR

PROMPT = """Ты составляешь экзаменационные вопросы для проверки поисковой системы по клиническим рекомендациям.

Тебе дан фрагмент клинической рекомендации. Составь ОДИН вопрос на русском языке, который:
1. Может задать пациент или врач в справочном чате.
2. Ответ на который содержится ТОЛЬКО в этом фрагменте (конкретный факт: цифра, критерий, доза, показатель, условие).
3. Сформулирован естественно, БЕЗ слов "согласно фрагменту", "в данном разделе", без упоминания документа.
4. Не является вопросом "да/нет".

Верни СТРОГО JSON без пояснений:
{"question": "...", "answer": "краткий точный ответ из фрагмента", "answer_span": "дословная цитата из фрагмента (10-30 слов), подтверждающая ответ"}

Название рекомендации: {title}
Раздел: {section}

Фрагмент:
{text}"""


def load_segments():
    docs = {}
    for p in sorted(SEGMENTS_DIR.glob("kr*.jsonl")):
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if rows:
            docs[p.stem] = rows
    return docs


def pick_candidates(rows, per_doc, rng):
    good = []
    for r in rows:
        t = r["text"]
        sec = r["section"].lower()
        if r["n_chars"] < 300 or r["n_chars"] > 2400:
            continue
        if any(x in sec for x in ("литератур", "содержание", "сокращени", "приложение", "состав", "конфликт")):
            continue
        score = len(re.findall(r"\d", t)) + 3 * len(re.findall(r"(мг|мл|ммоль|мкмоль|г/л|мкг|МЕ|%)", t))
        score += 5 * len(re.findall(r"(рекоменду\w+|не рекоменд\w+|показан\w+|противопоказан\w+|критери\w+)", t, re.I))
        if score >= 8:
            good.append((score, r))
    good.sort(key=lambda x: -x[0])
    pool = [r for _, r in good[: max(per_doc * 4, 12)]]
    return rng.sample(pool, min(per_doc, len(pool)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-doc", type=int, default=3)
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="ollama")
    rng = random.Random(args.seed)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / "questions_draft.jsonl"

    docs = load_segments()
    n_ok, n_fail = 0, 0
    with out_path.open("w", encoding="utf-8") as f:
        for doc_id, rows in docs.items():
            cands = pick_candidates(rows, args.per_doc, rng)
            for seg in cands:
                prompt = PROMPT.replace("{title}", seg["title"]).replace("{section}", seg["section"]).replace("{text}", seg["text"][:3500])
                try:
                    resp = client.chat.completions.create(
                        model=args.model, temperature=0.3,
                        messages=[{"role": "user", "content": prompt}])
                    raw = resp.choices[0].message.content.strip()
                    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
                    q = json.loads(raw)
                    assert q.get("question") and q.get("answer")
                except Exception as e:
                    print(f"[FAIL] {seg['segment_id']}: {e}")
                    n_fail += 1
                    continue

                span = q.get("answer_span", "")
                span_ok = span[:40].lower() in seg["text"].lower() if span else False

                f.write(json.dumps({
                    "qid": f"{seg['segment_id']}_q",
                    "question": q["question"],
                    "ground_truth": q["answer"],
                    "answer_span": span,
                    "span_in_segment": span_ok,
                    "gold_segment_ids": [seg["segment_id"]],
                    "gold_doc": seg["doc_id"],
                    "doc_title": seg["title"],
                    "section": seg["section"],
                    "type": "fact",
                    "verified": False,
                }, ensure_ascii=False) + "\n")
                n_ok += 1
                print(f"[OK] {seg['segment_id']}: {q['question'][:80]}")

    print(f"\nDraft: {out_path}  (ok={n_ok}, fail={n_fail})")
    print("NEXT: manual review of every row -> verified=true -> merged via build_eval.py")
    print("Add manually: hard-term questions (drugs/abbreviations/age pairs) and out-of-corpus traps.")


if __name__ == "__main__":
    main()
