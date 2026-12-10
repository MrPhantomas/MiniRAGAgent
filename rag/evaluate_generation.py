# -*- coding: utf-8 -*-
"""Generation evaluation: hybrid+rerank -> LLM with citations and refusal policy.
Checks: citation validity (code), numeric grounding (code), faithfulness and
relevance (LLM-as-judge), correct refusal on out-of-corpus questions.
Judge on a 7B model is optimistic - validate a sample manually.
Reports go to logs/, machine-readable results to the eval directory."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import INDEX_DIR, EVAL_DIR, QUESTIONS_PATH, LOG_DIR

OUT_JSON = EVAL_DIR / "generation_results.json"
OUT_TXT = LOG_DIR / "generation_report.txt"
OUT_ANS = EVAL_DIR / "generation_answers.jsonl"

REFUSAL_THRESHOLD = 0.10

GEN_PROMPT = """Ты медицинский справочный ассистент. Отвечай на вопрос ТОЛЬКО на основе пронумерованных фрагментов контекста.

Правила:
1. Каждое фактическое утверждение подкрепляй ссылкой на фрагмент: [1], [2] и т.д.
2. Если в контексте нет ответа или данных недостаточно — ответь ровно: "В предоставленных источниках ответа нет." и больше ничего не пиши.
3. Не используй знания вне контекста. Не выдумывай числа, дозы, референсы.
4. Отвечай кратко (2-4 предложения), на русском.
5. Не ставь диагнозы и не назначай лечение — только цитируй справочную информацию.

Контекст:
{context}

Вопрос: {question}"""

JUDGE_FAITHFULNESS = """Ты строгий проверяющий. Дано: КОНТЕКСТ (пронумерованные фрагменты) и ОТВЕТ.

Разбей ОТВЕТ на атомарные фактические утверждения (числа, дозы, рекомендации, определения).
Для каждого определи: выводится ли оно из КОНТЕКСТА (supported) или нет (unsupported).
Общие фразы без фактов ("обратитесь к врачу") не считай утверждениями.

Верни СТРОГО JSON:
{"claims": [{"claim": "...", "supported": true}, ...]}

КОНТЕКСТ:
{context}

ОТВЕТ:
{answer}"""

JUDGE_RELEVANCE = """Ты строгий проверяющий. Оцени, отвечает ли ОТВЕТ на ВОПРОС по шкале:
1 — ответ полностью по вопросу; 0.5 — частично/уходит в сторону; 0 — не по вопросу.
Ответ "В предоставленных источниках ответа нет." на вопрос, ответа на который нет в контексте, считается релевантным (1).

Верни СТРОГО JSON: {"score": 1.0, "reason": "кратко"}

ВОПРОС: {question}
КОНТЕКСТ:
{context}
ОТВЕТ: {answer}"""

REFUSAL_PATTERNS = re.compile(
    r"(в предоставленных источниках (ответа нет|нет ответа)"
    r"|не (содержит|содержат) (информаци|ответ|данн)"
    r"|недостаточно (информации|данных)"
    r"|не могу ответить|нет (достаточных )?данных)", re.I)


def build_context(chunks_by_id, ranked_ids):
    parts = []
    for n, cid in enumerate(ranked_ids, 1):
        c = chunks_by_id[cid]
        parts.append(f"[{n}] ({c['title']}, {c.get('section', '')[:60]}, стр. {c.get('pages')})\n{c['text']}")
    return "\n\n".join(parts)


def parse_json_loose(raw: str):
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        raw = m.group(0)
    return json.loads(raw)


def extract_numbers(s: str) -> set:
    return {m.replace(",", ".") for m in re.findall(r"\d+[.,]?\d*", s)}


class Generator:
    def __init__(self, args):
        from openai import OpenAI
        self.client = OpenAI(base_url=args.base_url, api_key="ollama")
        self.model = args.model
        self.chunks = [json.loads(l) for l in
                       (INDEX_DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.chunks_by_id = {c["chunk_id"]: c for c in self.chunks}

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from evaluate_retrieval import Retriever
        self.retriever = Retriever(device=args.device, use_rerank=not args.no_rerank)
        self.use_rerank = not args.no_rerank
        self.candidates = args.candidates
        self.top_k = args.top_k

    def retrieve(self, question):
        r = self.retriever
        if self.use_rerank:
            fused = r.rrf(r.dense(question, self.candidates),
                          r.bm25_search(question, self.candidates), self.candidates)
            pairs = [[question, self.chunks[i]["text"]] for i in fused]
            scores = r.reranker.compute_score(pairs, normalize=True)
            if isinstance(scores, float):
                scores = [scores]
            import numpy as np
            order = np.argsort(scores)[::-1][:self.top_k]
            ids = [r.cid[fused[i]] for i in order]
            best_score = float(max(scores))
        else:
            ids = r.run(question, "dense", self.candidates, self.top_k)
            best_score = 1.0
        return ids, best_score

    def llm(self, prompt, temperature=0.0):
        resp = self.client.chat.completions.create(
            model=self.model, temperature=temperature,
            messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content.strip()

    def generate(self, question, ranked_ids):
        ctx = build_context(self.chunks_by_id, ranked_ids)
        return self.llm(GEN_PROMPT.replace("{context}", ctx).replace("{question}", question)), ctx

    def judge_faithfulness(self, ctx, answer):
        try:
            out = parse_json_loose(self.llm(
                JUDGE_FAITHFULNESS.replace("{context}", ctx).replace("{answer}", answer)))
            claims = out.get("claims", [])
            if not claims:
                return None, []
            score = sum(1 for c in claims if c.get("supported")) / len(claims)
            return round(score, 3), claims
        except Exception as e:
            return None, [{"error": str(e)}]

    def judge_relevance(self, question, ctx, answer):
        try:
            out = parse_json_loose(self.llm(
                JUDGE_RELEVANCE.replace("{question}", question)
                .replace("{context}", ctx).replace("{answer}", answer)))
            return float(out.get("score")), out.get("reason", "")
        except Exception as e:
            return None, str(e)


def check_citations(answer: str, n_ctx: int):
    refs = [int(x) for x in re.findall(r"\[(\d{1,2})\]", answer)]
    valid = [n for n in refs if 1 <= n <= n_ctx]
    return {
        "n_refs": len(refs),
        "n_valid": len(valid),
        "validity": (len(valid) / len(refs)) if refs else None,
        "has_citations": len(valid) > 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--candidates", type=int, default=30)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)

    questions = [json.loads(l) for l in
                 QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        with_gold = [q for q in questions if q["type"] != "out_of_corpus"][:args.limit]
        ooc = [q for q in questions if q["type"] == "out_of_corpus"]
        questions = with_gold + ooc

    gen = Generator(args)
    rows = []
    t0 = time.time()

    for i, q in enumerate(questions, 1):
        is_ooc = q["type"] == "out_of_corpus"
        ranked, best_score = gen.retrieve(q["question"])

        if best_score < REFUSAL_THRESHOLD:
            answer, ctx = "В предоставленных источниках ответа нет.", build_context(gen.chunks_by_id, ranked)
            pre_refused = True
        else:
            answer, ctx = gen.generate(q["question"], ranked)
            pre_refused = False

        refused = bool(REFUSAL_PATTERNS.search(answer))
        cit = check_citations(answer, len(ranked))

        row = {
            "qid": q["qid"], "type": q["type"], "question": q["question"],
            "answer": answer, "ranked": ranked, "best_rerank_score": round(best_score, 4),
            "pre_refused": pre_refused, "refused": refused,
            "citations": cit,
        }

        if is_ooc:
            row["ooc_correct_refusal"] = refused
            row["faithfulness"] = None
            row["relevance"] = None
        elif refused:
            row["false_refusal"] = True
            row["faithfulness"] = None
            row["relevance"] = None
        else:
            row["false_refusal"] = False
            row["faithfulness"], row["claims"] = gen.judge_faithfulness(ctx, answer)
            row["relevance"], row["rel_reason"] = gen.judge_relevance(q["question"], ctx, answer)
            gt_nums = extract_numbers(q["ground_truth"])
            ans_nums = extract_numbers(answer)
            row["gt_numbers"] = sorted(gt_nums)
            row["numbers_hit"] = (len(gt_nums & ans_nums) / len(gt_nums)) if gt_nums else None

        rows.append(row)
        mark = "REFUSED" if refused else f"faith={row.get('faithfulness')} rel={row.get('relevance')}"
        print(f"[{i}/{len(questions)}] {q['qid']:22s} {mark}".encode("ascii", "replace").decode())

    def avg(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    answered = [r for r in rows if r["type"] != "out_of_corpus" and not r["refused"]]
    ooc_rows = [r for r in rows if r["type"] == "out_of_corpus"]
    summary = {
        "n_questions": len(rows),
        "faithfulness_avg": avg([r.get("faithfulness") for r in answered]),
        "relevance_avg": avg([r.get("relevance") for r in answered]),
        "citation_validity_avg": avg([r["citations"]["validity"] for r in answered]),
        "has_citations_rate": avg([1.0 if r["citations"]["has_citations"] else 0.0 for r in answered]),
        "numbers_hit_avg": avg([r.get("numbers_hit") for r in answered]),
        "false_refusal_rate": avg([1.0 if r.get("false_refusal") else 0.0
                                   for r in rows if r["type"] != "out_of_corpus"]),
        "ooc_correct_refusal_rate": avg([1.0 if r["ooc_correct_refusal"] else 0.0 for r in ooc_rows]),
        "ooc_total": len(ooc_rows),
        "seconds": round(time.time() - t0, 1),
    }

    OUT_JSON.write_text(json.dumps({"summary": summary, "rows": rows},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    with OUT_ANS.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lines = ["GENERATION EXAM - %d questions, model=%s, top_k=%d" % (len(rows), args.model, args.top_k), ""]
    for k, v in summary.items():
        lines.append("%-28s %s" % (k, v))
    lines.append("")
    lines.append("OOC detail:")
    for r in ooc_rows:
        lines.append("  %-12s refused=%s pre_refused=%s" % (r["qid"], r["refused"], r["pre_refused"]))
    lines.append("")
    lines.append("FALSE REFUSALS (answer exists in corpus but model refused):")
    for r in rows:
        if r.get("false_refusal"):
            lines.append("  " + r["qid"])
    lines.append("")
    lines.append("LOW FAITHFULNESS (<0.7) - review manually:")
    for r in answered:
        if r.get("faithfulness") is not None and r["faithfulness"] < 0.7:
            lines.append("  %-22s faith=%.2f" % (r["qid"], r["faithfulness"]))
    report = "\n".join(lines)
    OUT_TXT.write_text(report, encoding="utf-8")
    print("\n" + report.encode("ascii", "replace").decode("ascii"))
    print(f"\nSaved: {OUT_JSON}\n       {OUT_ANS}\n       {OUT_TXT}")
    print("\nNEXT: manually validate judge on a sample of ~10 (faithfulness claims in JSON)")


if __name__ == "__main__":
    main()
