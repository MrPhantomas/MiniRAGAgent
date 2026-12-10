# -*- coding: utf-8 -*-
"""Medical assistant tools: lab results (mock), KB search (RAG), two-phase booking.
Key properties enforced in code, not by prompt:
- relevance gate on search_kb (low-score context is never fed to the LLM);
- two-phase booking: confirmed=true is ignored unless the pending phase passed;
- idempotent booking writes (key = patient|specialty|date).
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import BOOKINGS_PATH, REPO_ROOT

MOCK_PATIENT = {
    "patient_id": "p001",
    "sex": "female",
    "age": 34,
    "labs": [
        {"date": "2026-06-10", "test": "hemoglobin", "name_ru": "Гемоглобин", "value": 128, "unit": "г/л"},
        {"date": "2026-12-01", "test": "hemoglobin", "name_ru": "Гемоглобин", "value": 105, "unit": "г/л"},
        {"date": "2026-12-01", "test": "ferritin",   "name_ru": "Ферритин",   "value": 14,  "unit": "нг/мл"},
        {"date": "2026-12-01", "test": "tsh",        "name_ru": "ТТГ",        "value": 2.1, "unit": "мЕд/л"},
        {"date": "2026-11-15", "test": "glucose",    "name_ru": "Глюкоза",    "value": 5.2, "unit": "ммоль/л"},
        {"date": "2026-11-15", "test": "hba1c",      "name_ru": "HbA1c",      "value": 5.4, "unit": "%"},
    ],
}


class GetLabsArgs(BaseModel):
    test: Optional[str] = Field(None)
    months: int = Field(12, ge=1, le=60)

class SearchKbArgs(BaseModel):
    query: str = Field(..., min_length=3, max_length=300)
    top_k: int = Field(3, ge=3, le=5)

class BookArgs(BaseModel):
    specialty: Literal["терапевт", "гематолог", "эндокринолог", "кардиолог"]
    date: str
    confirmed: bool = Field(False)

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "get_lab_results",
            "description": "Получить результаты анализов крови текущего пользователя из его медкарты. Используй, когда вопрос касается личных показателей пользователя ('мой гемоглобин', 'мои анализы').",
            "parameters": {
                "type": "object",
                "properties": {
                    "test": {"type": "string", "enum": ["hemoglobin", "ferritin", "tsh", "glucose", "hba1c"],
                             "description": "код анализа; не передавай, если нужны все"},
                    "months": {"type": "integer", "minimum": 1, "maximum": 60, "default": 12},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_kb",
            "description": "Поиск по базе клинических рекомендаций Минздрава: референсы, диагностические критерии, целевые уровни, препараты. Формулируй запрос с названием заболевания и показателя, например 'железодефицитная анемия степени тяжести гемоглобин'. Если получено НЕ НАЙДЕНО — переформулируй запрос (другие слова, название болезни), не повторяй тот же.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "поисковый запрос: заболевание + показатель, например 'железодефицитная анемия гемоглобин'"},
                    "top_k": {"type": "integer", "minimum": 3, "maximum": 5, "default": 3},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": "Записать пользователя к врачу. ДВУХФАЗНО: первый вызов без confirmed вернёт запрос подтверждения — передай его пользователю. Второй вызов с confirmed=true допустим ТОЛЬКО после явного согласия пользователя в диалоге и только для той же специальности и даты.",
            "parameters": {
                "type": "object",
                "properties": {
                    "specialty": {"type": "string", "enum": ["терапевт", "гематолог", "эндокринолог", "кардиолог"]},
                    "date": {"type": "string", "description": "дата приёма YYYY-MM-DD"},
                    "confirmed": {"type": "boolean", "default": False},
                },
                "required": ["specialty", "date"],
            },
        },
    },
]

_rag = None
RELEVANCE_THRESHOLD = 0.35


def _get_rag():
    global _rag
    if _rag is None:
        sys.path.insert(0, str(REPO_ROOT / "rag"))
        from evaluate_retrieval import Retriever
        _rag = Retriever(use_rerank=True)
    return _rag


def _search_kb(query: str, top_k: int) -> str:
    import numpy as np
    r = _get_rag()
    fused = r.rrf(r.dense(query, 30), r.bm25_search(query, 30), 30)
    pairs = [[query, r.chunks[i]["text"]] for i in fused]
    scores = r.reranker.compute_score(pairs, normalize=True)
    if isinstance(scores, float):
        scores = [scores]
    order = np.argsort(scores)[::-1][:top_k]
    best = float(scores[order[0]]) if len(order) else 0.0

    if best < RELEVANCE_THRESHOLD:
        return (f"НЕ НАЙДЕНО релевантных фрагментов по запросу '{query}' "
                f"(лучшая оценка релевантности {best:.2f} < {RELEVANCE_THRESHOLD}). "
                f"Переформулируй запрос: используй название заболевания и медицинский термин "
                f"(например 'железодефицитная анемия степени тяжести' вместо 'норма гемоглобина'). "
                f"НЕ используй числа из своей памяти.")

    parts = []
    for n, k in enumerate(order, 1):
        i = fused[k]
        c = r.chunks[i]
        parts.append(f"[{n}] (релевантность {float(scores[k]):.2f}) {c['title']} "
                     f"({c.get('kr_id')}, раздел: {str(c.get('section'))[:60]}, стр. {c.get('pages')})\n"
                     f"{c['text'][:900]}")
    return "\n\n".join(parts)


_pending_bookings = set()


def execute_tool(name: str, arguments: dict) -> str:
    try:
        if name == "get_lab_results":
            args = GetLabsArgs(**arguments)
            cutoff = (date.today() - timedelta(days=30 * args.months)).isoformat()
            labs = [l for l in MOCK_PATIENT["labs"]
                    if l["date"] >= cutoff and (args.test is None or l["test"] == args.test)]
            if not labs:
                return f"Анализов '{args.test}' за {args.months} мес. в медкарте нет."
            profile = f"Пациент: {MOCK_PATIENT['sex']}, {MOCK_PATIENT['age']} лет.\n"
            return profile + "\n".join(
                f"{l['date']}: {l['name_ru']} = {l['value']} {l['unit']}" for l in labs)

        if name == "search_kb":
            args = SearchKbArgs(**arguments)
            return _search_kb(args.query, args.top_k)

        if name == "book_appointment":
            args = BookArgs(**arguments)
            try:
                d = date.fromisoformat(args.date)
            except ValueError:
                return "ОШИБКА: дата должна быть в формате YYYY-MM-DD. Исправь аргумент."
            if d < date.today():
                return "ОШИБКА: дата в прошлом. Предложи пользователю другую дату."

            key = f"{MOCK_PATIENT['patient_id']}|{args.specialty}|{args.date}"

            if args.confirmed and key not in _pending_bookings:
                _pending_bookings.add(key)
                return (f"ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ: confirmed=true проигнорирован — фаза подтверждения "
                        f"не пройдена. Запись к врачу '{args.specialty}' на {args.date}. "
                        f"Спроси пользователя, согласен ли он. После явного согласия вызови повторно "
                        f"с confirmed=true.")
            if not args.confirmed:
                _pending_bookings.add(key)
                return (f"ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ: запись к врачу '{args.specialty}' на {args.date}. "
                        f"Спроси пользователя, согласен ли он. Если да — вызови инструмент повторно "
                        f"с confirmed=true. Если нет — не записывай.")

            _pending_bookings.discard(key)
            bookings = json.loads(BOOKINGS_PATH.read_text(encoding="utf-8")) if BOOKINGS_PATH.exists() else []
            if any(b["key"] == key for b in bookings):
                return f"Запись уже существует: {args.specialty}, {args.date}. Дубль не создан."
            bookings.append({"key": key, "specialty": args.specialty, "date": args.date})
            BOOKINGS_PATH.write_text(json.dumps(bookings, ensure_ascii=False, indent=2), encoding="utf-8")
            return f"ГОТОВО: пользователь записан к врачу '{args.specialty}' на {args.date}."

        return f"ОШИБКА: неизвестный инструмент '{name}'. Доступные: get_lab_results, search_kb, book_appointment."

    except ValidationError as e:
        return f"ОШИБКА ВАЛИДАЦИИ аргументов: {e.errors()}. Исправь аргументы и вызови снова."
    except Exception as e:
        return f"ОШИБКА исполнения: {type(e).__name__}: {e}"


if __name__ == "__main__":
    print(execute_tool("get_lab_results", {"test": "hemoglobin"}))
    print()
    print(execute_tool("book_appointment", {"specialty": "гематолог", "date": "2026-12-20", "confirmed": True}))
    print()
    print(execute_tool("book_appointment", {"specialty": "гематолог", "date": "2026-12-20", "confirmed": True}))
    print()
    print(execute_tool("book_appointment", {"specialty": "хирург", "date": "2026-12-20"}))
    print()
    print(_search_kb("гемоглобин норма женщины 34 года", 3))
    print()
    print(_search_kb("железодефицитная анемия степени тяжести гемоглобин", 3)[:600])
