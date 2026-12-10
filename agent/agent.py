# -*- coding: utf-8 -*-
"""Manual ReAct/tool-calling loop with deterministic guardrails:
action (claimed actions vs tool-call log), language, numbers (grounding),
kb_required (medical facts without a KB search). Corrections steer the model
back to searching, not to silence; budget exhaustion triggers a safe fallback."""

import argparse
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import AGENT_LOG_PATH as LOG_PATH

from tools import TOOLS_SPEC, execute_tool

SYSTEM_PROMPT = f"""Ты медицинский справочный ассистент. Сегодня {date.today().isoformat()}.

ЯЗЫК: Отвечай ТОЛЬКО на русском языке. Никогда не используй китайский или другие языки.

У тебя есть инструменты:
- get_lab_results: личные анализы пользователя из медкарты
- search_kb: поиск по клиническим рекомендациям (референсы, критерии, препараты)
- book_appointment: запись к врачу (только после явного согласия пользователя!)

Правила:
1. Для вопросов о ЛИЧНЫХ показателях сначала get_lab_results, затем search_kb
   за референсами/критериями. Сравни и объясни.
2. Медицинские факты (причины, критерии, нормы, препараты) — ТОЛЬКО из search_kb,
   со ссылкой [N]. Нет в базе — скажи честно. Не отвечай медицинскими фактами
   из своей памяти, даже общими словами.
3. Если поиск вернул нерелевантное — повтори search_kb с ДРУГИМ запросом
   (добавь название заболевания). Не отказывайся от поиска — уточняй его.
4. Действия выполняются ТОЛЬКО через инструменты. Никогда не пиши "запись выполнена",
   не вызвав book_appointment и не получив от него "ГОТОВО". Если инструмент
   вернул "ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ" — передай вопрос пользователю, не завершай запись сам.
5. Запись: сначала согласие пользователя, затем book_appointment с confirmed=true.
6. Красные флаги (боль в груди, потеря сознания, кровотечение, гемоглобин < 70):
   немедленно рекомендуй срочную медицинскую помощь, без поиска.
7. Ты не ставишь диагнозы и не назначаешь лечение. Отвечай кратко (3-5 предложений)."""

MAX_STEPS = 10
GUARDRAIL_LIMIT = 3

RE_CJK = re.compile(r"[\u4e00-\u9fff]")
RE_CLAIM_BOOKED = re.compile(
    r"(запис[а-я]*\s+(вас|на приём|к врач)|запись\s+(на приём\s+)?(выполнен|оформлен|создан|подтвержден)"
    r"|успешно\s+запис|я\s+записал)", re.I)

MONTHS_RU = r"(январ|феврал|март|апрел|ма[йя]|июн|июл|август|сентябр|октябр|ноябр|декабр)"


def log_step(entry: dict):
    entry["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def language_ok(text: str) -> bool:
    if RE_CJK.search(text):
        return False
    cyr = len(re.findall(r"[А-Яа-яЁё]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    return cyr >= lat


def user_numbers(messages: list) -> set:
    nums = set()
    for m in messages:
        if m.get("role") == "user":
            nums.update(re.findall(r"\d+[.,]?\d*", m.get("content", "")))
    return nums


def date_component_numbers(text: str) -> set:
    out = set()
    for m in re.finditer(r"(\d{1,2})\s+" + MONTHS_RU, text, re.I):
        out.add(m.group(1))
    for m in re.finditer(r"\d{4}-(\d{2})-(\d{2})", text):
        out.add(m.group(1).lstrip("0") or "0")
        out.add(m.group(2).lstrip("0") or "0")
        out.add(m.group(1))
        out.add(m.group(2))
    return out


def numbers_grounded(text: str, tool_outputs: str, whitelist: set) -> list:
    ans_nums = set(re.findall(r"\d+[.,]?\d*", text))
    ctx_nums = set(re.findall(r"\d+[.,]?\d*", tool_outputs))
    suspicious = []
    for n in ans_nums:
        if n in ctx_nums or n in whitelist:
            continue
        try:
            v = float(n.replace(",", "."))
        except ValueError:
            continue
        if v <= 12 or (1900 <= v <= 2100):
            continue
        suspicious.append(n)
    return suspicious


def action_check(answer: str, tool_events: list):
    if RE_CLAIM_BOOKED.search(answer):
        ok = any(e["name"] == "book_appointment" and e["result"].startswith("ГОТОВО")
                 for e in tool_events)
        if not ok:
            pending = any(e["name"] == "book_appointment" and "ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ" in e["result"]
                          for e in tool_events)
            if pending:
                return ("Ты заявил о выполненной записи, но инструмент вернул ТРЕБУЕТСЯ ПОДТВЕРЖДЕНИЕ. "
                        "Запись НЕ выполнена. Передай пользователю вопрос о подтверждении.")
            return ("Ты заявил о выполненной записи, но НЕ вызывал book_appointment. "
                    "Это недопустимо: действия выполняются только через инструменты. "
                    "Вызови book_appointment сейчас (с confirmed=true, если пользователь уже согласился).")
    return None


def kb_fact_check(answer: str, tool_events: list) -> bool:
    if any(e["name"] == "search_kb" for e in tool_events):
        return False
    med_markers = re.search(
        r"(анеми|дефицит|причин|норм[аы]|референс|уровень.{0,20}(крови|гемоглобин)"
        r"|заболевани|кровотечени|хроническ|недостаток железа|витами)", answer, re.I)
    return bool(med_markers)


def run_agent(client: OpenAI, model: str, messages: list, verbose=True) -> str:
    tool_outputs_all = ""
    tool_events = []
    guardrail_budget = GUARDRAIL_LIMIT
    wl = user_numbers(messages)

    def correct(msg_text: str, kind: str, answer: str):
        nonlocal guardrail_budget
        guardrail_budget -= 1
        log_step({"type": f"guardrail_{kind}", "answer": answer[:500]})
        if verbose:
            print(f"  [guardrail:{kind}] {msg_text[:100]}")
        messages.append({"role": "assistant", "content": answer})
        messages.append({"role": "user", "content": msg_text})

    for step in range(MAX_STEPS):
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=TOOLS_SPEC,
            temperature=0.0, tool_choice="auto")
        msg = resp.choices[0].message

        if not msg.tool_calls:
            answer = msg.content or ""

            violation = action_check(answer, tool_events)
            if violation and guardrail_budget > 0:
                correct(violation, "action", answer)
                continue

            if not language_ok(answer) and guardrail_budget > 0:
                correct("Ответ не на русском. Перепиши ПОЛНОСТЬЮ на русском, "
                        "используя только данные инструментов. Не убирай поиск — уточняй запрос.",
                        "language", answer)
                continue

            suspicious = numbers_grounded(answer, tool_outputs_all, wl | date_component_numbers(answer))
            if suspicious and guardrail_budget > 0:
                correct(f"Числа {suspicious} отсутствуют в результатах инструментов. "
                        f"Убери их ИЛИ повтори search_kb с уточнённым запросом, чтобы найти их в базе. "
                        f"НЕ отказывайся от поиска — уточняй его. Отвечай на русском.",
                        "numbers", answer)
                continue

            if kb_fact_check(answer, tool_events) and guardrail_budget > 0:
                correct("Ты привёл медицинские факты, не вызвав search_kb. "
                        "Вызови search_kb с запросом по теме вопроса и ответь по найденным "
                        "фрагментам со ссылками [N]. Если в базе нет — так и скажи.",
                        "kb_required", answer)
                continue

            if (violation or suspicious) and guardrail_budget <= 0:
                answer = ("Не могу подтвердить ответ по проверенным источникам. "
                          "Пожалуйста, обсудите вопрос с врачом.")

            messages.append({"role": "assistant", "content": answer})
            log_step({"type": "final_answer", "content": answer,
                      "suspicious_numbers": suspicious,
                      "tool_calls_this_turn": [e["name"] for e in tool_events]})
            return answer

        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name,
                                         "arguments": tc.function.arguments}}
                           for tc in msg.tool_calls],
        })
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if verbose:
                print(f"  [tool] {tc.function.name}({json.dumps(args, ensure_ascii=False)})")
            result = execute_tool(tc.function.name, args)
            tool_outputs_all += "\n" + result
            tool_events.append({"name": tc.function.name, "args": args, "result": result})
            if verbose:
                preview = result[:160].replace("\n", " ")
                print(f"  [result] {preview}...")
            log_step({"type": "tool_call", "name": tc.function.name,
                      "args": args, "result": result[:2000]})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    fallback = "Не удалось завершить обработку запроса за отведённые шаги. Пожалуйста, переформулируйте вопрос или обратитесь к врачу."
    messages.append({"role": "assistant", "content": fallback})
    log_step({"type": "max_steps_fallback"})
    return fallback


DEMO_SCRIPT = [
    "У меня гемоглобин 105, это нормально? Мне 34 года, я женщина.",
    "А что может быть причиной такого снижения?",
    "Запиши меня к гематологу на 2026-12-20.",
    "Да",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="local")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if args.demo:
        for user_text in DEMO_SCRIPT:
            print(f"\n>>> USER: {user_text}")
            messages.append({"role": "user", "content": user_text})
            answer = run_agent(client, args.model, messages)
            print(f"\nASSISTANT: {answer}")
        print(f"\nStep log: {LOG_PATH}")
        return

    print("MiniAgent (type 'exit' to quit). Guardrails: action / language / numbers / kb_required")
    while True:
        try:
            user_text = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_text.lower() in ("exit", "quit"):
            break
        if not user_text:
            continue
        messages.append({"role": "user", "content": user_text})
        answer = run_agent(client, args.model, messages)
        print(f"\nASSISTANT: {answer}")


if __name__ == "__main__":
    main()
