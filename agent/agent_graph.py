# -*- coding: utf-8 -*-
"""LangGraph port of the medical agent.

Graph: START -> llm_call -> (tool_calls?) -> tool_node -> llm_call -> ...
                         -> (final) -> guardrails -> END | correction -> llm_call
HITL: book_appointment pauses via interrupt() with a typed response_schema;
state persists in SqliteSaver, so approval survives a process restart.
The node restarts from the beginning on resume: validation before interrupt
is idempotent, the booking side effect happens strictly after it.
"""

import argparse
import json
import operator
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Optional

from typing_extensions import TypedDict
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    AnyMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage,
)
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import AGENT_STATE_DB as DB_PATH, BOOKINGS_PATH

from tools import TOOLS_SPEC, execute_tool, MOCK_PATIENT

SYSTEM_PROMPT = f"""Ты медицинский справочный ассистент. Сегодня {date.today().isoformat()}.
ЯЗЫК: только русский.
Инструменты: get_lab_results (личные анализы), search_kb (клинрекомендации),
book_appointment (запись к врачу; система сама запросит подтверждение у пользователя).
Правила: личные показатели -> get_lab_results, затем search_kb за критериями.
Факты и числа — только из инструментов, со ссылкой [N]. Нет в базе — скажи честно.
НЕ НАЙДЕНО — переформулируй запрос (название болезни + термин), не повторяй тот же.
Не ставь диагнозы, не назначай лечение. Красные флаги — срочная помощь без поиска.
Никогда не пиши "запись выполнена" без результата ГОТОВО от book_appointment."""

MAX_LLM_CALLS = 10
GUARDRAIL_BUDGET = 3

RE_CJK = re.compile(r"[\u4e00-\u9fff]")
RE_CLAIM_BOOKED = re.compile(
    r"(запис[а-я]*\s+(вас|на приём|к врач)|запись\s+(на приём\s+)?(выполнен|оформлен|создан|подтвержден)"
    r"|успешно\s+запис|я\s+записал)", re.I)


class Decision(BaseModel):
    approved: bool
    note: Optional[str] = None


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int
    guardrail_budget: int
    tool_events: list
    tool_outputs: str
    user_numbers: set


def make_model(base_url: str, model_name: str):
    model = ChatOpenAI(base_url=base_url, api_key="local",
                       model=model_name, temperature=0.0)
    lc_tools = [{"type": "function", "function": t["function"]} for t in TOOLS_SPEC]
    return model.bind_tools(lc_tools)


def make_llm_node(model):
    def llm_call(state: AgentState):
        msgs = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        resp = model.invoke(msgs)
        return {"messages": [resp], "llm_calls": state.get("llm_calls", 0) + 1}
    return llm_call


def book_with_interrupt(args: dict) -> str:
    specialty = args.get("specialty", "")
    d = args.get("date", "")
    try:
        dd = date.fromisoformat(d)
    except ValueError:
        return "ОШИБКА: дата должна быть YYYY-MM-DD."
    if dd < date.today():
        return "ОШИБКА: дата в прошлом. Предложи другую дату."
    if specialty not in ("терапевт", "гематолог", "эндокринолог", "кардиолог"):
        return ("ОШИБКА ВАЛИДАЦИИ: specialty должна быть одной из: "
                "терапевт, гематолог, эндокринолог, кардиолог.")

    decision = interrupt(
        {"action": "book_appointment", "specialty": specialty, "date": d,
         "question": f"Записать к врачу '{specialty}' на {d}?"},
        response_schema=Decision,
    )

    if not decision.approved:
        return "Пользователь ОТКЛОНИЛ запись. Не записывай."

    key = f"{MOCK_PATIENT['patient_id']}|{specialty}|{d}"
    bookings = json.loads(BOOKINGS_PATH.read_text(encoding="utf-8")) if BOOKINGS_PATH.exists() else []
    if any(b["key"] == key for b in bookings):
        return f"Запись уже существует: {specialty}, {d}. Дубль не создан."
    bookings.append({"key": key, "specialty": specialty, "date": d})
    BOOKINGS_PATH.write_text(json.dumps(bookings, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"ГОТОВО: пользователь записан к врачу '{specialty}' на {d}."


def tool_node(state: AgentState):
    last = state["messages"][-1]
    out, events = [], list(state.get("tool_events", []))
    agg = state.get("tool_outputs", "")
    for tc in last.tool_calls:
        print(f"  [tool] {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})")
        if tc["name"] == "book_appointment":
            result = book_with_interrupt(tc["args"])
        else:
            result = execute_tool(tc["name"], tc["args"])
        print(f"  [result] {result[:140]}...".replace("\n", " "))
        events.append({"name": tc["name"], "args": tc["args"], "result": result})
        agg += "\n" + result
        out.append(ToolMessage(content=result, tool_call_id=tc["id"]))
    return {"messages": out, "tool_events": events, "tool_outputs": agg}


def guardrails_node(state: AgentState):
    answer = state["messages"][-1].content or ""
    events = state.get("tool_events", [])
    budget = state.get("guardrail_budget", GUARDRAIL_BUDGET)
    violation = None

    if RE_CLAIM_BOOKED.search(answer):
        ok = any(e["name"] == "book_appointment" and e["result"].startswith("ГОТОВО")
                 for e in events)
        if not ok:
            violation = ("Ты заявил о записи, но book_appointment не вернул ГОТОВО. "
                         "Вызови инструмент или честно скажи, что запись не выполнена.")
    elif RE_CJK.search(answer):
        violation = "Ответ не на русском. Перепиши полностью на русском по данным инструментов."
    else:
        wl = set(state.get("user_numbers", set()))
        ctx = set(re.findall(r"\d+[.,]?\d*", state.get("tool_outputs", "")))
        for n in set(re.findall(r"\d+[.,]?\d*", answer)):
            if n in ctx or n in wl:
                continue
            try:
                v = float(n.replace(",", "."))
            except ValueError:
                continue
            if v <= 31 or 1900 <= v <= 2100:
                continue
            violation = (f"Число {n} отсутствует в результатах инструментов. Убери его или "
                         f"уточни search_kb. Не отказывайся от поиска — уточняй запрос.")
            break

    if violation and budget > 0:
        print(f"  [guardrail] {violation[:90]}")
        return {"messages": [HumanMessage(content=violation)],
                "guardrail_budget": budget - 1}
    if violation:
        return {"messages": [AIMessage(content="Не могу подтвердить ответ по проверенным источникам. "
                                               "Пожалуйста, обсудите вопрос с врачом.")]}
    return {}


def route_after_llm(state: AgentState) -> Literal["tool_node", "guardrails", "fallback"]:
    if state.get("llm_calls", 0) >= MAX_LLM_CALLS:
        return "fallback"
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tool_node"
    return "guardrails"


def route_after_guardrails(state: AgentState) -> Literal["llm_call", END]:
    if isinstance(state["messages"][-1], HumanMessage):
        return "llm_call"
    return END


def fallback_node(state: AgentState):
    return {"messages": [AIMessage(content="Не удалось завершить обработку. "
                                           "Переформулируйте вопрос или обратитесь к врачу.")]}


def build_graph(base_url: str, model_name: str):
    model = make_model(base_url, model_name)
    b = StateGraph(AgentState)
    b.add_node("llm_call", make_llm_node(model))
    b.add_node("tool_node", tool_node)
    b.add_node("guardrails", guardrails_node)
    b.add_node("fallback", fallback_node)
    b.add_edge(START, "llm_call")
    b.add_conditional_edges("llm_call", route_after_llm,
                            ["tool_node", "guardrails", "fallback"])
    b.add_edge("tool_node", "llm_call")
    b.add_conditional_edges("guardrails", route_after_guardrails, ["llm_call", END])
    b.add_edge("fallback", END)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    return b.compile(checkpointer=SqliteSaver(conn))


CONFIG = {"configurable": {"thread_id": "session_1"}}


def turn(graph, text):
    nums = set(re.findall(r"\d+[.,]?\d*", text))
    prev = graph.get_state(CONFIG).values or {}
    init = {
        "messages": [HumanMessage(content=text)],
        "llm_calls": 0,
        "guardrail_budget": GUARDRAIL_BUDGET,
        "tool_events": [],
        "tool_outputs": "",
        "user_numbers": (prev.get("user_numbers", set()) | nums),
    }
    return run_until_done(graph, init)


def run_until_done(graph, payload):
    while True:
        result = graph.invoke(payload, CONFIG)
        pending = result.get("__interrupt__") if isinstance(result, dict) else None
        if not pending:
            return result["messages"][-1].content
        intr = pending[0]
        print(f"\n[HITL] {json.dumps(intr.value, ensure_ascii=False)}")
        answer = input("[HITL] Approve? (yes/no): ").strip().lower()
        approved = answer in ("yes", "y", "да", "д")
        payload = Command(resume={"approved": approved})


def show_state(graph):
    snap = graph.get_state(CONFIG)
    print("next:", snap.next)
    for t in snap.tasks:
        for i in t.interrupts:
            print("PENDING INTERRUPT:", json.dumps(i.value, ensure_ascii=False))
    if not snap.tasks or not any(t.interrupts for t in snap.tasks):
        print("no pending interrupts")


DEMO = [
    "У меня гемоглобин 105, это нормально? Мне 34 года, я женщина.",
    "А что может быть причиной такого снижения?",
    "Запиши меня к гематологу на 2026-12-20.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--resume", choices=["yes", "no"])
    ap.add_argument("--state", action="store_true")
    args = ap.parse_args()

    graph = build_graph(args.base_url, args.model)

    if args.state:
        show_state(graph)
        return

    if args.resume:
        print(run_until_done(graph, Command(resume={"approved": args.resume == "yes"})))
        return

    if args.demo:
        for text in DEMO:
            print(f"\n>>> USER: {text}")
            print(f"\nASSISTANT: {turn(graph, text)}")
        print(f"\nState: {DB_PATH} (approval survives restart; use --state / --resume yes)")
        return

    print("MiniAgent on LangGraph (type 'exit' to quit). HITL via interrupt + SqliteSaver")
    while True:
        try:
            text = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("exit", "quit"):
            break
        if text:
            print(f"\nASSISTANT: {turn(graph, text)}")


if __name__ == "__main__":
    main()
