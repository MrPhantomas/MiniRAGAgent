# -*- coding: utf-8 -*-
"""Lab report photo -> OCR -> LLM post-correction -> pydantic JSON.
Deterministic domain validation: physiological ranges (order of magnitude),
unit normalization, reference consistency, flag vs value/reference.
Field-level accuracy (baseline regex vs LLM) on manual golden annotations.
Machine-readable results go to the eval directory, human-readable summary to logs/."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SOURCE_PHOTOS as PHOTOS, OCR_GOLDEN_DIR as GOLDEN, EVAL_DIR as OUT, LOG_DIR


class LabTest(BaseModel):
    name_raw: str
    name_normalized: str
    value: float
    unit: str
    reference_low: Optional[float] = None
    reference_high: Optional[float] = None
    flag: Optional[Literal["low", "high", "normal"]] = None
    confidence: Literal["high", "medium", "low"] = "high"
    correction_note: Optional[str] = None

class LabReport(BaseModel):
    tests: list[LabTest]


PHYS_RANGES = {
    "hemoglobin":  (20, 250, "г/л"),
    "ferritin":    (1, 5000, "нг/мл"),
    "tsh":         (0.01, 100, "мЕд/л"),
    "glucose":     (0.5, 50, "ммоль/л"),
    "hba1c":       (2, 20, "%"),
    "alt":         (1, 5000, "Ед/л"),
    "ast":         (1, 5000, "Ед/л"),
    "wbc":         (0.1, 200, "10^9/л"),
    "rbc":         (0.5, 10, "10^12/л"),
    "platelets":   (5, 2000, "10^9/л"),
    "creatinine":  (10, 2000, "мкмоль/л"),
}

UNIT_FIXES = {"g/l": "г/л", "g/L": "г/л", "г/l": "г/л", "ng/ml": "нг/мл",
              "me/l": "мЕд/л", "uiu/ml": "мЕд/л", "mmol/l": "ммоль/л",
              "u/l": "Ед/л", "iu/l": "Ед/л"}


def validate_report(report: LabReport) -> list[str]:
    problems = []
    for t in report.tests:
        rng = PHYS_RANGES.get(t.name_normalized)
        if rng:
            lo, hi, unit = rng
            if not (lo <= t.value <= hi):
                problems.append(f"{t.name_raw}: value={t.value} outside physiological range [{lo},{hi}] {unit} - suspected OCR magnitude error")
            if t.unit.lower().replace(" ", "") != unit.lower().replace(" ", ""):
                fixed = UNIT_FIXES.get(t.unit.lower(), None)
                if fixed:
                    problems.append(f"{t.name_raw}: unit '{t.unit}' -> normalize to '{fixed}'")
        if t.reference_low is not None and t.reference_high is not None:
            if t.reference_low >= t.reference_high:
                problems.append(f"{t.name_raw}: reference_low >= reference_high - reference parsing error")
            expected = "low" if t.value < t.reference_low else ("high" if t.value > t.reference_high else "normal")
            if t.flag and t.flag != expected:
                problems.append(f"{t.name_raw}: flag={t.flag}, expected {expected} from value/reference")
            if not t.flag:
                t.flag = expected
    return problems


_ocr = None

def run_ocr(photo_path: Path):
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR
        try:
            _ocr = PaddleOCR(lang="ru", use_textline_orientation=True,
                             use_doc_orientation_classify=False, use_doc_unwarping=False)
            api = "v3"
        except (ValueError, TypeError):
            _ocr = PaddleOCR(lang="ru", use_angle_cls=True)
            api = "v2"
        run_ocr.api = api
    lines = []
    if getattr(run_ocr, "api", "v2") == "v3":
        for res in _ocr.predict(str(photo_path)):
            texts = res.get("rec_texts", [])
            scores = res.get("rec_scores", [])
            polys = res.get("rec_polys", res.get("dt_polys", []))
            for i, text in enumerate(texts):
                conf = float(scores[i]) if i < len(scores) else 0.0
                bbox = [[int(x), int(y)] for x, y in polys[i]] if i < len(polys) else [[0, 0]]
                lines.append({"text": str(text), "conf": round(conf, 3), "bbox": bbox})
    else:
        result = _ocr.ocr(str(photo_path), cls=True)
        for block in result or []:
            for item in block or []:
                bbox, (text, conf) = item
                lines.append({"text": text, "conf": round(float(conf), 3),
                              "bbox": [[int(x), int(y)] for x, y in bbox]})
    lines.sort(key=lambda l: (min(p[1] for p in l["bbox"]) // 20, min(p[0] for p in l["bbox"])))
    return lines


PROMPT = """Ты исправляешь OCR-ошибки в лабораторных бланках и структурируешь результат.

Словарь показателей (канонические коды): hemoglobin (Гемоглобин, HGB), ferritin (Ферритин),
tsh (ТТГ), glucose (Глюкоза), hba1c (Гликированный гемоглобин), alt (АЛТ), ast (АСТ),
wbc (Лейкоциты, WBC), rbc (Эритроциты, RBC), platelets (Тромбоциты, PLT), creatinine (Креатинин).

Правила:
1. Исправляй очевидные OCR-ошибки в НАЗВАНИЯХ и символах: "1О5" -> 105 (кириллическая О в числе),
   "Гемоглобнн" -> "Гемоглобин", разрывы слов склеивай.
2. ЧИСЛА: меняй только если есть явная OCR-ошибка (буква в числе, потерянный порядок "109/л" -> "10^9/л").
   Аномальное, но правдоподобное значение (гемоглобин 65) НЕ исправляй — аномалия это сигнал, не ошибка.
3. Десятичный разделитель: запятая -> точка (5,4 -> 5.4).
4. Референс "120-150" -> reference_low=120, reference_high=150. "< 5.2" -> только reference_high.
5. Не добавляй показатели, которых нет в OCR-тексте. Не выдумывай референсы.
6. confidence: low если сомневаешься в исправлении; correction_note: что и почему исправил.

Верни СТРОГО JSON: {"tests": [{"name_raw","name_normalized","value","unit","reference_low","reference_high","flag","confidence","correction_note"}]}

OCR-текст (с confidence распознавания):
{ocr_text}"""


def llm_extract(ocr_lines, model, base_url):
    client = OpenAI(base_url=base_url, api_key="local")
    ocr_text = "\n".join(f"{l['text']}  (conf={l['conf']})" for l in ocr_lines)
    resp = client.chat.completions.create(
        model=model, temperature=0.0,
        messages=[{"role": "user", "content": PROMPT.replace("{ocr_text}", ocr_text)}])
    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    m = re.search(r"\{.*\}", raw, re.S)
    return LabReport.model_validate_json(m.group(0) if m else raw)


NAME_MAP = {"гемоглобин": "hemoglobin", "hgb": "hemoglobin", "ферритин": "ferritin",
            "ттг": "tsh", "глюкоза": "glucose", "алт": "alt", "аст": "ast",
            "лейкоцит": "wbc", "wbc": "wbc", "эритроцит": "rbc", "rbc": "rbc",
            "тромбоцит": "platelets", "plt": "platelets", "креатинин": "creatinine",
            "гликирован": "hba1c", "hba1c": "hba1c"}

def baseline_extract(ocr_lines) -> LabReport:
    tests = []
    for l in ocr_lines:
        text = l["text"]
        low = text.lower()
        code = next((v for k, v in NAME_MAP.items() if k in low), None)
        if not code:
            continue
        nums = re.findall(r"\d+[.,]?\d*", text.replace(" ", ""))
        if not nums:
            continue
        vals = [float(n.replace(",", ".")) for n in nums]
        t = LabTest(name_raw=text[:60], name_normalized=code, value=vals[0],
                    unit="?", confidence="low" if l["conf"] < 0.9 else "medium")
        if len(vals) >= 3:
            t.reference_low, t.reference_high = vals[-2], vals[-1]
        tests.append(t)
    return LabReport(tests=tests)


def field_accuracy(report: LabReport, golden: dict) -> dict:
    gold = {g["name_normalized"]: g for g in golden["tests"]}
    pred = {t.name_normalized: t for t in report.tests}
    stats = {"matched": 0, "missed": len(gold) - len(set(gold) & set(pred)),
             "extra": len(set(pred) - set(gold)),
             "fields_total": 0, "fields_correct": 0}
    for code, g in gold.items():
        p = pred.get(code)
        if not p:
            continue
        stats["matched"] += 1
        checks = [
            abs(p.value - g["value"]) < 1e-6,
            p.unit.replace(" ", "").lower() == g["unit"].replace(" ", "").lower(),
            (g.get("reference_low") is None or (p.reference_low is not None and abs(p.reference_low - g["reference_low"]) < 1e-6)),
            (g.get("reference_high") is None or (p.reference_high is not None and abs(p.reference_high - g["reference_high"]) < 1e-6)),
        ]
        stats["fields_total"] += len(checks)
        stats["fields_correct"] += sum(checks)
    stats["field_accuracy"] = round(stats["fields_correct"] / stats["fields_total"], 3) if stats["fields_total"] else None
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if args.eval:
        rows = []
        for gold_path in sorted(GOLDEN.glob("*.json")):
            if gold_path.name == "golden_template.json":
                continue
            photo = next((p for p in PHOTOS.iterdir() if p.stem == gold_path.stem), None)
            if not photo:
                print(f"[skip] no photo for {gold_path.name}")
                continue
            golden = json.loads(gold_path.read_text(encoding="utf-8"))
            lines = run_ocr(photo)
            base = baseline_extract(lines)
            base_acc = field_accuracy(base, golden)
            row = {"photo": photo.name, "baseline": base_acc}
            if not args.no_llm:
                try:
                    llm_rep = llm_extract(lines, args.model, args.base_url)
                    problems = validate_report(llm_rep)
                    llm_acc = field_accuracy(llm_rep, golden)
                    row["llm"] = llm_acc
                    row["validation_problems"] = problems
                except Exception as e:
                    row["llm_error"] = str(e)[:200]
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
        (OUT / "ocr_eval_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        def avg(key):
            vals = [r[key]["field_accuracy"] for r in rows if key in r and r[key]["field_accuracy"] is not None]
            return round(sum(vals) / len(vals), 3) if vals else None
        summary = f"FIELD-LEVEL ACCURACY: baseline={avg('baseline')}  llm={avg('llm')}"
        (LOG_DIR / "ocr_report.txt").write_text(summary + "\n", encoding="utf-8")
        print(f"\n{summary}")
        print(f"Saved: {OUT / 'ocr_eval_results.json'}\n       {LOG_DIR / 'ocr_report.txt'}")
        return

    if not args.photo:
        ap.error("--photo or --eval required")
    photo = Path(args.photo)
    lines = run_ocr(photo)
    print(f"OCR lines: {len(lines)}")
    for l in lines:
        print(f"  {l['conf']:.2f}  {l['text']}".encode("ascii", "replace").decode())

    report = baseline_extract(lines) if args.no_llm else llm_extract(lines, args.model, args.base_url)
    problems = validate_report(report)
    out = {"photo": photo.name, "report": report.model_dump(), "validation_problems": problems}
    out_path = OUT / f"ocr_{photo.stem}_result.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + json.dumps(out, ensure_ascii=False, indent=2).encode("ascii", "replace").decode())
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
