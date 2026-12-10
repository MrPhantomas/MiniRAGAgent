# MiniRAGAgent — Medical RAG + Tool-Calling Agent + OCR pipeline

End-to-end pet project: a medical assistant over Russian clinical guidelines (Ministry of Health),
built as three connected subprojects sharing one `data/` directory and a central `config.py`.

```
MiniRAGAgent/
├── config.py   central path configuration (all scripts import paths from here)
├── rag/        retrieval-augmented generation: parsing, indexing, evaluation
├── agent/      tool-calling medical agent (manual ReAct loop + LangGraph version)
├── ocr/        scanned PDF -> corpus segments; lab photo -> validated JSON
├── data/       shared corpus, eval sets, index (numbered by pipeline stage)
├── logs/       human-readable reports and runtime logs
└── requirements.txt
```

## What it demonstrates

- **RAG**: structure-aware parsing -> recursive chunking with overlap -> bge-m3 embeddings ->
  FAISS + BM25 -> RRF hybrid -> cross-encoder reranking -> generation with citations and refusal fallback.
- **Evaluation**: 63-question golden set (fact / hard-term / age-context / out-of-corpus),
  retrieval metrics (recall@k, MRR, nDCG) across 4 configurations, generation metrics
  (faithfulness, citation validity, numeric grounding, correct-refusal rate).
- **Agent**: OpenAI-style function calling on self-hosted Qwen (Ollama/vLLM), pydantic argument
  validation with recovery loop, human-in-the-loop two-phase booking, deterministic guardrails
  (action / language / numbers / kb-required) derived from observed failure modes.
- **LangGraph**: state graph with reducers, conditional edges, guardrail node,
  `interrupt()` + typed `response_schema` + SqliteSaver — approval survives process restart.
- **OCR**: scanned guideline (no text layer) recovered via OCR into the same segment format
  and returned to the RAG corpus.

## Measured results

Retrieval (57 questions with gold chunks):

| Config | recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|
| dense | 0.549 | 0.707 | 0.579 |
| dense + rerank | **0.634** | **0.892** | 0.681 |
| BM25 | 0.483 | 0.670 | 0.519 |
| hybrid + rerank | 0.631 | 0.893 | **0.688** |

Hard-term subset (drug names, codes, abbreviations): dense 0.460 -> hybrid 0.603 recall@5.

Generation (Qwen2.5-7B, top-4 context): numeric grounding 0.82, out-of-corpus correct refusal 5/6,
false-refusal rate 0.018. Known limitations: 7B judge inflates faithfulness; one hallucinated
dosage caught by the eval on an out-of-corpus trap question.

## Quickstart

```bash
python -m venv .venv && .venv\Scripts\activate    # Windows
pip install -r requirements.txt
# GPU torch (optional but recommended):
pip install torch --index-url https://download.pytorch.org/whl/cu124

# self-hosted LLM via Ollama
ollama pull qwen2.5:7b-instruct
```

All paths are defined once in `config.py` and resolved relative to the repository root,
so scripts can be launched from any working directory.

### 1. RAG pipeline

```bash
python rag/parse_pdfs.py            # PDF -> data/01_segments/*.jsonl
python rag/build_eval.py            # merge validated questions -> data/02_eval/questions.jsonl
python rag/build_index.py           # chunks + bge-m3 + FAISS + BM25 -> data/03_index/
python rag/evaluate_retrieval.py    # 4 configs -> logs/retrieval_report.txt
python rag/evaluate_generation.py   # citations, faithfulness, refusal -> logs/generation_report.txt
```

Optional eval regeneration (LLM candidates require manual review): `python rag/make_eval.py`.
Segment search helper: `python rag/find_segments.py kr669 "ферритин"`.

### 2. Agent

```bash
python agent/tools.py               # smoke test: tools without LLM
python agent/agent.py --demo        # manual ReAct loop with guardrails
python agent/agent_graph.py --demo  # LangGraph version, HITL via interrupt
# persistence demo: Ctrl+C at the approval prompt, then:
python agent/agent_graph.py --state
python agent/agent_graph.py --resume yes
```

### 3. OCR

```bash
python ocr/ocr_kr270.py --pages 1-5        # PaddleOCR probe (partial -> logs/)
python ocr/ocr_kr270.py                    # full run -> data/01_segments/kr270.jsonl
python ocr/ocr_kr270_rapid.py              # RapidOCR (ONNX) alternative, no paddle
python ocr/ocr_pipeline.py --photo data/00_source_photos/lab1.jpg   # lab photo -> validated JSON
python ocr/ocr_pipeline.py --eval          # field-level accuracy vs golden annotations
```

## Data layout (numbered by pipeline stage)

```
data/
├── 00_source_pdfs/     guideline PDFs with a text layer (not included: (c) MoH RF)
├── 00_source_scans/    scanned PDFs for the OCR branch
├── 00_source_photos/   lab report photos for ocr_pipeline (personal data, not included)
├── 01_segments/        parsed + OCR-recovered segments with metadata
│                       (doc, version, age group, section, pages; OCR flagged source="ocr")
├── 02_eval/            questions.jsonl, question source files, machine-readable results,
│   └── ocr_golden/     manual ground truth for OCR field-level accuracy
└── 03_index/           chunks.jsonl, embeddings.npy, faiss.index, bm25_tokens.json, meta.json

logs/                   retrieval_report.txt, generation_report.txt, ocr_report.txt,
                        agent_log.jsonl, kr270_ocr_raw.json
```

## Key design decisions

- **Central config**: directory layout lives in `config.py`; scripts import paths, never hardcode them.
- **Hybrid retrieval**: BM25 covers exact tokens (drug names, ICD codes, latin abbreviations)
  where dense embeddings fail; RRF fusion needs no score normalization.
- **Reranking**: cross-encoder on top-30 candidates; biggest gain in MRR (ordering), not recall.
- **Deterministic guardrails over prompt trust**: claimed actions are verified against the actual
  tool-call log; numbers in answers must appear in tool outputs (whitelist: user-provided values, dates);
  relevance gate refuses to feed low-score context to the LLM.
- **Two-phase booking enforced in code**, not by model interpretation; LangGraph version moves
  the pending phase into a durable checkpoint (interrupt + SqliteSaver).
- **Eval before tuning**: golden set with distractor pairs (hypo-/hyperthyroidism, adult/pediatric,
  diagnosis-normal vs treatment-target) designed to expose retrieval failures.

## Known limitations

- PDF tables parse lossy; some reference ranges from tables are missing (motivated the OCR branch).
- OCR segments contain systematic character errors (cyrillic->latin, exponents); flagged `source="ocr"`,
  post-correction intentionally out of scope for the prototype.
- 7B model failure modes observed and mitigated: code-switching, action hallucination,
  confirm-step bypass, fake citations over irrelevant context, query looping.
- LLM-as-judge on 7B is optimistic; manual validation of a sample is required.

## License

Code: MIT. Clinical guideline texts are property of their authors / MoH RF and are not redistributed.
