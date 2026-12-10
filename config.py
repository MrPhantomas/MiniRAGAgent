# -*- coding: utf-8 -*-
"""Central path configuration. All scripts import paths from here."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

DATA_DIR = REPO_ROOT / "data"
SOURCE_PDFS = DATA_DIR / "00_source_pdfs"
SOURCE_SCANS = DATA_DIR / "00_source_scans"
SOURCE_PHOTOS = DATA_DIR / "00_source_photos"
SEGMENTS_DIR = DATA_DIR / "01_segments"
EVAL_DIR = DATA_DIR / "02_eval"
OCR_GOLDEN_DIR = EVAL_DIR / "ocr_golden"
INDEX_DIR = DATA_DIR / "03_index"

LOG_DIR = REPO_ROOT / "logs"

QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
BOOKINGS_PATH = DATA_DIR / "bookings.json"
AGENT_STATE_DB = DATA_DIR / "agent_state.db"
AGENT_LOG_PATH = LOG_DIR / "agent_log.jsonl"

KR270_PDF = SOURCE_SCANS / "КР270.pdf"


def ensure_dirs():
    for d in (SEGMENTS_DIR, EVAL_DIR, INDEX_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
