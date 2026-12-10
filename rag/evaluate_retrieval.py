# -*- coding: utf-8 -*-
"""Retrieval evaluation: dense / dense+rerank / bm25 / hybrid+rerank.
Metrics: recall@k, MRR@10, nDCG@10 + per-type slices + diff vs dense.
Reports go to logs/, machine-readable results to the eval directory."""

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import INDEX_DIR, EVAL_DIR, QUESTIONS_PATH, LOG_DIR

OUT_JSON = EVAL_DIR / "retrieval_results.json"
OUT_TXT = LOG_DIR / "retrieval_report.txt"

RRF_K = 60


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return float("nan")
    return len(set(ranked[:k]) & gold) / len(gold)


def mrr_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    for i, cid in enumerate(ranked[:k], 1):
        if cid in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, cid in enumerate(ranked[:k], 1) if cid in gold)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else float("nan")


def aggregate(per_q: list[dict]) -> dict:
    out = {}
    for metric in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "ndcg@10"):
        vals = [q[metric] for q in per_q if not math.isnan(q[metric])]
        out[metric] = round(sum(vals) / len(vals), 4) if vals else None
    out["n"] = len(per_q)
    return out


class Retriever:
    def __init__(self, device=None, reranker_name="BAAI/bge-reranker-v2-m3", use_rerank=True):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.chunks = [json.loads(l) for l in
                       (INDEX_DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.cid = [c["chunk_id"] for c in self.chunks]
        self.cid_to_idx = {c: i for i, c in enumerate(self.cid)}

        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.device = device or ("cuda" if _cuda() else "cpu")
        print(f"Embedder on {self.device}...")
        meta = json.loads((INDEX_DIR / "meta.json").read_text(encoding="utf-8"))
        self.model = SentenceTransformer(meta["model"], device=self.device)

        from rank_bm25 import BM25Okapi
        tokens = json.loads((INDEX_DIR / "bm25_tokens.json").read_text(encoding="utf-8"))
        self.bm25 = BM25Okapi(tokens)

        self.reranker = None
        if use_rerank:
            from FlagEmbedding import FlagReranker
            print(f"Reranker {reranker_name}...")
            self.reranker = FlagReranker(reranker_name, use_fp16=(self.device == "cuda"),
                                         device=self.device)

    def dense(self, query: str, k: int) -> list[int]:
        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        _, ids = self.index.search(q, k)
        return [int(i) for i in ids[0] if i >= 0]

    def bm25_search(self, query: str, k: int) -> list[int]:
        import re
        toks = re.findall(r"[а-яёa-z0-9][а-яёa-z0-9\.\-/]*", query.lower())
        scores = self.bm25.get_scores(toks)
        return [int(i) for i in np.argsort(scores)[::-1][:k]]

    @staticmethod
    def rrf(list_a: list[int], list_b: list[int], k: int) -> list[int]:
        scores = defaultdict(float)
        for ranks in (list_a, list_b):
            for pos, idx in enumerate(ranks):
                scores[idx] += 1.0 / (RRF_K + pos + 1)
        return sorted(scores, key=scores.get, reverse=True)[:k]

    def rerank(self, query: str, cand: list[int], top_k: int) -> list[int]:
        if self.reranker is None or not cand:
            return cand[:top_k]
        pairs = [[query, self.chunks[i]["text"]] for i in cand]
        scores = self.reranker.compute_score(pairs, normalize=True)
        if isinstance(scores, float):
            scores = [scores]
        order = np.argsort(scores)[::-1][:top_k]
        return [cand[i] for i in order]

    def run(self, query: str, config: str, candidates: int, top_k: int) -> list[str]:
        if config == "dense":
            ids = self.dense(query, top_k)
        elif config == "dense+rerank":
            ids = self.rerank(query, self.dense(query, candidates), top_k)
        elif config == "bm25":
            ids = self.bm25_search(query, top_k)
        elif config == "hybrid+rerank":
            fused = self.rrf(self.dense(query, candidates),
                             self.bm25_search(query, candidates), candidates)
            ids = self.rerank(query, fused, top_k)
        else:
            raise ValueError(config)
        return [self.cid[i] for i in ids]


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=int, default=30)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    args = ap.parse_args()

    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)

    questions = [json.loads(l) for l in
                 QUESTIONS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [q for q in questions if q["type"] != "out_of_corpus" and q.get("gold_chunk_ids")]
    n_ooc = sum(1 for q in questions if q["type"] == "out_of_corpus")
    n_nogold = len(questions) - len(qs) - n_ooc
    print(f"Questions: {len(questions)} (retrieval exam: {len(qs)}, "
          f"ooc: {n_ooc}, no gold chunks: {n_nogold})")
    if n_nogold:
        print("WARNING: some questions have no gold_chunk_ids - check mapping in build_index.py")

    configs = ["dense", "bm25"]
    if not args.no_rerank:
        configs = ["dense", "dense+rerank", "bm25", "hybrid+rerank"]

    r = Retriever(device=args.device, reranker_name=args.reranker,
                  use_rerank=not args.no_rerank)

    results = {}
    per_config_q = {}
    for cfg in configs:
        t0 = time.time()
        per_q = []
        for q in qs:
            ranked = r.run(q["question"], cfg, args.candidates, args.top_k)
            gold = set(q["gold_chunk_ids"])
            row = {
                "qid": q["qid"], "type": q["type"],
                "recall@1": recall_at_k(ranked, gold, 1),
                "recall@3": recall_at_k(ranked, gold, 3),
                "recall@5": recall_at_k(ranked, gold, 5),
                "recall@10": recall_at_k(ranked, gold, 10),
                "mrr@10": mrr_at_k(ranked, gold, 10),
                "ndcg@10": ndcg_at_k(ranked, gold, 10),
                "ranked": ranked[:5],
                "gold": sorted(gold),
            }
            per_q.append(row)
        overall = aggregate(per_q)
        by_type = {}
        for t in sorted({q["type"] for q in qs}):
            by_type[t] = aggregate([x for x in per_q if x["type"] == t])
        results[cfg] = {"overall": overall, "by_type": by_type,
                        "seconds": round(time.time() - t0, 1)}
        per_config_q[cfg] = {x["qid"]: x for x in per_q}
        print(f"[{cfg:14s}] recall@5={overall['recall@5']:.3f} "
              f"MRR={overall['mrr@10']:.3f} nDCG={overall['ndcg@10']:.3f} "
              f"({results[cfg]['seconds']}s)")

    diffs = {}
    base = per_config_q.get("dense", {})
    for cfg in configs:
        if cfg == "dense":
            continue
        fixed, broken = [], []
        for qid, x in per_config_q[cfg].items():
            b = base[qid]["recall@5"]
            if x["recall@5"] > b:
                fixed.append(qid)
            elif x["recall@5"] < b:
                broken.append(qid)
        diffs[cfg] = {"fixed": fixed, "broken": broken}

    payload = {
        "config": {"candidates": args.candidates, "top_k": args.top_k,
                   "reranker": args.reranker if not args.no_rerank else None,
                   "rrf_k": RRF_K},
        "results": results,
        "diff_vs_dense": diffs,
        "per_question": per_config_q,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    lines.append("RETRIEVAL EXAM - %d questions (%d ooc excluded)" % (len(qs), n_ooc))
    lines.append("candidates=%d top_k=%d reranker=%s" %
                 (args.candidates, args.top_k, args.reranker if not args.no_rerank else "OFF"))
    lines.append("")
    header = "%-16s %9s %9s %9s %9s %8s %8s" % (
        "config", "recall@1", "recall@3", "recall@5", "recall@10", "MRR@10", "nDCG@10")
    lines.append(header)
    lines.append("-" * len(header))
    for cfg in configs:
        o = results[cfg]["overall"]
        lines.append("%-16s %9.3f %9.3f %9.3f %9.3f %8.3f %8.3f" % (
            cfg, o["recall@1"], o["recall@3"], o["recall@5"], o["recall@10"],
            o["mrr@10"], o["ndcg@10"]))
    lines.append("")
    lines.append("BY TYPE - recall@5:")
    types = sorted({q["type"] for q in qs})
    lines.append("%-16s" % "config" + "".join("%12s" % t for t in types))
    for cfg in configs:
        row = "%-16s" % cfg
        for t in types:
            v = results[cfg]["by_type"].get(t, {}).get("recall@5")
            row += "%12s" % ("%.3f" % v if v is not None else "-")
        lines.append(row)
    lines.append("")
    lines.append("DIFF vs dense (recall@5):")
    for cfg, d in diffs.items():
        lines.append("  %s: fixed=%d broken=%d" % (cfg, len(d["fixed"]), len(d["broken"])))
        if d["fixed"]:
            lines.append("    fixed:  " + ", ".join(d["fixed"][:15]))
        if d["broken"]:
            lines.append("    broken: " + ", ".join(d["broken"][:15]))
    report = "\n".join(lines)
    OUT_TXT.write_text(report, encoding="utf-8")
    print("\n" + report.encode("ascii", "replace").decode("ascii"))
    print(f"\nSaved: {OUT_JSON}\n       {OUT_TXT}")


if __name__ == "__main__":
    main()
