#!/usr/bin/env python3
"""Anka v2.2 — Faz 4: Yerel Anka v2 Bi-Encoder vs. E5-base A/B Kıyaslama Betiği."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Optional, Sequence

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.train_anka_v2_biencoder import build_training_pairs, evaluate_retrieval_metrics
from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from src.rag.anka_v2_biencoder import AnkaV2BiEncoder


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anka Bi-Encoder vs E5-base A/B kıyaslama")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--biencoder", required=True)
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--legal-dir", default="data/legal_korpus")
    p.add_argument("--pair-jsonl", default=None)
    p.add_argument("--eval-size", type=int, default=200)
    p.add_argument("--compare-e5", action="store_true")
    p.add_argument("--e5-model", default="intfloat/multilingual-e5-base")
    p.add_argument("--out-json", default="data/eval/anka_v2_biencoder_ab.json")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def _resolve_device(dev_arg: str) -> str:
    if dev_arg != "auto":
        return dev_arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    dev_str = _resolve_device(args.device)
    vocab = Vocabulary()
    vocab.load(args.vocab, freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(args.roots)
    compiler = CrystalCompiler(lex, build_default_graph(), vocab=vocab)
    tok = KristalTokenizer(compiler, vocab, literal_entity_mode=True, zero_oov_lower=True)

    pairs = build_training_pairs(
        legal_dir=args.legal_dir if not args.pair_jsonl else None,
        jsonl_paths=[],
        pair_jsonl=args.pair_jsonl,
        max_legal=args.eval_size,
        seed=2026,
    )[: args.eval_size]

    enc, meta = AnkaV2BiEncoder.load_standalone(
        base_checkpoint=args.checkpoint,
        biencoder_path=args.biencoder,
        tokenizer=tok,
        vocab=vocab,
        device=dev_str,
    )
    t0 = time.time()
    anka_metrics = evaluate_retrieval_metrics(enc, pairs)
    anka_metrics["elapsed_sec"] = round(time.time() - t0, 3)

    report: Dict[str, Any] = {
        "eval_pairs": len(pairs),
        "anka_biencoder": anka_metrics,
        "biencoder_meta": meta,
    }

    if args.compare_e5:
        from src.rag.semantic_embedding import SemanticEmbedder

        e5 = SemanticEmbedder(model_name=args.e5_model, device=dev_str)
        t1 = time.time()
        queries = [q for q, _ in pairs]
        passages = [p for _, p in pairs]
        qv = torch.tensor([e5.encode_query(q) for q in queries], dtype=torch.float32)
        pv = torch.tensor(e5.encode_passages(passages, batch_size=32), dtype=torch.float32)
        sim = qv @ pv.T
        n = sim.size(0)
        ranks = torch.argsort(sim, dim=-1, descending=True)
        r1 = sum(1 for i in range(n) if ranks[i, 0].item() == i)
        r3 = sum(1 for i in range(n) if i in ranks[i, :3].tolist())
        mrr10 = sum(
            1.0 / (ranks[i].tolist().index(i) + 1)
            for i in range(n)
            if ranks[i].tolist().index(i) < 10
        )
        e5_metrics = {
            "recall@1": round(r1 / float(n), 4),
            "recall@3": round(r3 / float(n), 4),
            "mrr@10": round(mrr10 / float(n), 4),
            "count": n,
            "elapsed_sec": round(time.time() - t1, 3),
        }
        report["e5_base"] = e5_metrics
        ratio = (
            anka_metrics["recall@3"] / max(e5_metrics["recall@3"], 1e-6)
            if e5_metrics["recall@3"] > 0
            else 1.0
        )
        report["gate_recall3_ratio_vs_e5"] = round(ratio, 4)
        report["gate_passed"] = ratio >= 0.95

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
