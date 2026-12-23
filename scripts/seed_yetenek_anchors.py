#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F2-B4 — 10 AHLAK-PUSULASI.md Değer Anchor'ını Qdrant `yetenek_agi` koleksiyonuna idempotent tohumlar."""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from src.rag.yetenek_agi import YetenekAgi


def main() -> int:
    p = argparse.ArgumentParser(description="F2-B4 Değer Anchor tohumlayıcı (yetenek_agi)")
    p.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", "http://192.168.1.22:6333"))
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    args = p.parse_args()

    vocab = Vocabulary()
    vocab.load(args.vocab, freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(args.roots)
    compiler = CrystalCompiler(lex, build_default_graph(), vocab=vocab)
    tok = KristalTokenizer(compiler, vocab, literal_entity_mode=True, zero_oov_lower=True)

    ag = YetenekAgi(tokenizer=tok, url=args.qdrant_url, timeout=5.0)
    before = ag.kart_sayisi()
    res = ag.tohumla_anchorlar()
    anchors = ag.anchorlari_oku()
    probe = ag.aktivasyon("Kişisel verilerin gizliliği ve mahremiyet ilkesi", top_k=3)

    summary = {
        "qdrant_url": args.qdrant_url,
        "collection": "yetenek_agi",
        "before_count": before,
        "upsert_result": res,
        "anchor_count_readback": len(anchors),
        "all_weights_immutable_2_0": all(
            p.get("tip") == "anchor" and p.get("degismez") is True and float(p.get("agirlik", 0.0)) == 2.0
            for p in anchors
        ),
        "probe_aktif_anchorlar": probe.get("aktif_anchorlar", []),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    assert summary["anchor_count_readback"] == 10
    assert summary["all_weights_immutable_2_0"] is True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
