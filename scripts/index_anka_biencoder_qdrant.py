#!/usr/bin/env python3
"""Anka v2.2 — Faz 4: Yerel Kristal Bi-Encoder + Morfolojik Sparse Qdrant İndeksleyici.

Mevcut donmuş v1 ve `*_sem` koleksiyonlarına DOKUNMADAN paralel `*_kristal`
koleksiyonlarını (`kanun_madde_kristal`, `marangoz_kristal`, `bahcivan_kristal`,
`genel_kristal`) 768-boyutlu yerel Anka v2 Morfolojik Bi-Encoder + Sparse RRF
ile indeksler.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.index_semantic_qdrant import parse_jsonl_knowledge_cards, parse_legal_articles
from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from src.rag.anka_v2_biencoder import AnkaV2BiEncoder
from src.rag.embedding import generate_sparse_vector
from src.rag.vector_memory import VectorMemory


def index_documents_with_biencoder(
    docs: Sequence[Dict[str, Any]],
    encoder: AnkaV2BiEncoder,
    rag_tokenizer: KristalTokenizer,
    vocab: Vocabulary,
    vm: VectorMemory,
    batch_size: int = 32,
) -> int:
    """Verilen belgeleri 768-b Kristal Bi-Encoder yoğun + morfolojik seyrek vektörle Qdrant'a yazar."""
    total = 0
    for start in range(0, len(docs), max(1, batch_size)):
        chunk = docs[start : start + batch_size]
        texts = [str(d["text"]) for d in chunk]
        dense_vecs = encoder.encode_passages(texts, batch_size=batch_size)
        sparse_vecs = []
        metadatas = []
        point_ids = []
        for idx_in_batch, doc in enumerate(chunk):
            txt = str(doc["text"])
            ids = rag_tokenizer.encode(txt)
            clean_ids = [i for i in ids if i not in (0, 1, 2, 3)]
            tags = " ".join(vocab.decode(i) for i in clean_ids)
            sparse_vecs.append(generate_sparse_vector(clean_ids, tags))
            meta = {k: v for k, v in doc.items() if k != "text"}
            meta["morphemes"] = tags[:1000]
            meta["crystal_tags"] = tags[:1000]
            meta["embedder"] = "anka_v2_biencoder"
            metadatas.append(meta)
            pid_hex = hashlib.sha256(
                f"{meta.get('source_file', 'src')}:{meta.get('madde', start + idx_in_batch)}:{txt[:120]}".encode(
                    "utf-8"
                )
            ).hexdigest()
            point_ids.append(int(pid_hex[:16], 16) % (2**63))

        vm.add_documents_batch(
            texts=texts,
            dense_vectors=dense_vecs,
            sparse_vectors=sparse_vecs,
            metadatas=metadatas,
            upsert=True,
            point_ids=point_ids,
        )
        total += len(chunk)
    return total


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Yerel Anka v2 Bi-Encoder Qdrant (*_kristal) indeksleyici")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--biencoder", required=True)
    p.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", "http://192.168.1.22:6333"))
    p.add_argument("--collection", required=True, help="Örn: kanun_madde_kristal")
    p.add_argument("--mode", choices=("legal", "jsonl"), required=True)
    p.add_argument("--legal-dir", default="data/legal_korpus")
    p.add_argument("--jsonl", action="append", default=[])
    p.add_argument("--domain", default="genel")
    p.add_argument("--max-cards", type=int, default=0)
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--recreate", action="store_true")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import torch

    args = parse_args(argv)
    dev_str = args.device
    if dev_str == "auto":
        dev_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    vocab = Vocabulary()
    vocab.load(args.vocab, freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(args.roots)
    compiler = CrystalCompiler(lex, build_default_graph(), vocab=vocab)
    tok = KristalTokenizer(compiler, vocab, literal_entity_mode=True, zero_oov_lower=True)
    rag_tok = KristalTokenizer(compiler, vocab, literal_entity_mode=False, zero_oov_lower=False)

    encoder, meta = AnkaV2BiEncoder.load_standalone(
        base_checkpoint=args.checkpoint,
        biencoder_path=args.biencoder,
        tokenizer=tok,
        vocab=vocab,
        device=dev_str,
    )

    if args.mode == "legal":
        docs = parse_legal_articles(args.legal_dir)
    else:
        docs = parse_jsonl_knowledge_cards(args.jsonl, domain=args.domain, max_cards=args.max_cards)

    vm = VectorMemory(
        collection_name=args.collection,
        vector_size=encoder.dim,
        url=args.qdrant_url,
        timeout=15.0,
        allow_fallback=False,
    )
    if args.recreate:
        vm.recreate_collection(vector_size=encoder.dim, confirm_destroy=True)
    elif not vm.client.collection_exists(args.collection):
        vm._create_hybrid_collection(encoder.dim)

    n = index_documents_with_biencoder(
        docs=docs,
        encoder=encoder,
        rag_tokenizer=rag_tok,
        vocab=vocab,
        vm=vm,
        batch_size=args.batch_size,
    )
    vm.close()
    print(
        f"[INDEX_KRISTAL] collection={args.collection} indexed={n} dim={encoder.dim} "
        f"elapsed={time.time() - t0:.1f}s meta={meta.get('val_metrics')}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
