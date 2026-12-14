#!/usr/bin/env python3
"""Anka v2 — Semantik (Dense E5) + Morfolojik (Sparse) Hibrit Qdrant İndeksleyici.

Mevcut donmuş koleksiyonlara (`kanun_madde`, `gts_bellek` vb.) DOKUNMADAN
yeni `kanun_madde_sem` koleksiyonunu kurar ve `data/legal_korpus/*.txt`
dosyalarındaki tüm kanun maddelerini (kanun adı + sayı + madde başlığı + gövde)
hem semantik 768-boyutlu yoğun vektörle hem de deterministik Türkçe morfolojik
seyrek vektörle (IDF) indeksler.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from src.rag.embedding import generate_sparse_vector
from src.rag.semantic_embedding import DEFAULT_SEMANTIC_MODEL, SemanticEmbedder
from src.rag.vector_memory import VectorMemory

_DOUBLED_PREFIX_RE = re.compile(
    r"^(?:(?:Teknik Çözüm|Usta Marangoz|Usta Cevabı|Teknik Rapor)\s*:\s*){2,}",
    re.IGNORECASE,
)

_MADDE_SPLIT_RE = re.compile(r"(?m)^(?=(?:Madde|MADDE|Ek Madde|EK MADDE|Geçici Madde|GEÇİCİ MADDE)\s+\d+)")
_WS_RE = re.compile(r"\s+")

# Kanun dosya adı -> okunaklı resmi başlık
LAW_TITLE_MAP: Dict[str, Tuple[str, str]] = {
    "0657_devlet_memurlari_kanunu.txt": ("Devlet Memurları Kanunu", "657"),
    "2577_idari_yargilama_usulu_kanunu.txt": ("İdari Yargılama Usulü Kanunu", "2577"),
    "2872_cevre_kanunu.txt": ("Çevre Kanunu", "2872"),
    "3194_imar_kanunu.txt": ("İmar Kanunu", "3194"),
    "4708_yapi_denetimi_hakkinda_kanun.txt": ("Yapı Denetimi Hakkında Kanun", "4708"),
    "4721_turk_medeni_kanunu.txt": ("Türk Medeni Kanunu", "4721"),
    "4857_is_kanunu.txt": ("İş Kanunu", "4857"),
    "5237_turk_ceza_kanunu.txt": ("Türk Ceza Kanunu", "5237"),
    "5271_ceza_muhakemeleri_kanunu.txt": ("Ceza Muhakemesi Kanunu", "5271"),
    "5378_engelliler_hakkinda_kanun.txt": ("Engelliler Hakkında Kanun", "5378"),
    "5510_sosyal_sigortalar_ve_genel_saglik_sigortasi_kanunu.txt": ("Sosyal Sigortalar ve Genel Sağlık Sigortası Kanunu", "5510"),
    "6098_turk_borclar_kanunu.txt": ("Türk Borçlar Kanunu", "6098"),
    "6100_hukuk_muhakemeleri_kanunu.txt": ("Hukuk Muhakemeleri Kanunu", "6100"),
    "6331_is_sagligi_ve_guvenligi_kanunu.txt": ("İş Sağlığı ve Güvenliği Kanunu", "6331"),
    "6446_elektrik_piyasasi_kanunu.txt": ("Elektrik Piyasası Kanunu", "6446"),
    "6502_tuketicinin_korunmasi_hakkinda_kanun.txt": ("Tüketicinin Korunması Hakkında Kanun", "6502"),
    "6698_kisisel_verilerin_korunmasi_kanunu.txt": ("Kişisel Verilerin Korunması Kanunu", "6698"),
}


def parse_legal_articles(legal_dir: str) -> List[Dict[str, Any]]:
    """data/legal_korpus/*.txt dosyalarından yapısal kanun maddeleri çıkarır."""
    docs: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(legal_dir, "*.txt"))):
        fname = os.path.basename(path)
        if fname in LAW_TITLE_MAP:
            law_name, law_no = LAW_TITLE_MAP[fname]
        else:
            parts = fname.replace(".txt", "").split("_", 1)
            law_no = parts[0].lstrip("0") or parts[0]
            law_name = (parts[1] if len(parts) > 1 else parts[0]).replace("_", " ").title()

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()

        chunks = _MADDE_SPLIT_RE.split(raw)
        for ch in chunks:
            cleaned = _WS_RE.sub(" ", ch).strip()
            if len(cleaned) < 40:
                continue
            m = re.match(
                r"^((?:Madde|MADDE|Ek Madde|EK MADDE|Geçici Madde|GEÇİCİ MADDE)\s+\d+)",
                cleaned,
            )
            if not m:
                continue
            madde = m.group(1)
            # Çok uzun maddeleri (örn. 5510 devasa maddeleri) ilk 1400 karakterde temiz tut
            if len(cleaned) > 1400:
                cleaned = cleaned[:1400].rsplit(" ", 1)[0]
            full_text = f"{law_name} (Sayı: {law_no}) {cleaned}"
            docs.append(
                {
                    "text": full_text,
                    "law_name": law_name,
                    "law_no": law_no,
                    "madde": madde,
                    "source_file": fname,
                }
            )
    return docs


def parse_jsonl_knowledge_cards(
    jsonl_paths: Sequence[str],
    domain: str,
    max_cards: int = 0,
) -> List[Dict[str, Any]]:
    """SFT / arena JSONL dosyalarından tekilleştirilmiş semantik bilgi kartları çıkarır."""
    import json

    docs: List[Dict[str, Any]] = []
    seen: set[bytes] = set()
    for path in jsonl_paths:
        if not os.path.isfile(path):
            continue
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                q = str(
                    row.get("soru")
                    or row.get("input")
                    or row.get("instruction")
                    or row.get("user")
                    or ""
                ).strip()
                ins = str(row.get("instruction") or "").strip()
                ans = str(
                    row.get("cevap")
                    or row.get("output")
                    or row.get("assistant")
                    or ""
                ).strip()
                if not ans or len(ans) < 15:
                    continue
                if "<BELGE>" in q or "<BELGE>" in ans:
                    continue
                ans = _DOUBLED_PREFIX_RE.sub("Teknik Çözüm: ", ans)
                # Eğer soru input'ta yoksa instruction'ı kullan
                topic = q if q else ins
                if not topic:
                    continue
                card = _WS_RE.sub(" ", f"{topic} — {ans}").strip()
                if len(card) > 1200:
                    card = card[:1200].rsplit(" ", 1)[0]
                h = hashlib.blake2b(card.lower().encode("utf-8"), digest_size=12).digest()
                if h in seen:
                    continue
                seen.add(h)
                docs.append(
                    {
                        "text": card,
                        "law_name": domain,
                        "law_no": domain,
                        "madde": f"{domain}_{len(docs)+1}",
                        "source_file": fname,
                    }
                )
                if max_cards > 0 and len(docs) >= max_cards:
                    return docs
    return docs


def index_legal_semantic(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    if args.mode == "jsonl":
        docs = parse_jsonl_knowledge_cards(args.jsonl, domain=args.collection, max_cards=args.max_cards)
    else:
        docs = parse_legal_articles(args.legal_dir)
    if not docs:
        raise RuntimeError(f"Hiç belge ayrıştırılamadı (mode={args.mode})")
    print(f"[SEM_IDX] Ayrıştırılan belge ({args.collection}): {len(docs):,}", flush=True)

    vocab = Vocabulary()
    vocab.load(args.vocab, freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(args.roots)
    compiler = CrystalCompiler(lex, build_default_graph(), vocab=vocab)
    tok = KristalTokenizer(compiler, vocab, literal_entity_mode=False, zero_oov_lower=False)

    embedder = SemanticEmbedder(model_name=args.model, device=args.device)
    vec_size = embedder.dim
    print(f"[SEM_IDX] Model yüklendi: {args.model} (dim={vec_size}, device={embedder.device})", flush=True)

    vm = VectorMemory(
        collection_name=args.collection,
        vector_size=vec_size,
        url=args.qdrant_url,
        timeout=args.timeout,
        allow_fallback=False,
    )
    if args.recreate:
        vm.recreate_collection(vector_size=vec_size, confirm_destroy=True)
    elif not vm.client.collection_exists(args.collection):
        vm._create_hybrid_collection(vec_size)

    batch_size = args.batch_size
    total_upserted = 0
    for start in range(0, len(docs), batch_size):
        batch = docs[start : start + batch_size]
        texts = [d["text"] for d in batch]
        dense_vecs = embedder.encode_passages(texts, batch_size=32)

        sparse_vecs = []
        metadatas = []
        point_ids = []
        for d in batch:
            ids = tok.encode(d["text"])
            clean_ids = [i for i in ids if i not in (0, 1, 2, 3)]
            tags = " ".join(vocab.decode(i) for i in clean_ids)
            sparse_vecs.append(generate_sparse_vector(clean_ids, tags))
            metadatas.append(
                {
                    "law_name": d["law_name"],
                    "law_no": d["law_no"],
                    "madde": d["madde"],
                    "source_file": d["source_file"],
                    "morphemes": tags[:1000],
                    "semantic_model": args.model,
                }
            )
            pid_hex = hashlib.sha256(
                f"{d['source_file']}:{d['madde']}:{d['text'][:120]}".encode("utf-8")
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
        total_upserted += len(batch)
        if total_upserted % (batch_size * 4) == 0 or total_upserted == len(docs):
            print(f"  [SEM_IDX] {total_upserted:,}/{len(docs):,} belge indekslendi", flush=True)

    count = vm.client.count(collection_name=args.collection).count
    vm.close()
    elapsed = time.time() - t0
    summary = {
        "collection": args.collection,
        "qdrant_url": args.qdrant_url,
        "model": args.model,
        "vector_size": vec_size,
        "articles_parsed": len(docs),
        "points_in_collection": count,
        "elapsed_sec": round(elapsed, 2),
    }
    print(f"[SEM_IDX] TAMAM ({elapsed:.1f}s) | {args.collection}: {count:,} nokta", flush=True)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Semantik + Morfolojik hibrit Qdrant indeksleyici")
    p.add_argument("--mode", choices=("legal", "jsonl"), default="legal")
    p.add_argument("--legal-dir", default="data/legal_korpus")
    p.add_argument("--jsonl", action="append", default=[], help="--mode jsonl için JSONL kaynak yolları")
    p.add_argument("--max-cards", type=int, default=0, help="JSONL modunda azami kart sayısı (0=sınırsız)")
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--qdrant-url", default="http://192.168.1.22:6333")
    p.add_argument("--collection", default="kanun_madde_sem")
    p.add_argument("--model", default=DEFAULT_SEMANTIC_MODEL)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--recreate", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    index_legal_semantic(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
