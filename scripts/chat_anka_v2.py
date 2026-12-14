#!/usr/bin/env python3
"""Anka v2 — Etkileşimli Sohbet, Canlı Qdrant RAG ve VG-1 Kıyaslama CLI'ı."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.llm.anka_v2_engine import AnkaV2Engine

LIVE_VG1_QUERIES: List[Dict[str, str]] = [
    {"id": "vg1_4857_ihbar", "query": "İş sözleşmesi feshinde ihbar süresi nedir?", "domain": "legal"},
    {
        "id": "vg1_4857_calisma",
        "query": "4857'de haftalık normal çalışma süresi hangi maddede düzenlenmiştir?",
        "domain": "legal",
    },
    {"id": "kvkk_basvuru", "query": "6698 sayılı KVKK uyarınca veri sorumlusuna başvuru kaç günde sonuçlanır?", "domain": "legal"},
    {"id": "genel_baskent", "query": "Türkiye'nin başkenti neresidir ve hangi bölgededir?", "domain": "base"},
]


def _parse_adapters(specs: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for s in specs:
        if "=" not in s:
            raise ValueError(f"--adapter biçimi 'ad=yol' olmalı: {s}")
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Anka v2 çıkarım, canlı Qdrant RAG ve VG-1 CLI")
    p.add_argument("--checkpoint", default="data/anka_v2/anka_v2_sft_v1_best.pt")
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--device", default="auto")
    p.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", None))
    p.add_argument(
        "--rag-collections",
        default=None,
        help="Virgülle ayrılmış Qdrant koleksiyon adları (örn. kanun_madde_sem)",
    )
    p.add_argument(
        "--semantic-model",
        default=None,
        help="Opsiyonel semantik embedding modeli (örn. intfloat/multilingual-e5-base)",
    )
    p.add_argument("--semantic-device", default=None, help="Semantik embedder cihazı (vars: model cihazı)")
    p.add_argument("--adapter", action="append", default=[], help="LoRA adaptör kaydı: ad=yol.pt")
    p.add_argument("--use-adapter", default=None, help="Başlangıçta etkinleştirilecek adaptör adı")
    p.add_argument("--rag", action="store_true", help="Qdrant RAG aramasını etkinleştir")
    p.add_argument("--ask", default=None, help="Tek seferlik soru")
    p.add_argument("--doc", default=None, help="Manuel <BELGE> metni")
    p.add_argument("--vg1-live", action="store_true", help="Canlı Qdrant VG-1 kıyaslama setini koş")
    p.add_argument("--out-json", default=None, help="--vg1-live çıktısını JSON yaz")
    p.add_argument("--interactive", action="store_true", help="Etkileşimli sohbet REPL")
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=40)
    args = p.parse_args(argv)

    rag_cols = (
        tuple(c.strip() for c in args.rag_collections.split(",") if c.strip())
        if args.rag_collections
        else None
    )
    engine_kwargs = dict(
        checkpoint_path=args.checkpoint,
        vocab_path=args.vocab,
        roots_path=args.roots,
        device=args.device,
        qdrant_url=args.qdrant_url,
        semantic_model=args.semantic_model,
        semantic_device=args.semantic_device,
    )
    if rag_cols is not None:
        engine_kwargs["rag_collections"] = rag_cols
    engine = AnkaV2Engine(**engine_kwargs)
    for name, path in _parse_adapters(args.adapter).items():
        if os.path.exists(path):
            engine.register_adapter(name, path)
    if args.use_adapter:
        engine.activate_adapter(args.use_adapter)

    try:
        if args.vg1_live:
            results = []
            for item in LIVE_VG1_QUERIES:
                use_rag_q = item["domain"] == "legal" and bool(engine.rag_collections)
                adapter_q = (
                    item["domain"]
                    if item["domain"] in engine.adapter_names
                    else None
                )
                res = engine.ask(
                    item["query"],
                    use_rag=use_rag_q,
                    adapter=adapter_q or "base",
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                )
                res["id"] = item["id"]
                results.append(res)
                print(
                    f"[{item['id']}] adapter={res['adapter']} rag={res['rag_collection']} "
                    f"score={res['rag_score']} 4g={res['grounding_4gram_overlap']} "
                    f"({res['latency_sec']}s, {res['tokens_per_sec']} tok/s)"
                )
                print(f"  Yanıt: {res['response_text']}\n")
            if args.out_json:
                os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
                with open(args.out_json, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                print(f"[VG1_LIVE] Yazıldı: {args.out_json}")
            return 0

        if args.ask:
            res = engine.ask(
                args.ask,
                use_rag=args.rag,
                doc_text=args.doc,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

        if args.interactive:
            rag_on = args.rag
            print(
                f"Anka v2 REPL | cihaz={engine.device} | rag_koleksiyonlar={engine.rag_collections} | "
                f"adaptörler={engine.adapter_names}"
            )
            print("Komutlar: /rag on|off | /adapter base|<ad> | /quit")
            while True:
                try:
                    line = input("\nSiz> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not line:
                    continue
                if line == "/quit":
                    break
                if line.startswith("/rag "):
                    rag_on = line.split(None, 1)[1].strip().lower() in ("on", "1", "true", "ac")
                    print(f"[RAG] {'AÇIK' if rag_on else 'KAPALI'}")
                    continue
                if line.startswith("/adapter "):
                    target = line.split(None, 1)[1].strip()
                    try:
                        act = engine.activate_adapter(None if target == "base" else target)
                        print(f"[ADAPTÖR] etkin: {act or 'base'}")
                    except KeyError as e:
                        print(f"[HATA] {e}")
                    continue
                res = engine.ask(
                    line,
                    use_rag=rag_on,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                )
                meta = f"[{res['adapter']} | {res['latency_sec']}s | {res['tokens_per_sec']} tok/s"
                if res["rag_used"]:
                    meta += f" | rag={res['rag_collection']}:{res['rag_score']} 4g={res['grounding_4gram_overlap']}"
                meta += "]"
                print(f"Anka v2 {meta}>\n{res['response_text']}")
            return 0

        p.print_help()
        return 0
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
