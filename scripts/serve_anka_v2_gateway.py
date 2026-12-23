#!/usr/bin/env python3
"""Anka v2.2 — Çok-Uzmanlı (LoRA) + FSM + Epistemik Merak + TriModalRouter + Kristal/Semantik RAG Gateway Başlatıcı."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Sequence

import uvicorn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.gateway.anka_v2_server import create_anka_v2_app
from src.llm.anka_v2_engine import AnkaV2Engine

DEFAULT_ADAPTERS: Dict[str, str] = {
    "legal": "data/anka_v2/anka_v2_3_lora_legal_best.pt",
    "marangoz": "data/anka_v2/anka_v2_3_lora_marangoz_best.pt",
    "bahcivan": "data/anka_v2/anka_v2_3_lora_bahcivan_best.pt",
    "muhendis": "data/anka_v2/anka_v2_3_lora_muhendis_best.pt",
    "ogretmen": "data/anka_v2/anka_v2_3_lora_ogretmen_best.pt",
    "arastirmaci": "data/anka_v2/anka_v2_3_lora_arastirmaci_best.pt",
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anka v2.2 çok-uzmanlı Kristal RAG HTTP Gateway")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--checkpoint", default="data/anka_v2/anka_v2_sft_v2_best.pt")
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--device", default="auto")
    p.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", "http://192.168.1.22:6333"))
    p.add_argument(
        "--rag-collections",
        default="kanun_madde_sem,marangoz_sem,bahcivan_sem,genel_sem",
    )
    p.add_argument(
        "--embedder-type",
        choices=("auto", "anka_biencoder", "e5", "kristal_hash"),
        default="auto",
        help="Yoğun vektör motoru seçimi (biencoder verilirse anka_biencoder önceliklenir)",
    )
    p.add_argument("--biencoder-ckpt", default=None, help="Yerel Anka v2 Morfolojik Bi-Encoder (.pt)")
    p.add_argument("--router-ckpt", default=None, help="Eğitilmiş TriModalRouter (.pt)")
    p.add_argument("--value-reward-ckpt", default=None, help="Eğitilmiş F2-B1 ValueRewardModel (.pt)")
    p.add_argument("--no-identity-guard", action="store_true", help="F2-B3 <DUSUNCE> Kimlik Koruyucusunu kapat")
    p.add_argument("--semantic-model", default="intfloat/multilingual-e5-base")
    p.add_argument("--semantic-device", default="cpu")
    p.add_argument("--no-fsm", action="store_true", help="Morfotaktik FSM logit maskesini kapat")
    p.add_argument("--epistemic-tau", type=float, default=2.5)
    p.add_argument("--record-epistemic", action="store_true", help="Epistemik başarısızlıkları future_train_vector.jsonl'a yaz")
    p.add_argument("--future-train-path", default="data/future_train_vector.jsonl")
    p.add_argument(
        "--adapter",
        action="append",
        default=[],
        help="Ek/özel LoRA adaptör kaydı: ad=yol.pt (verilmezse data/anka_v2/anka_v2_lora_*_best.pt otomatik yüklenir)",
    )
    p.add_argument("--no-rag", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    rag_cols = tuple(c.strip() for c in args.rag_collections.split(",") if c.strip())
    use_e5 = (not args.no_rag) and args.embedder_type in ("auto", "e5") and not args.biencoder_ckpt

    engine = AnkaV2Engine(
        checkpoint_path=args.checkpoint,
        vocab_path=args.vocab,
        roots_path=args.roots,
        device=args.device,
        qdrant_url=None if args.no_rag else args.qdrant_url,
        rag_collections=rag_cols,
        semantic_model=args.semantic_model if use_e5 else None,
        semantic_device=args.semantic_device,
        use_fsm=not args.no_fsm,
        use_epistemic=True,
        epistemic_tau=args.epistemic_tau,
        future_train_path=args.future_train_path,
        record_epistemic_failures=args.record_epistemic,
        router_state_path=args.router_ckpt,
        biencoder_path=args.biencoder_ckpt,
        embedder_type=args.embedder_type,
        value_reward_path=args.value_reward_ckpt,
        use_identity_guard=False if args.no_identity_guard else (True if args.value_reward_ckpt else False),
    )

    adapters: Dict[str, str] = {}
    if args.adapter:
        for spec in args.adapter:
            if "=" not in spec:
                raise ValueError(f"--adapter biçimi 'ad=yol.pt' olmalı: {spec}")
            k, v = spec.split("=", 1)
            adapters[k.strip()] = v.strip()
    else:
        for name, path in DEFAULT_ADAPTERS.items():
            if os.path.exists(path):
                adapters[name] = path

    for name, path in adapters.items():
        if os.path.exists(path):
            engine.register_adapter(name, path)
            print(f"[GATEWAY_V2] LoRA yüklendi: {name} <- {path}", flush=True)

    if engine._semantic_embedder is not None:
        _ = engine._semantic_embedder.dim
        print(
            f"[GATEWAY_V2] Semantik embedder hazır: {args.semantic_model} ({args.semantic_device})",
            flush=True,
        )

    print(
        f"[GATEWAY_V2.4] Dinleniyor: http://{args.host}:{args.port} | "
        f"device={engine.device} | adapters={engine.adapter_names} | "
        f"fsm={engine.use_fsm} | identity_guard={engine.use_identity_guard} | "
        f"router={'trimodal' if engine.router.has_neural_router else 'morphological'} | "
        f"embedder={engine.embedder_backend} | rag={engine.rag_collections}",
        flush=True,
    )
    app = create_anka_v2_app(engine)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
