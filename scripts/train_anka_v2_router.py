#!/usr/bin/env python3
"""Anka v2.2 — Faz 3: `TriModalRouter` Eğitim Betiği.

Donmuş `AnkaV2Model` gizli temsilleri (`P = mean(ln_f(h))`) + `CuriosityEngine`
merak vektörleri (`q_merak`) üzerinden 4-uzmanlı (`base`, `legal`, `marangoz`,
`bahcivan`) `TriModalRouter` ağırlıklarını eğitir ve doğrulama F1/doğruluk
raporuyla `data/anka_v2/anka_v2_trimodal_router.pt` (~2,4 MB) olarak kaydeder.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.gateway.anka_v2_router import AnkaV2TriModalRouter, EXPERT_NAMES_V2, EXPERT_NAMES_V2_7
from src.llm.anka_v2 import AnkaV2Model
from src.llm.anka_v2_epistemic import AnkaV2EpistemicMonitor
from src.llm.router import TriModalRouter
from src.llm.tokenizer import KristalTokenizer, Vocabulary


def _read_queries_from_jsonl(path: str, max_items: int, seed: int) -> List[str]:
    paths = [p.strip() for p in str(path).split(",") if p.strip()]
    queries: List[str] = []
    seen: set[str] = set()
    for one_path in paths:
        if not os.path.isfile(one_path):
            continue
        with open(one_path, "r", encoding="utf-8", errors="ignore") as f:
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
                    or row.get("user")
                    or row.get("instruction")
                    or ""
                ).strip()
                if not q or "<BELGE>" in q or len(q) < 6:
                    continue
                key = q.lower()
                if key in seen:
                    continue
                seen.add(key)
                queries.append(q)
    rng = random.Random(seed)
    rng.shuffle(queries)
    if max_items > 0:
        queries = queries[:max_items]
    return queries


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anka v2 TriModalRouter eğitim betiği")
    p.add_argument("--checkpoint", required=True, help="Donmuş AnkaV2 taban checkpoint yolu")
    p.add_argument("--save-path", default="data/anka_v2/anka_v2_trimodal_router.pt")
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument(
        "--base-jsonl",
        default="data/pedagogy/tr_genel_bilgi_v1.jsonl,data/pedagogy/high_school_foundation_dataset.jsonl",
    )
    p.add_argument("--legal-jsonl", default="data/pedagogy/legal_canonical_sft_v3.jsonl")
    p.add_argument("--marangoz-jsonl", default="data/pedagogy/marangoz_canonical_sft.jsonl")
    p.add_argument("--bahcivan-jsonl", default="data/pedagogy/bahcivan_arena.jsonl")
    p.add_argument("--muhendis-jsonl", default="", help="Opsiyonel 7-sınıflı router için mühendis SFT JSONL")
    p.add_argument("--ogretmen-jsonl", default="", help="Opsiyonel 7-sınıflı router için öğretmen SFT JSONL")
    p.add_argument("--arastirmaci-jsonl", default="", help="Opsiyonel 7-sınıflı router için araştırmacı SFT JSONL")
    p.add_argument("--max-per-domain", type=int, default=600)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--router-dim", type=int, default=256)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-val-acc", type=float, default=0.0, help="Pozitifse bu doğrulama eşiği altında hata döner")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def train_router(args: argparse.Namespace) -> Dict[str, Any]:
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    else:
        device = torch.device(args.device)

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    vocab = Vocabulary()
    vocab.load(args.vocab, freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(args.roots)
    compiler = CrystalCompiler(lex, build_default_graph(), vocab=vocab)
    tokenizer = KristalTokenizer(compiler, vocab, literal_entity_mode=True, zero_oov_lower=True)

    model, _ = AnkaV2Model.load_checkpoint(args.checkpoint, device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    monitor = AnkaV2EpistemicMonitor(
        vocab=vocab,
        tokenizer=tokenizer,
        hidden_dim=model.config.n_embd,
        device=device,
    )

    use_seven_class = bool(args.muhendis_jsonl or args.ogretmen_jsonl or args.arastirmaci_jsonl)
    expert_names = EXPERT_NAMES_V2_7 if use_seven_class else EXPERT_NAMES_V2

    domain_files: Dict[str, str] = {
        "base": args.base_jsonl,
        "legal": args.legal_jsonl,
        "marangoz": args.marangoz_jsonl,
        "bahcivan": args.bahcivan_jsonl,
    }
    if use_seven_class:
        domain_files["muhendis"] = args.muhendis_jsonl
        domain_files["ogretmen"] = args.ogretmen_jsonl
        domain_files["arastirmaci"] = args.arastirmaci_jsonl
    label_map = {name: idx for idx, name in enumerate(expert_names)}

    features_p: List[torch.Tensor] = []
    features_m: List[torch.Tensor] = []
    labels: List[int] = []
    per_domain_counts: Dict[str, int] = {}

    for domain, path in domain_files.items():
        qs = _read_queries_from_jsonl(path, max_items=args.max_per_domain, seed=args.seed)
        per_domain_counts[domain] = len(qs)
        for q in qs:
            ids = tokenizer.encode(q)
            sig = monitor.measure_pre(model, ids)
            features_p.append(sig.prompt_hidden.squeeze(0).cpu())
            features_m.append(sig.q_merak.squeeze(0).cpu())
            labels.append(label_map[domain])

    if len(labels) < 4:
        raise RuntimeError(f"Router eğitimi için yetersiz veri: {per_domain_counts}")

    P_all = torch.stack(features_p, dim=0)
    M_all = torch.stack(features_m, dim=0)
    Y_all = torch.tensor(labels, dtype=torch.long)

    perm = torch.randperm(len(labels))
    val_n = max(1, int(len(labels) * args.val_ratio))
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]
    if len(train_idx) == 0:
        train_idx = perm

    router = TriModalRouter(
        prompt_dim=model.config.n_embd,
        merak_dim=model.config.n_embd,
        rag_dim=model.config.n_embd,
        router_dim=args.router_dim,
        num_experts=len(expert_names),
        top_k=2,
        expert_names=list(expert_names),
    ).to(device)

    opt = torch.optim.AdamW(router.parameters(), lr=args.lr, weight_decay=1e-2)
    best_val_acc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None

    for epoch in range(1, args.epochs + 1):
        router.train()
        t_perm = train_idx[torch.randperm(len(train_idx))]
        for start in range(0, len(t_perm), args.batch_size):
            b_idx = t_perm[start : start + args.batch_size]
            pb = P_all[b_idx].to(device)
            mb = M_all[b_idx].to(device)
            yb = Y_all[b_idx].to(device)

            e_route = router.layer_norm(router.w_p(pb) + router.w_m(mb))
            logits = router.w_g(e_route)
            loss = F.cross_entropy(logits, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        router.eval()
        with torch.no_grad():
            pv = P_all[val_idx].to(device)
            mv = M_all[val_idx].to(device)
            yv = Y_all[val_idx].to(device)
            v_logits = router.w_g(router.layer_norm(router.w_p(pv) + router.w_m(mv)))
            preds = torch.argmax(v_logits, dim=-1)
            val_acc = float((preds == yv).float().mean().item())
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}

    if best_state is not None:
        router.load_state_dict(best_state)

    router.eval()
    per_class_val_acc: Dict[str, float] = {}
    with torch.no_grad():
        pv = P_all[val_idx].to(device)
        mv = M_all[val_idx].to(device)
        yv = Y_all[val_idx].to(device)
        v_logits = router.w_g(router.layer_norm(router.w_p(pv) + router.w_m(mv)))
        preds = torch.argmax(v_logits, dim=-1)
        for idx, ename in enumerate(expert_names):
            mask = yv == idx
            if int(mask.sum().item()) > 0:
                per_class_val_acc[ename] = round(float((preds[mask] == yv[mask]).float().mean().item()), 4)

    meta = {
        "base_checkpoint": args.checkpoint,
        "num_experts": len(expert_names),
        "expert_names": list(expert_names),
        "total_samples": len(labels),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "per_domain_counts": per_domain_counts,
        "best_val_acc": round(best_val_acc, 4),
        "per_class_val_acc": per_class_val_acc,
        "epochs": args.epochs,
    }
    AnkaV2TriModalRouter.save_trained_router(router, args.save_path, extra_meta=meta)
    print(
        f"[ROUTER_V2] Kaydedildi: {args.save_path} | classes={len(expert_names)} | "
        f"val_acc={best_val_acc:.4f} | per_class={per_class_val_acc} | counts={per_domain_counts}",
        flush=True,
    )
    if args.min_val_acc > 0.0 and best_val_acc < args.min_val_acc:
        raise RuntimeError(
            f"Router doğrulama kapısı GEÇEMEDİ: val_acc={best_val_acc:.4f} < {args.min_val_acc:.4f}"
        )
    return {"save_path": args.save_path, "best_val_acc": best_val_acc, "meta": meta}


def main(argv: Optional[Sequence[str]] = None) -> int:
    train_router(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
