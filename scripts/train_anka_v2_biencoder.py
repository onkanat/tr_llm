#!/usr/bin/env python3
"""Anka v2.2 — Faz 4: Yerel Morfolojik Bi-Encoder Contrastive (InfoNCE) Eğitim Betiği.

Donmuş `AnkaV2Model` üzerine 9,7 MB `"retriever"` LoRA + 2,3 MB morfem-ağırlıklı
havuzlama başlığını simetrik InfoNCE (MultipleNegativesRanking) kaybıyla eğitir;
doğrulama setinde Recall@1 / Recall@3 / MRR@10 ölçerek en iyi adaptörü kaydeder.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.index_semantic_qdrant import parse_jsonl_knowledge_cards, parse_legal_articles
from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.anka_v2 import AnkaV2Model
from src.llm.anka_v2_lora import LoRAConfig, inject_lora
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from src.rag.anka_v2_biencoder import AnkaV2BiEncoder, symmetric_infonce_loss


def build_training_pairs(
    legal_dir: Optional[str],
    jsonl_paths: Sequence[str],
    pair_jsonl: Optional[str] = None,
    max_legal: int = 3000,
    max_per_jsonl: int = 2500,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """Kanun maddeleri ve alan JSONL kartlarından `(query, positive_passage)` çiftleri kurar."""
    rng = random.Random(seed)
    pairs: List[Tuple[str, str]] = []

    if pair_jsonl and os.path.isfile(pair_jsonl):
        with open(pair_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                q = str(row.get("query") or row.get("soru") or row.get("input") or "").strip()
                p = str(row.get("passage") or row.get("doc") or row.get("output") or "").strip()
                if q and p:
                    pairs.append((q, p))

    if legal_dir and os.path.isdir(legal_dir):
        arts = parse_legal_articles(legal_dir)
        rng.shuffle(arts)
        for art in arts[:max_legal]:
            law_no = art["law_no"]
            law_name = art["law_name"]
            madde = art["madde"]
            text = art["text"]
            # İki doğal hukuk sorgu şablonu: hem açık madde hem konu-özeti
            first_sent = text.split(".", 1)[0][:140]
            q1 = f"{law_no} sayılı {law_name} {madde} hükmü nedir?"
            pairs.append((q1, text))
            if len(first_sent) > 35:
                q2 = f"{law_name} kapsamında {first_sent}"
                pairs.append((q2, text))

    for jp in jsonl_paths:
        if not os.path.isfile(jp):
            continue
        cards = parse_jsonl_knowledge_cards([jp], domain=os.path.basename(jp), max_cards=max_per_jsonl)
        for c in cards:
            full = c["text"]
            if " — " in full:
                q, _ = full.split(" — ", 1)
                q = q.strip()
                if len(q) >= 6:
                    pairs.append((q, full))

    rng.shuffle(pairs)
    return pairs


@torch.no_grad()
def evaluate_retrieval_metrics(
    encoder: AnkaV2BiEncoder,
    val_pairs: Sequence[Tuple[str, str]],
    batch_size: int = 32,
) -> Dict[str, float]:
    if not val_pairs:
        return {"recall@1": 0.0, "recall@3": 0.0, "mrr@10": 0.0, "count": 0}
    queries = [q for q, _ in val_pairs]
    passages = [p for _, p in val_pairs]
    was_model_train = encoder.model.training
    was_pool_train = encoder.pooling.training
    encoder.model.eval()
    encoder.pooling.eval()
    q_list: List[torch.Tensor] = []
    try:
        for start in range(0, len(queries), max(1, batch_size)):
            chunk = queries[start : start + batch_size]
            qx, qm = encoder._tokenize_batch(chunk, mode="query")
            q_list.append(encoder.forward_tokens(qx, qm).cpu().float())
    finally:
        if was_model_train:
            encoder.model.train()
        if was_pool_train:
            encoder.pooling.train()
    q_vecs = torch.cat(q_list, dim=0)
    p_vecs = torch.tensor(
        encoder.encode_passages(passages, batch_size=batch_size), dtype=torch.float32
    )
    sim = q_vecs @ p_vecs.T  # (N, N)
    n = sim.size(0)
    r1 = 0
    r3 = 0
    mrr10 = 0.0
    ranks = torch.argsort(sim, dim=-1, descending=True)
    for i in range(n):
        row = ranks[i].tolist()
        pos = row.index(i)
        if pos == 0:
            r1 += 1
        if pos < 3:
            r3 += 1
        if pos < 10:
            mrr10 += 1.0 / float(pos + 1)
    return {
        "recall@1": round(r1 / float(n), 4),
        "recall@3": round(r3 / float(n), 4),
        "mrr@10": round(mrr10 / float(n), 4),
        "count": n,
    }


def split_pairs_by_passage(
    pairs: Sequence[Tuple[str, str]],
    val_size: int,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Aynı pasajın hem eğitimde hem doğrulamada yer almasını önleyen sızıntısız bölme."""
    groups: Dict[str, List[Tuple[str, str]]] = {}
    for q, p in pairs:
        groups.setdefault(p, []).append((q, p))
    unique_passages = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(unique_passages)

    target_val = min(val_size, max(2, len(unique_passages) // 8))
    val_passages = set(unique_passages[:target_val])
    val_pairs: List[Tuple[str, str]] = []
    train_pairs: List[Tuple[str, str]] = []
    for p in unique_passages:
        if p in val_passages:
            # Her doğrulama pasajı için tek sorgu alarak 1-1 retrieval kıyasını temiz tutar
            val_pairs.append(groups[p][0])
        else:
            train_pairs.extend(groups[p])
    if len(train_pairs) < 2:
        train_pairs = list(pairs)
    rng.shuffle(train_pairs)
    return train_pairs, val_pairs


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anka v2 Morfolojik Bi-Encoder InfoNCE eğitimi")
    p.add_argument("--checkpoint", required=True, help="Donmuş AnkaV2 taban checkpoint")
    p.add_argument("--save-path", default="data/anka_v2/anka_v2_biencoder_lora_best.pt")
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--legal-dir", default="data/legal_korpus")
    p.add_argument("--jsonl", action="append", default=[])
    p.add_argument("--pair-jsonl", default=None)
    p.add_argument("--max-legal", type=int, default=3000)
    p.add_argument("--max-per-jsonl", type=int, default=2500)
    p.add_argument("--val-size", type=int, default=256)
    p.add_argument("--val-out", default=None, help="Sızıntısız doğrulama çiftlerini JSONL olarak kaydet")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--grad-checkpoint", action="store_true", help="CUDA VRAM koruması için gradient checkpointing")
    p.add_argument("--no-amp", action="store_true", help="CUDA FP16 AMP devre dışı bırak")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def train_biencoder(args: argparse.Namespace) -> Dict[str, Any]:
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

    jsonls = list(args.jsonl)
    if not jsonls and not args.pair_jsonl:
        for cand in (
            "data/pedagogy/marangoz_canonical_sft.jsonl",
            "data/pedagogy/bahcivan_arena.jsonl",
            "data/pedagogy/tr_genel_bilgi_v1.jsonl",
            "data/pedagogy/high_school_foundation_dataset.jsonl",
        ):
            if os.path.isfile(cand):
                jsonls.append(cand)

    pairs = build_training_pairs(
        legal_dir=args.legal_dir if (args.legal_dir and not args.pair_jsonl) else None,
        jsonl_paths=jsonls,
        pair_jsonl=args.pair_jsonl,
        max_legal=args.max_legal,
        max_per_jsonl=args.max_per_jsonl,
        seed=args.seed,
    )
    if len(pairs) < 4:
        raise RuntimeError(f"Bi-Encoder eğitimi için yetersiz çift: {len(pairs)}")

    train_pairs, val_pairs = split_pairs_by_passage(pairs, val_size=args.val_size, seed=args.seed)
    if args.val_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.val_out)), exist_ok=True)
        with open(args.val_out, "w", encoding="utf-8") as vf:
            for q, p_txt in val_pairs:
                vf.write(json.dumps({"query": q, "passage": p_txt}, ensure_ascii=False) + "\n")

    model, _ = AnkaV2Model.load_checkpoint(args.checkpoint, device=device)
    lora_cfg = LoRAConfig(r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
    inject_lora(model, lora_cfg, freeze_base=True)
    if args.grad_checkpoint or device.type == "cuda":
        model.gradient_checkpointing = True
    model.to(device)

    encoder = AnkaV2BiEncoder(
        model=model,
        tokenizer=tokenizer,
        vocab=vocab,
        lora_config=lora_cfg,
        max_length=args.max_length,
        device=device,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(
        encoder.pooling.parameters()
    )
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    rng = random.Random(args.seed + 1)
    best_mrr = -1.0
    losses: List[float] = []
    t0 = time.time()

    for step in range(1, args.steps + 1):
        # Cosine LR
        progress = float(step - 1) / float(max(1, args.steps - 1))
        cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        encoder.model.train()
        encoder.pooling.train()
        batch = [rng.choice(train_pairs) for _ in range(min(args.batch_size, len(train_pairs)))]
        qs = [q for q, _ in batch]
        ps = [p for _, p in batch]

        qx, qm = encoder._tokenize_batch(qs, mode="query")
        px, pm = encoder._tokenize_batch(ps, mode="passage")
        opt.zero_grad(set_to_none=True)
        if use_amp and scaler is not None:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                qv = encoder.forward_tokens(qx, qm)
                pv = encoder.forward_tokens(px, pm)
                loss = symmetric_infonce_loss(qv, pv, temperature=args.temperature)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            qv = encoder.forward_tokens(qx, qm)
            pv = encoder.forward_tokens(px, pm)
            loss = symmetric_infonce_loss(qv, pv, temperature=args.temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
        losses.append(float(loss.item()))

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_retrieval_metrics(encoder, val_pairs, batch_size=args.batch_size)
            print(
                f"[BIENCODER] step={step}/{args.steps} loss={loss.item():.4f} "
                f"R@1={metrics['recall@1']:.4f} R@3={metrics['recall@3']:.4f} "
                f"MRR@10={metrics['mrr@10']:.4f}",
                flush=True,
            )
            if metrics["mrr@10"] >= best_mrr:
                best_mrr = metrics["mrr@10"]
                encoder.save_adapter(
                    args.save_path,
                    extra_meta={
                        "base_checkpoint": args.checkpoint,
                        "step": step,
                        "train_pairs": len(train_pairs),
                        "val_pairs": len(val_pairs),
                        "val_metrics": metrics,
                        "morph_gate": round(float(torch.sigmoid(encoder.pooling.morph_logit).item()), 4),
                    },
                )

    return {
        "save_path": args.save_path,
        "best_mrr10": best_mrr,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "duration_sec": round(time.time() - t0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    train_biencoder(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
