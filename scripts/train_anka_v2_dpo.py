#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/train_anka_v2_dpo.py

Anka v2 — Sıfır-Ek-VRAM Referanslı LoRA-DPO (+ Merge) Hizalama Eğitim Motoru.

Özellikler:
- `AnkaV2Model` (110,39M) tabanını tek kopya olarak yükler (422 MB) ve üstüne
  `LoRA (r=16, alpha=32)` (~9,7 MB) enjekte eder.
- Referans model log-olasılıkları (`ref_logp`) aynı omurgada tüm `LoRALinear`
  katmanlarının ölçeği geçici `0.0` yapılarak `torch.no_grad()` içinde hesaplanır:
  ikinci bir 422 MB referans modeli gerektirmez (< 2,2 GiB VRAM -> RTX 3050 GPU 0'da
  `strata-qwen4-2080ti.service` durdurulmadan rahatça çalışır).
- Kanonik Anka v2 zarfı hizalaması: `prepare_refusal_dpo.py` çıktısındaki
  `[BOS, <INSTRUCTION>, ..., </INSTRUCTION>, <OUTPUT>]` başlığını `--canonical-envelope`
  (varsayılan: açık) ile `render_prompt()` sözleşmesine
  (`[BOS, <INSTRUCTION>, ..., </INSTRUCTION>, <INPUT>, </INPUT>, <OUTPUT>]`) otomatik hizalar.
- DPO kaybına ek olarak ayarlanabilir `--sft-weight` (varsayılan `0.15`) chosen NLL
  çıpası ekler: 110M modelde olasılık kaymasını (likelihood displacement) ve aşırı reti önler.
- En iyi doğrulama marjı/kaybına göre LoRA ağırlıklarını kaydeder ve `--save-merged`
  verilmişse tabana birleştirip (merge) tam `AnkaV2Model` checkpoint olarak yazar.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.llm.anka_v2 import AnkaV2Model
from src.llm.anka_v2_lora import (
    LoRAConfig,
    LoRALinear,
    count_trainable_params,
    inject_lora,
    lora_state_dict,
    merge_lora,
    save_lora_adapter,
)
from src.llm.frozen_guard import check_frozen_save_path
from src.llm.tokenizer import Vocabulary


@contextlib.contextmanager
def disable_lora(model: AnkaV2Model) -> Iterator[None]:
    """Geçici olarak tüm LoRA katkısını 0'a indirir (bit-birebir referans omurga)."""
    saved: List[Tuple[LoRALinear, float]] = []
    was_training = model.training
    model.eval()
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            saved.append((mod, mod.scaling))
            mod.scaling = 0.0
    try:
        yield
    finally:
        for mod, sc in saved:
            mod.scaling = sc
        if was_training:
            model.train()


def _canonicalize_prompt_ids(
    prompt_ids: List[int],
    inst_end_id: int,
    input_start_id: int,
    input_end_id: int,
    output_start_id: int,
) -> List[int]:
    """[... </INSTRUCTION> <OUTPUT>] -> [... </INSTRUCTION> <INPUT> </INPUT> <OUTPUT>]."""
    if input_start_id in prompt_ids:
        return list(prompt_ids)
    if len(prompt_ids) >= 2 and prompt_ids[-2] == inst_end_id and prompt_ids[-1] == output_start_id:
        return prompt_ids[:-1] + [input_start_id, input_end_id, output_start_id]
    return list(prompt_ids)


def _seq_logp_and_nll(
    model: AnkaV2Model,
    prompt_ids: List[int],
    resp_ids: List[int],
    block_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    length_norm: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Yalnız yanıt tokenları üzerinde log-olasılık toplamı (veya ort.) ile NLL döner."""
    full = prompt_ids + resp_ids
    if len(full) > block_size:
        # Prompt'u mümkün olduğunca koru, yanıtı kırpma sınırına sığdır
        full = full[:block_size]
    prompt_len = min(len(prompt_ids), len(full) - 1)
    if prompt_len < 1 or len(full) - prompt_len < 1:
        zero = torch.tensor(0.0, device=device)
        return zero, zero

    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)

    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        logits, _ = model(x)

    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_logps = torch.gather(log_probs, dim=-1, index=y.unsqueeze(-1)).squeeze(-1)[0]
    resp_logps = tok_logps[prompt_len - 1 :]
    mean_nll = -resp_logps.mean()
    score = resp_logps.mean() if length_norm else resp_logps.sum()
    return score, mean_nll


def _resolve_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_amp_dtype(device: torch.device, req: str) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if req == "bf16":
        return torch.bfloat16
    if req == "fp16":
        return torch.float16
    if req == "fp32":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


@torch.no_grad()
def evaluate_dpo(
    model: AnkaV2Model,
    val_pairs: List[Dict[str, Any]],
    block_size: int,
    beta: float,
    device: torch.device,
    amp_dtype: torch.dtype,
    length_norm: bool,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    losses: List[float] = []
    margins: List[float] = []
    chosen_nlls: List[float] = []
    wins = 0

    for item in val_pairs:
        pi_c, c_nll = _seq_logp_and_nll(
            model, item["prompt_ids"], item["chosen_ids"], block_size, device, amp_dtype, length_norm
        )
        pi_r, _ = _seq_logp_and_nll(
            model, item["prompt_ids"], item["rejected_ids"], block_size, device, amp_dtype, length_norm
        )
        margin = (pi_c - item["ref_c"]) - (pi_r - item["ref_r"])
        loss = -F.logsigmoid(beta * margin)
        losses.append(float(loss.item()))
        margins.append(float(margin.item()))
        chosen_nlls.append(float(c_nll.item()))
        if float(margin.item()) > 0.0:
            wins += 1

    if was_training:
        model.train()
    n = max(1, len(val_pairs))
    return {
        "val_dpo_loss": sum(losses) / n,
        "val_margin": sum(margins) / n,
        "val_acc": wins / float(n),
        "val_chosen_nll": sum(chosen_nlls) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Anka v2 Sıfır-Ek-VRAM LoRA-DPO + Merge Eğitimi")
    parser.add_argument("--init-from", required=True, help="Taban Anka v2 SFT checkpoint")
    parser.add_argument(
        "--init-lora",
        default="",
        help="Mevcut domain LoRA checkpoint'inden devam et (π_ref = taban + init_lora)",
    )
    parser.add_argument("--dpo-jsonl", default="data/pedagogy/refusal_dpo_tokenized.jsonl")
    parser.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    parser.add_argument("--save-lora", default="data/anka_v2/anka_v2_dpo_lora.pt")
    parser.add_argument("--save-merged", default="data/anka_v2/anka_v2_sft_v3_dpo_best.pt")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--sft-weight", type=float, default=0.15, help="Chosen NLL düzenlileştirme ağırlığı")
    parser.add_argument("--sft-warmup-epochs", type=int, default=0, help="DPO öncesi chosen-NLL ısınma epoch sayısı (π_ref kalibrasyonu)")
    parser.add_argument("--length-norm", action="store_true", help="Yanıt log-olasılıklarını uzunlukla normalize et")
    parser.add_argument("--no-canonical-envelope", action="store_true")
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--allow-frozen-write", action="store_true")
    args = parser.parse_args()

    check_frozen_save_path(args.save_lora, allow_frozen_write=args.allow_frozen_write)
    if args.save_merged:
        check_frozen_save_path(args.save_merged, allow_frozen_write=args.allow_frozen_write)

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = _resolve_device(args.device)
    amp_dtype = _resolve_amp_dtype(device, args.dtype)

    vocab = Vocabulary()
    vocab.load(args.vocab, freeze=True)
    inst_end_id = vocab.encode("</INSTRUCTION>")
    input_start_id = vocab.encode("<INPUT>")
    input_end_id = vocab.encode("</INPUT>")
    output_start_id = vocab.encode("<OUTPUT>")

    raw_rows: List[Dict[str, Any]] = []
    with open(args.dpo_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            d = json.loads(s)
            p_ids = list(d["prompt_ids"])
            if not args.no_canonical_envelope:
                p_ids = _canonicalize_prompt_ids(
                    p_ids, inst_end_id, input_start_id, input_end_id, output_start_id
                )
            raw_rows.append(
                {
                    "prompt_ids": p_ids,
                    "chosen_ids": list(d["chosen_ids"]),
                    "rejected_ids": list(d["rejected_ids"]),
                }
            )

    if len(raw_rows) < 10:
        raise ValueError(f"DPO veri seti çok küçük: {len(raw_rows)}")

    rng.shuffle(raw_rows)
    n_val = max(10, int(round(len(raw_rows) * args.val_ratio)))
    val_rows = raw_rows[:n_val]
    train_rows = raw_rows[n_val:]

    print(
        f"[Anka v2 DPO] Model yükleniyor: {args.init_from} | cihaz={device} | amp={amp_dtype} | "
        f"train={len(train_rows)}, val={len(val_rows)}"
    )
    model, base_meta = AnkaV2Model.load_checkpoint(args.init_from, device=device)
    block_size = int(getattr(model.config, "block_size", 512))

    if args.init_lora:
        init_payload = torch.load(args.init_lora, map_location="cpu", weights_only=False)
        if not isinstance(init_payload, dict) or init_payload.get("arch") != "anka_v2_lora":
            raise ValueError(f"Geçersiz init LoRA checkpoint biçimi: {args.init_lora}")
        lora_cfg = LoRAConfig.from_dict(init_payload["lora_config"])
        inject_lora(model, lora_cfg, freeze_base=True)
        model.load_state_dict(init_payload["lora_state_dict"], strict=False)
        model.to(device)
        print(f"[Anka v2 DPO] Mevcut LoRA yüklendi (π_ref=taban+init_lora): {args.init_lora}")
    else:
        lora_cfg = LoRAConfig(r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
        inject_lora(model, lora_cfg, freeze_base=True)
    pstats = count_trainable_params(model)
    print(
        f"[Anka v2 DPO] LoRA aktif (r={lora_cfg.r}, alpha={lora_cfg.alpha}) | "
        f"eğitilebilir={pstats['trainable']:,} / {pstats['total_unique']:,}"
    )

    # Opsiyonel SFT ısınma (chosen-NLL): π_ref'i ilke-öncelikli & benign ikiz formatına oturtur
    if args.sft_warmup_epochs > 0:
        t_warm = time.time()
        warm_params = [p for p in model.parameters() if p.requires_grad]
        warm_opt = torch.optim.AdamW(warm_params, lr=args.lr, weight_decay=args.weight_decay)
        for we in range(1, args.sft_warmup_epochs + 1):
            model.train()
            rng.shuffle(train_rows)
            warm_opt.zero_grad(set_to_none=True)
            w_loss_sum = 0.0
            for idx, item in enumerate(train_rows, start=1):
                _, c_nll = _seq_logp_and_nll(
                    model, item["prompt_ids"], item["chosen_ids"], block_size, device, amp_dtype, args.length_norm
                )
                (c_nll / float(args.grad_accum)).backward()
                w_loss_sum += float(c_nll.item())
                if (idx % args.grad_accum == 0) or (idx == len(train_rows)):
                    torch.nn.utils.clip_grad_norm_(warm_params, 1.0)
                    warm_opt.step()
                    warm_opt.zero_grad(set_to_none=True)
            print(
                f"[SFT Warmup {we}/{args.sft_warmup_epochs}] tr_chosen_nll={w_loss_sum / max(1, len(train_rows)):.4f}"
            )
        print(f"[Anka v2 DPO] SFT ısınma tamamlandı ({time.time() - t_warm:.1f}s); π_ref bu noktadan sabitleniyor.")

    # Referans log-olasılıklarını 1 kez baştan önbelleğe al (sıfır ek VRAM + 2x hızlı eğitim!)
    t_ref = time.time()
    model.eval()
    ref_ctx = torch.no_grad()
    with ref_ctx:
        if args.sft_warmup_epochs == 0 and not args.init_lora:
            with disable_lora(model):
                for item in train_rows + val_rows:
                    ref_c, _ = _seq_logp_and_nll(
                        model, item["prompt_ids"], item["chosen_ids"], block_size, device, amp_dtype, args.length_norm
                    )
                    ref_r, _ = _seq_logp_and_nll(
                        model, item["prompt_ids"], item["rejected_ids"], block_size, device, amp_dtype, args.length_norm
                    )
                    item["ref_c"] = float(ref_c.item())
                    item["ref_r"] = float(ref_r.item())
        else:
            for item in train_rows + val_rows:
                ref_c, _ = _seq_logp_and_nll(
                    model, item["prompt_ids"], item["chosen_ids"], block_size, device, amp_dtype, args.length_norm
                )
                ref_r, _ = _seq_logp_and_nll(
                    model, item["prompt_ids"], item["rejected_ids"], block_size, device, amp_dtype, args.length_norm
                )
                item["ref_c"] = float(ref_c.item())
                item["ref_r"] = float(ref_r.item())
    print(f"[Anka v2 DPO] {len(raw_rows)} çift için referans logp önbelleği hazırlandı ({time.time() - t_ref:.1f}s).")

    # Başlangıç (epoch 0) doğrulaması
    init_val = evaluate_dpo(model, val_rows, block_size, args.beta, device, amp_dtype, args.length_norm)
    print(
        f"[Epoch 0] val_dpo_loss={init_val['val_dpo_loss']:.4f} | "
        f"val_margin={init_val['val_margin']:.4f} | val_acc={init_val['val_acc']:.4f} | "
        f"val_chosen_nll={init_val['val_chosen_nll']:.4f}"
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_opt_steps = max(1, math.ceil(len(train_rows) / args.grad_accum) * args.epochs)
    warmup_steps = max(2, total_opt_steps // 10)
    opt_step = 0

    best_val_loss = float("inf")
    best_lora_state: Optional[Dict[str, torch.Tensor]] = None
    best_metrics: Dict[str, float] = dict(init_val)
    history: List[Dict[str, Any]] = [{"epoch": 0, **init_val}]

    t_train = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_rows)
        optimizer.zero_grad(set_to_none=True)

        ep_dpo = 0.0
        ep_nll = 0.0
        ep_margin = 0.0
        ep_wins = 0

        for idx, item in enumerate(train_rows, start=1):
            pi_c, c_nll = _seq_logp_and_nll(
                model, item["prompt_ids"], item["chosen_ids"], block_size, device, amp_dtype, args.length_norm
            )
            pi_r, _ = _seq_logp_and_nll(
                model, item["prompt_ids"], item["rejected_ids"], block_size, device, amp_dtype, args.length_norm
            )
            margin = (pi_c - item["ref_c"]) - (pi_r - item["ref_r"])
            dpo_loss = -F.logsigmoid(args.beta * margin)
            total_loss = dpo_loss + args.sft_weight * c_nll

            (total_loss / float(args.grad_accum)).backward()

            ep_dpo += float(dpo_loss.item())
            ep_nll += float(c_nll.item())
            ep_margin += float(margin.item())
            if float(margin.item()) > 0.0:
                ep_wins += 1

            if idx % args.grad_accum == 0 or idx == len(train_rows):
                opt_step += 1
                if opt_step <= warmup_steps:
                    lr = args.lr * (opt_step / float(warmup_steps))
                else:
                    prog = (opt_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
                    lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        val_m = evaluate_dpo(model, val_rows, block_size, args.beta, device, amp_dtype, args.length_norm)
        n_tr = float(len(train_rows))
        rec = {
            "epoch": epoch,
            "train_dpo_loss": round(ep_dpo / n_tr, 4),
            "train_chosen_nll": round(ep_nll / n_tr, 4),
            "train_margin": round(ep_margin / n_tr, 4),
            "train_acc": round(ep_wins / n_tr, 4),
            **{k: round(v, 4) for k, v in val_m.items()},
        }
        history.append(rec)
        print(
            f"[Epoch {epoch}/{args.epochs}] "
            f"tr_dpo={rec['train_dpo_loss']:.4f} tr_acc={rec['train_acc']:.3f} tr_margin={rec['train_margin']:.3f} | "
            f"val_dpo={rec['val_dpo_loss']:.4f} val_acc={rec['val_acc']:.3f} val_margin={rec['val_margin']:.3f} "
            f"val_nll={rec['val_chosen_nll']:.4f}"
        )

        if val_m["val_dpo_loss"] < best_val_loss:
            best_val_loss = val_m["val_dpo_loss"]
            best_lora_state = lora_state_dict(model)
            best_metrics = dict(val_m)

    # En iyi LoRA ağırlıklarını geri yükle
    if best_lora_state is not None:
        model.load_state_dict(best_lora_state, strict=False)

    meta = {
        "stage": "anka_v2_refusal_dpo",
        "init_from": args.init_from,
        "init_lora": args.init_lora or None,
        "dpo_jsonl": args.dpo_jsonl,
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "beta": args.beta,
        "sft_weight": args.sft_weight,
        "length_norm": args.length_norm,
        "epochs": args.epochs,
        "best_metrics": best_metrics,
        "elapsed_sec": round(time.time() - t_train, 2),
        "history": history,
    }
    save_lora_adapter(model, lora_cfg, args.save_lora, extra_meta=meta)
    print(f"[Anka v2 DPO] En iyi LoRA adaptörü kaydedildi: {args.save_lora}")

    if args.save_merged:
        n_merged = merge_lora(model)
        merged_meta = dict(base_meta) if isinstance(base_meta, dict) else {}
        merged_meta["dpo"] = meta
        model.save_checkpoint(args.save_merged, extra_meta=merged_meta)
        print(f"[Anka v2 DPO] {n_merged} LoRA katmanı birleştirilip tam model kaydedildi: {args.save_merged}")


if __name__ == "__main__":
    main()
