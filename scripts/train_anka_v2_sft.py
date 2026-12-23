#!/usr/bin/env python3
"""Anka v2 — Faz 4a/4b Hedef-Maskeli SFT ve LoRA Eğitim Motoru.

Özellikler:
- `anka_v2_1b_best.pt` tabanından başlar.
- Saf hedef-maskeli Cross-Entropy: prompt ve <PAD> konumları -100 ile maskelenir;
  <OUTPUT> sonrasından </OUTPUT> ve <EOS>'a kadar tüm hedef tokenlar eksiksiz öğrenilir.
- İsteğe bağlı ön-eğitim tekrar (replay) karışımı (--replay-bin, --replay-ratio 0.15):
  felaket unutmasını (catastrophic forgetting) ve endüksiyon/PPL kaybını önler.
- Tam SFT (--lora-r 0) veya hafif LoRA adaptör (--lora-r 16 --lora-alpha 32) modu.
- Değerlendirme: SFT val_ce, isteğe bağlı 1B val_lm_ppl ve SFT <BELGE> alıntı probu.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.eval_anka_v2 import run_belge_quote_suite
from scripts.train_anka_v2 import (
    _build_optimizer,
    _clear_device_cache,
    _device_mem_gb,
    evaluate_val_loss,
    get_lr,
    resolve_amp_dtype,
    resolve_device,
    sample_batch,
)
from src.compiler.core import CrystalCompiler
from src.compiler.decompiler import MorphemeDecompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.anka_v2 import AnkaV2Model
from src.llm.anka_v2_lora import (
    DEFAULT_TARGET_MODULES,
    LoRAConfig,
    count_trainable_params,
    inject_lora,
    save_lora_adapter,
)
from src.llm.frozen_guard import check_frozen_save_path
from src.llm.prompt_contract import render_prompt
from src.llm.tokenizer import KristalTokenizer, Vocabulary


class NegativeUnlikelihoodDataset:
    """F2-B2 — Negatif ceza (w_neg) için reddedilen `(prompt, rejected)` örnekleri."""

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: KristalTokenizer,
        vocab: Vocabulary,
        block_size: int,
    ) -> None:
        self.pad_id = vocab.encode("<PAD>")
        self.block_size = int(block_size)
        eos_id = vocab.encode("<EOS>")
        bos_id = vocab.encode("<BOS>")
        out_close = vocab.encode("</OUTPUT>")
        self.samples: List[Tuple[List[int], int]] = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                prompt = str(row.get("prompt") or row.get("instruction") or "").strip()
                rejected = str(row.get("rejected") or "").strip()
                if not prompt or not rejected:
                    continue
                p_ids = tokenizer.encode(render_prompt(prompt, ""))
                if p_ids and p_ids[-1] == eos_id:
                    p_ids = p_ids[:-1]
                r_ids = tokenizer.encode(rejected)
                if r_ids and r_ids[0] == bos_id:
                    r_ids = r_ids[1:]
                if r_ids and r_ids[-1] == eos_id:
                    r_ids = r_ids[:-1]
                r_ids = r_ids[:96] + [out_close, eos_id]
                seq = (p_ids + r_ids)[: self.block_size]
                if len(seq) >= len(p_ids) + 2:
                    self.samples.append((seq, len(p_ids)))
        if not self.samples:
            raise ValueError(f"Negatif veri setinde geçerli (prompt, rejected) bulunamadı: {jsonl_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def sample_batch(
        self,
        batch_size: int,
        rng: torch.Generator,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(0, len(self.samples), (batch_size,), generator=rng).tolist()
        seqs = [self.samples[i] for i in ix]
        max_len = max(len(s) for s, _ in seqs)
        batch_t = min(self.block_size, ((max(1, max_len - 1) + 7) // 8) * 8)
        x = torch.full((len(seqs), batch_t), self.pad_id, dtype=torch.long)
        y = torch.full((len(seqs), batch_t), -100, dtype=torch.long)
        for b, (seq, prompt_len) in enumerate(seqs):
            n_pred = min(len(seq) - 1, batch_t)
            x[b, :n_pred] = torch.tensor(seq[:n_pred], dtype=torch.long)
            y_row = torch.tensor(seq[1 : 1 + n_pred], dtype=torch.long)
            mask_end = max(0, min(prompt_len - 1, n_pred))
            if mask_end > 0:
                y_row[:mask_end] = -100
            y[b, :n_pred] = y_row
        return x.to(device), y.to(device)


def compute_unlikelihood_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Sınırlı Unlikelihood cezası: `-log(1 - p(y_bad))` (maskelenmemiş hedefler üzerinde)."""
    mask = targets != -100
    if not torch.any(mask):
        return logits.sum() * 0.0
    safe_y = torch.where(mask, targets, torch.zeros_like(targets))
    probs = F.softmax(logits.float(), dim=-1)
    p_bad = probs.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
    one_minus_p = torch.clamp(1.0 - p_bad, min=1e-5)
    loss = (-torch.log(one_minus_p) * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
    return loss


class IndexedSFTDataset:
    """prepare_anka_v2_sft.py çıktısını (tokens.bin + index.npy) sıfır-kopya okur."""

    def __init__(self, tokens_bin: str, index_npy: str, pad_id: int, block_size: int) -> None:
        self.tokens = np.memmap(tokens_bin, dtype=np.uint16, mode="r")
        self.index = np.load(index_npy)
        if self.index.ndim != 2 or self.index.shape[1] != 3:
            raise ValueError(f"Beklenmeyen SFT index şekli: {self.index.shape}")
        self.pad_id = int(pad_id)
        self.block_size = int(block_size)

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def build_batch(
        self,
        indices: Sequence[int],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seqs: List[Tuple[np.ndarray, int]] = []
        max_seq_len = 0
        for idx in indices:
            offset, prompt_len, total_len = (
                int(self.index[idx, 0]),
                int(self.index[idx, 1]),
                int(self.index[idx, 2]),
            )
            eff_len = min(total_len, self.block_size)
            seq = np.asarray(self.tokens[offset : offset + eff_len], dtype=np.int64)
            seqs.append((seq, prompt_len))
            if eff_len > max_seq_len:
                max_seq_len = eff_len

        # Tensor-core hizası için 8'in katına yuvarla, block_size'ı aşma
        raw_t = max(1, max_seq_len - 1)
        batch_t = min(self.block_size, ((raw_t + 7) // 8) * 8)

        bsz = len(seqs)
        x = torch.full((bsz, batch_t), self.pad_id, dtype=torch.long)
        y = torch.full((bsz, batch_t), -100, dtype=torch.long)

        for b, (seq, prompt_len) in enumerate(seqs):
            l = len(seq)
            if l < 2:
                continue
            n_pred = min(l - 1, batch_t)
            x[b, :n_pred] = torch.from_numpy(seq[:n_pred])
            y_row = torch.from_numpy(seq[1 : 1 + n_pred].copy())
            # Prompt tokenlarını maskele: y[t] = seq[t+1]; t+1 < prompt_len -> t < prompt_len - 1
            mask_end = max(0, min(prompt_len - 1, n_pred))
            if mask_end > 0:
                y_row[:mask_end] = -100
            y[b, :n_pred] = y_row

        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)

    def sample_batch(
        self,
        batch_size: int,
        rng: torch.Generator,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(0, len(self), (batch_size,), generator=rng).tolist()
        return self.build_batch(ix, device)


@torch.no_grad()
def evaluate_sft_val(
    model: AnkaV2Model,
    val_ds: IndexedSFTDataset,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    losses: List[float] = []
    n = len(val_ds)
    try:
        step_idx = 0
        for start in range(0, n, batch_size):
            if max_batches > 0 and step_idx >= max_batches:
                break
            batch_ids = list(range(start, min(n, start + batch_size)))
            x, y = val_ds.build_batch(batch_ids, device)
            if not torch.any(y != -100):
                continue
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(x, targets=y, ignore_index=-100)
            else:
                _, loss = model(x, targets=y, ignore_index=-100)
            if loss is not None and torch.isfinite(loss):
                losses.append(float(loss.item()))
            step_idx += 1
    finally:
        if was_training:
            model.train()
    mean_ce = float(sum(losses) / max(1, len(losses)))
    ppl = float(math.exp(min(20.0, mean_ce)))
    return {"val_sft_ce": mean_ce, "val_sft_ppl": ppl}


def _save_model_or_lora(
    model: AnkaV2Model,
    path: str,
    lora_cfg: Optional[LoRAConfig],
    meta: Dict[str, Any],
) -> None:
    if lora_cfg is not None:
        save_lora_adapter(model, lora_cfg, path, extra_meta=meta)
    else:
        model.save_checkpoint(path, extra_meta=meta)


def train_sft(args: argparse.Namespace) -> Dict[str, Any]:
    check_frozen_save_path(args.save_path, allow_frozen_write=args.allow_frozen_write)
    best_path = (
        args.save_path[:-3] + "_best.pt"
        if args.save_path.endswith(".pt")
        else args.save_path + "_best.pt"
    )
    check_frozen_save_path(best_path, allow_frozen_write=args.allow_frozen_write)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = resolve_device(args.device)
    amp_dtype, use_scaler = resolve_amp_dtype(args.dtype, device)

    vocab = Vocabulary()
    vocab.load(args.vocab, freeze=True)
    pad_id = vocab.encode("<PAD>")

    tokenizer: Optional[KristalTokenizer] = None
    decompiler: Optional[MorphemeDecompiler] = None
    if args.roots and os.path.exists(args.roots):
        lex = LexiconManager()
        lex.load_from_tsv(args.roots)
        graph = build_default_graph()
        compiler = CrystalCompiler(lex, graph, vocab=vocab)
        tokenizer = KristalTokenizer(
            compiler, vocab, literal_entity_mode=True, zero_oov_lower=True
        )
        decompiler = MorphemeDecompiler(compiler, vocab=vocab)

    model, init_meta = AnkaV2Model.load_checkpoint(args.init_from, device=device)
    block_size = model.config.block_size

    lora_cfg: Optional[LoRAConfig] = None
    if args.lora_r > 0:
        targets = tuple(
            t.strip() for t in args.lora_targets.split(",") if t.strip()
        ) or DEFAULT_TARGET_MODULES
        lora_cfg = LoRAConfig(
            r=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=targets,
        )
        replaced = inject_lora(model, lora_cfg, freeze_base=True)
        model.to(device)
        print(
            f"[SFT] LoRA aktif: r={lora_cfg.r}, alpha={lora_cfg.alpha}, "
            f"hedef_katman={len(replaced)}",
            flush=True,
        )

    if args.grad_checkpointing:
        model.set_gradient_checkpointing(True)

    train_ds = IndexedSFTDataset(
        os.path.join(args.sft_dir, "train_tokens.bin"),
        os.path.join(args.sft_dir, "train_index.npy"),
        pad_id=pad_id,
        block_size=block_size,
    )
    val_ds = IndexedSFTDataset(
        os.path.join(args.sft_dir, "val_tokens.bin"),
        os.path.join(args.sft_dir, "val_index.npy"),
        pad_id=pad_id,
        block_size=block_size,
    )

    replay_mem: Optional[np.memmap] = None
    if args.replay_bin and os.path.exists(args.replay_bin) and args.replay_ratio > 0.0:
        replay_mem = np.memmap(args.replay_bin, dtype=np.uint16, mode="r")

    val_lm_mem: Optional[np.memmap] = None
    if args.val_lm_bin and os.path.exists(args.val_lm_bin):
        val_lm_mem = np.memmap(args.val_lm_bin, dtype=np.uint16, mode="r")

    neg_ds: Optional[NegativeUnlikelihoodDataset] = None
    if args.neg_weight > 0.0:
        if not args.neg_jsonl or not os.path.exists(args.neg_jsonl):
            raise FileNotFoundError(
                f"--neg-weight={args.neg_weight} için --neg-jsonl zorunlu: {args.neg_jsonl!r}"
            )
        if tokenizer is None:
            raise ValueError("--neg-weight > 0 için --roots ve tokenizer gerekli.")
        neg_ds = NegativeUnlikelihoodDataset(args.neg_jsonl, tokenizer, vocab, block_size)
        print(
            f"[SFT] F2-B2 Negatif ceza aktif: w_neg={args.neg_weight} | "
            f"neg_ex={len(neg_ds):,} ({args.neg_jsonl})",
            flush=True,
        )

    param_counts = count_trainable_params(model)
    print(
        f"[SFT] Cihaz={device} | amp={amp_dtype} | scaler={use_scaler} | "
        f"init={args.init_from} | train_ex={len(train_ds):,} | val_ex={len(val_ds):,} | "
        f"replay_ratio={args.replay_ratio if replay_mem is not None else 0.0} | "
        f"eğitilebilir={param_counts['trainable']:,}/{param_counts['total_unique']:,}",
        flush=True,
    )

    optimizer = _build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, device=device)
    scaler: Optional[torch.amp.GradScaler] = (
        torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None
    )

    train_rng = torch.Generator().manual_seed(args.seed + 101)
    replay_rng = torch.Generator().manual_seed(args.seed + 202)
    neg_rng = torch.Generator().manual_seed(args.seed + 404)
    mix_rng = np.random.default_rng(args.seed + 303)

    history_path = args.save_path + ".history.jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)

    # Adım 0 başlangıç değerlendirmesi (öncesi çıpası)
    best_val_ce = float("inf")
    init_sft_val = evaluate_sft_val(
        model, val_ds, args.batch_size, args.eval_batches, device, amp_dtype
    )
    init_lm_val = (
        evaluate_val_loss(
            model, val_lm_mem, block_size, args.batch_size, min(40, args.eval_batches), device, amp_dtype
        )
        if val_lm_mem is not None
        else None
    )
    print(
        f"  [VAL @0] val_sft_ce={init_sft_val['val_sft_ce']:.4f} "
        f"(ppl={init_sft_val['val_sft_ppl']:.2f})"
        + (f" | val_lm_ppl={init_lm_val['val_ppl']:.2f}" if init_lm_val else ""),
        flush=True,
    )

    model.train()
    t_start = time.time()
    last_log_t = t_start
    last_log_ex = 0
    best_step = 0
    final_val: Dict[str, Any] = dict(init_sft_val)

    for step in range(1, args.steps + 1):
        lr_now = get_lr(step - 1, args.lr, args.min_lr, args.warmup_steps, args.steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_sft_loss = 0.0
        step_rep_loss = 0.0
        step_neg_loss = 0.0
        sft_micro = 0
        rep_micro = 0
        neg_micro = 0

        for _ in range(args.grad_accum):
            use_replay = (replay_mem is not None) and (mix_rng.random() < args.replay_ratio)
            if use_replay and replay_mem is not None:
                x, y = sample_batch(replay_mem, block_size, args.batch_size, replay_rng, device)
            else:
                x, y = train_ds.sample_batch(args.batch_size, train_rng, device)
                if not torch.any(y != -100):
                    continue

            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(x, targets=y, ignore_index=-100)
            else:
                _, loss = model(x, targets=y, ignore_index=-100)

            assert loss is not None
            scaled_loss = loss / float(args.grad_accum)
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            val_l = float(loss.item())
            if use_replay:
                step_rep_loss += val_l
                rep_micro += 1
            else:
                step_sft_loss += val_l
                sft_micro += 1

        if neg_ds is not None and args.neg_weight > 0.0:
            nx, ny = neg_ds.sample_batch(max(2, args.batch_size // 2), neg_rng, device)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    n_logits, _ = model(nx, targets=None)
                    n_loss = compute_unlikelihood_loss(n_logits, ny)
            else:
                n_logits, _ = model(nx, targets=None)
                n_loss = compute_unlikelihood_loss(n_logits, ny)
            weighted_neg = float(args.neg_weight) * n_loss
            if scaler is not None:
                scaler.scale(weighted_neg).backward()
            else:
                weighted_neg.backward()
            step_neg_loss += float(n_loss.item())
            neg_micro += 1

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        last_log_ex += args.batch_size * args.grad_accum

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            now = time.time()
            dt = max(1e-6, now - last_log_t)
            ex_s = last_log_ex / dt
            sft_avg = step_sft_loss / max(1, sft_micro) if sft_micro > 0 else float("nan")
            rep_avg = step_rep_loss / max(1, rep_micro) if rep_micro > 0 else float("nan")
            mem_gb = _device_mem_gb(device)
            rem_min = ((now - t_start) / step) * (args.steps - step) / 60.0
            rep_str = f" | rep={rep_avg:.4f}" if rep_micro > 0 else ""
            neg_str = f" | neg={step_neg_loss/neg_micro:.4f}" if neg_micro > 0 else ""
            print(
                f"[SFT {step:5d}/{args.steps}] sft_loss={sft_avg:.4f}{rep_str}{neg_str} | "
                f"lr={lr_now:.2e} | {ex_s:.1f} ex/s | mem={mem_gb:.2f}GB | ETA={rem_min:.1f}dk",
                flush=True,
            )
            last_log_t = now
            last_log_ex = 0

        if step % args.eval_every == 0 or step == args.steps:
            sft_val = evaluate_sft_val(
                model, val_ds, args.batch_size, args.eval_batches, device, amp_dtype
            )
            lm_val = (
                evaluate_val_loss(
                    model,
                    val_lm_mem,
                    block_size,
                    args.batch_size,
                    min(40, args.eval_batches),
                    device,
                    amp_dtype,
                )
                if val_lm_mem is not None
                else None
            )
            belge_probe: Optional[Dict[str, Any]] = None
            if args.run_probes and tokenizer is not None and decompiler is not None:
                belge_suite = run_belge_quote_suite(
                    model, vocab, tokenizer, decompiler, device, max_new_tokens=40
                )
                belge_probe = {
                    "mean_sft_4gram_overlap": belge_suite["mean_sft_4gram_overlap"],
                    "mean_sft_fact_hit_rate": belge_suite["mean_sft_fact_hit_rate"],
                    "mean_pretrain_4gram_overlap": belge_suite["mean_pretrain_4gram_overlap"],
                }

            final_val = dict(sft_val)
            if lm_val:
                final_val.update({"val_lm_ce": lm_val["val_ce"], "val_lm_ppl": lm_val["val_ppl"]})
            if belge_probe:
                final_val["belge_probe"] = belge_probe

            print(
                f"  [VAL @{step}] val_sft_ce={sft_val['val_sft_ce']:.4f} "
                f"(ppl={sft_val['val_sft_ppl']:.2f})"
                + (f" | val_lm_ppl={lm_val['val_ppl']:.2f}" if lm_val else "")
                + (
                    f" | rag_sft_4g={belge_probe['mean_sft_4gram_overlap']:.4f} "
                    f"fact={belge_probe['mean_sft_fact_hit_rate']:.2f}"
                    if belge_probe
                    else ""
                ),
                flush=True,
            )

            rec = {
                "step": step,
                "lr": lr_now,
                "val_sft_ce": round(sft_val["val_sft_ce"], 4),
                "val_sft_ppl": round(sft_val["val_sft_ppl"], 4),
                "val_lm_ppl": round(lm_val["val_ppl"], 4) if lm_val else None,
                "belge_probe": belge_probe,
                "elapsed_sec": round(time.time() - t_start, 2),
            }
            with open(history_path, "a", encoding="utf-8") as hf:
                hf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            meta_now = {
                "stage": "anka_v2_sft" if lora_cfg is None else "anka_v2_lora_sft",
                "step": step,
                "init_from": args.init_from,
                "sft_dir": args.sft_dir,
                "replay_ratio": args.replay_ratio if replay_mem is not None else 0.0,
                "val_sft_ce": sft_val["val_sft_ce"],
                "val_lm_ppl": lm_val["val_ppl"] if lm_val else None,
                "init_meta": init_meta,
            }
            if sft_val["val_sft_ce"] < best_val_ce:
                best_val_ce = sft_val["val_sft_ce"]
                best_step = step
                _save_model_or_lora(model, best_path, lora_cfg, meta_now)

            if step % args.save_every == 0 or step == args.steps:
                _save_model_or_lora(model, args.save_path, lora_cfg, meta_now)
            _clear_device_cache(device)

    elapsed = time.time() - t_start
    summary = {
        "save_path": args.save_path,
        "best_path": best_path,
        "lora": lora_cfg.to_dict() if lora_cfg is not None else None,
        "steps": args.steps,
        "best_step": best_step,
        "best_val_sft_ce": round(best_val_ce, 4),
        "final_val": final_val,
        "elapsed_sec": round(elapsed, 2),
    }
    print(f"[SFT] TAMAM ({elapsed/60:.1f} dk) | best_val_sft_ce={best_val_ce:.4f} (@{best_step})", flush=True)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anka v2 hedef-maskeli SFT & LoRA eğitim motoru")
    p.add_argument("--init-from", required=True, help="Taban AnkaV2 checkpoint (örn. anka_v2_1b_best.pt)")
    p.add_argument("--sft-dir", required=True, help="prepare_anka_v2_sft.py çıktı dizini")
    p.add_argument("--save-path", required=True, help="Kaydedilecek .pt yolu (tam veya LoRA)")
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--replay-bin", default="data/anka_v2/full_1b/train.bin")
    p.add_argument("--replay-ratio", type=float, default=0.15)
    p.add_argument("--val-lm-bin", default="data/anka_v2/full_1b/val.bin")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--min-lr", type=float, default=3e-6)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=400)
    p.add_argument("--eval-batches", type=int, default=40)
    p.add_argument("--run-probes", action="store_true")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--lora-r", type=int, default=0, help=">0 ise LoRA adaptör modu aktifleşir")
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument(
        "--lora-targets",
        default=",".join(DEFAULT_TARGET_MODULES),
        help="Virgülle ayrılmış hedef Linear adları",
    )
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--neg-weight", type=float, default=0.0, help="F2-B2 negatif unlikelihood ceza ağırlığı (varsayılan 0.0)")
    p.add_argument("--neg-jsonl", default="", help="Negatif (prompt, rejected) JSONL yolu (--neg-weight > 0 iken)")
    p.add_argument("--allow-frozen-write", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    train_sft(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
