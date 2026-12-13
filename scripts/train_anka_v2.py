#!/usr/bin/env python3
"""Anka v2 — CUDA (RTX 2080 Ti FP16 AMP) / MPS / CPU Eğitim Motoru ve Endüksiyon Probu."""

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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.compiler.core import CrystalCompiler
from src.compiler.decompiler import MorphemeDecompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.anka_v2 import AnkaV2Config, AnkaV2Model
from src.llm.frozen_guard import check_frozen_save_path
from src.llm.tokenizer import KristalTokenizer, Vocabulary


def resolve_device(device_arg: str) -> torch.device:
    req = (device_arg or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if req == "cpu":
        return torch.device("cpu")

    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"DURDURULDU: --device {device_arg} istendi ama CUDA kullanılamıyor "
                f"(cuda_available={torch.cuda.is_available()})."
            )
        if ":" in req:
            idx = int(req.split(":", 1)[1])
            if idx >= torch.cuda.device_count():
                raise RuntimeError(
                    f"DURDURULDU: --device {device_arg} istendi ama GPU sayısı {torch.cuda.device_count()}."
                )
        return torch.device(req)

    if req == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                f"DURDURULDU: --device mps istendi ama MPS kullanılamıyor "
                f"(mps_available={torch.backends.mps.is_available()})."
            )
        return torch.device("mps")

    raise ValueError(f"Desteklenmeyen cihaz: {device_arg}")


def resolve_amp_dtype(
    dtype_arg: str, device: torch.device
) -> Tuple[Optional[torch.dtype], bool]:
    """Döner: (autocast_dtype_veya_None, use_grad_scaler)."""
    req = (dtype_arg or "auto").strip().lower()
    if device.type != "cuda":
        if req in ("fp16", "bf16"):
            raise RuntimeError(f"CUDA dışı cihazda ({device.type}) --dtype {req} desteklenmez.")
        return None, False

    if req == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8:
            return torch.bfloat16, False
        return torch.float16, True

    if req == "fp16":
        return torch.float16, True
    if req == "bf16":
        return torch.bfloat16, False
    if req == "fp32":
        return None, False
    raise ValueError(f"Desteklenmeyen dtype: {dtype_arg}")


def get_lr(step: int, peak_lr: float, min_lr: float, warmup: int, total_steps: int) -> float:
    if warmup > 0 and step < warmup:
        return peak_lr * (step + 1) / warmup
    if total_steps <= warmup:
        return peak_lr
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def sample_batch(
    mem: np.memmap,
    block_size: int,
    batch_size: int,
    rng: torch.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_idx = len(mem) - block_size - 1
    if max_idx <= 0:
        raise RuntimeError(
            f"Veri dosyası block_size+1 ({block_size + 1}) için çok küçük: {len(mem)} token"
        )
    ix = torch.randint(0, max_idx, (batch_size,), generator=rng).tolist()
    x = torch.stack([torch.from_numpy(np.asarray(mem[i : i + block_size], dtype=np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(np.asarray(mem[i + 1 : i + 1 + block_size], dtype=np.int64)) for i in ix])
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate_val_loss(
    model: AnkaV2Model,
    val_mem: np.memmap,
    block_size: int,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    seed: int = 1337,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    eval_rng = torch.Generator().manual_seed(seed)
    losses: List[float] = []
    try:
        for _ in range(eval_batches):
            x, y = sample_batch(val_mem, block_size, batch_size, eval_rng, device)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(x, targets=y)
            else:
                _, loss = model(x, targets=y)
            if loss is not None:
                losses.append(float(loss.item()))
    finally:
        if was_training:
            model.train()
    mean_ce = float(sum(losses) / max(1, len(losses)))
    ppl = float(math.exp(min(20.0, mean_ce)))
    return {"val_ce": mean_ce, "val_ppl": ppl}


def _fourgrams(seq: Sequence[int]) -> set[Tuple[int, ...]]:
    if len(seq) < 4:
        return set()
    return {tuple(seq[i : i + 4]) for i in range(len(seq) - 3)}


@torch.no_grad()
def eval_induction_probes(
    model: AnkaV2Model,
    vocab: Vocabulary,
    tokenizer: Optional[KristalTokenizer],
    decompiler: Optional[MorphemeDecompiler],
    device: torch.device,
) -> Dict[str, Any]:
    """3 sabit argmax endüksiyon / kopya probu."""
    was_training = model.training
    model.eval()
    eos_id = vocab.encode("<EOS>")
    bos_id = vocab.encode("<BOS>")

    def _strip_eos(ids: List[int]) -> List[int]:
        if ids and ids[-1] == eos_id:
            return ids[:-1]
        return ids

    try:
        # 1. Rakam/dizi tekrarı: "7 4 9 2 7 4" -> "9 2"
        digit_prompt = [bos_id] + [vocab.encode(ch) for ch in ("7", "4", "9", "2", "7", "4")]
        x1 = torch.tensor([digit_prompt], dtype=torch.long, device=device)
        out1 = model.generate(x1, max_new_tokens=6, temperature=0.0, eos_id=eos_id)[0].tolist()
        gen1 = out1[len(digit_prompt) :]
        expected1 = [vocab.encode("9"), vocab.encode("2")]
        digit_exact = gen1[:2] == expected1

        # 2. Doğal Türkçe cümle tekrarı
        sent_ok = False
        sent_text = ""
        if tokenizer is not None and decompiler is not None:
            p2 = _strip_eos(
                tokenizer.encode("Kapıyı dikkatlice kapattı ve perdeleri sırayla çekti. Kapıyı")
            )
            x2 = torch.tensor([p2], dtype=torch.long, device=device)
            out2 = model.generate(x2, max_new_tokens=8, temperature=0.0, eos_id=eos_id)[0].tolist()
            gen2 = out2[len(p2) :]
            gen2_tags = " ".join(vocab.decode(i) for i in gen2)
            sent_text = decompiler.decompile_sentence(gen2_tags, capitalize=False)
            sent_ok = "dikkatlice" in sent_text.lower()

        # 3. Kısa <BELGE> alıntı kopyası (4-gram örtüşmesi)
        belge_overlap = 0.0
        if tokenizer is not None:
            doc_ids = _strip_eos(
                tokenizer.encode(
                    "İş sözleşmesinin feshinde ihbar süresi çalışma süresine göre iki haftadan sekiz haftaya kadar uzar."
                )
            )
            if doc_ids and doc_ids[0] == bos_id:
                doc_ids = doc_ids[1:]
            cue_ids = doc_ids[:6]
            prompt3 = (
                [bos_id, vocab.encode("<BELGE>")]
                + doc_ids
                + [vocab.encode("</BELGE>")]
                + cue_ids
                + [vocab.encode("<OUTPUT>")]
            )
            x3 = torch.tensor([prompt3], dtype=torch.long, device=device)
            out3 = model.generate(x3, max_new_tokens=20, temperature=0.0, eos_id=eos_id)[0].tolist()
            gen3 = out3[len(prompt3) :]
            doc_fg = _fourgrams(doc_ids)
            gen_fg = _fourgrams(gen3)
            if gen_fg:
                belge_overlap = len(doc_fg & gen_fg) / len(gen_fg)

        return {
            "digit_repeat_exact": bool(digit_exact),
            "digit_gen_tokens": [vocab.decode(i) for i in gen1],
            "sentence_repeat_ok": bool(sent_ok),
            "sentence_gen_text": sent_text,
            "belge_4gram_overlap": round(belge_overlap, 4),
        }
    finally:
        if was_training:
            model.train()


def _build_optimizer(
    model: AnkaV2Model, lr: float, weight_decay: float, device: torch.device
) -> torch.optim.Optimizer:
    decay_params: List[torch.nn.Parameter] = []
    nodecay_params: List[torch.nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        if p.dim() < 2 or "tok_emb" in name or "lm_head" in name:
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    kwargs: Dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95)}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except Exception:
            pass
    return torch.optim.AdamW(groups, **kwargs)


def _clear_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def _device_mem_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024**3)
    if device.type == "mps" and hasattr(torch, "mps"):
        return torch.mps.current_allocated_memory() / (1024**3)
    return 0.0


def _save_optimizer_sidecar(
    save_path: str,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    step: int,
    best_val_ce: float,
) -> None:
    opt_path = save_path + ".opt.pt"
    tmp_path = f"{opt_path}.tmp.{os.getpid()}"
    payload: Dict[str, Any] = {
        "step": step,
        "best_val_ce": best_val_ce,
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, opt_path)


def train(args: argparse.Namespace) -> Dict[str, Any]:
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
    vocab_size = len(vocab.stoi)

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

    train_mem = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    val_mem = np.memmap(args.val_bin, dtype=np.uint16, mode="r")

    start_step = 0
    best_val_ce = float("inf")

    if args.resume:
        if not os.path.exists(args.save_path):
            raise RuntimeError(f"--resume istendi ama checkpoint yok: {args.save_path}")
        model, _ = AnkaV2Model.load_checkpoint(args.save_path, device=device)
        cfg = model.config
    else:
        cfg = AnkaV2Config(
            vocab_size=vocab_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            d_ff=args.d_ff,
            block_size=args.block_size,
            dropout=args.dropout,
            tie_weights=not args.no_tie_weights,
        )
        model = AnkaV2Model(cfg).to(device)

    if args.grad_checkpoint:
        model.set_gradient_checkpointing(True)

    run_model: Any = torch.compile(model) if args.compile else model
    optimizer = _build_optimizer(model, lr=args.peak_lr, weight_decay=args.weight_decay, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    if args.resume:
        opt_path = args.save_path + ".opt.pt"
        if os.path.exists(opt_path):
            opt_ckpt = torch.load(opt_path, map_location=device, weights_only=False)
            optimizer.load_state_dict(opt_ckpt["optimizer_state_dict"])
            if scaler is not None and opt_ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(opt_ckpt["scaler_state_dict"])
            start_step = int(opt_ckpt.get("step", 0))
            best_val_ce = float(opt_ckpt.get("best_val_ce", float("inf")))

    ps = model.param_summary()
    print(
        f"=== ANKA v2 EĞİTİM ===\n"
        f"cihaz={device} | amp={amp_dtype} (scaler={use_scaler}) | "
        f"param={ps['total_unique']:,} (gövde={ps['transformer_body']:,}, emb={ps['embedding']:,})\n"
        f"cfg: L={cfg.n_layer} H={cfg.n_head} D={cfg.n_embd} FF={cfg.d_ff} T={cfg.block_size} | "
        f"train={len(train_mem):,} tok | val={len(val_mem):,} tok | adım={start_step}->{args.steps}",
        flush=True,
    )

    train_rng = torch.Generator().manual_seed(args.seed + start_step)
    history_path = args.save_path + ".history.jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)

    tokens_per_step = args.batch * args.accum * cfg.block_size
    t_start = time.time()
    t_window = t_start
    last_val = evaluate_val_loss(
        model, val_mem, cfg.block_size, args.batch, args.eval_batches, device, amp_dtype
    )
    print(f"[ADIM {start_step}] init val_ce={last_val['val_ce']:.4f} | ppl={last_val['val_ppl']:.2f}", flush=True)

    run_model.train()
    for step in range(start_step + 1, args.steps + 1):
        lr = get_lr(step - 1, args.peak_lr, args.min_lr, args.warmup, args.steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.accum):
            x, y = sample_batch(train_mem, cfg.block_size, args.batch, train_rng, device)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = run_model(x, targets=y)
                    loss_scaled = loss / args.accum
                if scaler is not None and use_scaler:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()
            else:
                _, loss = run_model(x, targets=y)
                loss_scaled = loss / args.accum
                loss_scaled.backward()
            step_loss += float(loss.item()) / args.accum

        if scaler is not None and use_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()

        if step % args.log_every == 0 or step == args.steps:
            now = time.time()
            dt = max(1e-6, now - t_window)
            steps_done_win = args.log_every if step % args.log_every == 0 else (step % args.log_every)
            tok_s = (steps_done_win * tokens_per_step) / dt
            rem_steps = args.steps - step
            eta_min = (rem_steps * (dt / max(1, steps_done_win))) / 60.0
            mem_gb = _device_mem_gb(device)
            print(
                f"[ADIM {step:>6}/{args.steps}] loss={step_loss:.4f} | lr={lr:.2e} | "
                f"{tok_s:,.0f} tok/s | mem={mem_gb:.2f}GB | ETA={eta_min:.1f}dk",
                flush=True,
            )
            t_window = now

        record: Optional[Dict[str, Any]] = None
        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
            _clear_device_cache(device)
            last_val = evaluate_val_loss(
                model, val_mem, cfg.block_size, args.batch, args.eval_batches, device, amp_dtype
            )
            record = {"step": step, "train_loss": round(step_loss, 5), "lr": lr, **last_val}
            print(
                f"  [VAL @{step}] val_ce={last_val['val_ce']:.4f} | val_ppl={last_val['val_ppl']:.2f}",
                flush=True,
            )
            if last_val["val_ce"] < best_val_ce:
                best_val_ce = last_val["val_ce"]
                model.save_checkpoint(best_path, extra_meta={"step": step, **last_val})

        if args.probe_every > 0 and (step % args.probe_every == 0 or step == args.steps):
            probe = eval_induction_probes(model, vocab, tokenizer, decompiler, device)
            print(f"  [PROB @{step}] {json.dumps(probe, ensure_ascii=False)}", flush=True)
            if record is None:
                record = {"step": step, "train_loss": round(step_loss, 5), "lr": lr}
            record["probe"] = probe

        if record is not None:
            with open(history_path, "a", encoding="utf-8") as hf:
                hf.write(json.dumps(record, ensure_ascii=False) + "\n")

        if args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
            model.save_checkpoint(
                args.save_path,
                extra_meta={"step": step, "best_val_ce": best_val_ce, **last_val},
            )
            _save_optimizer_sidecar(args.save_path, optimizer, scaler, step, best_val_ce)

    final_probe = eval_induction_probes(model, vocab, tokenizer, decompiler, device)
    total_sec = round(time.time() - t_start, 2)
    summary = {
        "save_path": args.save_path,
        "best_path": best_path,
        "steps": args.steps,
        "best_val_ce": best_val_ce,
        "final_val": last_val,
        "final_probe": final_probe,
        "elapsed_sec": total_sec,
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "params": ps,
    }
    print(f"=== BİTTİ ({total_sec}s) | best_val_ce={best_val_ce:.4f} ===", flush=True)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anka v2 eğitim motoru")
    p.add_argument("--train-bin", required=True)
    p.add_argument("--val-bin", required=True)
    p.add_argument("--save-path", required=True)
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--grad-checkpoint", action="store_true", default=False)
    p.add_argument("--no-tie-weights", action="store_true", default=False)
    p.add_argument("--n-layer", type=int, default=12)
    p.add_argument("--n-head", type=int, default=12)
    p.add_argument("--n-embd", type=int, default=768)
    p.add_argument("--d-ff", type=int, default=2048)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--peak-lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=25)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--probe-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--allow-frozen-write", action="store_true", default=False)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
