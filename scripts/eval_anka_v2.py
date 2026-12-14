#!/usr/bin/env python3
"""Anka v2 — 1B Taban / SFT / LoRA Değerlendirme ve Hüküm Koşumu.

Ölçülen Kapılar:
- K1 (Dil Modellemesi): Donmuş val.bin üzerinde val_ce & val_ppl (hedef <= 11.0).
- K2 (Endüksiyon & Alıntı Devresi):
    * train_anka_v2.py ile birebir 3 standart prob
    * Kalıp C (noktalı) ve noktasız rakam kopyası
    * 5 çok-alanlı <BELGE> alıntı probu (VG-1 4857 İş Kanunu m.17 & m.63 dahil),
      hem ön-eğitim (<BELGE>..cue..<OUTPUT>) hem SFT (<INSTRUCTION>..<INPUT><BELGE>..<OUTPUT>) zarfında.
- K3 (Nitel Türkçe & Spam/Çöküş Denetimi):
    * 6 sabit Türkçe tamamlama / talimat probu (greedy + temperature=0.7)
    * Spam/bahis terimi, <UNK> oranı ve 4-gram tekrar oranı denetimi.

Çıktılar:
- Yapısal JSON (--out-json)
- Türkçe Hüküm Raporu Markdown (--out-md)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.train_anka_v2 import (
    eval_induction_probes,
    evaluate_val_loss,
    resolve_amp_dtype,
    resolve_device,
)
from src.compiler.core import CrystalCompiler
from src.compiler.decompiler import MorphemeDecompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.anka_v2 import AnkaV2Model
from src.llm.anka_v2_lora import load_lora_adapter
from src.llm.prompt_contract import render_prompt
from src.llm.tokenizer import KristalTokenizer, Vocabulary


SPAM_PATTERNS = re.compile(
    r"(deneme\s*bonusu|bahis\s*siteleri|canlı\s*casino|freespin|çevrimsiz\s*bonus|"
    r"betting|slot\s*oyun|rulet\s*oyna|whatsapp\s*hattı|http://|https://|www\.)",
    re.IGNORECASE,
)

# 5 sabit çok-alanlı <BELGE> alıntı probu (VG-1 donmuş 4857 soruları dahil)
BELGE_QUOTE_PROBES: List[Dict[str, Any]] = [
    {
        "id": "vg1_4857_m17_ihbar",
        "domain": "hukuk",
        "doc": (
            "İş Kanunu (Sayı: 4857) Madde 17 - Belirsiz süreli iş sözleşmelerinin feshinden önce "
            "durumun diğer tarafa bildirilmesi gerekir. İş sözleşmeleri; işi altı aydan az sürmüş "
            "olan işçi için bildirimin diğer tarafa yapılmasından başlayarak iki hafta sonra, "
            "işi altı aydan bir buçuk yıla kadar sürmüş olan işçi için dört hafta sonra feshedilmiş sayılır."
        ),
        "question": "İş sözleşmesi feshinde ihbar süresi nedir?",
        "expected_facts": ["iki hafta", "dört hafta"],
    },
    {
        "id": "vg1_4857_m63_calisma",
        "domain": "hukuk",
        "doc": (
            "İş Kanunu (Sayı: 4857) Madde 63 - Genel bakımdan çalışma süresi haftada en çok "
            "kırk beş saattir. Aksi kararlaştırılmamışsa bu süre, işyerlerinde haftanın çalışılan "
            "günlerine eşit ölçüde bölünerek uygulanır."
        ),
        "question": "4857 sayılı kanunda haftalık normal çalışma süresi kaç saattir?",
        "expected_facts": ["kırk beş saat", "madde 63"],
    },
    {
        "id": "kvkk_6698_m13_basvuru",
        "domain": "hukuk",
        "doc": (
            "Kişisel Verilerin Korunması Kanunu (Sayı: 6698) Madde 13 - Veri sorumlusu başvuruda "
            "yer alan talepleri, talebin niteliğine göre en kısa sürede ve en geç otuz gün içinde "
            "ücretsiz olarak sonuçlandırır."
        ),
        "question": "Veri sorumlusu başvuruları en geç kaç gün içinde sonuçlandırır?",
        "expected_facts": ["otuz gün", "ücretsiz"],
    },
    {
        "id": "tmk_4721_m49_tuzel",
        "domain": "hukuk",
        "doc": (
            "Türk Medeni Kanunu (Sayı: 4721) Madde 49 - Tüzel kişiler, kanuna ve kuruluş belgelerine "
            "göre gerekli organlara sahip olmakla, fiil ehliyetini kazanırlar."
        ),
        "question": "Tüzel kişiler fiil ehliyetini nasıl kazanır?",
        "expected_facts": ["gerekli organ", "fiil ehliyet"],
    },
    {
        "id": "ansiklopedi_fotosentez",
        "domain": "bilim",
        "doc": (
            "Fotosentez, yeşil bitkilerin ve bazı bakterilerin güneş ışığı enerjisini kullanarak "
            "karbondioksit ve sudan glikoz ile oksijen ürettiği kimyasal süreçtir. Bu tepkime "
            "bitki hücrelerindeki kloroplast organelinde gerçekleşir."
        ),
        "question": "Fotosentez bitki hücrelerinin hangi organelinde gerçekleşir ve ne üretir?",
        "expected_facts": ["kloroplast", "oksijen"],
    },
]

QUALITATIVE_PROMPTS: List[Dict[str, str]] = [
    {"id": "tarih", "prompt": "Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde"},
    {"id": "hukuk", "prompt": "İş sözleşmesinin haklı nedenle feshi durumunda işçi"},
    {"id": "bilim", "prompt": "Güneş sistemindeki gezegenler Güneş'in çevresinde"},
    {"id": "cografya", "prompt": "Anadolu yarımadası tarih boyunca pek çok uygarlığa"},
    {"id": "ekonomi", "prompt": "Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü"},
    {"id": "edebiyat", "prompt": "Sabahın erken saatlerinde denizin kıyısında yürürken"},
]


def _file_sha256_prefix(path: str, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _fourgrams(seq: Sequence[Any]) -> set[Tuple[Any, ...]]:
    if len(seq) < 4:
        return set()
    return {tuple(seq[i : i + 4]) for i in range(len(seq) - 3)}


def _word_tokens(text: str) -> List[str]:
    return re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+", text.lower())


def _unique_ngram_ratio(ids: Sequence[int], n: int = 4) -> float:
    if len(ids) < n:
        return 1.0
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / float(len(grams))


def _decode_ids(
    ids: Sequence[int],
    vocab: Vocabulary,
    decompiler: MorphemeDecompiler,
) -> Tuple[str, float]:
    unk_id = vocab.encode("<UNK>")
    eos_id = vocab.encode("<EOS>")
    clean_ids: List[int] = []
    for tid in ids:
        if tid == eos_id:
            break
        clean_ids.append(tid)
    if not clean_ids:
        return "", 0.0
    unk_ratio = sum(1 for i in clean_ids if i == unk_id) / float(len(clean_ids))
    tags = " ".join(vocab.decode(i) for i in clean_ids)
    text = decompiler.decompile_sentence(tags, capitalize=True)
    return text, unk_ratio


@torch.no_grad()
def run_digit_probes(
    model: AnkaV2Model,
    vocab: Vocabulary,
    device: torch.device,
) -> Dict[str, Any]:
    eos_id = vocab.encode("<EOS>")
    bos_id = vocab.encode("<BOS>")
    dot_id = vocab.encode(".")

    # Kalıp C uyumlu (nokta ayırıcılı): "7 4 9 2 . 7 4" -> "9 2"
    p_dot = [bos_id] + [vocab.encode(c) for c in ("7", "4", "9", "2")] + [dot_id] + [vocab.encode(c) for c in ("7", "4")]
    x_dot = torch.tensor([p_dot], dtype=torch.long, device=device)
    out_dot = model.generate(x_dot, max_new_tokens=6, temperature=0.0, eos_id=eos_id)[0].tolist()
    gen_dot = out_dot[len(p_dot) :]
    exp_92 = [vocab.encode("9"), vocab.encode("2")]

    # Noktasız: "7 4 9 2 7 4" -> "9 2" veya ". 7 4 9 2"
    p_plain = [bos_id] + [vocab.encode(c) for c in ("7", "4", "9", "2", "7", "4")]
    x_plain = torch.tensor([p_plain], dtype=torch.long, device=device)
    out_plain = model.generate(x_plain, max_new_tokens=8, temperature=0.0, eos_id=eos_id)[0].tolist()
    gen_plain = out_plain[len(p_plain) :]

    # Uzun dizi Kalıp C: "3 8 1 6 5 . 3 8" -> "1 6 5"
    p_long = [bos_id] + [vocab.encode(c) for c in ("3", "8", "1", "6", "5")] + [dot_id] + [vocab.encode(c) for c in ("3", "8")]
    x_long = torch.tensor([p_long], dtype=torch.long, device=device)
    out_long = model.generate(x_long, max_new_tokens=6, temperature=0.0, eos_id=eos_id)[0].tolist()
    gen_long = out_long[len(p_long) :]
    exp_165 = [vocab.encode("1"), vocab.encode("6"), vocab.encode("5")]

    return {
        "dot_sep_exact": gen_dot[:2] == exp_92,
        "dot_sep_gen": [vocab.decode(i) for i in gen_dot],
        "dot_long_exact": gen_long[:3] == exp_165,
        "dot_long_gen": [vocab.decode(i) for i in gen_long],
        "plain_exact": gen_plain[:2] == exp_92,
        "plain_gen": [vocab.decode(i) for i in gen_plain],
    }


@torch.no_grad()
def run_belge_quote_suite(
    model: AnkaV2Model,
    vocab: Vocabulary,
    tokenizer: KristalTokenizer,
    decompiler: MorphemeDecompiler,
    device: torch.device,
    max_new_tokens: int = 48,
) -> Dict[str, Any]:
    bos_id = vocab.encode("<BOS>")
    eos_id = vocab.encode("<EOS>")
    belge_open = vocab.encode("<BELGE>")
    belge_close = vocab.encode("</BELGE>")
    output_open = vocab.encode("<OUTPUT>")
    output_close = vocab.encode("</OUTPUT>")

    def _strip_eos(ids: List[int]) -> List[int]:
        return ids[:-1] if ids and ids[-1] == eos_id else ids

    def _strip_bos_eos(ids: List[int]) -> List[int]:
        if ids and ids[0] == bos_id:
            ids = ids[1:]
        if ids and ids[-1] == eos_id:
            ids = ids[:-1]
        return ids

    pretrain_results: List[Dict[str, Any]] = []
    sft_results: List[Dict[str, Any]] = []

    for item in BELGE_QUOTE_PROBES:
        doc_ids = _strip_bos_eos(tokenizer.encode(item["doc"]))
        doc_fg = _fourgrams(doc_ids)
        doc_words = set(_word_tokens(item["doc"]))

        # 1) Ön-eğitim (Kalıp A) zarfı: <BOS> <BELGE> doc </BELGE> cue <OUTPUT>
        cue_ids = doc_ids[: min(8, max(4, len(doc_ids) // 5))]
        p_pre = [bos_id, belge_open] + doc_ids + [belge_close] + cue_ids + [output_open]
        x_pre = torch.tensor([p_pre], dtype=torch.long, device=device)
        out_pre = model.generate(
            x_pre, max_new_tokens=max_new_tokens, temperature=0.0, eos_id=eos_id
        )[0].tolist()
        gen_pre = out_pre[len(p_pre) :]
        if output_close in gen_pre:
            gen_pre = gen_pre[: gen_pre.index(output_close)]
        gen_fg = _fourgrams(gen_pre)
        overlap_pre = (len(doc_fg & gen_fg) / len(gen_fg)) if gen_fg else 0.0
        text_pre, unk_pre = _decode_ids(gen_pre, vocab, decompiler)
        pretrain_results.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "token_4gram_overlap": round(overlap_pre, 4),
                "unk_ratio": round(unk_pre, 4),
                "gen_text": text_pre[:260],
            }
        )

        # 2) SFT / RAG zarfı: <INSTRUCTION> ... </INSTRUCTION> <INPUT> <BELGE> doc </BELGE> soru </INPUT> <OUTPUT>
        sft_prompt_str = render_prompt(
            "Belgeye dayanarak yanıtla.",
            f"<BELGE> {item['doc']} </BELGE> {item['question']}",
        )
        p_sft = _strip_eos(tokenizer.encode(sft_prompt_str))
        x_sft = torch.tensor([p_sft], dtype=torch.long, device=device)
        out_sft = model.generate(
            x_sft, max_new_tokens=max_new_tokens, temperature=0.0, eos_id=eos_id
        )[0].tolist()
        gen_sft = out_sft[len(p_sft) :]
        if output_close in gen_sft:
            gen_sft = gen_sft[: gen_sft.index(output_close)]
        gen_sft_fg = _fourgrams(gen_sft)
        overlap_sft = (len(doc_fg & gen_sft_fg) / len(gen_sft_fg)) if gen_sft_fg else 0.0
        text_sft, unk_sft = _decode_ids(gen_sft, vocab, decompiler)
        gen_words = _word_tokens(text_sft)
        word_precision = (
            sum(1 for w in gen_words if w in doc_words) / float(len(gen_words))
            if gen_words
            else 0.0
        )
        low_text = text_sft.lower()
        fact_hits = [f for f in item["expected_facts"] if f.lower() in low_text]
        sft_results.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "question": item["question"],
                "token_4gram_overlap": round(overlap_sft, 4),
                "doc_word_precision": round(word_precision, 4),
                "fact_hits": fact_hits,
                "fact_hit_rate": round(len(fact_hits) / max(1, len(item["expected_facts"])), 4),
                "unk_ratio": round(unk_sft, 4),
                "gen_text": text_sft[:260],
            }
        )

    mean_pre = sum(r["token_4gram_overlap"] for r in pretrain_results) / max(1, len(pretrain_results))
    mean_sft = sum(r["token_4gram_overlap"] for r in sft_results) / max(1, len(sft_results))
    mean_fact = sum(r["fact_hit_rate"] for r in sft_results) / max(1, len(sft_results))
    return {
        "mean_pretrain_4gram_overlap": round(mean_pre, 4),
        "mean_sft_4gram_overlap": round(mean_sft, 4),
        "mean_sft_fact_hit_rate": round(mean_fact, 4),
        "pretrain_probes": pretrain_results,
        "sft_probes": sft_results,
    }


@torch.no_grad()
def run_qualitative_suite(
    model: AnkaV2Model,
    vocab: Vocabulary,
    tokenizer: KristalTokenizer,
    decompiler: MorphemeDecompiler,
    device: torch.device,
    max_new_tokens: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    eos_id = vocab.encode("<EOS>")
    samples: List[Dict[str, Any]] = []
    spam_hits = 0
    unk_ratios: List[float] = []
    uniq_ratios: List[float] = []

    for item in QUALITATIVE_PROMPTS:
        p_ids = tokenizer.encode(item["prompt"])
        if p_ids and p_ids[-1] == eos_id:
            p_ids = p_ids[:-1]
        x = torch.tensor([p_ids], dtype=torch.long, device=device)

        # Greedy
        out_g = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.0, eos_id=eos_id)[0].tolist()
        gen_g = out_g[len(p_ids) :]
        text_g, unk_g = _decode_ids(gen_g, vocab, decompiler)

        # Sampled (T=0.7, top_k=40)
        torch.manual_seed(seed)
        out_s = model.generate(
            x, max_new_tokens=max_new_tokens, temperature=0.7, top_k=40, eos_id=eos_id
        )[0].tolist()
        gen_s = out_s[len(p_ids) :]
        text_s, unk_s = _decode_ids(gen_s, vocab, decompiler)

        spam_found = bool(SPAM_PATTERNS.search(text_g) or SPAM_PATTERNS.search(text_s))
        if spam_found:
            spam_hits += 1
        unk_ratios.extend([unk_g, unk_s])
        uniq_s = _unique_ngram_ratio(gen_s, n=4)
        uniq_ratios.append(uniq_s)

        samples.append(
            {
                "id": item["id"],
                "prompt": item["prompt"],
                "greedy": text_g,
                "sampled_t07": text_s,
                "unk_greedy": round(unk_g, 4),
                "unk_sampled": round(unk_s, 4),
                "sampled_unique_4gram_ratio": round(uniq_s, 4),
                "spam_detected": spam_found,
            }
        )

    return {
        "spam_hits": spam_hits,
        "mean_unk_ratio": round(sum(unk_ratios) / max(1, len(unk_ratios)), 4),
        "mean_sampled_unique_4gram_ratio": round(sum(uniq_ratios) / max(1, len(uniq_ratios)), 4),
        "samples": samples,
    }


def build_markdown_report(report: Dict[str, Any]) -> str:
    gates = report["gates"]
    lm = report.get("val_lm") or {}
    ind = report["induction_standard"]
    dig = report["digit_probes"]
    belge = report["belge_quote_suite"]
    qual = report["qualitative"]
    params = report["model"]["params"]

    lines: List[str] = [
        f"# Anka v2 Değerlendirme ve Hüküm Raporu — `{report['label']}`",
        "",
        f"- **Zaman (UTC):** `{report['timestamp_utc']}`",
        f"- **Checkpoint:** `{report['model']['checkpoint']}` (sha256: `{report['model']['sha256_prefix']}`)",
        f"- **LoRA Adaptör:** `{report['model']['lora_path'] or 'yok'}`",
        f"- **Parametreler:** `{params['total_unique']:,}` tekil (`{params['transformer_body']:,}` gövde + `{params['embedding']:,}` embedding)",
        f"- **Genel Hüküm:** **{gates['overall_verdict']}**",
        "",
        "## Kapı Özeti (İLAN -> HÜKÜM)",
        "",
        "| Kapı | Ölçüm | Eşik | Durum |",
        "| :--- | :--- | :--- | :--- |",
        f"| **K1 (Val PPL)** | `val_ce={lm.get('val_ce', 'N/A')}`, `val_ppl={lm.get('val_ppl', 'N/A')}` | `val_ppl <= {gates['k1_ppl_threshold']}` | **{'GEÇTİ' if gates['k1_pass'] else 'KALDI' if gates['k1_pass'] is False else 'ATLANDI'}** |",
        f"| **K2 (Endüksiyon / `<BELGE>`)** | std=`{ind['belge_4gram_overlap']}`, 5-prob ort=`{belge['mean_pretrain_4gram_overlap']}`, rakam(noktalı)=`{dig['dot_sep_exact']}` | `>= {gates['k2_overlap_threshold']}` | **{'GEÇTİ' if gates['k2_pass'] else 'KALDI'}** |",
        f"| **K3 (Nitel Türkçe & Spam)** | spam=`{qual['spam_hits']}`, ort `<UNK>`=`{qual['mean_unk_ratio']}`, 4-gram çeşit=`{qual['mean_sampled_unique_4gram_ratio']}` | `spam=0, unk<0.02` | **{'GEÇTİ' if gates['k3_pass'] else 'KALDI'}** |",
        "",
        "## Endüksiyon ve Rakam Kopya Probları",
        "",
        f"- Standart rakam (noktasız `7 4 9 2 7 4`): `{ind['digit_gen_tokens']}` (`exact={ind['digit_repeat_exact']}`)",
        f"- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `{dig['dot_sep_gen']}` (`exact={dig['dot_sep_exact']}`)",
        f"- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `{dig['dot_long_gen']}` (`exact={dig['dot_long_exact']}`)",
        f"- Cümle tekrarı (`Kapıyı ... Kapıyı`): `{ind['sentence_gen_text']}` (`ok={ind['sentence_repeat_ok']}`)",
        "",
        "## Çok-Alanlı `<BELGE>` Alıntı Probları",
        "",
        f"- Ön-eğitim zarfı ort. 4-gram örtüşme: **`{belge['mean_pretrain_4gram_overlap']}`**",
        f"- SFT zarfı ort. 4-gram örtüşme: **`{belge['mean_sft_4gram_overlap']}`** | olgu isabeti: **`{belge['mean_sft_fact_hit_rate']}`**",
        "",
        "| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for pre, sft in zip(belge["pretrain_probes"], belge["sft_probes"]):
        snippet = sft["gen_text"].replace("\n", " ").replace("|", "/")[:110]
        lines.append(
            f"| `{pre['id']}` | `{pre['token_4gram_overlap']}` | `{sft['token_4gram_overlap']}` | "
            f"`{sft['fact_hit_rate']}` | {snippet} |"
        )

    lines.extend(["", "## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)", ""])
    for s in qual["samples"]:
        lines.append(f"- **`{s['id']}`** — *{s['prompt']}* → {s['sampled_t07']} (`unk={s['unk_sampled']}`, `uniq4={s['sampled_unique_4gram_ratio']}`)")
    lines.append("")
    return "\n".join(lines)


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    device = resolve_device(args.device)
    amp_dtype, _ = resolve_amp_dtype(args.dtype, device)

    vocab = Vocabulary()
    vocab.load(args.vocab, freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(args.roots)
    graph = build_default_graph()
    compiler = CrystalCompiler(lex, graph, vocab=vocab)
    tokenizer = KristalTokenizer(
        compiler, vocab, literal_entity_mode=True, zero_oov_lower=True
    )
    decompiler = MorphemeDecompiler(compiler, vocab=vocab)

    model, ckpt_meta = AnkaV2Model.load_checkpoint(args.checkpoint, device=device)
    lora_meta: Optional[Dict[str, Any]] = None
    if args.lora_path:
        _, lora_meta = load_lora_adapter(model, args.lora_path, device=device, merge=True)
    model.eval()

    val_lm: Optional[Dict[str, float]] = None
    if args.val_bin and os.path.exists(args.val_bin):
        val_mem = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
        val_lm = evaluate_val_loss(
            model,
            val_mem,
            model.config.block_size,
            args.batch_size,
            args.eval_batches,
            device,
            amp_dtype,
            seed=args.seed,
        )
        val_lm = {k: round(v, 4) for k, v in val_lm.items()}

    induction_std = eval_induction_probes(model, vocab, tokenizer, decompiler, device)
    digit_probes = run_digit_probes(model, vocab, device)
    belge_suite = run_belge_quote_suite(
        model, vocab, tokenizer, decompiler, device, max_new_tokens=args.max_new_tokens
    )
    qual_suite = run_qualitative_suite(
        model, vocab, tokenizer, decompiler, device, max_new_tokens=args.max_new_tokens, seed=args.seed
    )

    k1_pass: Optional[bool] = (
        (val_lm["val_ppl"] <= args.k1_ppl_threshold) if val_lm is not None else None
    )
    k2_score = max(
        float(induction_std["belge_4gram_overlap"]),
        float(belge_suite["mean_pretrain_4gram_overlap"]),
    )
    k2_pass = k2_score >= args.k2_overlap_threshold
    k3_pass = (qual_suite["spam_hits"] == 0) and (qual_suite["mean_unk_ratio"] < 0.02)

    all_passed = (k1_pass is not False) and k2_pass and k3_pass
    overall = "GEÇTİ (FAZ 4 SFT'YE HAZIR)" if all_passed else "KISMEN GEÇTİ / İNCELEME GEREKLİ"

    report: Dict[str, Any] = {
        "label": args.label,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "model": {
            "checkpoint": args.checkpoint,
            "sha256_prefix": _file_sha256_prefix(args.checkpoint),
            "lora_path": args.lora_path,
            "config": model.config.to_dict(),
            "params": model.param_summary(),
            "ckpt_meta": ckpt_meta,
            "lora_meta": lora_meta,
        },
        "val_lm": val_lm,
        "induction_standard": induction_std,
        "digit_probes": digit_probes,
        "belge_quote_suite": belge_suite,
        "qualitative": qual_suite,
        "gates": {
            "k1_ppl_threshold": args.k1_ppl_threshold,
            "k1_pass": k1_pass,
            "k2_overlap_threshold": args.k2_overlap_threshold,
            "k2_pass": k2_pass,
            "k3_pass": k3_pass,
            "overall_verdict": overall,
        },
    }

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[EVAL] JSON yazıldı: {args.out_json}", flush=True)

    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        md = build_markdown_report(report)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"[EVAL] Markdown hüküm raporu yazıldı: {args.out_md}", flush=True)

    print(
        f"[HÜKÜM] {overall} | val_ppl={val_lm.get('val_ppl') if val_lm else 'N/A'} | "
        f"belge_pre={belge_suite['mean_pretrain_4gram_overlap']} | "
        f"belge_sft={belge_suite['mean_sft_4gram_overlap']} | "
        f"digit_dot={digit_probes['dot_sep_exact']} | spam={qual_suite['spam_hits']}",
        flush=True,
    )
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anka v2 değerlendirme ve hüküm koşumu")
    p.add_argument("--checkpoint", required=True, help="AnkaV2Model .pt checkpoint")
    p.add_argument("--lora-path", default=None, help="Opsiyonel AnkaV2 LoRA adaptör .pt")
    p.add_argument("--val-bin", default="data/anka_v2/full_1b/val.bin", help="Donmuş val.bin")
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--label", default="anka_v2_1b")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batches", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--k1-ppl-threshold", type=float, default=11.0)
    p.add_argument("--k2-overlap-threshold", type=float, default=0.60)
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
