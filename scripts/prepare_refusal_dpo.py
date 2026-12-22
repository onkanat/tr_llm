#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/prepare_refusal_dpo.py

İlkeli Ret DPO Veri Seti Kristal Tokenizasyonu.
scripts/prepare_dpo_dataset.py kalıbını (prompt_ids / chosen_ids / rejected_ids;
BOS/EOS/INSTRUCTION/OUTPUT etiketleri) izler, ancak:
  - Girdi/çıktı/sözlük/kök yolları CLI argümanıdır.
  - Sözlüğü SALT-OKUNUR (`freeze=True`) yükler; ASLA `vocab.save()` çağırmaz
    (dondurulmuş sözlük ve dosya sözleşmesine tam uyum).
  - Eski `scripts/prepare_dpo_dataset.py` dosyasına dokunmaz.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.tokenizer import KristalTokenizer, Vocabulary


def _strip_bos_eos(ids: List[int], bos_id: int, eos_id: int) -> List[int]:
    out = list(ids)
    if out and out[0] == bos_id:
        out = out[1:]
    if out and out[-1] == eos_id:
        out = out[:-1]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Refusal DPO JSONL Kristal tokenizasyonu")
    parser.add_argument("--input", default="data/pedagogy/refusal_dpo.jsonl", help="Ham DPO JSONL girdisi")
    parser.add_argument(
        "--output",
        default="data/pedagogy/refusal_dpo_tokenized.jsonl",
        help="Tokenize edilmiş DPO JSONL çıktısı",
    )
    parser.add_argument(
        "--vocab",
        default="data/rebuild/vocab_anka_r1_33114.json",
        help="Salt-okunur sözlük JSON yolu",
    )
    parser.add_argument("--roots", default="data/lexicon/roots.tsv", help="Kök sözlüğü TSV yolu")
    parser.add_argument(
        "--no-zero-oov-lower",
        action="store_true",
        help="zero_oov_lower yedeklemesini devre dışı bırak",
    )
    parser.add_argument(
        "--no-literal-entity",
        action="store_true",
        help="literal_entity_mode bayrağını devre dışı bırak",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"DPO girdi dosyası bulunamadı: {args.input}")
    if not os.path.exists(args.vocab):
        raise FileNotFoundError(f"Sözlük dosyası bulunamadı: {args.vocab}")
    if not os.path.exists(args.roots):
        raise FileNotFoundError(f"Kök sözlüğü bulunamadı: {args.roots}")

    lexicon = LexiconManager()
    lexicon.load_from_tsv(args.roots)
    graph = build_default_graph()
    compiler = CrystalCompiler(lexicon, graph)

    vocab = Vocabulary()
    vocab.load(args.vocab, freeze=True)
    tokenizer = KristalTokenizer(
        compiler,
        vocab,
        literal_entity_mode=not args.no_literal_entity,
        zero_oov_lower=not args.no_zero_oov_lower,
    )

    bos_id = vocab.encode("<BOS>")
    eos_id = vocab.encode("<EOS>")
    unk_id = vocab.encode("<UNK>")
    inst_start_id = vocab.encode("<INSTRUCTION>")
    inst_end_id = vocab.encode("</INSTRUCTION>")
    output_start_id = vocab.encode("<OUTPUT>")
    output_end_id = vocab.encode("</OUTPUT>")

    tokenized_records: List[Dict[str, List[int]]] = []
    total_tokens = 0
    total_unks = 0
    raw_count = 0

    with open(args.input, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            raw_count += 1
            data = json.loads(line)
            prompt_text = str(data.get("prompt", "")).strip()
            chosen_text = str(data.get("chosen", "")).strip()
            rejected_text = str(data.get("rejected", "")).strip()
            if not prompt_text or not chosen_text or not rejected_text:
                raise ValueError(f"Satır {line_no}: prompt/chosen/rejected boş olamaz")
            if chosen_text == rejected_text:
                raise ValueError(f"Satır {line_no}: chosen ve rejected eşit olamaz")

            prompt_raw = _strip_bos_eos(tokenizer.encode(prompt_text), bos_id, eos_id)
            chosen_raw = _strip_bos_eos(tokenizer.encode(chosen_text), bos_id, eos_id)
            rejected_raw = _strip_bos_eos(tokenizer.encode(rejected_text), bos_id, eos_id)

            prompt_ids = [bos_id, inst_start_id] + prompt_raw + [inst_end_id, output_start_id]
            chosen_ids = chosen_raw + [output_end_id, eos_id]
            rejected_ids = rejected_raw + [output_end_id, eos_id]

            if not prompt_ids or not chosen_ids or not rejected_ids:
                raise ValueError(f"Satır {line_no}: tokenize edilmiş alanlardan biri boş")

            for seq in (prompt_ids, chosen_ids, rejected_ids):
                total_tokens += len(seq)
                total_unks += sum(1 for tid in seq if tid == unk_id)

            tokenized_records.append(
                {
                    "prompt_ids": prompt_ids,
                    "chosen_ids": chosen_ids,
                    "rejected_ids": rejected_ids,
                }
            )

    if len(tokenized_records) != raw_count:
        raise RuntimeError(f"Satır sayısı uyuşmuyor: çıktı={len(tokenized_records)} != girdi={raw_count}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for rec in tokenized_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    unk_ratio = (100.0 * total_unks / total_tokens) if total_tokens else 0.0
    print(f"Girdi:  {args.input} ({raw_count} satır)")
    print(f"Çıktı:  {args.output} ({len(tokenized_records)} satır)")
    print(f"Sözlük: {args.vocab} ({len(vocab.stoi)} token, salt-okunur)")
    print(f"Toplam token: {total_tokens} | <UNK>: {total_unks} (%{unk_ratio:.4f})")


if __name__ == "__main__":
    main()
