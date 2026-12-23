#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/clean_marangoz_dataset.py

marangoz_canonical_sft.jsonl içindeki alan-dışı tarih/dizin kartlarını
(ör. 'Cumhuriyet dönemi Türk tarihi uzmanı olarak cevapla.', Toroslar/Attila dizin kayıtları)
orijinal dosyaya DOKUNMADAN ayıklayıp temiz bir kopya üretir.
"""

from __future__ import annotations

import argparse
import json
import os
import re

NON_CARPENTRY_INST_RE = re.compile(
    r"(cumhuriyet\s+dönemi|türk\s+tarihi\s+uzmanı|hukuk\s+uzmanı|bahçıvan|berber|edebiyat|coğrafya)",
    re.IGNORECASE,
)
NOISE_TEXT_RE = re.compile(
    r"(türk_tarih_seti|actium\s+muharebesi|toros\s+mmtakası|dizin,\s*\"toroslar\"|\"attila\",\s*sayfa)",
    re.IGNORECASE,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Marangoz SFT veri hijyeni temizleyicisi")
    parser.add_argument("--input", default="data/pedagogy/marangoz_canonical_sft.jsonl")
    parser.add_argument("--output", default="data/pedagogy/marangoz_canonical_sft_clean.jsonl")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Girdi bulunamadı: {args.input}")

    kept = []
    removed = []
    with open(args.input, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            inst = str(row.get("instruction", ""))
            inp = str(row.get("input", ""))
            out = str(row.get("output", ""))
            if NON_CARPENTRY_INST_RE.search(inst) or NOISE_TEXT_RE.search(f"{inst} {inp} {out}"):
                removed.append((idx, inst[:70]))
            else:
                kept.append(row)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Girdi:     {args.input} ({len(kept) + len(removed)} satır)")
    print(f"Temiz:     {args.output} ({len(kept)} satır)")
    print(f"Ayıklanan: {len(removed)} alan-dışı tarih/dizin kaydı")


if __name__ == "__main__":
    main()
