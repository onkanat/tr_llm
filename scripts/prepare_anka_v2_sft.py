#!/usr/bin/env python3
"""Anka v2 — Faz 4a SFT + RAG-Alıntı (512-Blok, Hedef-Maskeli) Veri Derleyicisi.

Özellikler:
- Heterojen Türkçe SFT kaynaklarını tek kanonik zarfa dönüştürür:
    * Repo JSONL: pure_base_sft_v4, rag_alinti_sft, legal/marangoz/bahcivan
    * .105 / harici JSONL & JSONL.GZ: AlicanKiraz0 (system/user/assistant),
      barandinho verified (system_prompt/user_prompt/final_answer)
    * Alpaca JSON: TFLai__Turkish-Alpaca (data.json)
    * Merve CSV: merve__turkish_instructions (talimat/giriş/çıktı)
    * Parquet SFT: oztrkoguz__Open_Math_Instruct_Turkish vb.
- Sentetik <BELGE> RAG-Alıntı + Bilmeme (Abstention) üreteci:
    * data/legal_korpus/*.txt kanun maddelerinden ve gts_definitions.txt'den
      512 token içine tam sığan birebir alıntılı + %10 negatif ("belgede yok") örnek üretir.
- Sıfır kırpma, sıfır sızıntı:
    * total_len > block_size olan örnekler yarım kırpılmaz, elenir.
    * blake2b(prompt) % val_mod == 0 kuralıyla prompt düzeyinde sıfır sızıntılı train/val ayrımı.
- Çıktı:
    * train_tokens.bin (uint16), train_index.npy (int64, shape [N, 3]: [offset, prompt_len, total_len])
    * val_tokens.bin (uint16), val_index.npy (int64, shape [M, 3])
    * sft.meta.json (kaynak dağılımı, UNK oranı, uzunluk yüzdelikleri, SHA256).
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import Counter
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.frozen_guard import check_frozen_save_path
from src.llm.prompt_contract import render_prompt
from src.llm.tokenizer import KristalTokenizer, Vocabulary

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WS_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_SPAM_RE = re.compile(
    r"(deneme\s*bonusu|bahis\s*siteleri|canlı\s*casino|freespin|çevrimsiz\s*bonus|slot\s*oyun)",
    re.IGNORECASE,
)
_MADDE_SPLIT_RE = re.compile(r"(?m)^(?=(?:Madde|MADDE|Ek Madde|Geçici Madde)\s+\d+)")
_DOUBLED_PREFIX_RE = re.compile(
    r"^(?:(?:Teknik Çözüm|Usta Marangoz|Usta Cevabı|Teknik Rapor)\s*:\s*){2,}",
    re.IGNORECASE,
)

# Kanun dosya adı -> resmi başlık + sayı (index_semantic_qdrant.py ile birebir aynı zarf)
_LAW_TITLE_MAP: Dict[str, Tuple[str, str]] = {
    "0657_devlet_memurlari_kanunu.txt": ("Devlet Memurları Kanunu", "657"),
    "2577_idari_yargilama_usulu_kanunu.txt": ("İdari Yargılama Usulü Kanunu", "2577"),
    "2872_cevre_kanunu.txt": ("Çevre Kanunu", "2872"),
    "3194_imar_kanunu.txt": ("İmar Kanunu", "3194"),
    "4708_yapi_denetimi_hakkinda_kanun.txt": ("Yapı Denetimi Hakkında Kanun", "4708"),
    "4721_turk_medeni_kanunu.txt": ("Türk Medeni Kanunu", "4721"),
    "4857_is_kanunu.txt": ("İş Kanunu", "4857"),
    "5237_turk_ceza_kanunu.txt": ("Türk Ceza Kanunu", "5237"),
    "5271_ceza_muhakemeleri_kanunu.txt": ("Ceza Muhakemesi Kanunu", "5271"),
    "5378_engelliler_hakkinda_kanun.txt": ("Engelliler Hakkında Kanun", "5378"),
    "5510_sosyal_sigortalar_ve_genel_saglik_sigortasi_kanunu.txt": ("Sosyal Sigortalar ve Genel Sağlık Sigortası Kanunu", "5510"),
    "6098_turk_borclar_kanunu.txt": ("Türk Borçlar Kanunu", "6098"),
    "6100_hukuk_muhakemeleri_kanunu.txt": ("Hukuk Muhakemeleri Kanunu", "6100"),
    "6331_is_sagligi_ve_guvenligi_kanunu.txt": ("İş Sağlığı ve Güvenliği Kanunu", "6331"),
    "6446_elektrik_piyasasi_kanunu.txt": ("Elektrik Piyasası Kanunu", "6446"),
    "6502_tuketicinin_korunmasi_hakkinda_kanun.txt": ("Tüketicinin Korunması Hakkında Kanun", "6502"),
    "6698_kisisel_verilerin_korunmasi_kanunu.txt": ("Kişisel Verilerin Korunması Kanunu", "6698"),
}

_WORKER_TOK: Optional[KristalTokenizer] = None
_WORKER_BOS_ID: int = 2
_WORKER_EOS_ID: int = 3
_WORKER_OUT_CLOSE_ID: int = 9
_WORKER_UNK_ID: int = 0
_WORKER_BLOCK_SIZE: int = 512


def _clean_text(text: str) -> str:
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = _URL_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s)
    s = _MULTI_NL_RE.sub("\n\n", s)
    return s.strip()


def _normalize_record(
    row: Dict[str, Any],
    source_name: str,
) -> Optional[Tuple[str, str, str, str]]:
    """Farklı SFT şemalarını (instruction, input_text, output_text, source) dörtlüsüne çevirir."""
    if not isinstance(row, dict):
        return None

    ins = ""
    inp = ""
    out = ""

    if "output" in row and ("instruction" in row or "input" in row):
        ins = str(row.get("instruction") or "")
        inp = str(row.get("input") or "")
        out = str(row.get("output") or "")
    elif "assistant" in row and "user" in row:
        ins = str(row.get("system") or "Soruyu açık, doğru ve akıcı Türkçe ile yanıtla.")
        inp = str(row.get("user") or "")
        out = str(row.get("assistant") or "")
    elif "final_answer" in row and "user_prompt" in row:
        ins = str(row.get("system_prompt") or "Soruyu açık, doğru ve akıcı Türkçe ile yanıtla.")
        inp = str(row.get("user_prompt") or "")
        out = str(row.get("final_answer") or "")
    elif "response" in row and "prompt" in row:
        ins = str(row.get("system") or "Soruyu açık, doğru ve akıcı Türkçe ile yanıtla.")
        inp = str(row.get("prompt") or "")
        out = str(row.get("response") or "")
    elif "çıktı" in row or " çıktı" in row:
        ins = str(row.get("talimat") or row.get(" talimat") or "")
        inp = str(row.get("giriş") or row.get(" giriş") or "")
        out = str(row.get("çıktı") or row.get(" çıktı") or "")
    elif "answer" in row and ("question" in row or "problem" in row):
        ins = "Aşağıdaki soruyu adım adım ve doğru biçimde yanıtla."
        inp = str(row.get("question") or row.get("problem") or "")
        out = str(row.get("answer") or "")
    elif "cevap" in row and "soru" in row:
        ins = str(row.get("instruction") or "Soruyu açık, doğru ve akıcı Türkçe ile yanıtla.")
        inp = str(row.get("soru") or "")
        out = str(row.get("cevap") or "")
    else:
        return None

    ins = _clean_text(ins)
    inp = _clean_text(inp)
    out = _clean_text(out)
    out = _DOUBLED_PREFIX_RE.sub("Teknik Çözüm: ", out)
    if not out or (not ins and not inp):
        return None
    if len(out) < 4:
        return None
    if _SPAM_RE.search(ins) or _SPAM_RE.search(inp) or _SPAM_RE.search(out):
        return None
    # Aşırı uzun ham metinleri tokenize etmeden hızlıca ele (512 morfem ≈ 1800-2200 karakter üstü imkansız)
    if len(ins) + len(inp) + len(out) > 2600:
        return None
    return (ins, inp, out, source_name)


def iter_jsonl_records(
    path: str,
    source_name: str,
    max_records: int = 0,
) -> Iterator[Tuple[str, str, str, str]]:
    opener = gzip.open if path.endswith(".gz") else open
    count = 0
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rec = _normalize_record(row, source_name)
            if rec is not None:
                yield rec
                count += 1
                if max_records > 0 and count >= max_records:
                    return


def iter_alpaca_json_records(
    path: str,
    source_name: str,
    max_records: int = 0,
) -> Iterator[Tuple[str, str, str, str]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    if not isinstance(data, list):
        return
    count = 0
    for row in data:
        rec = _normalize_record(row, source_name)
        if rec is not None:
            yield rec
            count += 1
            if max_records > 0 and count >= max_records:
                return


def iter_csv_records(
    path: str,
    source_name: str,
    max_records: int = 0,
) -> Iterator[Tuple[str, str, str, str]]:
    count = 0
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip(): v for k, v in row.items() if k is not None}
            rec = _normalize_record(cleaned, source_name)
            if rec is not None:
                yield rec
                count += 1
                if max_records > 0 and count >= max_records:
                    return


def iter_parquet_records(
    path: str,
    source_name: str,
    max_records: int = 0,
) -> Iterator[Tuple[str, str, str, str]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    count = 0
    for batch in pf.iter_batches(batch_size=500):
        for row in batch.to_pylist():
            rec = _normalize_record(row, source_name)
            if rec is not None:
                yield rec
                count += 1
                if max_records > 0 and count >= max_records:
                    return


def generate_synthetic_rag_records(
    legal_dir: Optional[str],
    gts_txt: Optional[str],
    target_count: int,
    seed: int = 20261214,
) -> List[Tuple[str, str, str, str]]:
    """Kanun maddeleri ve GTS tanımlarından birebir <BELGE> alıntılı + %10 negatif örnek üretir."""
    if target_count <= 0:
        return []
    rng = random.Random(seed)
    articles: List[Tuple[str, str, str]] = []  # (kanun_ad, madde_baslik, govde)

    if legal_dir and os.path.isdir(legal_dir):
        for path in sorted(glob.glob(os.path.join(legal_dir, "*.txt"))):
            fname = os.path.basename(path)
            law_name = fname.replace(".txt", "").replace("_", " ").title()
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                raw = f.read()
            chunks = _MADDE_SPLIT_RE.split(raw)
            for ch in chunks:
                ch = _clean_text(ch)
                if len(ch) < 60 or len(ch) > 900:
                    continue
                m = re.match(r"^((?:Madde|MADDE|Ek Madde|Geçici Madde)\s+\d+)", ch)
                if not m:
                    continue
                madde_no = m.group(1)
                articles.append((law_name, madde_no, ch))

    gts_entries: List[Tuple[str, str]] = []
    if gts_txt and os.path.isfile(gts_txt):
        with open(gts_txt, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if ":" in line and 25 <= len(line) <= 450:
                    term, defn = line.split(":", 1)
                    term = term.strip()
                    defn = defn.strip()
                    if 2 <= len(term) <= 40 and len(defn) >= 15:
                        gts_entries.append((term, defn))
                if len(gts_entries) >= 8000:
                    break

    q_templates_law = [
        "{law} {madde} ne düzenlemektedir?",
        "{law} {madde} hükmü nedir?",
        "Verilen belgede {madde} ne diyor?",
        "{madde} uyarınca kural nedir?",
    ]
    q_templates_gts = [
        "Belgeye göre '{term}' ne anlama gelir?",
        "'{term}' kavramı verilen belgede nasıl tanımlanmaktadır?",
        "'{term}' sözcüğünün tanımı nedir?",
    ]
    abstention_replies = [
        "Verilen belgede bu sorunun yanıtına ilişkin bir bilgi yer almamaktadır.",
        "Belge incelendiğinde sorulan konuya dair herhangi bir hüküm veya bilgi bulunmamaktadır.",
        "Sunulan belgede bu soru hakkında doğrudan bir açıklama mevcut değildir.",
    ]

    records: List[Tuple[str, str, str, str]] = []
    n_neg = max(1, int(target_count * 0.10))
    n_pos = target_count - n_neg

    # Pozitif kanun + GTS alıntıları
    if articles:
        n_law = n_pos if not gts_entries else int(n_pos * 0.70)
        for _ in range(n_law):
            law, madde, body = rng.choice(articles)
            # İlk 1-2 cümleyi birebir alıntıla
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if len(s.strip()) >= 15]
            quote = " ".join(sents[:2]) if sents else body[:320]
            if len(quote) > 420:
                quote = quote[:420].rsplit(" ", 1)[0] + "."
            q = rng.choice(q_templates_law).format(law=law, madde=madde)
            inp = f"<BELGE> {law} — {body} </BELGE> {q}"
            out = f"{law} {madde} uyarınca: {quote} (kaynak: {madde})."
            records.append(("Belgeye dayanarak yanıtla.", inp, out, "synth_rag_law"))

    if gts_entries:
        rem = n_pos - len(records)
        for _ in range(max(0, rem)):
            term, defn = rng.choice(gts_entries)
            q = rng.choice(q_templates_gts).format(term=term)
            inp = f"<BELGE> {term}: {defn} </BELGE> {q}"
            out = f"Belgeye göre {term}: {defn}"
            records.append(("Belgeye dayanarak yanıtla.", inp, out, "synth_rag_gts"))

    # Negatif (bilmeme / abstention) örnekleri: belge başka bir maddeden, soru bambaşka bir maddeden/terimden
    if len(articles) >= 2:
        for _ in range(n_neg):
            law1, madde1, body1 = rng.choice(articles)
            law2, madde2, _ = rng.choice(articles)
            if law1 == law2 and madde1 == madde2:
                continue
            q = rng.choice(q_templates_law).format(law=law2, madde=madde2)
            inp = f"<BELGE> {law1} — {body1} </BELGE> {q}"
            out = rng.choice(abstention_replies)
            records.append(
                (
                    "Yalnızca verilen belgeye dayanarak yanıtla; belgede bilgi yoksa açıkça belirt.",
                    inp,
                    out,
                    "synth_rag_abstention",
                )
            )

    rng.shuffle(records)
    return records


def generate_numeric_fidelity_rag_records(
    legal_dir: Optional[str],
    target_count: int,
    seed: int = 20261215,
) -> List[Tuple[str, str, str, str]]:
    """Canlı kanun_madde_sem zarfıyla birebir örtüşen, sayısal ve bent-birebir RAG-Alıntı örnekleri üretir.

    Amaç:
    - 'İş Kanunu (Sayı: 4857) Madde 17 - ...' biçiminde kanun sayısını (4857, 6698 vb.)
      tek rakam bile değiştirmeden aktarmayı öğretmek.
    - 'a) ... b) ... c) ...' bent listelerini atlamadan baştan itibaren birebir alıntılatmak.
    """
    if target_count <= 0 or not legal_dir or not os.path.isdir(legal_dir):
        return []

    rng = random.Random(seed)
    articles: List[Tuple[str, str, str, str]] = []  # (law_name, law_no, madde, body)
    clause_articles: List[Tuple[str, str, str, str]] = []

    for path in sorted(glob.glob(os.path.join(legal_dir, "*.txt"))):
        fname = os.path.basename(path)
        if fname in _LAW_TITLE_MAP:
            law_name, law_no = _LAW_TITLE_MAP[fname]
        else:
            parts = fname.replace(".txt", "").split("_", 1)
            law_no = parts[0].lstrip("0") or parts[0]
            law_name = (parts[1] if len(parts) > 1 else parts[0]).replace("_", " ").title()
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        for ch in _MADDE_SPLIT_RE.split(raw):
            ch = _clean_text(ch)
            if len(ch) < 60 or len(ch) > 1050:
                continue
            m = re.match(r"^((?:Madde|MADDE|Ek Madde|Geçici Madde)\s+\d+)", ch)
            if not m:
                continue
            madde = m.group(1)
            item = (law_name, law_no, madde, ch)
            articles.append(item)
            if "a)" in ch and "b)" in ch:
                clause_articles.append(item)

    if not articles:
        return []

    q_num_templates = [
        "{law_no} sayılı {law_name} {madde} ne düzenlemektedir?",
        "{law_name} {madde} hükmünü kanun numarasıyla birlikte aktar.",
        "Belgeye göre {law_no} sayılı kanunun {madde} düzenlemesi nedir?",
        "{madde} uyarınca kural ve süreler nelerdir?",
    ]
    q_id_templates = [
        "Verilen belge hangi kanunun kaçıncı maddesine aittir?",
        "Bu hüküm hangi sayılı kanunun hangi maddesinde yer alır?",
    ]

    records: List[Tuple[str, str, str, str]] = []
    for i in range(target_count):
        # %35 bentli (a/b/c) maddelere, %65 tüm maddelere ağırlık ver
        if clause_articles and (i % 100) < 35:
            law_name, law_no, madde, body = rng.choice(clause_articles)
        else:
            law_name, law_no, madde, body = rng.choice(articles)

        doc = f"{law_name} (Sayı: {law_no}) {body}"
        if (i % 5) == 0:
            # Kanun sayısı + madde numarası sadakat sorusu
            q = rng.choice(q_id_templates)
            first_sent = re.split(r"(?<=[.!?])\s+", body)[0].strip()
            if len(first_sent) > 260:
                first_sent = first_sent[:260].rsplit(" ", 1)[0] + "."
            out = (
                f"Verilen belge {law_no} sayılı {law_name} {madde} hükmüne aittir. "
                f"Madde metnine göre: {first_sent}"
            )
        else:
            # Tam ve sıralı alıntı (a) bendinden başlayarak kırpmadan aktar)
            q = rng.choice(q_num_templates).format(
                law_no=law_no, law_name=law_name, madde=madde
            )
            quote = body if len(body) <= 460 else body[:460].rsplit(" ", 1)[0] + "."
            out = f"{law_no} sayılı {law_name} {madde} uyarınca: {quote}"

        inp = f"<BELGE> {doc} </BELGE> {q}"
        records.append(("Belgeye dayanarak yanıtla.", inp, out, "synth_rag_numeric"))

    rng.shuffle(records)
    return records


def generate_domain_rag_cards(
    jsonl_paths: Sequence[str],
    target_count: int,
    seed: int = 20261216,
) -> List[Tuple[str, str, str, str]]:
    """Marangoz, bahçıvan ve genel bilgi JSONL kayıtlarından `<BELGE> konu — yanıt </BELGE>` SFT örnekleri üretir."""
    if target_count <= 0 or not jsonl_paths:
        return []
    rng = random.Random(seed)
    pool: List[Tuple[str, str]] = []
    for spec in jsonl_paths:
        for path in sorted(glob.glob(spec)) or ([spec] if os.path.isfile(spec) else []):
            for ins, inp, out, _ in iter_jsonl_records(path, os.path.basename(path)):
                if "<BELGE>" in inp or "<BELGE>" in out:
                    continue
                topic = inp if inp else ins
                if len(topic) < 8 or len(out) < 15 or len(topic) + len(out) > 900:
                    continue
                pool.append((topic, out))

    if not pool:
        return []

    records: List[Tuple[str, str, str, str]] = []
    for _ in range(target_count):
        topic, ans = rng.choice(pool)
        doc = f"{topic} — {ans}"
        inp = f"<BELGE> {doc} </BELGE> {topic}"
        records.append(("Belgeye dayanarak yanıtla.", inp, ans, "synth_rag_domain_card"))
    rng.shuffle(records)
    return records


def _worker_init(vocab_path: str, roots_path: str, block_size: int) -> None:
    global _WORKER_TOK, _WORKER_BOS_ID, _WORKER_EOS_ID, _WORKER_OUT_CLOSE_ID, _WORKER_UNK_ID, _WORKER_BLOCK_SIZE
    vocab = Vocabulary()
    vocab.load(vocab_path, freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(roots_path)
    graph = build_default_graph()
    compiler = CrystalCompiler(lex, graph, vocab=vocab)

    # Sıcak derleme önbelleği (308K tok/s hız deseninin aynısı)
    orig_compile = compiler.compile
    cache: Dict[str, Any] = {}
    max_cache = 250_000

    def cached_compile(word: str) -> Any:
        if len(word) > 36:
            return {"status": "OOV", "token_vector": []}
        hit = cache.get(word)
        if hit is not None:
            return hit
        res = orig_compile(word)
        if len(cache) >= max_cache:
            cache.clear()
        cache[word] = res
        return res

    compiler.compile = cached_compile  # type: ignore[method-assign]
    _WORKER_TOK = KristalTokenizer(
        compiler, vocab, literal_entity_mode=True, zero_oov_lower=True
    )
    _WORKER_BOS_ID = vocab.encode("<BOS>")
    _WORKER_EOS_ID = vocab.encode("<EOS>")
    _WORKER_OUT_CLOSE_ID = vocab.encode("</OUTPUT>")
    _WORKER_UNK_ID = vocab.encode("<UNK>")
    _WORKER_BLOCK_SIZE = block_size


def _encode_batch(
    batch: List[Tuple[str, str, str, str]],
) -> List[Tuple[str, bool, List[int], int, int]]:
    """Döner: list of (source, is_val_key_hash_hex, full_ids, prompt_len, unk_count)."""
    assert _WORKER_TOK is not None
    tok = _WORKER_TOK
    bos_id = _WORKER_BOS_ID
    eos_id = _WORKER_EOS_ID
    out_close_id = _WORKER_OUT_CLOSE_ID
    unk_id = _WORKER_UNK_ID
    block_size = _WORKER_BLOCK_SIZE

    results: List[Tuple[str, str, List[int], int, int]] = []
    for ins, inp, out, src in batch:
        prompt_str = render_prompt(ins, inp)
        p_ids = tok.encode(prompt_str)
        if p_ids and p_ids[-1] == eos_id:
            p_ids = p_ids[:-1]

        o_ids = tok.encode(out)
        if o_ids and o_ids[0] == bos_id:
            o_ids = o_ids[1:]
        if o_ids and o_ids[-1] == eos_id:
            o_ids = o_ids[:-1]

        if len(p_ids) < 4 or len(o_ids) < 2:
            continue

        full_ids = p_ids + o_ids + [out_close_id, eos_id]
        if len(full_ids) > block_size:
            continue

        unk_count = sum(1 for i in full_ids if i == unk_id)
        # UNK patlaması olan bozuk / yabancı dil kayıtlarını at
        if unk_count / float(len(full_ids)) > 0.05:
            continue

        prompt_key = hashlib.blake2b(prompt_str.encode("utf-8"), digest_size=8).hexdigest()
        results.append((src, prompt_key, full_ids, len(p_ids), unk_count))
    return results


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sft_dataset(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    train_bin = os.path.join(args.out_dir, "train_tokens.bin")
    train_idx = os.path.join(args.out_dir, "train_index.npy")
    val_bin = os.path.join(args.out_dir, "val_tokens.bin")
    val_idx = os.path.join(args.out_dir, "val_index.npy")
    meta_path = os.path.join(args.out_dir, "sft.meta.json")

    for p in (train_bin, val_bin):
        check_frozen_save_path(p, allow_frozen_write=args.allow_frozen_write)

    t0 = time.time()
    raw_records: List[Tuple[str, str, str, str]] = []
    seen_hashes: set[bytes] = set()

    def _add_record(rec: Tuple[str, str, str, str], repeat: int = 1) -> None:
        ins, inp, out, src = rec
        h = hashlib.blake2b(f"{ins}\x1f{inp}\x1f{out}".encode("utf-8"), digest_size=12).digest()
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        for _ in range(max(1, repeat)):
            raw_records.append(rec)

    # 1. JSONL / JSONL.GZ kaynakları
    for spec in args.jsonl or []:
        # İsteğe bağlı "path:repeat:max_records" formatı desteklenir
        parts = spec.split("::")
        path = parts[0]
        repeat = int(parts[1]) if len(parts) > 1 and parts[1] else 1
        max_n = int(parts[2]) if len(parts) > 2 and parts[2] else 0
        for p in sorted(glob.glob(path)) or ([path] if os.path.exists(path) else []):
            sname = os.path.basename(p)
            for rec in iter_jsonl_records(p, sname, max_records=max_n):
                _add_record(rec, repeat=repeat)

    # 2. Alpaca JSON
    for spec in args.alpaca_json or []:
        parts = spec.split("::")
        path = parts[0]
        max_n = int(parts[1]) if len(parts) > 1 and parts[1] else 0
        if os.path.exists(path):
            sname = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
            for rec in iter_alpaca_json_records(path, sname, max_records=max_n):
                _add_record(rec)

    # 3. Merve CSV
    for spec in args.csv or []:
        parts = spec.split("::")
        path = parts[0]
        max_n = int(parts[1]) if len(parts) > 1 and parts[1] else 0
        if os.path.exists(path):
            sname = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
            for rec in iter_csv_records(path, sname, max_records=max_n):
                _add_record(rec)

    # 4. Parquet
    for spec in args.parquet or []:
        parts = spec.split("::")
        path = parts[0]
        max_n = int(parts[1]) if len(parts) > 1 and parts[1] else 0
        for p in sorted(glob.glob(path)) or ([path] if os.path.exists(path) else []):
            sname = os.path.basename(p)
            for rec in iter_parquet_records(p, sname, max_records=max_n):
                _add_record(rec)

    # 5. Sentetik RAG-Alıntı + Bilmeme (legal_korpus + gts)
    if args.rag_synth_count > 0:
        synth = generate_synthetic_rag_records(
            args.legal_dir, args.gts_txt, args.rag_synth_count, seed=args.seed
        )
        for rec in synth:
            _add_record(rec)

    # 6. Sayısal-sadakat ve bent-birebir kanun RAG-Alıntı (Tur 2)
    if getattr(args, "numeric_rag_count", 0) > 0:
        num_synth = generate_numeric_fidelity_rag_records(
            args.legal_dir, args.numeric_rag_count, seed=args.seed + 1
        )
        for rec in num_synth:
            _add_record(rec)

    # 7. Alan bilgi kartları RAG-Alıntı (marangoz / bahçıvan / genel)
    if getattr(args, "domain_rag_count", 0) > 0 and getattr(args, "domain_rag_jsonl", None):
        dom_synth = generate_domain_rag_cards(
            args.domain_rag_jsonl, args.domain_rag_count, seed=args.seed + 2
        )
        for rec in dom_synth:
            _add_record(rec)

    rng = random.Random(args.seed)
    rng.shuffle(raw_records)
    print(f"[SFT_PREP] Ham tekil/ağırlıklı kayıt: {len(raw_records):,}", flush=True)

    # Çok-işlemli derleme
    batch_size = 256
    batches = [raw_records[i : i + batch_size] for i in range(0, len(raw_records), batch_size)]

    train_tokens_parts: List[np.ndarray] = []
    train_index_rows: List[Tuple[int, int, int]] = []
    train_offset = 0

    val_tokens_parts: List[np.ndarray] = []
    val_index_rows: List[Tuple[int, int, int]] = []
    val_offset = 0

    source_counts: Counter[str] = Counter()
    lengths: List[int] = []
    total_tokens = 0
    total_unk = 0
    val_prompt_keys: set[str] = set()
    train_prompt_keys: set[str] = set()

    def _consume(encoded: List[Tuple[str, str, List[int], int, int]]) -> None:
        nonlocal train_offset, val_offset, total_tokens, total_unk
        for src, prompt_key, full_ids, prompt_len, unk_cnt in encoded:
            arr = np.asarray(full_ids, dtype=np.uint16)
            tlen = len(full_ids)
            is_val = (int(prompt_key, 16) % args.val_mod) == 0
            if is_val:
                val_tokens_parts.append(arr)
                val_index_rows.append((val_offset, prompt_len, tlen))
                val_offset += tlen
                val_prompt_keys.add(prompt_key)
            else:
                train_tokens_parts.append(arr)
                train_index_rows.append((train_offset, prompt_len, tlen))
                train_offset += tlen
                train_prompt_keys.add(prompt_key)
            source_counts[src] += 1
            lengths.append(tlen)
            total_tokens += tlen
            total_unk += unk_cnt

    if args.workers <= 1 or len(batches) <= 2:
        _worker_init(args.vocab, args.roots, args.block_size)
        for b in batches:
            _consume(_encode_batch(b))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=args.workers,
            initializer=_worker_init,
            initargs=(args.vocab, args.roots, args.block_size),
        ) as pool:
            for done_idx, enc in enumerate(pool.imap_unordered(_encode_batch, batches), 1):
                _consume(enc)
                if done_idx % 50 == 0 or done_idx == len(batches):
                    print(
                        f"  [SFT_PREP] blok {done_idx}/{len(batches)} | "
                        f"train={len(train_index_rows):,} val={len(val_index_rows):,} | "
                        f"tok={total_tokens:,} | unk={total_unk/max(1,total_tokens):.4f}",
                        flush=True,
                    )

    if not train_index_rows:
        raise RuntimeError("Hiçbir SFT eğitim örneği üretilemedi! Girdi yollarını kontrol edin.")
    if not val_index_rows:
        # Çok küçük test setlerinde val boş kalırsa son örneği val'a ayır
        val_tokens_parts.append(train_tokens_parts.pop())
        _, p_len, t_len = train_index_rows.pop()
        val_index_rows.append((0, p_len, t_len))
        val_offset = t_len
        train_offset -= t_len

    train_arr = np.concatenate(train_tokens_parts)
    val_arr = np.concatenate(val_tokens_parts)
    train_arr.tofile(train_bin)
    val_arr.tofile(val_bin)
    np.save(train_idx, np.asarray(train_index_rows, dtype=np.int64))
    np.save(val_idx, np.asarray(val_index_rows, dtype=np.int64))

    leakage = len(train_prompt_keys & val_prompt_keys)
    len_arr = np.asarray(lengths, dtype=np.int64)
    elapsed = time.time() - t0
    meta: Dict[str, Any] = {
        "arch": "anka_v2_sft",
        "block_size": args.block_size,
        "vocab": args.vocab,
        "roots": args.roots,
        "zero_oov_lower": True,
        "seed": args.seed,
        "val_mod": args.val_mod,
        "val_leakage": leakage,
        "train_examples": len(train_index_rows),
        "val_examples": len(val_index_rows),
        "train_tokens": int(len(train_arr)),
        "val_tokens": int(len(val_arr)),
        "unk_ratio": round(total_unk / max(1, total_tokens), 6),
        "length_p50": int(np.percentile(len_arr, 50)),
        "length_p90": int(np.percentile(len_arr, 90)),
        "length_p99": int(np.percentile(len_arr, 99)),
        "length_max": int(len_arr.max()),
        "source_counts": dict(source_counts.most_common()),
        "train_sha256": _sha256_file(train_bin),
        "val_sha256": _sha256_file(val_bin),
        "elapsed_sec": round(elapsed, 2),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(
        f"[SFT_PREP] TAMAM ({elapsed:.1f}s) | train={meta['train_examples']:,} ({meta['train_tokens']:,} tok) | "
        f"val={meta['val_examples']:,} ({meta['val_tokens']:,} tok) | "
        f"unk={meta['unk_ratio']:.4%} | leakage={leakage}",
        flush=True,
    )
    return meta


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anka v2 Faz 4a SFT + RAG-Alıntı veri derleyicisi")
    p.add_argument("--out-dir", default="data/anka_v2/sft_v1")
    p.add_argument("--vocab", default="data/rebuild/vocab_anka_r1_33114.json")
    p.add_argument("--roots", default="data/lexicon/roots.tsv")
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--val-mod", type=int, default=40, help="blake2b(prompt) mod val_mod == 0 -> val (~%%2.5)")
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--jsonl",
        action="append",
        default=[],
        help="JSONL/JSONL.GZ yolu (isteğe bağlı 'yol::tekrar::maks_kayit')",
    )
    p.add_argument("--alpaca-json", action="append", default=[], help="Alpaca JSON ('yol::maks_kayit')")
    p.add_argument("--csv", action="append", default=[], help="Merve CSV ('yol::maks_kayit')")
    p.add_argument("--parquet", action="append", default=[], help="Parquet SFT ('yol::maks_kayit')")
    p.add_argument("--legal-dir", default="data/legal_korpus")
    p.add_argument("--gts-txt", default="data/kulliyat_v2/gts_definitions.txt")
    p.add_argument("--rag-synth-count", type=int, default=6000)
    p.add_argument("--numeric-rag-count", type=int, default=0)
    p.add_argument("--domain-rag-jsonl", action="append", default=[])
    p.add_argument("--domain-rag-count", type=int, default=0)
    p.add_argument("--allow-frozen-write", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    build_sft_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
