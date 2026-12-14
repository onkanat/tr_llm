"""Anka v2 — Faz 4 SFT, LoRA ve Değerlendirme Hattı TDD Testleri."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.eval_anka_v2 import build_markdown_report, evaluate, parse_args as parse_eval_args
from scripts.prepare_anka_v2_sft import (
    _normalize_record,
    build_sft_dataset,
    generate_synthetic_rag_records,
    parse_args as parse_sft_prep_args,
)
from scripts.train_anka_v2_sft import (
    IndexedSFTDataset,
    parse_args as parse_sft_train_args,
    train_sft,
)
from src.llm.anka_v2 import AnkaV2Config, AnkaV2Model
from src.llm.anka_v2_engine import AnkaV2Engine
from src.llm.anka_v2_lora import (
    LoRAConfig,
    LoRALinear,
    count_trainable_params,
    inject_lora,
    load_lora_adapter,
    merge_lora,
    save_lora_adapter,
)
from src.llm.tokenizer import Vocabulary

REPO_ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = REPO_ROOT / "data" / "rebuild" / "vocab_anka_r1_33114.json"
ROOTS_PATH = REPO_ROOT / "data" / "lexicon" / "roots.tsv"


def _tiny_config(vocab_size: int = 128) -> AnkaV2Config:
    return AnkaV2Config(
        vocab_size=vocab_size,
        n_layer=2,
        n_head=4,
        n_embd=64,
        d_ff=128,
        block_size=64,
        dropout=0.0,
        tie_weights=True,
    )


def test_lora_inject_freeze_merge_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = _tiny_config(vocab_size=128)
    model = AnkaV2Model(cfg)
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        base_logits, _ = model(x)

    lora_cfg = LoRAConfig(r=4, alpha=8.0, dropout=0.0)
    replaced = inject_lora(model, lora_cfg, freeze_base=True)
    # 2 katman * 5 hedef Linear = 10
    assert len(replaced) == 10

    counts = count_trainable_params(model)
    assert counts["trainable"] > 0
    assert counts["trainable"] < counts["total_unique"] // 2

    # Başlangıçta lora_b == 0 olduğundan çıktı taban modelle özdeş olmalı
    with torch.no_grad():
        init_lora_logits, _ = model(x)
    assert torch.allclose(base_logits, init_lora_logits, atol=1e-6)

    # lora_b'ye sıfırdan farklı değer ver ve save -> load -> merge eşdeğerliğini doğrula
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.normal_(0.0, 0.05)

    with torch.no_grad():
        adapted_logits, _ = model(x)
    assert not torch.allclose(base_logits, adapted_logits, atol=1e-4)

    adapter_path = tmp_path / "tiny_lora.pt"
    save_lora_adapter(model, lora_cfg, str(adapter_path), extra_meta={"domain": "hukuk"})
    assert adapter_path.exists()

    # Aynı taban ağırlıklarına adaptörü yükle ve birleştir
    base_ckpt = tmp_path / "base.pt"
    # Orijinal tabanı geri almak için sıfırdan temiz kopya kaydetmek yerine merge öncesi state alalım
    # Önce bir kopyaya yükleyip merge edelim:
    model_clone = AnkaV2Model(cfg)
    # Taban ağırlıklarını kopyala (LoRA'sız)
    clean_sd = {}
    for k, v in model.state_dict().items():
        if ".lora_a" in k or ".lora_b" in k:
            continue
        clean_sd[k.replace(".base.", ".")] = v.clone()
    model_clone.load_state_dict(clean_sd, strict=True)
    model_clone.eval()

    loaded_cfg, meta = load_lora_adapter(model_clone, str(adapter_path), device="cpu", merge=True)
    assert loaded_cfg.r == 4
    assert meta["domain"] == "hukuk"
    assert not any(isinstance(m, LoRALinear) for m in model_clone.modules())
    assert model_clone.lm_head.weight.data_ptr() == model_clone.tok_emb.weight.data_ptr()

    with torch.no_grad():
        merged_logits, _ = model_clone(x)
    assert torch.allclose(adapted_logits, merged_logits, atol=1e-5)

    # İlk modelde merge_lora çağrısı da aynı sonucu verir
    n_merged = merge_lora(model)
    assert n_merged == 10
    with torch.no_grad():
        merged_orig, _ = model(x)
    assert torch.allclose(adapted_logits, merged_orig, atol=1e-5)


def test_indexed_sft_dataset_target_only_masking(tmp_path: Path) -> None:
    # seq = [2, 10, 11, 8, 20, 21, 9, 3]  (prompt_len=4, total_len=8)
    # prompt: [2, 10, 11, 8 (<OUTPUT>)]
    # target: [20, 21, 9 (</OUTPUT>), 3 (<EOS>)]
    seq = np.asarray([2, 10, 11, 8, 20, 21, 9, 3], dtype=np.uint16)
    tok_path = tmp_path / "train_tokens.bin"
    idx_path = tmp_path / "train_index.npy"
    seq.tofile(tok_path)
    np.save(idx_path, np.asarray([[0, 4, 8]], dtype=np.int64))

    ds = IndexedSFTDataset(str(tok_path), str(idx_path), pad_id=1, block_size=32)
    x, y = ds.build_batch([0], torch.device("cpu"))

    assert x.shape == (1, 8)
    assert y.shape == (1, 8)
    # x[0, :7] == [2, 10, 11, 8, 20, 21, 9], x[0, 7] == 1 (PAD)
    assert x[0].tolist() == [2, 10, 11, 8, 20, 21, 9, 1]
    # y[0, 0..2] (prompt hedefleri) == -100, y[0, 3..6] == [20, 21, 9, 3], y[0, 7] == -100 (PAD)
    assert y[0].tolist() == [-100, -100, -100, 20, 21, 9, 3, -100]


def test_sft_record_normalization_schemas() -> None:
    r1 = _normalize_record(
        {"instruction": "Soru sor", "input": "", "output": "Açık bir yanıt."}, "alpaca"
    )
    assert r1 is not None and r1[2] == "Açık bir yanıt."

    r2 = _normalize_record(
        {"system": "Uzmansın", "user": "Merhaba?", "assistant": "Merhaba, nasıl yardımcı olabilirim?"},
        "alican",
    )
    assert r2 is not None and r2[0] == "Uzmansın" and r2[1] == "Merhaba?"

    r3 = _normalize_record(
        {"system_prompt": "Asistan", "user_prompt": "2+2?", "final_answer": "Cevap dörttür."},
        "barandinho",
    )
    assert r3 is not None and r3[2] == "Cevap dörttür."

    r4 = _normalize_record(
        {"talimat": "Başlık öner", "giriş": "Kısa metin", "çıktı": "Yeni Başlık"}, "merve"
    )
    assert r4 is not None and r4[0] == "Başlık öner"

    # Spam elenmeli
    spam = _normalize_record(
        {"instruction": "Reklam", "input": "", "output": "Canlı casino deneme bonusu kazan!"}, "bad"
    )
    assert spam is None

    # Tur 2: bahcivan_arena soru/cevap şeması + çift Teknik Çözüm temizliği
    r5 = _normalize_record(
        {"soru": "Gül ne zaman budanır?", "cevap": "Güller ilkbahar başında budanır."},
        "bahcivan_arena",
    )
    assert r5 is not None and r5[1] == "Gül ne zaman budanır?" and "ilkbahar" in r5[2]

    r6 = _normalize_record(
        {
            "instruction": "Dolgu verniği nasıl sürülür?",
            "input": "",
            "output": "Teknik Çözüm: Teknik Çözüm: Önce zımpara yapılır.",
        },
        "marangoz",
    )
    assert r6 is not None and r6[2] == "Teknik Çözüm: Önce zımpara yapılır."


@pytest.mark.skipif(
    not (VOCAB_PATH.exists() and ROOTS_PATH.exists()),
    reason="Sözlük veya roots.tsv yok",
)
def test_sft_prep_train_lora_and_eval_smoke(tmp_path: Path) -> None:
    # 1. Küçük gerçek Türkçe JSONL + sentetik RAG oluştur
    sample_jsonl = tmp_path / "mini_sft.jsonl"
    rows = [
        {
            "instruction": "Belgeye dayanarak yanıtla.",
            "input": "<BELGE> İş Kanunu Madde 63: Haftalık çalışma süresi en çok kırk beş saattir. </BELGE> Haftalık çalışma süresi kaç saattir?",
            "output": "İş Kanunu Madde 63 uyarınca haftalık çalışma süresi en çok kırk beş saattir.",
        },
        {
            "instruction": "Soruyu kısaca yanıtla.",
            "input": "Türkiye'nin başkenti neresidir?",
            "output": "Türkiye'nin başkenti Ankara'dır.",
        },
        {
            "instruction": "Soruyu kısaca yanıtla.",
            "input": "Suyun kaynama noktası kaç derecedir? uzunuzunbirbelirtecdizgisiotuzaltikarakterdenuzun",
            "output": "Normal basınçta su yüz derecede kaynar.",
        },
        {
            "instruction": "Belgeye dayanarak yanıtla.",
            "input": "<BELGE> Türk Medeni Kanunu Madde 49: Tüzel kişiler gerekli organlara sahip olmakla fiil ehliyetini kazanırlar. </BELGE> Tüzel kişiler fiil ehliyetini nasıl kazanır?",
            "output": "Tüzel kişiler gerekli organlara sahip olmakla fiil ehliyetini kazanırlar.",
        },
    ]
    with open(sample_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sft_dir = tmp_path / "sft_out"
    prep_args = parse_sft_prep_args(
        [
            "--out-dir",
            str(sft_dir),
            "--vocab",
            str(VOCAB_PATH),
            "--roots",
            str(ROOTS_PATH),
            "--block-size",
            "128",
            "--val-mod",
            "4",
            "--workers",
            "1",
            "--rag-synth-count",
            "0",
            "--jsonl",
            str(sample_jsonl),
        ]
    )
    meta = build_sft_dataset(prep_args)
    assert meta["val_leakage"] == 0
    assert meta["train_examples"] >= 1
    assert meta["val_examples"] >= 1
    assert meta["length_max"] <= 128

    # 2. Gerçek sözlük boyutunda minik AnkaV2 taban checkpoint ve val.bin üret
    vocab = Vocabulary()
    vocab.load(str(VOCAB_PATH), freeze=True)
    tiny_cfg = AnkaV2Config(
        vocab_size=len(vocab.stoi),
        n_layer=1,
        n_head=2,
        n_embd=32,
        d_ff=64,
        block_size=128,
        dropout=0.0,
        tie_weights=True,
    )
    base_model = AnkaV2Model(tiny_cfg)
    base_ckpt = tmp_path / "base_v2.pt"
    base_model.save_checkpoint(str(base_ckpt), extra_meta={"step": 1})

    val_bin = tmp_path / "val.bin"
    np.random.default_rng(0).integers(0, len(vocab.stoi), size=600, dtype=np.uint16).tofile(val_bin)

    # 3. LoRA SFT smoke (2 adım CPU)
    lora_save = tmp_path / "sft_lora.pt"
    sft_args = parse_sft_train_args(
        [
            "--init-from",
            str(base_ckpt),
            "--sft-dir",
            str(sft_dir),
            "--save-path",
            str(lora_save),
            "--vocab",
            str(VOCAB_PATH),
            "--roots",
            str(ROOTS_PATH),
            "--replay-bin",
            str(val_bin),
            "--replay-ratio",
            "0.25",
            "--val-lm-bin",
            str(val_bin),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--eval-every",
            "2",
            "--save-every",
            "2",
            "--eval-batches",
            "2",
            "--lora-r",
            "4",
            "--lora-alpha",
            "8",
        ]
    )
    summary = train_sft(sft_args)
    assert os.path.exists(summary["best_path"])
    assert os.path.exists(summary["save_path"])

    # 4. eval_anka_v2.py (base + LoRA) smoke testi
    out_json = tmp_path / "eval.json"
    out_md = tmp_path / "eval.md"
    ev_args = parse_eval_args(
        [
            "--checkpoint",
            str(base_ckpt),
            "--lora-path",
            str(summary["best_path"]),
            "--val-bin",
            str(val_bin),
            "--vocab",
            str(VOCAB_PATH),
            "--roots",
            str(ROOTS_PATH),
            "--label",
            "smoke_test",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--batch-size",
            "2",
            "--eval-batches",
            "2",
            "--max-new-tokens",
            "8",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    report = evaluate(ev_args)
    assert out_json.exists() and out_md.exists()
    assert "val_lm" in report and report["val_lm"]["val_ppl"] > 0
    assert "digit_probes" in report and "belge_quote_suite" in report
    md_text = build_markdown_report(report)
    assert "Kapı Özeti" in md_text


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "legal_korpus").is_dir(),
    reason="data/legal_korpus yok",
)
def test_synthetic_rag_quote_and_abstention_generator() -> None:
    gts = REPO_ROOT / "data" / "kulliyat_v2" / "gts_definitions.txt"
    recs = generate_synthetic_rag_records(
        str(REPO_ROOT / "data" / "legal_korpus"),
        str(gts) if gts.exists() else None,
        target_count=40,
        seed=42,
    )
    assert len(recs) >= 35
    sources = {r[3] for r in recs}
    assert "synth_rag_law" in sources
    assert "synth_rag_abstention" in sources
    for ins, inp, out, _ in recs:
        assert "<BELGE>" in inp and "</BELGE>" in inp
        assert len(out) >= 10


@pytest.mark.skipif(
    not (VOCAB_PATH.exists() and ROOTS_PATH.exists()),
    reason="Sözlük veya roots.tsv yok",
)
def test_anka_v2_engine_hotswap_lora_and_manual_rag(tmp_path: Path) -> None:
    vocab = Vocabulary()
    vocab.load(str(VOCAB_PATH), freeze=True)
    cfg = AnkaV2Config(
        vocab_size=len(vocab.stoi),
        n_layer=1,
        n_head=2,
        n_embd=32,
        d_ff=64,
        block_size=128,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(11)
    base_model = AnkaV2Model(cfg)
    base_ckpt = tmp_path / "base_sft.pt"
    base_model.save_checkpoint(str(base_ckpt))

    # İki farklı LoRA adaptörü kaydet
    lora_cfg = LoRAConfig(r=4, alpha=8.0, dropout=0.0)
    m_a = AnkaV2Model(cfg)
    m_a.load_state_dict(base_model.state_dict())
    inject_lora(m_a, lora_cfg, freeze_base=True)
    with torch.no_grad():
        for mod in m_a.modules():
            if isinstance(mod, LoRALinear):
                mod.lora_b.fill_(0.05)
    path_a = tmp_path / "lora_legal.pt"
    save_lora_adapter(m_a, lora_cfg, str(path_a), extra_meta={"domain": "legal"})

    m_b = AnkaV2Model(cfg)
    m_b.load_state_dict(base_model.state_dict())
    inject_lora(m_b, lora_cfg, freeze_base=True)
    with torch.no_grad():
        for mod in m_b.modules():
            if isinstance(mod, LoRALinear):
                mod.lora_b.fill_(-0.05)
    path_b = tmp_path / "lora_marangoz.pt"
    save_lora_adapter(m_b, lora_cfg, str(path_b), extra_meta={"domain": "marangoz"})

    eng = AnkaV2Engine(
        checkpoint_path=str(base_ckpt),
        vocab_path=str(VOCAB_PATH),
        roots_path=str(ROOTS_PATH),
        device="cpu",
        qdrant_url=None,
    )
    res_base_before = eng.ask(
        "İhbar süresi nedir?",
        doc_text="İş Kanunu Madde 17: İhbar süresi iki haftadır.",
        max_new_tokens=6,
        temperature=0.0,
    )
    assert res_base_before["adapter"] == "base"
    assert res_base_before["rag_used"] is True
    assert res_base_before["grounding_4gram_overlap"] is not None

    eng.register_adapter("legal", str(path_a))
    eng.register_adapter("marangoz", str(path_b))
    assert eng.adapter_names == ["legal", "marangoz"]

    res_legal = eng.ask("İhbar süresi nedir?", adapter="legal", max_new_tokens=6, temperature=0.0)
    assert res_legal["adapter"] == "legal"

    res_mar = eng.ask("Zımpara seçimi?", adapter="marangoz", max_new_tokens=6, temperature=0.0)
    assert res_mar["adapter"] == "marangoz"

    # Base'e geri dönünce deterministik olarak başlangıçla özdeş yanıt vermeli
    res_base_after = eng.ask(
        "İhbar süresi nedir?",
        doc_text="İş Kanunu Madde 17: İhbar süresi iki haftadır.",
        adapter="base",
        max_new_tokens=6,
        temperature=0.0,
    )
    assert res_base_after["adapter"] == "base"
    assert res_base_after["response_text"] == res_base_before["response_text"]
    eng.close()


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "legal_korpus").is_dir(),
    reason="data/legal_korpus yok",
)
def test_parse_legal_articles_covers_4857_and_6698() -> None:
    from scripts.index_semantic_qdrant import parse_legal_articles

    docs = parse_legal_articles(str(REPO_ROOT / "data" / "legal_korpus"))
    assert len(docs) >= 3500
    law_nos = {d["law_no"] for d in docs}
    assert "4857" in law_nos
    assert "6698" in law_nos
    m17 = [d for d in docs if d["law_no"] == "4857" and d["madde"].lower() == "madde 17"]
    m63 = [d for d in docs if d["law_no"] == "4857" and d["madde"].lower() == "madde 63"]
    assert m17 and "iki hafta" in m17[0]["text"].lower()
    assert m63 and ("kırkbeş" in m63[0]["text"].lower() or "kırk beş" in m63[0]["text"].lower())


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "legal_korpus").is_dir(),
    reason="data/legal_korpus yok",
)
def test_numeric_fidelity_rag_and_jsonl_cards(tmp_path: Path) -> None:
    from scripts.index_semantic_qdrant import parse_jsonl_knowledge_cards
    from scripts.prepare_anka_v2_sft import (
        generate_domain_rag_cards,
        generate_numeric_fidelity_rag_records,
    )

    num_recs = generate_numeric_fidelity_rag_records(
        str(REPO_ROOT / "data" / "legal_korpus"), target_count=30, seed=7
    )
    assert len(num_recs) == 30
    assert any("(Sayı:" in inp and "sayılı" in out for _, inp, out, _ in num_recs)

    sample = tmp_path / "cards.jsonl"
    sample.write_text(
        "\n".join(
            [
                json.dumps(
                    {"soru": "Gül budama?", "cevap": "İlkbahar başında 45 derece açıyla budanır."},
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "instruction": "Dolgu verniği nedir?",
                        "input": "",
                        "output": "Teknik Çözüm: Teknik Çözüm: Ahşap gözeneklerini dolduran astardır.",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "instruction": "Belgeye dayanarak yanıtla.",
                        "input": "<BELGE> İç içe belge atlanmalı </BELGE> Soru?",
                        "output": "Bu satır kartlara girmemeli.",
                    },
                    ensure_ascii=False,
                ),
            ]
        ),
        encoding="utf-8",
    )
    cards = parse_jsonl_knowledge_cards([str(sample)], domain="test_dom")
    assert len(cards) == 2
    assert all("Teknik Çözüm: Teknik Çözüm:" not in c["text"] for c in cards)
    assert all("<BELGE>" not in c["text"] for c in cards)

    dom_recs = generate_domain_rag_cards([str(sample)], target_count=6, seed=9)
    assert len(dom_recs) == 6
    assert all("<BELGE>" in inp and "—" in inp for _, inp, _, _ in dom_recs)


def test_extract_statutory_ref_parser() -> None:
    from src.llm.anka_v2_engine import extract_statutory_ref

    assert extract_statutory_ref("4857 sayılı İş Kanunu Madde 17'ye göre ihbar süresi nedir?") == ("4857", "17")
    assert extract_statutory_ref("6698 KVKK m.13 başvuru süresi?") == ("6698", "13")
    assert extract_statutory_ref("4857'de haftalık çalışma süresi?") == ("4857", None)
    assert extract_statutory_ref("Türkiye'nin başkenti neresidir?") == (None, None)





