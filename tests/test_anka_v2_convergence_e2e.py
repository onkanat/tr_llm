"""Anka v2.2 — Uçtan Uca Birleşik Kristal Geri-Yakınsama Entegrasyon Testi.

Tek bir `AnkaV2Engine` üzerinde tüm 4 Kristal sütununun uyum içinde çalıştığını doğrular:
1. Morfotaktik FSM-Kılavuzlu Çıkarım (0 sahipsiz ek, 0 yapısal sızıntı)
2. Epistemik Merak (`CuriosityEngine`) + 14 alanlı `future_train_vector.jsonl` kaydı
3. Morfolojik Kök + Eğitilmiş `TriModalRouter` alan yönlendirmesi
4. Paylaşımlı `"__retriever__"` LoRA `AnkaV2BiEncoder` (0 harici E5, sıcak-değişimle alan LoRA'sı korunur)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.index_anka_biencoder_qdrant import index_documents_with_biencoder
from scripts.train_anka_v2_biencoder import parse_args as parse_bi_args, train_biencoder
from scripts.train_anka_v2_router import parse_args as parse_router_args, train_router
from src.compiler.decompiler import SUFFIX_EXACTS, SUFFIX_PREFIXES
from src.llm.anka_v2 import AnkaV2Config, AnkaV2Model
from src.llm.anka_v2_engine import AnkaV2Engine
from src.llm.anka_v2_lora import LoRAConfig, LoRALinear, inject_lora, save_lora_adapter
from src.llm.tokenizer import Vocabulary
from src.rag.vector_memory import VectorMemory
from tests.test_future_train_vector_schema import sema_sorunlari

REPO_ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = REPO_ROOT / "data" / "rebuild" / "vocab_anka_r1_33114.json"
ROOTS_PATH = REPO_ROOT / "data" / "lexicon" / "roots.tsv"


def test_full_anka_v2_2_convergence_stack_end_to_end(tmp_path: Path) -> None:
    vocab = Vocabulary()
    vocab.load(str(VOCAB_PATH), freeze=True)

    torch.manual_seed(42)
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
    base = AnkaV2Model(cfg)
    base_ckpt = tmp_path / "base_sft_v2.pt"
    base.save_checkpoint(str(base_ckpt))

    # 1. Üç alan LoRA adaptörü oluştur (r=4, alpha=8 -> Bi-Encoder ile aynı LoRA şekli!)
    lora_cfg = LoRAConfig(r=4, alpha=8.0, dropout=0.0)
    domain_paths = {}
    for dom, val in (("legal", 0.04), ("marangoz", -0.04), ("bahcivan", 0.02)):
        m = AnkaV2Model(cfg)
        m.load_state_dict(base.state_dict())
        inject_lora(m, lora_cfg, freeze_base=True)
        with torch.no_grad():
            for mod in m.modules():
                if isinstance(mod, LoRALinear):
                    mod.lora_b.fill_(val)
        p = tmp_path / f"lora_{dom}.pt"
        save_lora_adapter(m, lora_cfg, str(p), extra_meta={"domain": dom})
        domain_paths[dom] = str(p)

    # 2. Mini TriModalRouter eğit
    router_ckpt = tmp_path / "router.pt"
    dom_samples = {
        "base": ["Türkiye'nin başkenti neresidir?", "Suyun kaynama noktası kaçtır?"],
        "legal": ["4857 sayılı İş Kanunu ihbar süresi nedir?", "6698 KVKK başvuru süresi?"],
        "marangoz": ["Masif ahşap zımpara seçimi?", "Kırlangıç kuyruğu geçme nasıl yapılır?"],
        "bahcivan": ["Gül budama zamanı nedir?", "Domates fidesi nasıl sulanır?"],
    }
    jpaths = {}
    for dom, qs in dom_samples.items():
        jp = tmp_path / f"r_{dom}.jsonl"
        jp.write_text(
            "\n".join(json.dumps({"input": q, "output": "yanıt"}, ensure_ascii=False) for q in qs),
            encoding="utf-8",
        )
        jpaths[dom] = str(jp)
    train_router(
        parse_router_args(
            [
                "--checkpoint", str(base_ckpt),
                "--save-path", str(router_ckpt),
                "--vocab", str(VOCAB_PATH),
                "--roots", str(ROOTS_PATH),
                "--base-jsonl", jpaths["base"],
                "--legal-jsonl", jpaths["legal"],
                "--marangoz-jsonl", jpaths["marangoz"],
                "--bahcivan-jsonl", jpaths["bahcivan"],
                "--router-dim", "32",
                "--epochs", "6",
                "--batch-size", "4",
                "--device", "cpu",
            ]
        )
    )

    # 3. Paylaşımlı AnkaV2BiEncoder (aynı r=4 LoRA şekli) eğit
    bi_ckpt = tmp_path / "biencoder.pt"
    pair_file = tmp_path / "pairs.jsonl"
    pairs = [
        ("4857 sayılı İş Kanunu Madde 17 ihbar süresi", "İş Kanunu (Sayı: 4857) Madde 17: İhbar süresi iki haftadır."),
        ("Gül budama zamanı", "Güller ilkbahar başında 45 derece açıyla budanır."),
        ("Ahşap zımpara sırası", "Ahşap yüzeyde önce 120 sonra 220 numara zımpara kullanılır."),
        ("Türkiye başkenti", "Türkiye'nin başkenti Ankara'dır."),
    ]
    pair_file.write_text(
        "\n".join(json.dumps({"query": q, "passage": p}, ensure_ascii=False) for q, p in pairs),
        encoding="utf-8",
    )
    train_biencoder(
        parse_bi_args(
            [
                "--checkpoint", str(base_ckpt),
                "--save-path", str(bi_ckpt),
                "--vocab", str(VOCAB_PATH),
                "--roots", str(ROOTS_PATH),
                "--pair-jsonl", str(pair_file),
                "--val-size", "2",
                "--max-length", "64",
                "--lora-r", "4",
                "--lora-alpha", "8",
                "--steps", "4",
                "--batch-size", "4",
                "--eval-every", "4",
                "--device", "cpu",
            ]
        )
    )

    # 4. Birleşik AnkaV2Engine kur (FSM + Epistemik + TriModalRouter + Paylaşımlı Bi-Encoder!)
    ftv_path = tmp_path / "future_train_vector.jsonl"
    eng = AnkaV2Engine(
        checkpoint_path=str(base_ckpt),
        vocab_path=str(VOCAB_PATH),
        roots_path=str(ROOTS_PATH),
        device="cpu",
        qdrant_url=None,
        use_fsm=True,
        use_epistemic=True,
        epistemic_tau=1.5,
        epistemic_similarity_threshold=0.1,
        future_train_path=str(ftv_path),
        record_epistemic_failures=True,
        router_state_path=str(router_ckpt),
        biencoder_path=str(bi_ckpt),
        embedder_type="anka_biencoder",
    )
    for name, path in domain_paths.items():
        eng.register_adapter(name, path)

    # İç __retriever__ kullanıcıya görünmemeli, ama embedder backend anka_biencoder olmalı
    assert eng.adapter_names == ["bahcivan", "legal", "marangoz"]
    assert eng.embedder_backend == "anka_biencoder"
    assert eng.router.has_neural_router is True

    # In-memory Qdrant kanun_madde_kristal koleksiyonu bağla ve paylaşımlı Bi-Encoder ile indeksle
    vm = VectorMemory(collection_name="kanun_madde_kristal", vector_size=32, location=":memory:")
    index_documents_with_biencoder(
        [{"text": pairs[0][1], "law_no": "4857", "madde": "Madde 17", "source_file": "4857.txt"}],
        eng._biencoder,
        eng._rag_tokenizer,
        eng.vocab,
        vm,
        batch_size=2,
    )
    eng._memories["kanun_madde_kristal"] = vm

    # 5. Tam uçtan uca sorgu: auto routing + paylaşımlı Bi-Encoder RAG + FSM decode + Epistemik kayıt!
    res = eng.ask(
        query="4857 sayılı İş Kanunu Madde 17 ihbar süresi nedir?",
        adapter="auto",
        use_rag=True,
        max_new_tokens=16,
        temperature=0.0,
    )
    assert res["adapter"] == "legal"
    assert res["route"]["routing_mode"] == "trimodal"
    assert res["rag_used"] is True
    assert res["rag_collection"] == "kanun_madde_kristal"
    assert res["embedder_backend"] == "anka_biencoder"
    assert res["fsm_enabled"] is True
    assert res["fsm_stats"]["total_steps"] > 0
    assert res["epistemic"] is not None
    assert res["epistemic"]["entropy_pre"] > 0.0
    # FSM çıktısında ham ek sızıntısı 0
    for w in (res["response_text"] or "").split():
        assert not (w.startswith(SUFFIX_PREFIXES) or w in SUFFIX_EXACTS)

    # Epistemik başarısızlık (rastgele model yüksek entropi + yüksek RAG skoru) 14 alanlı şemayla yazılmış olmalı
    assert res["epistemic"]["epistemic_failure"] is True
    assert res["epistemic"]["future_train_recorded"] is True
    rows = [json.loads(ln) for ln in ftv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    assert sema_sorunlari(rows[0]) == []

    # Paylaşımlı Bi-Encoder çağrısı sonrası aktif alan adaptörü ("legal") korunmuş olmalı!
    assert eng.active_adapter == "legal"

    eng.close()
