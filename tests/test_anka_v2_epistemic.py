"""Anka v2.2 — Faz 2: Epistemik Merak (`CuriosityEngine`) ve LoRA Sürekli Öğrenme TDD Testleri."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.gateway.anka_v2_retrain import AnkaV2RetrainPipeline
from src.llm.anka_v2 import AnkaV2Config, AnkaV2Model
from src.llm.anka_v2_epistemic import AnkaV2EpistemicMonitor
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from tests.test_future_train_vector_schema import sema_sorunlari

REPO_ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = REPO_ROOT / "data" / "rebuild" / "vocab_anka_r1_33114.json"
ROOTS_PATH = REPO_ROOT / "data" / "lexicon" / "roots.tsv"


@pytest.fixture(scope="module")
def tr_tok():
    vocab = Vocabulary()
    vocab.load(str(VOCAB_PATH), freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(str(ROOTS_PATH))
    compiler = CrystalCompiler(lex, build_default_graph(), vocab=vocab)
    tok = KristalTokenizer(compiler, vocab, literal_entity_mode=True, zero_oov_lower=True)
    return vocab, compiler, tok


def test_epistemic_monitor_uses_unk_id_0_not_pad_1(tr_tok, tmp_path: Path) -> None:
    vocab, _, tok = tr_tok
    assert vocab.encode("<UNK>") == 0
    assert vocab.encode("<PAD>") == 1

    cfg = AnkaV2Config(
        vocab_size=len(vocab.stoi),
        n_layer=1,
        n_head=2,
        n_embd=32,
        d_ff=64,
        block_size=64,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(7)
    model = AnkaV2Model(cfg)
    model.eval()

    monitor = AnkaV2EpistemicMonitor(
        vocab=vocab,
        tokenizer=tok,
        hidden_dim=cfg.n_embd,
        tau=100.0,  # Yalnızca <UNK> sinyali tetiklesin diye çok yüksek eşik
        future_train_path=str(tmp_path / "ftv.jsonl"),
        record_failures=True,
        device="cpu",
    )
    assert monitor.unk_token_id == 0

    # <PAD>=1 içeren ama <UNK>=0 içermeyen dizi has_unk=False olmalı
    ids_with_pad = [vocab.encode("<BOS>"), vocab.encode("ev"), vocab.encode("<PAD>")]
    pre_pad = monitor.measure_pre(model, ids_with_pad)
    assert pre_pad.has_unk is False
    assert pre_pad.q_merak.shape == (1, cfg.n_embd)
    assert pre_pad.prompt_hidden.shape == (1, cfg.n_embd)

    # <UNK>=0 içeren dizi epistemik boşluğu kesin tetiklemeli
    ids_with_unk = [vocab.encode("<BOS>"), vocab.encode("<UNK>"), vocab.encode("ev")]
    pre_unk = monitor.measure_pre(model, ids_with_unk)
    assert pre_unk.has_unk is True
    assert pre_unk.needs_retrieval is True


def test_epistemic_failure_writes_exact_14_field_schema_and_lora_retrains(
    tr_tok, tmp_path: Path
) -> None:
    vocab, _, tok = tr_tok
    ftv_path = tmp_path / "future_train_vector.jsonl"
    arch_path = tmp_path / "future_train_archive.jsonl"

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
    torch.manual_seed(13)
    base_model = AnkaV2Model(cfg)
    base_ckpt = tmp_path / "base_v2.pt"
    base_model.save_checkpoint(str(base_ckpt))

    monitor = AnkaV2EpistemicMonitor(
        vocab=vocab,
        tokenizer=tok,
        hidden_dim=cfg.n_embd,
        tau=2.5,
        similarity_threshold=0.72,
        future_train_path=str(ftv_path),
        record_failures=True,
        device="cpu",
    )

    prompt_ids = tok.encode("4857 sayılı İş Kanunu Madde 17 ihbar süresi nedir?")
    pre = monitor.measure_pre(base_model, prompt_ids)
    assert pre.entropy_pre > 0.0

    # Yüksek benzerlikli belge + yüksek post-entropi -> epistemic_failure & kütük kaydı
    ev = monitor.evaluate_post(
        pre=pre,
        entropy_post=4.2,
        instruction="Belgeye dayanarak yanıtla.",
        query="4857 sayılı İş Kanunu Madde 17 ihbar süresi nedir?",
        doc_text="İş Kanunu Madde 17: İşi altı aydan az sürmüş işçi için ihbar süresi iki haftadır.",
        rag_collection="kanun_madde_sem",
        rag_score=0.91,
        morpheme_output="bilgi yok",
        decompiled_text="Bilgi yok.",
        grounding_4gram=0.0,
    )
    assert ev.epistemic_failure is True
    assert ev.future_train_recorded is True
    assert ftv_path.exists()

    rows = [json.loads(ln) for ln in ftv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    # 14 alanlı resmi şema sözleşmesini birebir doğrula (0 hata!)
    assert sema_sorunlari(rows[0]) == []

    # Fail-closed kontrolü: eksik parametreyle reddetmeli
    bad_pipe = AnkaV2RetrainPipeline(future_train_path=str(ftv_path))
    with pytest.raises(RuntimeError, match="fail-closed"):
        bad_pipe.run_lora_retrain(steps=2)

    # AnkaV2RetrainPipeline CPU smoke: backlog -> IndexedSFT -> 2 adım LoRA patch -> arşiv
    save_lora = tmp_path / "lora_epistemic.pt"
    pipe = AnkaV2RetrainPipeline(
        base_checkpoint=str(base_ckpt),
        save_lora_path=str(save_lora),
        vocab_path=str(VOCAB_PATH),
        roots_path=str(ROOTS_PATH),
        future_train_path=str(ftv_path),
        archive_path=str(arch_path),
        device="cpu",
    )
    assert pipe.get_pending_count() == 1
    res = pipe.run_lora_retrain(
        steps=2,
        batch_size=2,
        lora_r=4,
        lora_alpha=8.0,
        block_size=128,
        oversample_factor=4,
        dtype="fp32",
    )
    assert res["status"] == "success"
    assert res["samples_trained"] == 1
    assert Path(res["save_path"]).exists()
    assert Path(res["best_path"]).exists()
    # Başarı sonrası aktif backlog temizlenmiş ve arşive taşınmış olmalı
    assert pipe.get_pending_count() == 0
    assert arch_path.exists() and "Madde 17" in arch_path.read_text(encoding="utf-8")
