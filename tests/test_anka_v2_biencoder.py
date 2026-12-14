"""Anka v2.2 — Faz 4: Yerel Morfolojik Bi-Encoder (`AnkaV2BiEncoder`) TDD Testleri."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.index_anka_biencoder_qdrant import index_documents_with_biencoder
from scripts.train_anka_v2_biencoder import parse_args as parse_bi_args, train_biencoder
from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.anka_v2 import AnkaV2Config, AnkaV2Model
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from src.rag.anka_v2_biencoder import (
    AnkaV2BiEncoder,
    build_morpheme_weight_table,
)
from src.rag.vector_memory import VectorMemory

REPO_ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = REPO_ROOT / "data" / "rebuild" / "vocab_anka_r1_33114.json"
ROOTS_PATH = REPO_ROOT / "data" / "lexicon" / "roots.tsv"


@pytest.fixture(scope="module")
def tr_pipeline():
    vocab = Vocabulary()
    vocab.load(str(VOCAB_PATH), freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(str(ROOTS_PATH))
    compiler = CrystalCompiler(lex, build_default_graph(), vocab=vocab)
    tok = KristalTokenizer(compiler, vocab, literal_entity_mode=True, zero_oov_lower=True)
    rag_tok = KristalTokenizer(compiler, vocab, literal_entity_mode=False, zero_oov_lower=False)
    return vocab, compiler, tok, rag_tok


def test_morpheme_weight_table_and_biencoder_unit_norm(tr_pipeline) -> None:
    vocab, _, tok, _ = tr_pipeline
    mw = build_morpheme_weight_table(vocab)
    assert mw.shape == (len(vocab.stoi),)
    # NEG=4.0 > kök=3.5 > çekim eki=0.1 > PAD=0.0
    assert mw[vocab.encode("NEG")].item() == pytest.approx(4.0)
    assert mw[vocab.encode("ev")].item() == pytest.approx(3.5)
    assert mw[vocab.encode("CASE_LOC")].item() == pytest.approx(0.1)
    assert mw[vocab.encode("<PAD>")].item() == pytest.approx(0.0)

    torch.manual_seed(17)
    cfg = AnkaV2Config(
        vocab_size=len(vocab.stoi),
        n_layer=1,
        n_head=4,
        n_embd=64,
        d_ff=128,
        block_size=128,
        dropout=0.0,
        tie_weights=True,
    )
    model = AnkaV2Model(cfg)
    enc = AnkaV2BiEncoder(model=model, tokenizer=tok, vocab=vocab, max_length=64, device="cpu")
    assert enc.dim == 64

    q1 = enc.encode_query("4857 sayılı İş Kanunu ihbar süresi nedir?")
    q2 = enc.encode_query("4857 sayılı İş Kanunu ihbar süresi nedir?")
    assert len(q1) == 64
    assert q1 == q2  # Deterministik
    norm = sum(v * v for v in q1) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-4)

    pvecs = enc.encode_passages(
        [
            "İş Kanunu Madde 17: İhbar süresi iki haftadır.",
            "Güller ilkbahar başında budanır.",
        ],
        batch_size=2,
    )
    assert len(pvecs) == 2
    for pv in pvecs:
        assert len(pv) == 64
        assert (sum(v * v for v in pv) ** 0.5) == pytest.approx(1.0, abs=1e-4)


def test_biencoder_infonce_training_roundtrip_and_qdrant_memory_index(
    tr_pipeline, tmp_path: Path
) -> None:
    vocab, _, tok, rag_tok = tr_pipeline
    torch.manual_seed(29)
    cfg = AnkaV2Config(
        vocab_size=len(vocab.stoi),
        n_layer=1,
        n_head=4,
        n_embd=64,
        d_ff=128,
        block_size=128,
        dropout=0.0,
        tie_weights=True,
    )
    base = AnkaV2Model(cfg)
    base_ckpt = tmp_path / "base_v2.pt"
    base.save_checkpoint(str(base_ckpt))

    pair_file = tmp_path / "pairs.jsonl"
    pairs = [
        ("İş Kanunu ihbar süresi nedir?", "İş Kanunu Madde 17: İşi altı aydan az sürmüş işçi için ihbar süresi iki haftadır."),
        ("KVKK başvuru süresi kaç gündür?", "6698 sayılı KVKK Madde 13: Veri sorumlusu başvuruyu en geç otuz gün içinde sonuçlandırır."),
        ("Haftalık çalışma süresi kaç saattir?", "İş Kanunu Madde 63: Haftalık çalışma süresi en çok kırk beş saattir."),
        ("Masif ahşap zımpara sırası nedir?", "Masif ahşap yüzeyde önce 120 sonra 220 numara zımpara kullanılır."),
        ("Kırlangıç kuyruğu geçme nerede kullanılır?", "Kırlangıç kuyruğu geçme tekniği çekmece köşelerinde yüksek dayanım sağlar."),
        ("Güller ne zaman budanır?", "Güller ilkbahar başında 45 derece açıyla dışa bakan göz üzerinden budanır."),
        ("Domates fideleri nasıl sulanır?", "Domates fideleri düzenli sulanmalı ve toprak drenajı kontrol edilmelidir."),
        ("Türkiye'nin başkenti neresidir?", "Türkiye Cumhuriyeti'nin başkenti Ankara'dır."),
    ]
    pair_file.write_text(
        "\n".join(json.dumps({"query": q, "passage": p}, ensure_ascii=False) for q, p in pairs),
        encoding="utf-8",
    )

    save_path = tmp_path / "anka_v2_biencoder_lora_best.pt"
    args = parse_bi_args(
        [
            "--checkpoint",
            str(base_ckpt),
            "--save-path",
            str(save_path),
            "--vocab",
            str(VOCAB_PATH),
            "--roots",
            str(ROOTS_PATH),
            "--pair-jsonl",
            str(pair_file),
            "--val-size",
            "2",
            "--max-length",
            "64",
            "--lora-r",
            "4",
            "--lora-alpha",
            "8",
            "--steps",
            "8",
            "--batch-size",
            "4",
            "--lr",
            "3e-3",
            "--eval-every",
            "4",
            "--device",
            "cpu",
        ]
    )
    res = train_biencoder(args)
    assert save_path.exists()
    assert res["final_loss"] <= res["initial_loss"] + 0.5

    # Standalone yükleme + in-memory Qdrant indeksleme ve hibrit arama smoke
    loaded_enc, meta = AnkaV2BiEncoder.load_standalone(
        base_checkpoint=str(base_ckpt),
        biencoder_path=str(save_path),
        tokenizer=tok,
        vocab=vocab,
        device="cpu",
    )
    assert loaded_enc.dim == 64
    assert "val_metrics" in meta

    vm = VectorMemory(collection_name="test_kristal", vector_size=64, location=":memory:")
    docs = [{"text": p, "domain": "test"} for _, p in pairs]
    count = index_documents_with_biencoder(docs, loaded_enc, rag_tok, vocab, vm, batch_size=4)
    assert count == len(pairs)

    q_vec = loaded_enc.encode_query("İş Kanunu ihbar süresi")
    hits = vm.hybrid_recall(dense_query=q_vec, sparse_query=None, top_k=3)
    assert len(hits) >= 1
    vm.close()
