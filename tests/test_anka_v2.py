import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts import prepare_anka_v2_corpus, train_anka_v2
from src.compiler.core import CrystalCompiler
from src.compiler.decompiler import MorphemeDecompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.anka_v2 import AnkaV2Config, AnkaV2Model
from src.llm.tokenizer import KristalTokenizer, Vocabulary


@pytest.fixture(scope="module")
def tr_pipeline():
    lex = LexiconManager()
    lex.load_from_tsv(os.path.join(REPO_ROOT, "data/lexicon/roots.tsv"))
    graph = build_default_graph()
    vocab = Vocabulary()
    vocab.load(os.path.join(REPO_ROOT, "data/rebuild/vocab_anka_r1_33114.json"), freeze=True)
    compiler = CrystalCompiler(lex, graph, vocab=vocab)
    decompiler = MorphemeDecompiler(compiler, vocab=vocab)
    return vocab, compiler, decompiler


def test_anka_v2_weight_tying_and_param_summary():
    cfg_small = AnkaV2Config(
        vocab_size=256, n_layer=2, n_head=4, n_embd=64, d_ff=128, block_size=64
    )
    m_small = AnkaV2Model(cfg_small)
    assert m_small.tok_emb.weight is m_small.lm_head.weight
    ps = m_small.param_summary()
    assert ps["embedding"] == 256 * 64
    assert ps["total_unique"] == ps["embedding"] + ps["transformer_body"]

    # Varsayılan 12-katman yapılandırması (~110M parametre, ~85M gövde)
    cfg_full = AnkaV2Config()
    m_full = AnkaV2Model(cfg_full)
    ps_full = m_full.param_summary()
    assert 105_000_000 < ps_full["total_unique"] < 115_000_000
    assert 80_000_000 < ps_full["transformer_body"] < 90_000_000

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    logits, loss = m_small(x, targets=y)
    assert logits.shape == (2, 16, 256)
    assert loss is not None and torch.isfinite(loss)


def test_anka_v2_strict_causality_no_neg_leakage(tr_pipeline):
    vocab, _, _ = tr_pipeline
    cfg = AnkaV2Config(
        vocab_size=len(vocab.stoi), n_layer=2, n_head=4, n_embd=64, d_ff=128, block_size=64
    )
    model = AnkaV2Model(cfg)
    model.eval()

    gel_id = vocab.encode("gel")
    neg_id = vocab.encode("NEG")
    imp_neg_id = vocab.encode("IMPOTENTIAL_NEG")
    past_id = vocab.encode("TENSE_PAST")
    ev_id = vocab.encode("ev")

    x1 = torch.tensor([[ev_id, gel_id, past_id, past_id]], dtype=torch.long)
    x2 = torch.tensor([[ev_id, gel_id, neg_id, imp_neg_id]], dtype=torch.long)

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    # Konum 0 ve 1 (NEG'den önce) gelecekteki NEG değişiminden kesinlikle etkilenmemeli
    assert torch.equal(logits1[:, :2, :], logits2[:, :2, :])
    assert not torch.equal(logits1[:, 2:, :], logits2[:, 2:, :])


def test_anka_v2_kv_cache_equivalence():
    torch.manual_seed(42)
    cfg = AnkaV2Config(
        vocab_size=128, n_layer=2, n_head=4, n_embd=64, d_ff=128, block_size=64
    )
    model = AnkaV2Model(cfg)
    model.eval()

    x = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        full_logits, _ = model(x)

        # Prefill 6 token, sonra adım adım 4 token
        l_pre, _, past_kv = model(x[:, :6], use_cache=True)
        step_logits = [l_pre]
        for t in range(6, 10):
            lt, _, past_kv = model(x[:, t : t + 1], past_key_values=past_kv, use_cache=True)
            step_logits.append(lt)
        cat_logits = torch.cat(step_logits, dim=1)

        # Çoklu-token chunk devamı (past_kv != None, T > 1)
        l_pre2, _, past2 = model(x[:, :5], use_cache=True)
        l_chunk, _, _ = model(x[:, 5:], past_key_values=past2, use_cache=True)
        chunk_logits = torch.cat([l_pre2, l_chunk], dim=1)

    assert torch.allclose(full_logits, cat_logits, atol=1e-4, rtol=1e-4)
    assert torch.allclose(full_logits, chunk_logits, atol=1e-4, rtol=1e-4)


def test_anka_v2_checkpoint_roundtrip(tmp_path: Path):
    cfg = AnkaV2Config(
        vocab_size=128, n_layer=2, n_head=4, n_embd=64, d_ff=128, block_size=32
    )
    model = AnkaV2Model(cfg)
    model.eval()
    ckpt_path = str(tmp_path / "v2_test.pt")
    model.save_checkpoint(ckpt_path, extra_meta={"step": 7})

    loaded, meta = AnkaV2Model.load_checkpoint(ckpt_path, device="cpu")
    loaded.eval()
    assert meta["step"] == 7
    assert loaded.tok_emb.weight is loaded.lm_head.weight

    x = torch.randint(0, 128, (1, 12))
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = loaded(x)
    assert torch.equal(l1, l2)


def test_zero_oov_lower_tokenizer_and_decompiler_roundtrip(tr_pipeline):
    vocab, compiler, decompiler = tr_pipeline
    size_before = len(vocab.stoi)

    tok_legacy = KristalTokenizer(
        compiler, vocab, literal_entity_mode=True, zero_oov_lower=False
    )
    tok_v2 = KristalTokenizer(
        compiler, vocab, literal_entity_mode=True, zero_oov_lower=True
    )
    assert len(vocab.stoi) == size_before

    unk_id = vocab.encode("<UNK>")

    # Geriye dönük uyumluluk: default zero_oov_lower=False hâlâ "pi" için <UNK> üretir
    legacy_ids = tok_legacy.encode("3,14 sayısı pi sayısının yaklaşık değeridir.")
    assert unk_id in legacy_ids

    # zero_oov_lower=True: küçük harfli OOV sözcüklerde UNK == 0 ve doğru geri dönüşüm
    cases = [
        ("3,14 sayısı pi sayısının yaklaşık değeridir.", "3,14 sayısı pi sayısının yaklaşık değeridir."),
        ("kuarkların ve tensor ile xqz verileri.", "Kuarkların ve tensor ile xqz verileri."),
        ("Ankara'ya gideceğim ve Türkiye'de konuşacağım.", "Ankara'ya gideceğim ve Türkiye'de konuşacağım."),
    ]
    for src, expected in cases:
        ids = tok_v2.encode(src)
        assert unk_id not in ids, f"Beklenmeyen UNK: {[vocab.decode(i) for i in ids]}"
        tags = " ".join(vocab.decode(i) for i in ids)
        reconstructed = decompiler.decompile_sentence(tags, capitalize=True)
        assert reconstructed == expected

    # Kısaltma/büyük-harf davranışı legacy ile özdeş kalır
    assert tok_v2.encode("TBMM'de karar alındı.") == tok_legacy.encode("TBMM'de karar alındı.")

    # Şapkalı â/î/û ve büyük-harf preserve_case: UNK == 0
    kismi_ids = tok_v2.encode("Kısmî çalışma süresidir.")
    assert unk_id not in kismi_ids, f"Kısmî UNK üretti: {[vocab.decode(i) for i in kismi_ids]}"


def test_corpus_and_train_smoke_end_to_end(tmp_path: Path):
    txt_file = tmp_path / "sample.txt"
    para1 = (
        "Türkiye Cumhuriyeti anayasal düzeni içinde çalışma hayatı ve iş sözleşmesi kuralları "
        "işçi ve işveren haklarını açıkça korur; ihbar süreleri kıdeme göre belirlenir ve "
        "yazılı bildirim yapılması zorunlu tutulur. Taraflar arasındaki uyuşmazlıklarda önce "
        "arabuluculuk yoluna gidilir, ardından görevli iş mahkemelerinde dava süreci yürütülür. "
        "Sözleşmenin haklı nedenle derhal feshi hâlinde dahi bildirim esasları ve delil yükümlülüğü "
        "mevzuat çerçevesinde ayrıntılı biçimde değerlendirilir ve kayıt altına alınır."
    )
    paragraphs = []
    for i in range(45):
        paragraphs.append(f"{para1} Bu nedenle {i} numaralı örnek belgede kuarkların ve pi oranı ayrıntılı anlatılır.")
    txt_file.write_text("\n\n".join(paragraphs), encoding="utf-8")

    out_dir = tmp_path / "corpus"
    prepare_anka_v2_corpus.main(
        [
            "--extra-txt-glob",
            str(txt_file),
            "--out-dir",
            str(out_dir),
            "--target-tokens",
            "4000",
            "--val-tokens",
            "300",
            "--val-mod",
            "5",
            "--block-size",
            "256",
            "--copy-ratio",
            "0.25",
            "--workers",
            "1",
            "--zero-oov-lower",
        ]
    )

    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    meta_json = out_dir / "train.bin.meta.json"
    assert train_bin.exists() and val_bin.exists() and meta_json.exists()

    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert meta["val_leakage"] == 0
    assert meta["unk_ratio"] == 0.0
    assert meta["totals"]["copy_windows"] > 0

    train_arr = np.memmap(str(train_bin), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(val_bin), dtype=np.uint16, mode="r")
    assert len(train_arr) >= 64 and len(val_arr) >= 64

    ckpt_path = tmp_path / "anka_v2_smoke.pt"
    train_anka_v2.main(
        [
            "--train-bin",
            str(train_bin),
            "--val-bin",
            str(val_bin),
            "--save-path",
            str(ckpt_path),
            "--device",
            "cpu",
            "--n-layer",
            "2",
            "--n-head",
            "2",
            "--n-embd",
            "64",
            "--d-ff",
            "128",
            "--block-size",
            "32",
            "--batch",
            "2",
            "--accum",
            "1",
            "--steps",
            "3",
            "--warmup",
            "1",
            "--eval-every",
            "2",
            "--eval-batches",
            "2",
            "--save-every",
            "2",
            "--probe-every",
            "3",
            "--log-every",
            "1",
        ]
    )

    assert ckpt_path.exists()
    assert Path(str(ckpt_path) + ".opt.pt").exists()
    assert Path(str(ckpt_path)[:-3] + "_best.pt").exists()
    hist_path = Path(str(ckpt_path) + ".history.jsonl")
    assert hist_path.exists()

    # Resume testi (3 -> 5 adım)
    train_anka_v2.main(
        [
            "--train-bin",
            str(train_bin),
            "--val-bin",
            str(val_bin),
            "--save-path",
            str(ckpt_path),
            "--device",
            "cpu",
            "--steps",
            "5",
            "--batch",
            "2",
            "--accum",
            "1",
            "--eval-every",
            "2",
            "--eval-batches",
            "2",
            "--save-every",
            "2",
            "--probe-every",
            "5",
            "--log-every",
            "1",
            "--resume",
        ]
    )

    _, loaded_meta = AnkaV2Model.load_checkpoint(str(ckpt_path))
    assert loaded_meta["step"] == 5
    lines = [json.loads(ln) for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any("probe" in ln for ln in lines)


def test_spam_filter_and_gts_and_copy_modes(tmp_path: Path, tr_pipeline):
    vocab, _, _ = tr_pipeline

    spam_txt = (
        "En iyi Forex şirketlerinde kaldıraçlı işlem yaparak hemen yüksek kazanç elde edin, "
        "deneme bonusu veren casino ve bahis siteleri listemizi hemen inceleyin."
    )
    clean_txt = (
        "Türkiye Cumhuriyet Merkez Bankası para politikası kurulu toplantısında enflasyon "
        "beklentileri ve finansal istikrar göstergeleri ayrıntılı olarak değerlendirilmiştir."
    )
    assert not prepare_anka_v2_corpus.passes_quality_filter(spam_txt, min_chars=50, spam_filter=True)
    assert prepare_anka_v2_corpus.passes_quality_filter(clean_txt, min_chars=50, spam_filter=True)

    # GTS okuyucu testi
    gts_file = tmp_path / "gts.txt"
    gts_rows = [f"madde_{i}\tTürkçede örnek açıklama cümlesi ve anlam tanımı numara {i}" for i in range(12)]
    gts_file.write_text("\n".join(gts_rows), encoding="utf-8")
    batches = list(prepare_anka_v2_corpus._iter_gts_batches(str(gts_file), batch_size=10, group_size=6))
    assert len(batches) == 1
    _, grp_texts = batches[0]
    assert len(grp_texts) == 2
    assert "madde_0:" in grp_texts[0]

    # Kalıp C sayısal tekrar kopya penceresi (mode >= 80)
    digit_ids = [vocab.encode(str(d)) for d in range(10)]
    body = [vocab.encode("ev")] * 90
    c_hash = 85 << 8
    assert ((c_hash >> 8) % 100) >= 80
    seq = prepare_anka_v2_corpus.build_copy_window_ids(
        body,
        doc_hash=c_hash,
        block_size=512,
        bos_id=vocab.encode("<BOS>"),
        eos_id=vocab.encode("<EOS>"),
        belge_start_id=vocab.encode("<BELGE>"),
        belge_end_id=vocab.encode("</BELGE>"),
        output_start_id=vocab.encode("<OUTPUT>"),
        dot_id=vocab.encode("."),
        digit_ids=digit_ids,
    )
    assert seq is not None
    dot_id = vocab.encode(".")
    assert dot_id in seq
    dot_idx = seq.index(dot_id)
    assert seq[1:dot_idx] == seq[dot_idx + 1 : -1]


def test_anka_v2_generate_repetition_penalty_and_no_repeat_ngram():
    torch.manual_seed(123)
    cfg = AnkaV2Config(
        vocab_size=64, n_layer=1, n_head=2, n_embd=32, d_ff=64, block_size=64, dropout=0.0
    )
    model = AnkaV2Model(cfg)
    model.eval()

    prompt = torch.tensor([[2, 10, 11, 12, 13]], dtype=torch.long)

    # Varsayılan parametreler (rep=1.0, ngram=0) bit-uyumlu ve deterministik olmalı
    out_a = model.generate(prompt, max_new_tokens=20, temperature=0.0)
    out_b = model.generate(
        prompt,
        max_new_tokens=20,
        temperature=0.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
    )
    assert torch.equal(out_a, out_b)

    # no_repeat_ngram_size=3 üretilen kısımda hiçbir 3-gramı iki kez tekrar ettirmemeli
    out_nr = model.generate(
        prompt,
        max_new_tokens=24,
        temperature=0.0,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )
    gen = out_nr[0, prompt.size(1) :].tolist()
    assert len(gen) == 24
    trigrams = [tuple(gen[i : i + 3]) for i in range(len(gen) - 2)]
    assert len(trigrams) == len(set(trigrams))


