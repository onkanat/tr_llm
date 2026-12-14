"""Anka v2.2 — Faz 1: Morfotaktik FSM-Kılavuzlu Çıkarım (Constrained Decoding) TDD Testleri."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch

from src.compiler.core import CrystalCompiler
from src.compiler.decompiler import MorphemeDecompiler, SUFFIX_EXACTS, SUFFIX_PREFIXES
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.anka_v2 import AnkaV2Config, AnkaV2Model
from src.llm.fsm_decoder import (
    MorphotacticsFSMIndex,
    STRUCTURAL_SUPPRESS_TOKENS,
)
from src.llm.tokenizer import KristalTokenizer, Vocabulary

REPO_ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = REPO_ROOT / "data" / "rebuild" / "vocab_anka_r1_33114.json"
ROOTS_PATH = REPO_ROOT / "data" / "lexicon" / "roots.tsv"


@pytest.fixture(scope="module")
def fsm_bundle():
    vocab = Vocabulary()
    vocab.load(str(VOCAB_PATH), freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(str(ROOTS_PATH))
    graph = build_default_graph()
    compiler = CrystalCompiler(lex, graph, vocab=vocab)
    tokenizer = KristalTokenizer(
        compiler, vocab, literal_entity_mode=True, zero_oov_lower=True
    )
    decompiler = MorphemeDecompiler(compiler, vocab=vocab)
    fsm = MorphotacticsFSMIndex.from_compiler(
        compiler, vocab, roots_path=str(ROOTS_PATH)
    )
    return vocab, compiler, tokenizer, decompiler, fsm


def test_fsm_dfa_compilation_and_boundary_suffix_ban(fsm_bundle) -> None:
    vocab, _, _, _, fsm = fsm_bundle
    # Powerset DFA kompakt olmalı (onlarca durum, binlerce değil)
    assert 10 <= fsm.num_states <= 150

    boundary_mask = fsm._masks_cpu[fsm.boundary_idx]
    # Kelime sınırında 64 ekin TAMAMI yasaklı olmalı (CASE_GEN vb. sızamaz)
    assert len(fsm.affix_id_to_tag) == 64
    for aid, tag in fsm.affix_id_to_tag.items():
        assert not bool(boundary_mask[aid]), f"Kelime sınırında izinli sızıntı eki: {tag}"

    # Yapısal zarf jetonları da yasaklı olmalı
    for tok in STRUCTURAL_SUPPRESS_TOKENS:
        if tok in vocab.stoi:
            assert not bool(boundary_mask[vocab.stoi[tok]]), f"Yapısal jeton açık: {tok}"

    # Kapanmamış </ENT>, <CAP>, <ALL_CAPS> kelime sınırında yasaklı
    for tok in ("</ENT>", "<CAP>", "<ALL_CAPS>"):
        assert not bool(boundary_mask[vocab.stoi[tok]]), f"Varlık içi jeton dışarıda açık: {tok}"

    # "gel" fiil kökü + TENSE_PAST geçerli, ancak "gel" + CASE_GEN (isim eki) geçersiz!
    gel_id = vocab.encode("gel")
    tense_past_id = vocab.encode("TENSE_PAST")
    case_gen_id = vocab.encode("CASE_GEN")
    assert fsm.validate_sequence([gel_id, tense_past_id]).valid
    assert not fsm.validate_sequence([gel_id, case_gen_id]).valid
    assert not fsm.validate_sequence([case_gen_id]).valid

    # "ev" isim kökü + CASE_LOC geçerli, "ev" + TENSE_PROG (fiil eki) geçersiz!
    ev_id = vocab.encode("ev")
    case_loc_id = vocab.encode("CASE_LOC")
    tense_prog_id = vocab.encode("TENSE_PROG")
    assert fsm.validate_sequence([ev_id, case_loc_id]).valid
    assert not fsm.validate_sequence([ev_id, tense_prog_id]).valid


def test_fsm_zero_false_bans_on_real_turkish_sentences(fsm_bundle) -> None:
    """Gerçek Türkçe cümlelerin (hukuk, marangoz, bahçıvan, genel) tokenizer çıktısı %100 kabul edilmeli."""
    vocab, _, tokenizer, _, fsm = fsm_bundle
    bos_id = vocab.encode("<BOS>")
    eos_id = vocab.encode("<EOS>")

    sentences = [
        "4857 sayılı İş Kanunu Madde 17 uyarınca ihbar süreleri kıdeme göre belirlenir.",
        "6698 sayılı Kişisel Verilerin Korunması Kanunu kapsamında veri sorumlusu başvuruyu otuz günde sonuçlandırır.",
        "Belirsiz süreli iş sözleşmelerinin feshinden önce durumun diğer tarafa bildirilmesi gerekir.",
        "Haftalık çalışma süresi genel bakımdan en çok kırk beş saattir.",
        "Tüzel kişiler gerekli organlara sahip olmakla fiil ehliyetini kazanırlar.",
        "Masif meşe ahşap dolap yüzeyinde önce 120 sonra 220 numara zımpara kullanılır.",
        "Kırlangıç kuyruğu geçme tekniği çekmece köşelerinde yüksek dayanım sağlar.",
        "Dolgu verniği kuruduktan sonra ince zımpara ile pürüzler alınır.",
        "Güller ilkbahar başında 45 derece açıyla dışa bakan göz üzerinden budanır.",
        "Domates fideleri düzenli sulanmalı ve toprak drenajı kontrol edilmelidir.",
        "3,14 sayısı pi sayısının yaklaşık değeridir.",
        "Ankara'ya gideceğim ve Türkiye'de konuşacağım.",
        "TBMM'de yeni yasa tasarısı oy çokluğuyla kabul edildi.",
        "Atatürk, Anadolu'nun bağımsızlığı için Samsun'a çıktı.",
        "Kuarkların ve tensor ile xqz verilerinin analizi tamamlandı.",
        "Gülümseyerek bahçedeki gülleri suladık ama eve gelmedik.",
        "Gelme! Bekle, konuşalım ve kararımızı sonra verelim.",
        "Evdeki masadaki kitapları okuyup yazmadan önce düşündü.",
        "Çocuklar koşarak bahçeye çıktılar, oynamaya başladılar.",
        "Kısmî çalışma süresinde ücret orantılı olarak ödenir.",
    ]

    # Mevcut pedagoji verilerinden ek gerçek cümleler yükle (en az 100 cümleye çıkar)
    ped_files = [
        REPO_ROOT / "data" / "pedagogy" / "tr_genel_bilgi_v1.jsonl",
        REPO_ROOT / "data" / "pedagogy" / "marangoz_canonical_sft.jsonl",
        REPO_ROOT / "data" / "pedagogy" / "bahcivan_arena.jsonl",
    ]
    for pf in ped_files:
        if not pf.exists():
            continue
        with open(pf, "r", encoding="utf-8") as f:
            count = 0
            for line in f:
                if count >= 35:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                txt = row.get("output") or row.get("cevap") or ""
                if txt and "<BELGE>" not in txt and len(txt) <= 300:
                    sentences.append(txt)
                    count += 1

    assert len(sentences) >= 20
    failures = []
    for s in sentences:
        ids = tokenizer.encode(s)
        # <BOS> başını soy, <EOS> sonunu koru (üretim akışı)
        body = ids[1:] if ids and ids[0] == bos_id else ids
        res = fsm.validate_sequence(body)
        if not res.valid:
            ctx = [vocab.decode(t) for t in body[max(0, (res.failed_step or 0) - 3) : (res.failed_step or 0) + 2]]
            failures.append((s[:60], res, ctx))

    assert not failures, f"FSM yanlış yasak tespit etti ({len(failures)}/{len(sentences)}): {failures[:5]}"


def test_fsm_constrained_generation_zero_leaks_and_latency(fsm_bundle) -> None:
    """Rastgele ağırlıklı AnkaV2Model ile 30 serbest üretimde 0 sahipsiz ek, 0 kırık <ENT>, 0 yapısal sızıntı."""
    vocab, _, _, decompiler, fsm = fsm_bundle
    torch.manual_seed(99)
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
    model = AnkaV2Model(cfg)
    model.eval()

    eos_id = vocab.encode("<EOS>")
    out_open_id = vocab.encode("<OUTPUT>")
    prompt = torch.tensor([[vocab.encode("<BOS>"), vocab.encode("ev"), out_open_id]], dtype=torch.long)

    # 1. use_fsm yokken bit-özdeş deterministik davranış korunur
    raw_a = model.generate(prompt, max_new_tokens=16, temperature=0.0)
    raw_b = model.generate(prompt, max_new_tokens=16, temperature=0.0, logit_processor=None)
    assert torch.equal(raw_a, raw_b)

    # 2. FSM aktifken 30 farklı rastgele örneklemede 0 ihlal
    structural_set = set(STRUCTURAL_SUPPRESS_TOKENS)
    total_mask_ms = 0.0
    total_steps = 0
    for seed in range(30):
        torch.manual_seed(1000 + seed)
        proc = fsm.create_processor()
        out, telem = model.generate(
            prompt,
            max_new_tokens=24,
            temperature=1.0,
            top_k=50,
            eos_id=eos_id,
            logit_processor=proc,
            return_telemetry=True,
        )
        gen_ids = out[0, prompt.size(1) :].tolist()
        assert telem["steps"] == len(gen_ids)
        assert telem["mean_entropy"] >= 0.0

        # Tüm üretilen dizi FSM kurallarına %100 uygun olmalı
        val = fsm.validate_sequence(gen_ids)
        assert val.valid, f"Seed {seed} FSM ihlali: {val} | {[vocab.decode(i) for i in gen_ids]}"

        tags = [vocab.decode(i) for i in gen_ids]
        # Yapısal zarf sızıntısı 0
        assert not (set(tags) & structural_set), f"Yapısal sızıntı: {tags}"
        # Decompiler çıktısında ham ek etiketi (CASE_*, TENSE_*, POSS_*, ...) sızıntısı 0
        # (Not: son adım <ENT> içinde max_new_tokens dolduysa kesilmiş olabilir; ama sahipsiz ek 0 olmalı)
        decomp = decompiler.decompile_sentence(" ".join(tags), capitalize=False)
        for word in decomp.split():
            assert not (word.startswith(SUFFIX_PREFIXES) or word in SUFFIX_EXACTS), (
                f"Decompiler çıktısına ham ek sızdı: {word!r} | tags={tags}"
            )
        total_steps += proc.total_steps

    # 3. Maske uygulama hızı ölçümü (CPU üzerinde adım başına < 2 ms)
    proc_bench = fsm.create_processor()
    proc_bench.reset(1)
    dummy_logits = torch.randn(1, len(vocab.stoi))
    t0 = time.perf_counter()
    for _ in range(100):
        _ = proc_bench.apply(dummy_logits)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    assert elapsed_ms < 2.0, f"FSM maskeleme çok yavaş: {elapsed_ms:.3f} ms/adım"
