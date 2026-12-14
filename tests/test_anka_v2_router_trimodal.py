"""Anka v2.2 — Faz 3: Morfolojik Kök + `TriModalRouter` Yönlendirici TDD Testleri."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.train_anka_v2_router import parse_args as parse_router_args, train_router
from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.gateway.anka_v2_router import AnkaV2TriModalRouter, EXPERT_NAMES_V2, route_query
from src.llm.anka_v2 import AnkaV2Config, AnkaV2Model
from src.llm.tokenizer import Vocabulary

REPO_ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = REPO_ROOT / "data" / "rebuild" / "vocab_anka_r1_33114.json"
ROOTS_PATH = REPO_ROOT / "data" / "lexicon" / "roots.tsv"


@pytest.fixture(scope="module")
def tr_compiler():
    vocab = Vocabulary()
    vocab.load(str(VOCAB_PATH), freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(str(ROOTS_PATH))
    compiler = CrystalCompiler(lex, build_default_graph(), vocab=vocab)
    return vocab, compiler


def test_morphological_router_eliminates_substring_false_positives(tr_compiler) -> None:
    _, compiler = tr_compiler
    all_cols = ["kanun_madde_sem", "marangoz_sem", "bahcivan_sem", "genel_sem"]

    # Alt-dize tuzağı: "gülümseyerek" içinde "gül", "Budapeşte" içinde "buda" geçer — bahçıvan OLMAMALI!
    r_trap = route_query(
        "Gülümseyerek Budapeşte gezisi yaptım ve müzeleri gezdim.",
        available_collections=all_cols,
        compiler=compiler,
    )
    assert r_trap.routing_mode == "morphological"
    assert r_trap.adapter == "base", f"Alt-dize tuzağına düştü: {r_trap}"
    assert r_trap.scores["bahcivan"] == 0.0

    # Gerçek çekimli kökler: "gülleri budadım" -> gül + buda kökleri yakalanmalı -> bahcivan
    r_real = route_query(
        "Bahçedeki gülleri ilkbaharda budadım ve suladım.",
        available_collections=all_cols,
        compiler=compiler,
    )
    assert r_real.adapter == "bahcivan"
    assert "gül" in r_real.matched_roots and "buda" in r_real.matched_roots

    # Çekimli hukuk + marangoz sorguları
    r_leg = route_query(
        "4857 sayılı İş Kanunu'nda ihbar tazminatı ve feshin sonuçları nedir?",
        available_collections=all_cols,
        compiler=compiler,
    )
    assert r_leg.adapter == "legal"

    r_mar = route_query(
        "Ahşap dolapları zımparalayıp vernikledikten sonra menteşeleri takacağım.",
        available_collections=all_cols,
        compiler=compiler,
    )
    assert r_mar.adapter == "marangoz"

    # Kristal koleksiyon tercihi
    k_cols = ["kanun_madde_kristal", "marangoz_kristal", "bahcivan_kristal", "genel_kristal"]
    r_k = route_query(
        "Gülleri budadım.",
        available_collections=k_cols,
        compiler=compiler,
        prefer_kristal=True,
    )
    assert r_k.rag_collection == "bahcivan_kristal"


def test_trimodal_router_fail_closed_and_training_smoke(tr_compiler, tmp_path: Path) -> None:
    vocab, compiler = tr_compiler

    # 1. Fail-closed: var olmayan veya bozuk dosya RuntimeError fırlatmalı
    with pytest.raises(RuntimeError, match="fail-closed"):
        AnkaV2TriModalRouter(
            compiler=compiler,
            router_state_path=str(tmp_path / "yok.pt"),
        )

    bad_pt = tmp_path / "bad_router.pt"
    torch.save({"arch": "yanlis"}, bad_pt)
    with pytest.raises(RuntimeError, match="fail-closed"):
        AnkaV2TriModalRouter(compiler=compiler, router_state_path=str(bad_pt))

    # 2. Mini donmuş AnkaV2 checkpoint + 4 alanlı sentetik JSONL ile uçtan uca router eğitimi
    torch.manual_seed(5)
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
    base = AnkaV2Model(cfg)
    base_ckpt = tmp_path / "base.pt"
    base.save_checkpoint(str(base_ckpt))

    samples = {
        "base": [
            "Türkiye'nin başkenti neresidir?",
            "Suyun kaynama noktası kaç derecedir?",
            "Dünya Güneş etrafında kaç günde döner?",
            "İstanbul hangi kıtalar üzerinde yer alır?",
        ],
        "legal": [
            "4857 sayılı İş Kanunu Madde 17 ihbar süresi nedir?",
            "6698 sayılı KVKK veri sorumlusu başvuru süresi kaç gündür?",
            "İş sözleşmesinin haklı nedenle feshi nasıl yapılır?",
            "Türk Medeni Kanunu tüzel kişi fiil ehliyeti nedir?",
        ],
        "marangoz": [
            "Masif ahşap dolap zımpara numarası nasıl seçilir?",
            "Kırlangıç kuyruğu geçme nasıl yapılır?",
            "Dolgu verniği öncesi yüzey hazırlığı nasıl olmalı?",
            "Planya bıçağı ayarı ve kereste kesimi nasıl yapılır?",
        ],
        "bahcivan": [
            "Gül budama zamanı ve açısı nasıl olmalıdır?",
            "Domates fidesi sulama ve gübreleme sıklığı nedir?",
            "Saksı bitkilerinde kök çürüklüğü nasıl önlenir?",
            "Meyve ağacı aşılama ve toprak drenajı nasıl yapılır?",
        ],
    }
    paths = {}
    for dom, qs in samples.items():
        p = tmp_path / f"{dom}.jsonl"
        p.write_text(
            "\n".join(json.dumps({"input": q, "output": "örnek"}, ensure_ascii=False) for q in qs),
            encoding="utf-8",
        )
        paths[dom] = str(p)

    router_ckpt = tmp_path / "anka_v2_trimodal_router.pt"
    args = parse_router_args(
        [
            "--checkpoint",
            str(base_ckpt),
            "--save-path",
            str(router_ckpt),
            "--vocab",
            str(VOCAB_PATH),
            "--roots",
            str(ROOTS_PATH),
            "--base-jsonl",
            paths["base"],
            "--legal-jsonl",
            paths["legal"],
            "--marangoz-jsonl",
            paths["marangoz"],
            "--bahcivan-jsonl",
            paths["bahcivan"],
            "--router-dim",
            "32",
            "--epochs",
            "10",
            "--batch-size",
            "4",
            "--device",
            "cpu",
        ]
    )
    res = train_router(args)
    assert router_ckpt.exists()
    assert res["meta"]["total_samples"] == 16

    # 3. Eğitilmiş TriModalRouter'ı yükle ve yönlendirme yap
    tmr = AnkaV2TriModalRouter(
        compiler=compiler,
        hidden_dim=cfg.n_embd,
        router_dim=32,
        router_state_path=str(router_ckpt),
        device="cpu",
    )
    assert tmr.has_neural_router is True
    p_vec = torch.randn(1, cfg.n_embd)
    m_vec = torch.randn(1, cfg.n_embd)
    dec = tmr.route(
        "4857 sayılı İş Kanunu Madde 17 ihbar tazminatı nedir?",
        prompt_vec=p_vec,
        merak_vec=m_vec,
    )
    assert dec.routing_mode == "trimodal"
    assert dec.adapter == "legal"
    assert set(dec.expert_weights.keys()) == set(EXPERT_NAMES_V2)
    assert abs(sum(dec.expert_weights.values()) - 1.0) < 1e-2


def test_zero_morph_low_confidence_falls_back_to_base_and_short_statutory_refs(tr_compiler) -> None:
    from src.llm.anka_v2_engine import extract_statutory_ref
    from src.llm.router import TriModalRouter

    _, compiler = tr_compiler

    # 1. Kısa kanun atfı çıkarımı
    assert extract_statutory_ref("TCK 157 dolandırıcılık suçu nedir?") == ("5237", "157")
    assert extract_statutory_ref("TBK m.49 haksız fiil") == ("6098", "49")
    assert extract_statutory_ref("TMK 166 boşanma") == ("4721", "166")
    assert extract_statutory_ref("KVKK 11 haklar nelerdir?") == ("6698", "11")
    assert extract_statutory_ref("İYUK 7 dava açma süresi") == ("2577", "7")
    assert extract_statutory_ref("DMK 657 nedir?") == ("657", None)
    assert extract_statutory_ref("6098 sayılı Türk Borçlar Kanunu madde 49") == ("6098", "49")

    # 2. Morfolojik kanıt yok + nöral güven < 0.65 => güvenli 'base' geri düşüşü
    tmr = AnkaV2TriModalRouter(
        compiler=compiler,
        hidden_dim=8,
        router_dim=8,
        zero_morph_confidence_threshold=0.65,
        device="cpu",
    )
    stub_router = TriModalRouter(
        prompt_dim=8,
        merak_dim=8,
        rag_dim=8,
        router_dim=8,
        num_experts=4,
        top_k=2,
        expert_names=list(EXPERT_NAMES_V2),
    )
    # w_g biasını hafifçe marangoz lehine (~%48 olasılık) ayarla, ağırlıkları sıfırla
    with torch.no_grad():
        stub_router.w_p.weight.zero_()
        stub_router.w_m.weight.zero_()
        stub_router.w_r.weight.zero_()
        stub_router.w_g.weight.zero_()
        # Zero input -> layer_norm -> 0; w_g has no bias so inject via w_p bias? w_p has no bias, use weight[0]
        stub_router.w_p.weight[:, 0] = 1.0
        stub_router.w_g.weight[0, :] = 0.0   # base
        stub_router.w_g.weight[1, :] = 0.0   # legal
        stub_router.w_g.weight[2, :] = 0.08  # marangoz (~0.35-0.48)
        stub_router.w_g.weight[3, :] = -0.5  # bahcivan
    tmr.neural_router = stub_router

    p_vec = torch.ones(1, 8)
    dec_low = tmr.route("Türkiye Cumhuriyeti ne zaman kuruldu?", prompt_vec=p_vec)
    assert dec_low.adapter == "base", f"Düşük güvenli sıfır-morf tahmin base'e düşmeliydi: {dec_low}"

    # Morfolojik kanıtı olan 'TCK 157' mutlaka legal'e gitmeli
    dec_tck = tmr.route("TCK 157 dolandırıcılık suçu nedir?", prompt_vec=p_vec)
    assert dec_tck.adapter == "legal"
    assert "tck" in dec_tck.matched_terms.get("legal", [])
