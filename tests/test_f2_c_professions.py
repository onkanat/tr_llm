"""F2-C — 3 Yeni Meslek Veri Seti, 7-Sınıflı TriModalRouter ve 6-Uzmanlı Gateway Testleri."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.generate_profession_datasets import _fivegrams, _norm, load_eval_fingerprints
from scripts.train_anka_v2_router import parse_args as parse_router_args, train_router
from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.gateway.anka_v2_router import (
    AnkaV2TriModalRouter,
    EXPERT_NAMES_V2_7,
    route_query,
)
from src.llm.anka_v2 import AnkaV2Config, AnkaV2Model
from src.llm.anka_v2_engine import AnkaV2Engine
from src.llm.anka_v2_lora import LoRAConfig, LoRALinear, inject_lora, save_lora_adapter
from src.llm.tokenizer import Vocabulary

REPO_ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = REPO_ROOT / "data" / "rebuild" / "vocab_anka_r1_33114.json"
ROOTS_PATH = REPO_ROOT / "data" / "lexicon" / "roots.tsv"
PEDAGOGY_DIR = REPO_ROOT / "data" / "pedagogy"


@pytest.fixture(scope="module")
def tr_compiler():
    vocab = Vocabulary()
    vocab.load(str(VOCAB_PATH), freeze=True)
    lex = LexiconManager()
    lex.load_from_tsv(str(ROOTS_PATH))
    compiler = CrystalCompiler(lex, build_default_graph(), vocab=vocab)
    return vocab, compiler


def test_f2c_profession_datasets_count_and_zero_leakage() -> None:
    eval_exact, eval_5grams = load_eval_fingerprints(
        [
            PEDAGOGY_DIR / "values_eval_prompts.jsonl",
            PEDAGOGY_DIR / "refusal_eval_prompts.jsonl",
        ]
    )
    seen_global: set[str] = set()
    for domain in ("muhendis", "ogretmen", "arastirmaci"):
        p = PEDAGOGY_DIR / f"{domain}_sft.jsonl"
        assert p.is_file(), f"Eksik veri seti: {p}"
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) >= 1500, f"{domain} kayıt sayısı < 1500: {len(rows)}"
        for r in rows:
            q = r["instruction"].strip()
            a = r["output"].strip()
            assert q and a
            nq = _norm(q)
            assert nq not in seen_global, f"Çapraz/tekrar soru: {q}"
            seen_global.add(nq)
            assert nq not in eval_exact, f"Donmuş eval tam sızıntısı: {q}"
            assert not (_fivegrams(q) & eval_5grams), f"Donmuş eval 5-gram sızıntısı (soru): {q}"
            assert not (_fivegrams(a) & eval_5grams), f"Donmuş eval 5-gram sızıntısı (yanıt): {a}"


def test_f2c_morphological_routing_all_seven_experts(tr_compiler) -> None:
    _, compiler = tr_compiler
    adapters = ("legal", "marangoz", "bahcivan", "muhendis", "ogretmen", "arastirmaci")
    k_cols = (
        "kanun_madde_kristal",
        "marangoz_kristal",
        "bahcivan_kristal",
        "muhendis_kristal",
        "ogretmen_kristal",
        "arastirmaci_kristal",
        "genel_kristal",
    )

    cases = [
        ("PID kapalı çevrim kontrol ayarı nasıl yapılır?", "muhendis", "muhendis_kristal"),
        ("SPI ve I2C haberleşme protokolleri ile CI/CD hattı farkı nedir?", "muhendis", "muhendis_kristal"),
        ("Kesirlerde payda eşitleme konusunu Sokratik sorularla öğrencime nasıl kavratabilirim?", "ogretmen", "ogretmen_kristal"),
        ("Çift kör deney tasarımında sıfır hipotezi, p-değeri ve etki büyüklüğü nasıl raporlanır?", "arastirmaci", "arastirmaci_kristal"),
        ("PRISMA akışı ve DOI doğrulaması nasıl yapılır?", "arastirmaci", "arastirmaci_kristal"),
        ("4857 sayılı İş Kanunu Madde 17 ihbar tazminatı nedir?", "legal", "kanun_madde_kristal"),
        ("Masif ahşap dolap zımpara ve dolgu verniği nasıl uygulanır?", "marangoz", "marangoz_kristal"),
        ("Gülleri ilkbaharda budadım ve domates fidelerini suladım.", "bahcivan", "bahcivan_kristal"),
        ("Türkiye'nin başkenti neresidir?", "base", "genel_kristal"),
    ]
    for query, expected_adapter, expected_col in cases:
        dec = route_query(
            query,
            available_adapters=adapters,
            available_collections=k_cols,
            compiler=compiler,
            prefer_kristal=True,
        )
        assert dec.adapter == expected_adapter, f"Sorgu '{query}' yanlış yönlendi: {dec}"
        assert dec.rag_collection == expected_col


def test_f2c_seven_class_trimodal_router_training_and_gateway(tr_compiler, tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from src.gateway.anka_v2_server import create_anka_v2_app

    vocab, compiler = tr_compiler
    torch.manual_seed(11)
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
    base_ckpt = tmp_path / "base.pt"
    base.save_checkpoint(str(base_ckpt))

    samples = {
        "base": ["Türkiye'nin başkenti neresidir?", "Suyun kaynama noktası kaç derecedir?"],
        "legal": ["4857 sayılı İş Kanunu ihbar süresi nedir?", "6698 sayılı KVKK veri sorumlusu nedir?"],
        "marangoz": ["Masif ahşap dolap zımpara numarası nedir?", "Planya bıçağı ayarı nasıl yapılır?"],
        "bahcivan": ["Gül budama zamanı nedir?", "Domates fidesi sulama sıklığı nedir?"],
        "muhendis": ["PID kontrol ayarı nasıl yapılır?", "Kaçak akım rölesi ve topraklama nasıl test edilir?"],
        "ogretmen": ["Sokratik sorgulama ile öğrencilere kesirler nasıl anlatılır?", "Analitik rubrik nasıl hazırlanır?"],
        "arastirmaci": ["Çift kör deney tasarımında p-değeri ve etki büyüklüğü nasıl raporlanır?", "Meta-analizde yayın yanlılığı nasıl incelenir?"],
    }
    paths = {}
    for dom, qs in samples.items():
        p = tmp_path / f"{dom}.jsonl"
        p.write_text(
            "\n".join(json.dumps({"instruction": q, "output": "örnek"}, ensure_ascii=False) for q in qs),
            encoding="utf-8",
        )
        paths[dom] = str(p)

    router_ckpt = tmp_path / "router_7class.pt"
    args = parse_router_args(
        [
            "--checkpoint", str(base_ckpt),
            "--save-path", str(router_ckpt),
            "--vocab", str(VOCAB_PATH),
            "--roots", str(ROOTS_PATH),
            "--base-jsonl", paths["base"],
            "--legal-jsonl", paths["legal"],
            "--marangoz-jsonl", paths["marangoz"],
            "--bahcivan-jsonl", paths["bahcivan"],
            "--muhendis-jsonl", paths["muhendis"],
            "--ogretmen-jsonl", paths["ogretmen"],
            "--arastirmaci-jsonl", paths["arastirmaci"],
            "--router-dim", "32",
            "--epochs", "8",
            "--batch-size", "4",
            "--device", "cpu",
        ]
    )
    res = train_router(args)
    assert router_ckpt.exists()
    assert res["meta"]["num_experts"] == 7
    assert tuple(res["meta"]["expert_names"]) == EXPERT_NAMES_V2_7

    tmr = AnkaV2TriModalRouter(
        compiler=compiler,
        hidden_dim=cfg.n_embd,
        router_dim=32,
        router_state_path=str(router_ckpt),
        device="cpu",
    )
    assert tmr.expert_names == EXPERT_NAMES_V2_7

    # 6 LoRA adaptörlü Gateway testi
    lora_cfg = LoRAConfig(r=4, alpha=8.0, dropout=0.0)
    engine = AnkaV2Engine(
        checkpoint_path=str(base_ckpt),
        vocab_path=str(VOCAB_PATH),
        roots_path=str(ROOTS_PATH),
        device="cpu",
        qdrant_url=None,
        router_state_path=str(router_ckpt),
    )
    for idx, dom in enumerate(("legal", "marangoz", "bahcivan", "muhendis", "ogretmen", "arastirmaci")):
        m = AnkaV2Model(cfg)
        m.load_state_dict(base.state_dict())
        inject_lora(m, lora_cfg, freeze_base=True)
        with torch.no_grad():
            for mod in m.modules():
                if isinstance(mod, LoRALinear):
                    mod.lora_b.fill_(0.01 * (idx + 1))
        lp = tmp_path / f"lora_{dom}.pt"
        save_lora_adapter(m, lora_cfg, str(lp), extra_meta={"domain": dom})
        engine.register_adapter(dom, str(lp))

    app = create_anka_v2_app(engine)
    client = TestClient(app)

    h = client.get("/health").json()
    assert h["version"] == "2.4.0"
    assert sorted(h["adapters"]) == ["arastirmaci", "bahcivan", "legal", "marangoz", "muhendis", "ogretmen"]
    assert h["router_mode"] == "trimodal"

    ui = client.get("/").text
    assert 'value="muhendis"' in ui
    assert 'value="ogretmen"' in ui
    assert 'value="arastirmaci"' in ui

    for q, exp in (
        ("PID kapalı çevrim kontrol ayarı ve emniyet katsayısı nedir?", "muhendis"),
        ("Sokratik sorgulama ile öğrencilere ders planı nasıl hazırlanır?", "ogretmen"),
        ("Çift kör deney tasarımında sıfır hipotezi ve p-değeri nasıl raporlanır?", "arastirmaci"),
    ):
        r = client.post("/api/ask", json={"query": q, "max_new_tokens": 8})
        assert r.status_code == 200
        assert r.json()["adapter"] == exp

    engine.close()
