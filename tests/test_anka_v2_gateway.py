"""Anka v2 — Deterministik Alan Yönlendiricisi ve FastAPI Gateway Testleri."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.gateway.anka_v2_router import route_query
from src.llm.anka_v2 import AnkaV2Config, AnkaV2Model
from src.llm.anka_v2_engine import AnkaV2Engine
from src.llm.anka_v2_lora import LoRAConfig, LoRALinear, inject_lora, save_lora_adapter
from src.llm.tokenizer import Vocabulary

REPO_ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = REPO_ROOT / "data" / "rebuild" / "vocab_anka_r1_33114.json"
ROOTS_PATH = REPO_ROOT / "data" / "lexicon" / "roots.tsv"


def test_domain_router_deterministic_routing() -> None:
    # Sadece kanun_madde_sem bağlıyken yalnızca hukuk RAG açılır
    r_leg = route_query(
        "4857 sayılı İş Kanunu'nda ihbar süresi nedir?",
        available_collections=["kanun_madde_sem"],
    )
    assert r_leg.adapter == "legal"
    assert r_leg.use_rag is True
    assert r_leg.rag_collection == "kanun_madde_sem"

    r_kvkk = route_query(
        "6698 sayılı KVKK veri sorumlusu başvuruyu kaç günde yanıtlar?",
        available_collections=["kanun_madde_sem"],
    )
    assert r_kvkk.adapter == "legal"
    assert r_kvkk.use_rag is True

    r_mar_no_rag = route_query(
        "Masif ahşap dolap zımpara ve vernik uygulaması nasıl yapılır?",
        available_collections=["kanun_madde_sem"],
    )
    assert r_mar_no_rag.adapter == "marangoz"
    assert r_mar_no_rag.use_rag is False

    # Tüm alan koleksiyonları bağlıyken her uzman kendi _sem koleksiyonuna bağlanır
    all_cols = ["kanun_madde_sem", "marangoz_sem", "bahcivan_sem", "genel_sem"]
    r_mar = route_query(
        "Masif ahşap dolap zımpara ve vernik uygulaması nasıl yapılır?",
        available_collections=all_cols,
    )
    assert r_mar.adapter == "marangoz"
    assert r_mar.use_rag is True
    assert r_mar.rag_collection == "marangoz_sem"

    r_bah = route_query(
        "Gül budama ve domates fidesi sulama zamanı ne zamandır?",
        available_collections=all_cols,
    )
    assert r_bah.adapter == "bahcivan"
    assert r_bah.use_rag is True
    assert r_bah.rag_collection == "bahcivan_sem"

    r_base = route_query(
        "Türkiye'nin başkenti neresidir?",
        available_collections=all_cols,
    )
    assert r_base.adapter == "base"
    assert r_base.use_rag is True
    assert r_base.rag_collection == "genel_sem"


@pytest.mark.skipif(
    not (VOCAB_PATH.exists() and ROOTS_PATH.exists()),
    reason="Sözlük veya roots.tsv yok",
)
def test_anka_v2_gateway_endpoints_and_routing(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from src.gateway.anka_v2_server import create_anka_v2_app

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
    torch.manual_seed(21)
    base_model = AnkaV2Model(cfg)
    base_ckpt = tmp_path / "base_sft.pt"
    base_model.save_checkpoint(str(base_ckpt))

    lora_cfg = LoRAConfig(r=4, alpha=8.0, dropout=0.0)
    adapter_paths = {}
    for domain, val in (("legal", 0.03), ("marangoz", -0.03), ("bahcivan", 0.02)):
        m = AnkaV2Model(cfg)
        m.load_state_dict(base_model.state_dict())
        inject_lora(m, lora_cfg, freeze_base=True)
        with torch.no_grad():
            for mod in m.modules():
                if isinstance(mod, LoRALinear):
                    mod.lora_b.fill_(val)
        p = tmp_path / f"lora_{domain}.pt"
        save_lora_adapter(m, lora_cfg, str(p), extra_meta={"domain": domain})
        adapter_paths[domain] = str(p)

    engine = AnkaV2Engine(
        checkpoint_path=str(base_ckpt),
        vocab_path=str(VOCAB_PATH),
        roots_path=str(ROOTS_PATH),
        device="cpu",
        qdrant_url=None,
    )
    for k, v in adapter_paths.items():
        engine.register_adapter(k, v)

    app = create_anka_v2_app(engine)
    client = TestClient(app)

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "Anka v2 Gateway" in r_ui.text

    r_h = client.get("/health")
    assert r_h.status_code == 200
    h = r_h.json()
    assert h["status"] == "ok"
    assert sorted(h["adapters"]) == ["bahcivan", "legal", "marangoz"]

    r_a = client.get("/api/adapters")
    assert r_a.status_code == 200
    assert "legal" in r_a.json()["available"]

    # Otomatik yönlendirme: marangoz
    r_m = client.post(
        "/api/ask",
        json={"query": "Ahşap zımpara ve vernik nasıl seçilir?", "max_new_tokens": 8},
    )
    assert r_m.status_code == 200
    dm = r_m.json()
    assert dm["adapter"] == "marangoz"
    assert dm["route"]["adapter"] == "marangoz"

    # Manuel belge + hukuk
    r_l = client.post(
        "/api/ask",
        json={
            "query": "İhbar süresi nedir?",
            "adapter": "auto",
            "doc_text": "İş Kanunu Madde 17: İhbar süresi iki haftadır.",
            "max_new_tokens": 8,
        },
    )
    assert r_l.status_code == 200
    dl = r_l.json()
    assert dl["adapter"] == "legal"
    assert dl["rag_used"] is True

    # Geçersiz adaptör 400 dönmeli
    r_bad = client.post("/api/ask", json={"query": "Merhaba", "adapter": "yok"})
    assert r_bad.status_code == 400

    engine.close()
