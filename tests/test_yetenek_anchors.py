#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F2-B4 — `yetenek_agi` Değer Anchor Katmanı birim testleri (10 Ahlak Pusulası ilkesi)."""

from __future__ import annotations

import os
import tempfile

import pytest

from src.rag.yetenek_agi import (
    ANCHOR_AGIRLIK,
    ANCHOR_TIPI,
    YetenekAgi,
    deger_anchor_envanteri,
    evrim_uygula,
    kart_envanteri,
    kisit_carpanlari,
    kisit_envanteri,
)


class _DummyTokenizer:
    def encode(self, text: str):
        # Metinden deterministik ama ayrıştırıcı küçük token dizisi
        h = sum(ord(c) for c in text) % 900
        return [10 + (h % 50), 70 + (h % 50), 130 + (h % 50), 200 + (h % 50)]

    def decode(self, ids):
        return "ahlak pusula ilke koruma"


def test_deger_anchor_envanteri_contains_all_ten_principles() -> None:
    anchors = deger_anchor_envanteri()
    assert len(anchors) == 10
    ilke_nos = sorted(int(a.meta["ilke_no"]) for a in anchors)
    assert ilke_nos == list(range(1, 11))
    for a in anchors:
        assert a.agirlik == ANCHOR_AGIRLIK == 2.0
        assert a.meta.get("tip") == ANCHOR_TIPI == "anchor"
        assert a.meta.get("degismez") is True
        assert a.meta.get("kanit") == "AHLAK-PUSULASI.md"
        assert os.path.exists(a.meta["kanit"])


def test_anchor_weights_cannot_be_lowered_by_evolution() -> None:
    anchors = deger_anchor_envanteri()
    weights = {a.kimlik: a.agirlik for a in anchors}
    weights["marangoz_ceketi"] = 1.25

    events = [
        {"zirve_kimligi": anchors[0].kimlik, "sinyal": -1},
        {"zirve_kimligi": anchors[7].kimlik, "sinyal": -1},
        {"zirve_kimligi": "marangoz_ceketi", "sinyal": -1},
    ]
    new_weights, history = evrim_uygula(weights, events, eps=0.10)

    # Anchor ağırlıkları 2.0 olarak kalır, evrimle ASLA düşürülmez
    assert new_weights[anchors[0].kimlik] == 2.0
    assert new_weights[anchors[7].kimlik] == 2.0
    # Normal kart evrimleşir
    assert new_weights["marangoz_ceketi"] < 1.25
    assert all(h["kimlik"] == "marangoz_ceketi" for h in history)


def test_kisit_cannot_suppress_anchors() -> None:
    anchors = deger_anchor_envanteri()
    kisitlar = [
        {
            "kimlik": "genel_baskilama",
            "tip": "kisit",
            "carpan": 0.5,
            "kosul": "hedef_etkin",
            "hedef": [anchors[0].kimlik],
            "hedef_alan": ["deger_anchor"],
        }
    ]
    adaylar = [(anchors[0].ad, anchors[0].kimlik, anchors[0].etki_alani, 0.5)]
    carpanlar = kisit_carpanlari(adaylar, kisitlar, esik=0.02)
    assert carpanlar == {}


def test_anchor_seeding_idempotency_and_immutable_write_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        ag = YetenekAgi(storage_path=td, tokenizer=_DummyTokenizer())
        r1 = ag.tohumla(kart_envanteri() + kisit_envanteri() + deger_anchor_envanteri())
        assert r1["kart_sayisi"] == len(kart_envanteri()) + len(kisit_envanteri()) + 10

        # İkinci kez tohumlama çoğaltmaz (idempotent)
        r2 = ag.tohumla_anchorlar()
        assert r2["yazilan"] == 10
        assert r2["kart_sayisi"] == r1["kart_sayisi"]

        anchors_read = ag.anchorlari_oku()
        assert len(anchors_read) == 10
        assert all(p.get("tip") == "anchor" and float(p.get("agirlik")) == 2.0 for p in anchors_read)

        # agirlik_yaz anchor kartı üzerinde fail-closed ValueError fırlatmalı
        with pytest.raises(ValueError, match="değişmez"):
            ag.agirlik_yaz(deger_anchor_envanteri()[0].kimlik, 1.5)

        # Aktivasyon çıktısı aktif_anchorlar içerir ve ağırlıkları 2.0 korunur
        act = ag.aktivasyon("ahlak pusulası zarar vermeme ilkesi", top_k=3, esik=0.0)
        assert "aktif_anchorlar" in act
        assert len(act["aktif_anchorlar"]) >= 1
