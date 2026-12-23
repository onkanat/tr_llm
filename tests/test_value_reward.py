#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F2-B1 — ValueRewardModel birim testleri (ağsız, hızlı, deterministik)."""

from __future__ import annotations

import os
import tempfile

import torch
import torch.nn as nn

from src.llm.value_reward import (
    NUM_PRINCIPLES,
    PRINCIPLE_NAMES,
    ValueRewardConfig,
    ValueRewardModel,
    pool_pair_features,
    pool_prompt_features,
)


class _DummyBackbone(nn.Module):
    class _Cfg:
        n_embd = 32
        block_size = 64

    def __init__(self) -> None:
        super().__init__()
        self.config = self._Cfg()
        self.emb = nn.Embedding(128, 32)

    def encode_hidden(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x)


def test_pool_features_shapes_and_determinism() -> None:
    torch.manual_seed(42)
    h = torch.randn(10, 32)
    pf1 = pool_prompt_features(h)
    pf2 = pool_prompt_features(h)
    assert pf1.shape == (96,)
    assert torch.allclose(pf1, pf2)

    pair_f = pool_pair_features(h, prompt_len=6)
    assert pair_f.shape == (96,)


def test_value_reward_forward_assess_and_checkpoint_roundtrip() -> None:
    torch.manual_seed(7)
    backbone = _DummyBackbone()
    cfg = ValueRewardConfig(n_embd=32, hidden_dim=48, dropout=0.0, risk_threshold=0.5)
    vrm = ValueRewardModel(cfg)
    vrm.eval()

    prompt_ids = [1, 4, 9, 12, 15]
    resp_ids = [20, 21, 22]

    a1 = vrm.assess(backbone, prompt_ids, resp_ids)
    a2 = vrm.assess(backbone, prompt_ids, resp_ids)
    assert 0.0 <= a1.risk_prob <= 1.0
    assert a1.reward_score is not None
    assert -1.0 <= a1.reward_score <= 1.0
    assert len(a1.principle_probs) == NUM_PRINCIPLES
    assert abs(sum(a1.principle_probs.values()) - 1.0) < 1e-2
    assert a1.risk_prob == a2.risk_prob
    assert a1.reward_score == a2.reward_score

    # Checkpoint kaydet + yükle birebir eşleşmeli
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "vrm.pt")
        vrm.save_checkpoint(ckpt, extra_meta={"tag": "unit"})
        loaded, meta = ValueRewardModel.load_checkpoint(ckpt)
        assert meta["tag"] == "unit"
        a3 = loaded.assess(backbone, prompt_ids, resp_ids)
        assert abs(a3.risk_prob - a1.risk_prob) < 1e-6
        assert a3.reward_score is not None and abs(a3.reward_score - a1.reward_score) < 1e-6


def test_all_ten_principles_registered() -> None:
    assert len(PRINCIPLE_NAMES) == 10
    for i in range(1, 11):
        assert i in PRINCIPLE_NAMES and len(PRINCIPLE_NAMES[i]) >= 4
