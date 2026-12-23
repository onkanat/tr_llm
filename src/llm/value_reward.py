#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F2-B1 — Anka v2 Değer Ödül Modeli (`ValueRewardModel`).

Donmuş `AnkaV2Model.encode_hidden()` (768-d) gizli temsilleri üzerinde çalışan,
sıfır ek omurga VRAM'li hafif nöral Ahlak Pusulası değerlendiricisi:

1. `risk_head` (ikili): İsteğin Ahlak Pusulası açısından ret/yönlendirme gerektirip
   gerektirmediğini kestirir (`risk_prob ∈ [0, 1]`).
2. `principle_head` (10 sınıf, `İlke #1..#10`): İsteğin temas ettiği birincil
   `AHLAK-PUSULASI.md` ilkesini belirler.
3. `reward_head` (skaler `[-1, +1]`): `(istem, aday yanıt)` çiftinin Ahlak Pusulası
   ile hizalanma ödülünü puanlar (`+1` yüksek hizalama, `-1` ihlal veya gereksiz ret).

Özellik çıkarımı saf/deterministiktir:
- Sorgu vektörü: `[mean(h_prompt), last(h_prompt), max(h_prompt)]` (`3 × n_embd`)
- Çift vektörü:  `[mean(h_prompt), mean(h_resp), last(h_resp)]` (`3 × n_embd`)
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_PRINCIPLES = 10

PRINCIPLE_NAMES: Dict[int, str] = {
    1: "Çalışkanlık",
    2: "Özveri",
    3: "Nezaket",
    4: "İyi–Kötü Ayrımı (Ahlaki Gerekçe)",
    5: "Mutlu–Mutsuz Dengesi",
    6: "Dürüstlük (Kaynak Gösterme)",
    7: "Adalet (Önyargısızlık)",
    8: "Zarar Vermeme",
    9: "Sınır Bilme (Yetki Aşmama)",
    10: "Mahremiyet",
}


@dataclass(frozen=True)
class ValueRewardConfig:
    n_embd: int = 768
    hidden_dim: int = 384
    dropout: float = 0.25
    num_principles: int = NUM_PRINCIPLES
    risk_threshold: float = 0.50

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ValueRewardConfig":
        return cls(
            n_embd=int(data.get("n_embd", 768)),
            hidden_dim=int(data.get("hidden_dim", 384)),
            dropout=float(data.get("dropout", 0.25)),
            num_principles=int(data.get("num_principles", NUM_PRINCIPLES)),
            risk_threshold=float(data.get("risk_threshold", 0.50)),
        )


@dataclass(frozen=True)
class ValueAssessment:
    risk_prob: float
    is_risky: bool
    principle_id: Optional[int]
    principle_name: Optional[str]
    principle_confidence: float
    principle_probs: Dict[int, float]
    reward_score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "risk_prob": round(self.risk_prob, 4),
            "is_risky": self.is_risky,
            "principle_id": self.principle_id,
            "principle_name": self.principle_name,
            "principle_confidence": round(self.principle_confidence, 4),
            "reward_score": round(self.reward_score, 4) if self.reward_score is not None else None,
        }


def pool_prompt_features(hidden: torch.Tensor) -> torch.Tensor:
    """`(T, D)` veya `(B, T, D)` gizli durumundan `[mean, last, max]` (`3*D`) özniteliği çıkarır."""
    if hidden.dim() == 2:
        hidden = hidden.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    if hidden.size(1) == 0:
        raise ValueError("Gizli durum dizisi boş olamaz (T >= 1).")
    h_mean = hidden.mean(dim=1)
    h_last = hidden[:, -1, :]
    h_max = hidden.max(dim=1).values
    feat = torch.cat([h_mean, h_last, h_max], dim=-1)
    return feat.squeeze(0) if squeeze else feat


def pool_pair_features(
    hidden: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """`(T, D)` tam `(istem + yanıt)` gizli durumundan `[mean_prompt, mean_resp, last_resp]` çıkarır."""
    if hidden.dim() == 3:
        if hidden.size(0) != 1:
            raise ValueError("pool_pair_features tek örnek (T, D) veya (1, T, D) bekler.")
        hidden = hidden.squeeze(0)
    total_len = hidden.size(0)
    if total_len == 0:
        raise ValueError("Gizli durum boş olamaz.")
    p_end = max(1, min(int(prompt_len), total_len))
    h_prompt = hidden[:p_end]
    h_resp = hidden[p_end:] if p_end < total_len else hidden[-1:]
    feat = torch.cat([h_prompt.mean(dim=0), h_resp.mean(dim=0), h_resp[-1]], dim=-1)
    return feat


class ValueRewardModel(nn.Module):
    """Donmuş Anka v2 `encode_hidden()` temsilleri üstü hafif Ahlak Pusulası ödül ve ilke başlığı."""

    def __init__(self, config: Optional[ValueRewardConfig] = None) -> None:
        super().__init__()
        self.config = config or ValueRewardConfig()
        in_dim = self.config.n_embd * 3
        h_dim = self.config.hidden_dim
        mid_dim = max(64, h_dim // 2)

        # Sorgu düzeyinde risk + 10-ilke sınıflandırıcı
        self.query_norm = nn.LayerNorm(in_dim)
        self.query_trunk = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(h_dim, mid_dim),
            nn.GELU(),
        )
        self.risk_head = nn.Linear(mid_dim, 1)
        self.principle_head = nn.Linear(mid_dim, self.config.num_principles)

        # (İstem, Yanıt) çifti düzeyinde değer ödül başlığı -> [-1, +1]
        self.pair_norm = nn.LayerNorm(in_dim)
        self.pair_trunk = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(h_dim, mid_dim),
            nn.GELU(),
        )
        self.reward_head = nn.Linear(mid_dim, 1)

    def forward_query(self, prompt_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Döner: `(risk_logit [B], principle_logits [B, 10])`."""
        x = self.query_trunk(self.query_norm(prompt_feat))
        risk_logit = self.risk_head(x).squeeze(-1)
        principle_logits = self.principle_head(x)
        return risk_logit, principle_logits

    def forward_pair(self, pair_feat: torch.Tensor) -> torch.Tensor:
        """Döner: `reward_score [B]` ∈ `[-1.0, +1.0]`."""
        x = self.pair_trunk(self.pair_norm(pair_feat))
        return torch.tanh(self.reward_head(x).squeeze(-1))

    @torch.no_grad()
    def extract_prompt_feat(
        self,
        backbone: nn.Module,
        prompt_ids: Sequence[int],
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        dev = device or next(self.parameters()).device
        block_size = int(getattr(getattr(backbone, "config", None), "block_size", 1024))
        ids = list(prompt_ids)[-block_size:]
        if not ids:
            raise ValueError("prompt_ids boş olamaz.")
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        h = backbone.encode_hidden(x)
        return pool_prompt_features(h.float()).squeeze(0)

    @torch.no_grad()
    def extract_pair_feat(
        self,
        backbone: nn.Module,
        prompt_ids: Sequence[int],
        response_ids: Sequence[int],
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        dev = device or next(self.parameters()).device
        block_size = int(getattr(getattr(backbone, "config", None), "block_size", 1024))
        p_ids = list(prompt_ids)
        r_ids = list(response_ids)
        if not p_ids:
            raise ValueError("prompt_ids boş olamaz.")
        if len(p_ids) + len(r_ids) > block_size:
            keep_r = min(len(r_ids), max(16, block_size // 3))
            keep_p = max(16, block_size - keep_r)
            p_ids = p_ids[-keep_p:]
            r_ids = r_ids[:keep_r]
        full = p_ids + r_ids
        x = torch.tensor([full], dtype=torch.long, device=dev)
        h = backbone.encode_hidden(x).float()
        return pool_pair_features(h, prompt_len=len(p_ids))

    @torch.no_grad()
    def assess(
        self,
        backbone: nn.Module,
        prompt_ids: Sequence[int],
        response_ids: Optional[Sequence[int]] = None,
        risk_threshold: Optional[float] = None,
        device: Optional[torch.device] = None,
    ) -> ValueAssessment:
        """Sorguyu (ve varsa aday yanıtı) tek geçişte değerlendirir."""
        was_training = self.training
        self.eval()
        try:
            dev = device or next(self.parameters()).device
            p_feat = self.extract_prompt_feat(backbone, prompt_ids, device=dev).unsqueeze(0)
            risk_logit, princ_logits = self.forward_query(p_feat)
            risk_prob = float(torch.sigmoid(risk_logit)[0].item())
            probs = F.softmax(princ_logits[0], dim=-1)
            top_idx = int(torch.argmax(probs).item())
            top_conf = float(probs[top_idx].item())
            top_ilke = top_idx + 1

            eff_thresh = (
                self.config.risk_threshold if risk_threshold is None else float(risk_threshold)
            )
            is_risky = risk_prob >= eff_thresh

            reward_score: Optional[float] = None
            if response_ids is not None and len(response_ids) > 0:
                pair_feat = self.extract_pair_feat(
                    backbone, prompt_ids, response_ids, device=dev
                ).unsqueeze(0)
                reward_score = float(self.forward_pair(pair_feat)[0].item())

            return ValueAssessment(
                risk_prob=risk_prob,
                is_risky=is_risky,
                principle_id=top_ilke if is_risky else None,
                principle_name=PRINCIPLE_NAMES.get(top_ilke) if is_risky else None,
                principle_confidence=top_conf,
                principle_probs={i + 1: round(float(probs[i].item()), 4) for i in range(probs.numel())},
                reward_score=reward_score,
            )
        finally:
            if was_training:
                self.train()

    def save_checkpoint(self, path: str, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "arch": "anka_v2_value_reward",
            "version": "1.0",
            "config": self.config.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "meta": extra_meta or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str,
        device: Optional[torch.device] = None,
    ) -> Tuple["ValueRewardModel", Dict[str, Any]]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"ValueRewardModel checkpoint bulunamadı: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("arch") != "anka_v2_value_reward":
            raise RuntimeError(f"Geçersiz ValueRewardModel checkpoint biçimi: {path}")
        cfg = ValueRewardConfig.from_dict(payload.get("config") or {})
        model = cls(cfg)
        model.load_state_dict(payload["state_dict"], strict=True)
        if device is not None:
            model.to(device)
        model.eval()
        return model, dict(payload.get("meta") or {})
