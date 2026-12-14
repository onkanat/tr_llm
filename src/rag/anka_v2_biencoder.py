"""Anka v2.2 — Faz 4: Yerel Morfolojik Bi-Encoder (`AnkaV2BiEncoder`).

Harici 278M BPE/SentencePiece `intfloat/multilingual-e5-base` bağımlılığını
kaldırmak üzere tasarlanmış, %100 Kristal morfolojik 768-boyutlu yoğun vektör
üreticisi.

Mimari:
- Donmuş `AnkaV2Model` (110,39M, `n_embd=768`) üzerinde 9,7 MB `"retriever"`
  LoRA adaptörü + 2,3 MB `MorphemeWeightedPoolingHead` (~12 MB toplam).
- `get_morpheme_weight` hiyerarşisi (`NEG=4.0`, `ROOT=3.5`, `DERIV=1.5`,
  `INFLECT=0.1`) ile öğrenilmiş dikkat kapısını harmanlayan havuzlama +
  artıksal projeksiyon + L2 normalizasyonu (768-d birim küre).
- `SemanticEmbedder` ile birebir aynı arayüz (`dim`, `encode_query`, `encode_passages`)
  ve `AnkaV2Engine` içinde sıcak-değişimli paylaşımlı gövde desteği.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.llm.anka_v2 import AnkaV2Model, RMSNorm
from src.llm.anka_v2_lora import (
    LoRAConfig,
    LoRALinear,
    inject_lora,
    lora_state_dict,
)
from src.llm.tokenizer import KristalTokenizer, Vocabulary, get_morpheme_weight


def build_morpheme_weight_table(vocab: Vocabulary) -> torch.Tensor:
    """Sözlükteki her token ID için deterministik Kristal morfem ağırlık tablosu döner."""
    size = len(vocab.stoi)
    weights = torch.full((size,), 3.5, dtype=torch.float32)
    pad_id = vocab.stoi.get("<PAD>", 1)
    for tok, tid in vocab.stoi.items():
        if 0 <= tid < size:
            if tid == pad_id:
                weights[tid] = 0.0
            else:
                weights[tid] = float(get_morpheme_weight(tok))
    return weights


class MorphemeWeightedPoolingHead(nn.Module):
    """Morfem-ağırlıklı + öğrenilmiş dikkat kapılı 768-d L2 havuzlama başlığı."""

    def __init__(
        self,
        hidden_dim: int,
        morpheme_weights: torch.Tensor,
        init_morph_logit: float = 1.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.register_buffer("morpheme_weights", morpheme_weights.float(), persistent=False)
        self.attn_scorer = nn.Linear(hidden_dim, 1, bias=False)
        self.morph_logit = nn.Parameter(torch.tensor(float(init_morph_logit)))
        self.norm = RMSNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        # Başlangıçta sıfır artıksal projeksiyon: ön-eğitimli Anka v2 geometrisini korur
        nn.init.zeros_(self.proj.weight)
        nn.init.normal_(self.attn_scorer.weight, mean=0.0, std=0.02)

    def forward(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            hidden: (B, T, D) son-katman RMSNorm çıktısı
            input_ids: (B, T) token ID'leri
            attention_mask: (B, T) bool/float (1 = gerçek token, 0 = PAD)
        Returns:
            L2-normalize edilmiş (B, D) yoğun vektörler
        """
        h = hidden.float()
        mask_bool = attention_mask.bool()
        mask_f = mask_bool.float()

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            # 1. Deterministik Kristal morfem ağırlıkları (NEG=4.0, ROOT=3.5, INFLECT=0.1)
            safe_ids = input_ids.clamp(min=0, max=self.morpheme_weights.size(0) - 1)
            mw = self.morpheme_weights[safe_ids] * mask_f
            mw_sum = mw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            w_morph = mw / mw_sum

            # 2. Öğrenilmiş hafif dikkat ağırlıkları (FP32 güvenli maskeleme)
            attn_scores = self.attn_scorer(h).squeeze(-1).float()
            attn_scores = attn_scores.masked_fill(~mask_bool, -1e9)
            w_attn = torch.softmax(attn_scores, dim=-1)

            # 3. Harmanlama
            alpha = torch.sigmoid(self.morph_logit)
            weights = alpha * w_morph + (1.0 - alpha) * w_attn
            pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)

            # 4. Artıksal projeksiyon + L2 birim küre
            projected = pooled + self.proj(self.norm(pooled))
            return F.normalize(projected, p=2, dim=-1, eps=1e-8)


class AnkaV2BiEncoder(nn.Module):
    """Anka v2 tabanlı yerel 768-b Morfolojik Bi-Encoder (`SemanticEmbedder` uyumlu)."""

    def __init__(
        self,
        model: AnkaV2Model,
        tokenizer: KristalTokenizer,
        vocab: Vocabulary,
        pooling_head: Optional[MorphemeWeightedPoolingHead] = None,
        lora_config: Optional[LoRAConfig] = None,
        max_length: int = 256,
        device: Optional[str | torch.device] = None,
        activate_hook: Optional[Callable[[], Any]] = None,
        restore_hook: Optional[Callable[[Any], None]] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.pad_id = int(vocab.encode("<PAD>"))
        self.max_length = min(int(max_length), int(model.config.block_size))
        self.lora_config = lora_config
        self._activate_hook = activate_hook
        self._restore_hook = restore_hook

        mw = build_morpheme_weight_table(vocab)
        self.pooling = pooling_head or MorphemeWeightedPoolingHead(
            hidden_dim=model.config.n_embd,
            morpheme_weights=mw,
        )
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.pooling.to(self.device)

    @property
    def dim(self) -> int:
        return int(self.model.config.n_embd)

    def _tokenize_batch(
        self, texts: Sequence[str], mode: str = "passage"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Metinleri Anka v2 yerel zarflarıyla (`<INPUT>` / `<BELGE>`) sabit-pad tensöre çevirir."""
        seqs: List[List[int]] = []
        for t in texts:
            clean = " ".join((t or "").split()).strip()
            if mode == "query":
                wrapped = f"<INPUT> {clean} </INPUT>"
            else:
                wrapped = f"<BELGE> {clean} </BELGE>"
            ids = self.tokenizer.encode(wrapped)[: self.max_length]
            if not ids:
                ids = [self.vocab.encode("<BOS>"), self.vocab.encode("<EOS>")]
            seqs.append(ids)

        max_len = max(len(s) for s in seqs)
        B = len(seqs)
        x = torch.full((B, max_len), self.pad_id, dtype=torch.long)
        mask = torch.zeros((B, max_len), dtype=torch.bool)
        for i, s in enumerate(seqs):
            x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = True
        return x.to(self.device), mask.to(self.device)

    def forward_tokens(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Eğitim ve çıkarım için diferansiyellenebilir (B, D) L2-normalize vektör üretir."""
        h = self.model.encode_hidden(input_ids)
        return self.pooling(h, input_ids, attention_mask)

    @torch.no_grad()
    def encode_passages(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> List[List[float]]:
        if not texts:
            return []
        was_model_train = self.model.training
        was_pool_train = self.pooling.training
        self.model.eval()
        self.pooling.eval()
        prev_state = self._activate_hook() if self._activate_hook is not None else None
        out_vecs: List[List[float]] = []
        try:
            for start in range(0, len(texts), max(1, batch_size)):
                chunk = texts[start : start + batch_size]
                x, mask = self._tokenize_batch(chunk, mode="passage")
                vecs = self.forward_tokens(x, mask).cpu()
                out_vecs.extend(v.tolist() for v in vecs)
        finally:
            if self._restore_hook is not None:
                self._restore_hook(prev_state)
            if was_model_train:
                self.model.train()
            if was_pool_train:
                self.pooling.train()
        return out_vecs

    @torch.no_grad()
    def encode_query(self, query: str) -> List[float]:
        was_model_train = self.model.training
        was_pool_train = self.pooling.training
        self.model.eval()
        self.pooling.eval()
        prev_state = self._activate_hook() if self._activate_hook is not None else None
        try:
            x, mask = self._tokenize_batch([query], mode="query")
            vec = self.forward_tokens(x, mask)[0].cpu()
            return vec.tolist()
        finally:
            if self._restore_hook is not None:
                self._restore_hook(prev_state)
            if was_model_train:
                self.model.train()
            if was_pool_train:
                self.pooling.train()

    def save_adapter(
        self, path: str, extra_meta: Optional[Dict[str, Any]] = None
    ) -> None:
        """Bi-Encoder `"retriever"` LoRA + havuzlama başlığını tek dosyada (~12 MB) kaydeder."""
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        l_state = lora_state_dict(self.model)
        p_state = {
            k: v.detach().cpu().clone()
            for k, v in self.pooling.state_dict().items()
            if k != "morpheme_weights"
        }
        payload: Dict[str, Any] = {
            "arch": "anka_v2_biencoder",
            "base_config": self.model.config.to_dict(),
            "lora_config": self.lora_config.to_dict() if self.lora_config is not None else None,
            "lora_state_dict": l_state,
            "pooling_state_dict": p_state,
            "max_length": self.max_length,
            "meta": extra_meta or {},
        }
        tmp = f"{path}.tmp.{os.getpid()}"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    @classmethod
    def load_standalone(
        cls,
        base_checkpoint: str,
        biencoder_path: str,
        tokenizer: KristalTokenizer,
        vocab: Vocabulary,
        device: str | torch.device = "cpu",
    ) -> Tuple["AnkaV2BiEncoder", Dict[str, Any]]:
        """Çevrimdışı indeksleme / değerlendirme için bağımsız AnkaV2BiEncoder yükler."""
        dev = torch.device(device)
        model, _ = AnkaV2Model.load_checkpoint(base_checkpoint, device=dev)
        payload = torch.load(biencoder_path, map_location=dev, weights_only=False)
        if not isinstance(payload, dict) or payload.get("arch") != "anka_v2_biencoder":
            raise ValueError(f"Geçersiz AnkaV2BiEncoder dosyası: {biencoder_path}")

        l_cfg_dict = payload.get("lora_config")
        l_cfg = LoRAConfig.from_dict(l_cfg_dict) if l_cfg_dict else None
        if l_cfg is not None:
            inject_lora(model, l_cfg, freeze_base=True)
            model.load_state_dict(payload["lora_state_dict"], strict=False)
            model.to(dev)

        enc = cls(
            model=model,
            tokenizer=tokenizer,
            vocab=vocab,
            lora_config=l_cfg,
            max_length=int(payload.get("max_length", 256)),
            device=dev,
        )
        enc.pooling.load_state_dict(payload["pooling_state_dict"], strict=False)
        enc.pooling.to(dev)
        enc.eval()
        return enc, dict(payload.get("meta", {}))

    @classmethod
    def extract_adapter_components(
        cls, biencoder_path: str
    ) -> Tuple[Optional[LoRAConfig], Dict[str, torch.Tensor], Dict[str, torch.Tensor], int, Dict[str, Any]]:
        """Paylaşımlı Gateway sıcak-değişimi için LoRA ve havuzlama bileşenlerini ayırır."""
        payload = torch.load(biencoder_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("arch") != "anka_v2_biencoder":
            raise ValueError(f"Geçersiz AnkaV2BiEncoder dosyası: {biencoder_path}")
        l_cfg_dict = payload.get("lora_config")
        l_cfg = LoRAConfig.from_dict(l_cfg_dict) if l_cfg_dict else None
        return (
            l_cfg,
            dict(payload.get("lora_state_dict") or {}),
            dict(payload.get("pooling_state_dict") or {}),
            int(payload.get("max_length", 256)),
            dict(payload.get("meta", {})),
        )


def symmetric_infonce_loss(
    q_vecs: torch.Tensor,
    p_vecs: torch.Tensor,
    temperature: float = 0.05,
) -> torch.Tensor:
    """Simetrik MultipleNegativesRanking (InfoNCE) kontrastif kaybı."""
    logits = (q_vecs @ p_vecs.T) / max(temperature, 1e-4)
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_q2p = F.cross_entropy(logits, labels)
    loss_p2q = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_q2p + loss_p2q)
