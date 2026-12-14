"""Anka v2 — Semantik (Multilingual-E5 / BGE) Yoğun Vektör Üretici.

Eski MD5 rastgele-hash tabanlı yoğun vektör yerine gerçek çok-dilli Türkçe
semantik embedding (varsayılan: `intfloat/multilingual-e5-base`, 768 boyut)
üretir; Kristal morfolojik `SparseVector` ile Qdrant RRF hibrit aramada
birleştirilmek üzere tasarlanmıştır.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

DEFAULT_SEMANTIC_MODEL = "intfloat/multilingual-e5-base"


class SemanticEmbedder:
    """Lazy-loaded çok-dilli semantik embedding sarmalayıcısı (768-boyut E5 uyumlu)."""

    def __init__(
        self,
        model_name: str = DEFAULT_SEMANTIC_MODEL,
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        self._model = None
        self._is_e5 = "e5" in model_name.lower()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Semantik embedding için `sentence-transformers` gerekli: "
                "pip install sentence-transformers"
            ) from exc
        self._model = SentenceTransformer(self.model_name, device=self.device)

    @property
    def dim(self) -> int:
        self._ensure_loaded()
        assert self._model is not None
        return int(self._model.get_sentence_embedding_dimension())

    def encode_passages(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> List[List[float]]:
        self._ensure_loaded()
        assert self._model is not None
        prepared = [f"passage: {t}" for t in texts] if self._is_e5 else list(texts)
        vecs = self._model.encode(
            prepared,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return [v.tolist() for v in vecs]

    def encode_query(self, query: str) -> List[float]:
        self._ensure_loaded()
        assert self._model is not None
        prepared = f"query: {query}" if self._is_e5 else query
        vec = self._model.encode(
            [prepared],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vec.tolist()
