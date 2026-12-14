"""Anka v2 — Birleşik Çıkarım, Canlı Qdrant RAG ve Sıcak-Değişimli LoRA Motoru.

Özellikler:
- Tek bir `AnkaV2Model` (110M, 422 MB) örneği üzerinde birden fazla alan LoRA adaptörünü
  (`legal`, `marangoz`, `bahcivan` vb.) bellek kopyalamadan milisaniye içinde değiştirir.
- Canlı Qdrant (ör. `http://192.168.1.22:6333`) üzerinde `kanun_madde`, `gts_bellek`,
  `anka_bellek`, `simulasyon_bellek` koleksiyonlarında morfem-hibrit (dense+sparse RRF)
  arama yapar ve en iyi belgeyi `<BELGE> ... </BELGE>` zarfıyla 512-token bütçesi
  içinde güvenli biçimde koşullar.
- Üretim sonrası belgeyle token 4-gram alıntı örtüşmesi, `<UNK>` oranı ve hız
  telemetrisi döner.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from src.compiler.core import CrystalCompiler
from src.compiler.decompiler import MorphemeDecompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.anka_v2 import AnkaV2Model
from src.llm.anka_v2_lora import (
    LoRAConfig,
    LoRALinear,
    inject_lora,
)
from src.llm.prompt_contract import render_prompt
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from src.rag.embedding import generate_kristal_vector, generate_sparse_vector
from src.rag.semantic_embedding import SemanticEmbedder
from src.rag.vector_memory import VectorMemory

DEFAULT_RAG_COLLECTIONS: Tuple[str, ...] = (
    "kanun_madde",
    "gts_bellek",
    "anka_bellek",
    "simulasyon_bellek",
)

_KNOWN_LAW_NOS = {
    "657", "2577", "2872", "3194", "4708", "4721", "4857", "5237",
    "5271", "5378", "5510", "6098", "6100", "6331", "6446", "6502", "6698",
}
_LAW_NO_RE = re.compile(r"\b(\d{3,4})\b")
_MADDE_NO_RE = re.compile(r"(?:madde|md\.?|m\.)\s*(\d+)\b", re.IGNORECASE)


def extract_statutory_ref(query: str) -> Tuple[Optional[str], Optional[str]]:
    """Sorgudan açık kanun numarası (örn. '4857') ve madde numarası (örn. '17') çıkarır."""
    law_no: Optional[str] = None
    for m in _LAW_NO_RE.finditer(query or ""):
        cand = m.group(1).lstrip("0") or m.group(1)
        if cand in _KNOWN_LAW_NOS:
            law_no = cand
            break
    madde_no: Optional[str] = None
    mm = _MADDE_NO_RE.search(query or "")
    if mm:
        madde_no = mm.group(1).lstrip("0") or mm.group(1)
    return law_no, madde_no


def _fourgrams(seq: Sequence[int]) -> set[Tuple[int, ...]]:
    if len(seq) < 4:
        return set()
    return {tuple(seq[i : i + 4]) for i in range(len(seq) - 3)}


class AnkaV2Engine:
    """Anka v2 çıkarım + canlı Qdrant hibrit RAG + sıcak-değişimli LoRA motoru."""

    def __init__(
        self,
        checkpoint_path: str,
        vocab_path: str = "data/rebuild/vocab_anka_r1_33114.json",
        roots_path: str = "data/lexicon/roots.tsv",
        device: str = "auto",
        qdrant_url: Optional[str] = None,
        rag_collections: Sequence[str] = DEFAULT_RAG_COLLECTIONS,
        qdrant_timeout: float = 3.0,
        semantic_model: Optional[str] = None,
        semantic_device: Optional[str] = None,
    ) -> None:
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.vocab = Vocabulary()
        self.vocab.load(vocab_path, freeze=True)
        lex = LexiconManager()
        lex.load_from_tsv(roots_path)
        graph = build_default_graph()
        self.compiler = CrystalCompiler(lex, graph, vocab=self.vocab)
        self.tokenizer = KristalTokenizer(
            self.compiler, self.vocab, literal_entity_mode=True, zero_oov_lower=True
        )
        self._rag_tokenizer = KristalTokenizer(
            self.compiler, self.vocab, literal_entity_mode=False, zero_oov_lower=False
        )
        self.decompiler = MorphemeDecompiler(self.compiler, vocab=self.vocab)
        self._semantic_embedder: Optional[SemanticEmbedder] = (
            SemanticEmbedder(
                model_name=semantic_model,
                device=semantic_device or str(self.device),
            )
            if semantic_model
            else None
        )

        self.model, self.ckpt_meta = AnkaV2Model.load_checkpoint(
            checkpoint_path, device=self.device
        )
        self.model.eval()
        self.checkpoint_path = checkpoint_path

        # Sıcak-değişimli LoRA deposu: name -> (LoRAConfig, state_dict, meta)
        self._adapters: Dict[str, Tuple[LoRAConfig, Dict[str, torch.Tensor], Dict[str, Any]]] = {}
        self._injected_lora_cfg: Optional[LoRAConfig] = None
        self.active_adapter: Optional[str] = None

        # Opsiyonel Qdrant bağlantıları
        self.qdrant_url = qdrant_url
        self._memories: Dict[str, VectorMemory] = {}
        if qdrant_url:
            for col in rag_collections:
                try:
                    vm = VectorMemory(
                        collection_name=col,
                        url=qdrant_url,
                        timeout=qdrant_timeout,
                        allow_fallback=False,
                    )
                    if vm.client.collection_exists(col):
                        self._memories[col] = vm
                except Exception:
                    continue

    @property
    def rag_collections(self) -> List[str]:
        return list(self._memories.keys())

    @property
    def adapter_names(self) -> List[str]:
        return sorted(self._adapters.keys())

    def register_adapter(self, name: str, adapter_path: str) -> Dict[str, Any]:
        """Bir LoRA adaptörünü belleğe kaydeder (henüz etkinleştirmez)."""
        payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("arch") != "anka_v2_lora":
            raise ValueError(f"Geçersiz AnkaV2 LoRA dosyası: {adapter_path}")
        cfg = LoRAConfig.from_dict(payload["lora_config"])
        if self._injected_lora_cfg is None:
            inject_lora(self.model, cfg, freeze_base=True)
            self.model.to(self.device)
            self._injected_lora_cfg = cfg
            self._zero_lora_b()
        else:
            if (
                cfg.r != self._injected_lora_cfg.r
                or cfg.target_modules != self._injected_lora_cfg.target_modules
            ):
                raise ValueError(
                    f"Sıcak-değişim için LoRA şekli uyuşmalı: beklenen r={self._injected_lora_cfg.r}, "
                    f"gelen r={cfg.r}"
                )
        self._adapters[name] = (cfg, payload["lora_state_dict"], payload.get("meta", {}))
        return payload.get("meta", {})

    @torch.no_grad()
    def _zero_lora_b(self) -> None:
        for mod in self.model.modules():
            if isinstance(mod, LoRALinear):
                mod.lora_b.zero_()

    @torch.no_grad()
    def activate_adapter(self, name: Optional[str]) -> Optional[str]:
        """Seçili LoRA adaptörünü etkinleştirir; None ise saf taban/SFT ağırlıklarına döner."""
        if name is None or name == "base":
            if self._injected_lora_cfg is not None:
                self._zero_lora_b()
            self.active_adapter = None
            return None
        if name not in self._adapters:
            raise KeyError(
                f"Kayıtlı adaptör bulunamadı: '{name}'. Mevcutlar: {self.adapter_names}"
            )
        cfg, state, _ = self._adapters[name]
        for mod in self.model.modules():
            if isinstance(mod, LoRALinear):
                mod.scaling = cfg.scaling
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device)
        self.active_adapter = name
        return name

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        collections: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Canlı Qdrant koleksiyonlarında semantik/morfem-hibrit (dense+sparse RRF) arama yapar."""
        if not self._memories:
            return []
        ids = self._rag_tokenizer.encode(query)
        clean_ids = [i for i in ids if i not in (0, 1, 2, 3)]
        tags = " ".join(self.vocab.decode(i) for i in clean_ids)
        if self._semantic_embedder is not None:
            dense_q = self._semantic_embedder.encode_query(query)
        else:
            dense_q = generate_kristal_vector(clean_ids, tags)
        sparse_q = generate_sparse_vector(clean_ids, tags)

        target_cols = (
            [c for c in collections if c in self._memories]
            if collections
            else list(self._memories.keys())
        )
        req_law_no, req_madde_no = extract_statutory_ref(query)
        fetch_k = max(top_k, 10) if (req_law_no or req_madde_no) else top_k

        hits: List[Dict[str, Any]] = []
        seen_texts: set[str] = set()
        for col in target_cols:
            vm = self._memories[col]
            # Açık kanun + madde numarası varsa Qdrant metadata eşleşmesini doğrudan çek (deterministik sadakat)
            if col == "kanun_madde_sem" and req_law_no and req_madde_no:
                try:
                    from qdrant_client.http import models as qmodels

                    pts, _ = vm.client.scroll(
                        collection_name=col,
                        scroll_filter=qmodels.Filter(
                            must=[
                                qmodels.FieldCondition(
                                    key="law_no",
                                    match=qmodels.MatchValue(value=req_law_no),
                                ),
                                qmodels.FieldCondition(
                                    key="madde",
                                    match=qmodels.MatchValue(value=f"Madde {req_madde_no}"),
                                ),
                            ]
                        ),
                        limit=2,
                        with_payload=True,
                        with_vectors=False,
                    )
                    for pt in pts:
                        payload = dict(pt.payload or {})
                        txt = str(payload.get("text", "")).strip()
                        if txt and txt not in seen_texts:
                            seen_texts.add(txt)
                            hits.append(
                                {
                                    "score": 1.0,
                                    "text": txt,
                                    "metadata": payload,
                                    "collection": col,
                                }
                            )
                except Exception:
                    pass
            try:
                res = vm.hybrid_recall(
                    dense_query=dense_q,
                    sparse_query=sparse_q,
                    top_k=fetch_k,
                    query_tags=tags,
                )
                for item in res:
                    entry = dict(item)
                    txt = str(entry.get("text", "")).strip()
                    if txt in seen_texts:
                        continue
                    seen_texts.add(txt)
                    entry["collection"] = col
                    meta = entry.get("metadata") or {}
                    if req_law_no and str(meta.get("law_no", "")) == req_law_no:
                        entry["score"] = round(float(entry.get("score", 0.0)) + 0.18, 4)
                    if req_madde_no and str(meta.get("madde", "")).lower() == f"madde {req_madde_no}":
                        entry["score"] = round(float(entry.get("score", 0.0)) + 0.25, 4)
                    hits.append(entry)
            except Exception:
                continue
        hits.sort(key=lambda r: float(r.get("score", 0.0)), reverse=True)
        return hits[:top_k]

    def _fit_rag_prompt(
        self,
        instruction: str,
        query: str,
        doc_text: Optional[str],
        max_new_tokens: int,
    ) -> Tuple[List[int], List[int]]:
        """512-token bütçesi içinde max_new_tokens yer bırakarak prompt + belge tokenlarını hazırlar."""
        eos_id = self.vocab.encode("<EOS>")
        bos_id = self.vocab.encode("<BOS>")
        budget = max(32, self.model.config.block_size - max_new_tokens)

        def _strip_eos(ids: List[int]) -> List[int]:
            return ids[:-1] if ids and ids[-1] == eos_id else ids

        if not doc_text:
            p_ids = _strip_eos(self.tokenizer.encode(render_prompt(instruction, query)))
            if len(p_ids) > budget:
                p_ids = p_ids[-budget:]
            return p_ids, []

        # Belgeyi gerekirse bütçeye sığacak şekilde kısalt (sorgu ve zarf korunur)
        doc_clean = " ".join(doc_text.split())
        doc_ids = _strip_eos(self.tokenizer.encode(doc_clean))
        if doc_ids and doc_ids[0] == bos_id:
            doc_ids = doc_ids[1:]

        base_prompt = _strip_eos(
            self.tokenizer.encode(render_prompt(instruction, f"<BELGE>  </BELGE> {query}"))
        )
        max_doc_tokens = max(24, budget - len(base_prompt) - 4)
        if len(doc_ids) > max_doc_tokens:
            doc_ids = doc_ids[:max_doc_tokens]
            # Kırpılan belgeyi decompile etmek yerine orantılı karakter kesimi yap
            ratio = max_doc_tokens / max(1, len(self.tokenizer.encode(doc_clean)))
            cut_chars = max(60, int(len(doc_clean) * ratio))
            doc_clean = doc_clean[:cut_chars].rsplit(" ", 1)[0]

        full_prompt = _strip_eos(
            self.tokenizer.encode(
                render_prompt(instruction, f"<BELGE> {doc_clean} </BELGE> {query}")
            )
        )
        if len(full_prompt) > budget:
            full_prompt = full_prompt[-budget:]
        return full_prompt, doc_ids

    @torch.no_grad()
    def ask(
        self,
        query: str,
        instruction: Optional[str] = None,
        use_rag: bool = False,
        doc_text: Optional[str] = None,
        rag_collections: Optional[Sequence[str]] = None,
        adapter: Optional[str] = None,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_k: Optional[int] = 40,
        repetition_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
        min_rag_score: float = 0.0,
    ) -> Dict[str, Any]:
        """Sorguyu isteğe bağlı RAG, tekrar cezası ve LoRA adaptörüyle yanıtlar."""
        t0 = time.time()
        if adapter is not None:
            self.activate_adapter(adapter)

        rag_hit: Optional[Dict[str, Any]] = None
        if doc_text is None and use_rag and self._memories:
            hits = self.retrieve(query, top_k=3, collections=rag_collections)
            if hits and float(hits[0].get("score", 0.0)) >= min_rag_score:
                rag_hit = hits[0]
                doc_text = str(rag_hit.get("text", "")).strip()

        eff_instruction = instruction or (
            "Belgeye dayanarak yanıtla."
            if doc_text
            else "Soruyu açık, doğru ve akıcı Türkçe ile yanıtla."
        )

        # RAG alıntı modunda daha yumuşak, açık üretimde daha sıkı tekrar koruması
        eff_rep = (
            repetition_penalty
            if repetition_penalty is not None
            else (1.06 if doc_text else 1.15)
        )
        eff_ngram = (
            no_repeat_ngram_size
            if no_repeat_ngram_size is not None
            else (6 if doc_text else 4)
        )

        prompt_ids, doc_ids = self._fit_rag_prompt(
            eff_instruction, query, doc_text, max_new_tokens=max_new_tokens
        )
        eos_id = self.vocab.encode("<EOS>")
        out_close_id = self.vocab.encode("</OUTPUT>")
        unk_id = self.vocab.encode("<UNK>")

        x = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out = self.model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k if temperature > 0.0 else None,
            eos_id=eos_id,
            repetition_penalty=eff_rep,
            no_repeat_ngram_size=eff_ngram,
        )[0].tolist()

        gen_ids = out[len(prompt_ids) :]
        clean_gen: List[int] = []
        for tid in gen_ids:
            if tid in (eos_id, out_close_id):
                break
            clean_gen.append(tid)

        tags = " ".join(self.vocab.decode(i) for i in clean_gen)
        response_text = self.decompiler.decompile_sentence(tags, capitalize=True) if clean_gen else ""
        unk_ratio = (
            sum(1 for i in clean_gen if i == unk_id) / float(len(clean_gen))
            if clean_gen
            else 0.0
        )

        grounding_4gram: Optional[float] = None
        if doc_ids:
            doc_fg = _fourgrams(doc_ids)
            gen_fg = _fourgrams(clean_gen)
            grounding_4gram = (len(doc_fg & gen_fg) / float(len(gen_fg))) if gen_fg else 0.0

        elapsed = time.time() - t0
        return {
            "query": query,
            "instruction": eff_instruction,
            "adapter": self.active_adapter or "base",
            "response_text": response_text,
            "generated_tokens": len(clean_gen),
            "prompt_tokens": len(prompt_ids),
            "unk_ratio": round(unk_ratio, 4),
            "latency_sec": round(elapsed, 3),
            "tokens_per_sec": round(len(clean_gen) / max(1e-6, elapsed), 1),
            "rag_used": bool(doc_text),
            "rag_collection": rag_hit.get("collection") if rag_hit else ("manual" if doc_text else None),
            "rag_score": round(float(rag_hit.get("score", 0.0)), 4) if rag_hit else None,
            "rag_doc_snippet": (doc_text[:280] if doc_text else None),
            "grounding_4gram_overlap": round(grounding_4gram, 4) if grounding_4gram is not None else None,
        }

    def close(self) -> None:
        for vm in self._memories.values():
            try:
                vm.close()
            except Exception:
                pass
        self._memories.clear()
