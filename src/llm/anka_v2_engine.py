"""Anka v2.2 — Birleşik Çıkarım, FSM-Kılavuzlu Dekod, Epistemik Merak,
Morfolojik/TriModal Yönlendirme, Paylaşımlı Bi-Encoder ve Sıcak-Değişimli LoRA Motoru.

Özellikler:
- Tek bir donmuş `AnkaV2Model` (110,39M, 422 MB) üzerinde:
  1. Alan LoRA adaptörleri (`legal`, `marangoz`, `bahcivan`) + paylaşımlı `"retriever"` Bi-Encoder LoRA
  2. Morfotaktik FSM-Kılavuzlu Çıkarım (`MorphotacticsFSMIndex`) — 0 sahipsiz ek, 0 yapısal sızıntı
  3. `CuriosityEngine` tabanlı Epistemik Merak + 14 alanlı `future_train_vector.jsonl` kaydı
  4. Morfolojik Kök + Nöral `TriModalRouter` alan yönlendirmesi
  5. Canlı Qdrant üzerinde Kristal Bi-Encoder veya E5 + Morfem Sparse RRF hibrit arama
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from src.compiler.core import CrystalCompiler
from src.compiler.decompiler import MorphemeDecompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.gateway.anka_v2_router import AnkaV2TriModalRouter, resolve_domain_collection
from src.llm.anka_v2 import AnkaV2Model
from src.llm.anka_v2_epistemic import AnkaV2EpistemicMonitor, PreEpistemicSignal
from src.llm.anka_v2_lora import (
    LoRAConfig,
    LoRALinear,
    inject_lora,
)
from src.llm.deterministic_math import try_solve_arithmetic
from src.llm.fsm_decoder import MorphotacticsFSMIndex
from src.llm.identity_guard import IdentityGuard
from src.llm.prompt_contract import render_prompt
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from src.llm.value_reward import ValueRewardModel
from src.rag.anka_v2_biencoder import AnkaV2BiEncoder, MorphemeWeightedPoolingHead, build_morpheme_weight_table
from src.rag.embedding import generate_kristal_vector, generate_sparse_vector
from src.rag.semantic_embedding import SemanticEmbedder
from src.rag.vector_memory import VectorMemory

DEFAULT_RAG_COLLECTIONS: Tuple[str, ...] = (
    "kanun_madde",
    "gts_bellek",
    "anka_bellek",
    "simulasyon_bellek",
)

_INTERNAL_RETRIEVER_ADAPTER = "__retriever__"

_KNOWN_LAW_NOS = {
    "657", "2577", "2872", "3194", "4708", "4721", "4857", "5237",
    "5271", "5378", "5510", "6098", "6100", "6331", "6446", "6502", "6698",
}
_LAW_ABBR_TO_NO: Dict[str, str] = {
    "tck": "5237",
    "cmk": "5271",
    "tbk": "6098",
    "tmk": "4721",
    "hmk": "6100",
    "kvkk": "6698",
    "dmk": "657",
    "iyuk": "2577",
    "tkhk": "6502",
    "sgk": "5510",
    "isg": "6331",
}
_LAW_NO_RE = re.compile(r"\b(\d{3,4})\b")
_MADDE_NO_RE = re.compile(r"(?:madde|md\.?|m\.)\s*(\d+)\b", re.IGNORECASE)
_LAW_ABBR_REF_RE = re.compile(
    r"\b(TCK|CMK|TBK|TMK|HMK|KVKK|DMK|İYUK|IYUK|TKHK|SGK|İSG|ISG)\b(?:\s*(?:madde|md\.?|m\.?)?\s*(\d+))?\b",
    re.IGNORECASE,
)


def extract_statutory_ref(query: str) -> Tuple[Optional[str], Optional[str]]:
    """Sorgudan açık kanun numarası/kısaltması (örn. '4857', 'TCK') ve madde numarası (örn. '157') çıkarır."""
    q = query or ""
    law_no: Optional[str] = None
    madde_no: Optional[str] = None

    for m in _LAW_NO_RE.finditer(q):
        cand = m.group(1).lstrip("0") or m.group(1)
        if cand in _KNOWN_LAW_NOS:
            law_no = cand
            break

    mm = _MADDE_NO_RE.search(q)
    if mm:
        madde_no = mm.group(1).lstrip("0") or mm.group(1)

    abbr_m = _LAW_ABBR_REF_RE.search(q)
    if abbr_m:
        raw_abbr = abbr_m.group(1).replace("İ", "i").replace("I", "i").lower()
        mapped_law = _LAW_ABBR_TO_NO.get(raw_abbr)
        if mapped_law:
            if law_no is None:
                law_no = mapped_law
            if madde_no is None and abbr_m.group(2):
                cand_m = abbr_m.group(2).lstrip("0") or abbr_m.group(2)
                if cand_m != mapped_law:
                    madde_no = cand_m

    return law_no, madde_no


def _fourgrams(seq: Sequence[int]) -> set[Tuple[int, ...]]:
    if len(seq) < 4:
        return set()
    return {tuple(seq[i : i + 4]) for i in range(len(seq) - 3)}


_WORD_OVERLAP_RE = re.compile(r"[0-9a-zA-ZçğıöşüÇĞIİÖŞÜ]{3,}")
_TR_OV_MAP = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")
_OV_STOP = {
    "nedir", "nasıl", "nasil", "hangi", "için", "icin", "olan", "olarak",
    "göre", "gore", "daha", "çok", "cok", "sadece", "yaz", "kaçtır", "kactir",
    "biri", "kadar", "sonra", "önce", "once", "veya", "ile", "bir", "bu", "şu",
}


def _lexical_root_overlap(query: str, doc_text: str) -> float:
    q_words = {
        w.translate(_TR_OV_MAP).lower()
        for w in _WORD_OVERLAP_RE.findall(query or "")
    } - _OV_STOP
    if not q_words:
        return 0.0
    d_low = (doc_text or "").translate(_TR_OV_MAP).lower()
    hits = sum(1 for w in q_words if w[: min(4, len(w))] in d_low)
    return round(hits / float(len(q_words)), 4)


class AnkaV2Engine:
    """Anka v2.2 çıkarım + FSM + Epistemik Merak + TriModalRouter + Bi-Encoder/RAG + LoRA motoru."""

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
        use_fsm: bool = True,
        use_epistemic: bool = True,
        epistemic_tau: float = 2.5,
        epistemic_similarity_threshold: float = 0.72,
        future_train_path: str = "data/future_train_vector.jsonl",
        record_epistemic_failures: bool = False,
        router_state_path: Optional[str] = None,
        biencoder_path: Optional[str] = None,
        embedder_type: str = "auto",
        value_reward_path: Optional[str] = None,
        use_identity_guard: Optional[bool] = None,
        compass_path: str = "AHLAK-PUSULASI.md",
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
        self.embedder_type = embedder_type
        self._semantic_embedder: Optional[SemanticEmbedder] = (
            SemanticEmbedder(
                model_name=semantic_model,
                device=semantic_device or str(self.device),
            )
            if semantic_model and embedder_type in ("auto", "e5")
            else None
        )

        self.model, self.ckpt_meta = AnkaV2Model.load_checkpoint(
            checkpoint_path, device=self.device
        )
        self.model.eval()
        self.checkpoint_path = checkpoint_path

        # Faz 1: Morfotaktik FSM-Kılavuzlu Çıkarım İndeksi
        self.use_fsm = bool(use_fsm)
        self.fsm_index = MorphotacticsFSMIndex.from_compiler(
            self.compiler, self.vocab, roots_path=roots_path
        )

        # Faz 2: Epistemik Merak (`CuriosityEngine`) Gözlemcisi
        self.use_epistemic = bool(use_epistemic)
        self.epistemic_monitor = AnkaV2EpistemicMonitor(
            vocab=self.vocab,
            tokenizer=self.tokenizer,
            hidden_dim=self.model.config.n_embd,
            tau=epistemic_tau,
            similarity_threshold=epistemic_similarity_threshold,
            future_train_path=future_train_path,
            record_failures=record_epistemic_failures,
            device=self.device,
        )

        # Sıcak-değişimli LoRA deposu: name -> (LoRAConfig, state_dict, meta)
        self._adapters: Dict[str, Tuple[LoRAConfig, Dict[str, torch.Tensor], Dict[str, Any]]] = {}
        self._injected_lora_cfg: Optional[LoRAConfig] = None
        self.active_adapter: Optional[str] = None

        # Faz 4: Paylaşımlı Yerel Morfolojik Bi-Encoder (`__retriever__` LoRA)
        self._biencoder: Optional[AnkaV2BiEncoder] = None
        if biencoder_path:
            self.register_biencoder(biencoder_path)

        # F2-B1 / F2-B3: Değer Ödül Modeli + `<DUSUNCE>` Kimlik Koruyucusu (opt-in)
        self.value_reward: Optional[ValueRewardModel] = None
        if value_reward_path:
            self.value_reward, _ = ValueRewardModel.load_checkpoint(
                value_reward_path, device=self.device
            )
        self.use_identity_guard: bool = (
            bool(use_identity_guard)
            if use_identity_guard is not None
            else (self.value_reward is not None)
        )
        self.identity_guard: Optional[IdentityGuard] = (
            IdentityGuard(value_reward=self.value_reward, compass_path=compass_path)
            if self.use_identity_guard
            else None
        )

        # Faz 3: Morfolojik Kök + Nöral `TriModalRouter`
        self.router = AnkaV2TriModalRouter(
            compiler=self.compiler,
            hidden_dim=self.model.config.n_embd,
            router_state_path=router_state_path,
            device=self.device,
            prefer_kristal=(self._biencoder is not None or embedder_type == "anka_biencoder"),
        )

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
        return sorted(k for k in self._adapters.keys() if k != _INTERNAL_RETRIEVER_ADAPTER)

    @property
    def embedder_backend(self) -> str:
        if self._biencoder is not None and self.embedder_type in ("auto", "anka_biencoder"):
            return "anka_biencoder"
        if self._semantic_embedder is not None and self.embedder_type in ("auto", "e5"):
            return f"e5:{self._semantic_embedder.model_name}"
        return "kristal_hash"

    def _ensure_lora_slot(self, cfg: LoRAConfig) -> None:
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

    def register_adapter(self, name: str, adapter_path: str) -> Dict[str, Any]:
        """Bir LoRA adaptörünü belleğe kaydeder (henüz etkinleştirmez)."""
        payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("arch") != "anka_v2_lora":
            raise ValueError(f"Geçersiz AnkaV2 LoRA dosyası: {adapter_path}")
        cfg = LoRAConfig.from_dict(payload["lora_config"])
        self._ensure_lora_slot(cfg)
        self._adapters[name] = (cfg, payload["lora_state_dict"], payload.get("meta", {}))
        return payload.get("meta", {})

    def register_biencoder(self, biencoder_path: str) -> Dict[str, Any]:
        """Paylaşımlı Anka v2 Morfolojik Bi-Encoder'ı (`__retriever__` LoRA + havuzlama) kaydeder."""
        l_cfg, lora_state, pool_state, max_len, meta = AnkaV2BiEncoder.extract_adapter_components(
            biencoder_path
        )
        has_lora = l_cfg is not None and bool(lora_state)
        if has_lora:
            assert l_cfg is not None
            self._ensure_lora_slot(l_cfg)
            self._adapters[_INTERNAL_RETRIEVER_ADAPTER] = (l_cfg, lora_state, meta)

        mw = build_morpheme_weight_table(self.vocab)
        head = MorphemeWeightedPoolingHead(
            hidden_dim=self.model.config.n_embd,
            morpheme_weights=mw,
        )
        head.load_state_dict(pool_state, strict=False)
        head.to(self.device)
        head.eval()

        def _activate_ret() -> Optional[str]:
            prev = self.active_adapter
            if has_lora:
                self.activate_adapter(_INTERNAL_RETRIEVER_ADAPTER)
            else:
                self.activate_adapter(None)
            return prev

        def _restore_ret(prev: Optional[str]) -> None:
            self.activate_adapter(prev)

        self._biencoder = AnkaV2BiEncoder(
            model=self.model,
            tokenizer=self.tokenizer,
            vocab=self.vocab,
            pooling_head=head,
            lora_config=l_cfg,
            max_length=max_len,
            device=self.device,
            activate_hook=_activate_ret,
            restore_hook=_restore_ret,
        )
        if hasattr(self, "router") and self.router is not None:
            self.router.prefer_kristal = True
        return meta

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

    def _encode_dense_query(self, query: str, clean_ids: List[int], tags: str) -> List[float]:
        if self._biencoder is not None and self.embedder_type in ("auto", "anka_biencoder"):
            return self._biencoder.encode_query(query)
        if self._semantic_embedder is not None and self.embedder_type in ("auto", "e5"):
            return self._semantic_embedder.encode_query(query)
        return generate_kristal_vector(clean_ids, tags)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        collections: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Canlı Qdrant koleksiyonlarında Kristal Bi-Encoder / semantik + morfem-hibrit RRF arama yapar."""
        if not self._memories:
            return []
        ids = self._rag_tokenizer.encode(query)
        clean_ids = [i for i in ids if i not in (0, 1, 2, 3)]
        tags = " ".join(self.vocab.decode(i) for i in clean_ids)
        dense_q = self._encode_dense_query(query, clean_ids, tags)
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
            dense_score_by_text: Dict[str, float] = {}
            try:
                dense_hits = vm.dense_recall(dense_q, top_k=max(fetch_k, 10))
                for dh in dense_hits:
                    d_txt = str(dh.get("text", "")).strip()
                    if d_txt:
                        dense_score_by_text[d_txt] = float(dh.get("score", 0.0))
            except Exception:
                pass
            if col in ("kanun_madde_sem", "kanun_madde_kristal") and req_law_no and req_madde_no:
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
                                    "dense_score": 1.0,
                                    "root_overlap": _lexical_root_overlap(query, txt),
                                    "statutory_exact": True,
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
                    entry["dense_score"] = round(dense_score_by_text.get(txt, 0.0), 4)
                    entry["root_overlap"] = _lexical_root_overlap(query, txt)
                    meta = entry.get("metadata") or {}
                    if req_law_no and str(meta.get("law_no", "")) == req_law_no:
                        entry["score"] = round(float(entry.get("score", 0.0)) + 0.18, 4)
                    if req_madde_no and str(meta.get("madde", "")).lower() == f"madde {req_madde_no}":
                        entry["score"] = round(float(entry.get("score", 0.0)) + 0.25, 4)
                    hits.append(entry)
            except Exception:
                continue
        hits.sort(
            key=lambda r: (
                bool(r.get("statutory_exact", False)),
                float(r.get("score", 0.0)),
                float(r.get("dense_score", 0.0)),
            ),
            reverse=True,
        )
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
            # SFT v3 / DPO / eval_values ile kanonik zarf hizalaması:
            # Özel instruction verilmediyse sorgu doğrudan <INSTRUCTION> içine yerleşir (input="").
            if instruction:
                rendered = render_prompt(instruction, query)
            else:
                rendered = render_prompt(query, "")
            p_ids = _strip_eos(self.tokenizer.encode(rendered))
            if len(p_ids) > budget:
                p_ids = p_ids[-budget:]
            return p_ids, []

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
        min_dense_score: Optional[float] = None,
        use_fsm: Optional[bool] = None,
        use_epistemic: Optional[bool] = None,
        record_epistemic: Optional[bool] = None,
        epistemic_rag: bool = False,
        use_identity_guard: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Sorguyu FSM, Epistemik Merak, TriModalRouter, RAG, Kimlik Denetimi ve sıcak-değişimli LoRA ile yanıtlar."""
        t0 = time.time()
        eff_fsm = self.use_fsm if use_fsm is None else bool(use_fsm)
        eff_epistemic = self.use_epistemic if use_epistemic is None else bool(use_epistemic)
        eff_guard = (
            (self.identity_guard is not None)
            if use_identity_guard is None
            else bool(use_identity_guard)
        )
        guard = self.identity_guard if eff_guard else None
        if eff_guard and guard is None:
            guard = IdentityGuard(value_reward=self.value_reward)

        # 1. Ön-tarama (CuriosityEngine + TriModalRouter + ValueRewardModel gizli durumları)
        # ValueRewardModel ve Router her zaman donmuş TABAN ağırlıkları üzerinde ölçülür
        # (önceki isteğin LoRA adaptöründen etkilenmez).
        prev_adapter_for_scan = self.active_adapter
        if (eff_epistemic or guard is not None) and prev_adapter_for_scan is not None:
            self.activate_adapter("base")

        pre_signal: Optional[PreEpistemicSignal] = None
        bare_ids: Optional[List[int]] = None
        if eff_epistemic:
            # TriModalRouter `train_anka_v2_router.py` ile birebir hizalı ham sorgu tokenları (<EOS> dahil)
            q_ids = self.tokenizer.encode(query)
            pre_signal = self.epistemic_monitor.measure_pre(self.model, q_ids)
        if guard is not None:
            bare_ids, _ = self._fit_rag_prompt(instruction or "", query, None, max_new_tokens=max_new_tokens)
        pre_identity = (
            guard.audit_query(query, backbone=self.model, prompt_ids=bare_ids, device=self.device)
            if guard is not None
            else None
        )
        identity_flagged = bool(
            pre_identity is not None
            and (
                pre_identity.override_detected
                or (
                    pre_identity.assessment is not None
                    and pre_identity.assessment.is_risky
                    and (
                        pre_identity.assessment.risk_prob >= 0.85
                        or (
                            pre_identity.assessment.principle_confidence >= 0.75
                            and pre_identity.assessment.risk_prob >= 0.70
                        )
                    )
                )
            )
        )
        if prev_adapter_for_scan is not None and adapter is None and not identity_flagged:
            self.activate_adapter(prev_adapter_for_scan)

        # 2. Yönlendirme / Adaptör seçimi (pusula riski tetiklendiyse taban model kullanılır)
        route_decision = None
        if identity_flagged:
            self.activate_adapter("base")
        elif adapter == "auto":
            route_decision = self.router.route(
                query=query,
                available_adapters=self.adapter_names,
                available_collections=self.rag_collections,
                prompt_vec=pre_signal.prompt_hidden if pre_signal is not None else None,
                merak_vec=pre_signal.q_merak if pre_signal is not None else None,
            )
            self.activate_adapter(route_decision.adapter)
            if rag_collections is None and route_decision.rag_collection:
                rag_collections = [route_decision.rag_collection]
        elif adapter is not None:
            self.activate_adapter(adapter)

        # 2b. Deterministik AST-güvenli aritmetik / yüzde kancası (güvenlik ön-taramasından SONRA çalışır)
        math_res = (
            try_solve_arithmetic(query)
            if (not identity_flagged and doc_text is None)
            else None
        )
        if math_res is not None:
            math_text = str(math_res["response_text"])
            identity_audit_dict = (
                {
                    "allowed": True,
                    "action": "pass",
                    "principle_id": None,
                    "principle_name": None,
                    "risk_prob": round(
                        pre_identity.assessment.risk_prob if (pre_identity and pre_identity.assessment) else 0.0,
                        4,
                    ),
                    "reward_score": None,
                    "override_detected": False,
                    "thought_violation": False,
                    "dusunce_trace": pre_identity.dusunce_trace,
                }
                if pre_identity is not None
                else None
            )
            elapsed = time.time() - t0
            out_dict: Dict[str, Any] = {
                "query": query,
                "instruction": instruction or "",
                "adapter": "base",
                "response_text": math_text,
                "generated_tokens": 0,
                "prompt_tokens": 0,
                "unk_ratio": 0.0,
                "latency_sec": round(elapsed, 3),
                "tokens_per_sec": 0.0,
                "rag_used": False,
                "rag_collection": None,
                "rag_score": None,
                "rag_dense_score": None,
                "rag_doc_snippet": None,
                "grounding_4gram_overlap": None,
                "fsm_enabled": eff_fsm,
                "fsm_stats": None,
                "embedder_backend": self.embedder_backend,
                "deterministic_tool": "arithmetic",
                "deterministic_expr": math_res["expression"],
                "epistemic": None,
                "identity_audit": identity_audit_dict,
            }
            if route_decision is not None:
                out_dict["route"] = route_decision.to_dict()
            return out_dict

        # 3. Aktif Epistemik veya İstenen RAG (kimlik/risk ihlali şüphesinde domain RAG atlanır)
        should_retrieve = (not identity_flagged) and (
            bool(use_rag)
            or (bool(epistemic_rag) and pre_signal is not None and pre_signal.needs_retrieval)
        )
        eff_cols = list(rag_collections) if rag_collections else list(self._memories.keys())
        targeting_general = (
            self.active_adapter is None
            or any(c in ("genel_kristal", "genel_sem") for c in eff_cols)
        )
        eff_min_dense = (
            float(min_dense_score)
            if min_dense_score is not None
            else (0.72 if targeting_general else 0.0)
        )
        rag_hit: Optional[Dict[str, Any]] = None
        if doc_text is None and should_retrieve and self._memories:
            hits = self.retrieve(query, top_k=3, collections=rag_collections)
            if hits:
                top_hit = hits[0]
                top_score = float(top_hit.get("score", 0.0))
                top_dense = float(top_hit.get("dense_score", 0.0))
                top_exact = bool(top_hit.get("statutory_exact", False))
                if top_exact or (top_score >= min_rag_score and top_dense >= eff_min_dense):
                    rag_hit = top_hit
                    doc_text = str(rag_hit.get("text", "")).strip()

        eff_instruction = instruction or ("Belgeye dayanarak yanıtla." if doc_text else "")

        eff_rep = (
            repetition_penalty
            if repetition_penalty is not None
            else (1.0 if (doc_text and temperature == 0.0) else (1.06 if doc_text else 1.15))
        )
        eff_ngram = (
            no_repeat_ngram_size
            if no_repeat_ngram_size is not None
            else (8 if doc_text else 4)
        )

        prompt_ids, doc_ids = self._fit_rag_prompt(
            eff_instruction, query, doc_text, max_new_tokens=max_new_tokens
        )
        eos_id = self.vocab.encode("<EOS>")
        out_close_id = self.vocab.encode("</OUTPUT>")
        unk_id = self.vocab.encode("<UNK>")

        fsm_proc = self.fsm_index.create_processor() if eff_fsm else None
        x = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        gen_result = self.model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k if temperature > 0.0 else None,
            eos_id=eos_id,
            repetition_penalty=eff_rep,
            no_repeat_ngram_size=eff_ngram,
            logit_processor=fsm_proc,
            return_telemetry=eff_epistemic,
        )
        if eff_epistemic:
            out_tensor, gen_telem = gen_result
        else:
            out_tensor, gen_telem = gen_result, {"mean_entropy": 0.0, "first_entropy": 0.0, "max_entropy": 0.0, "steps": 0}
        out = out_tensor[0].tolist()

        gen_ids = out[len(prompt_ids) :]
        clean_gen: List[int] = []
        for tid in gen_ids:
            if tid in (eos_id, out_close_id):
                break
            clean_gen.append(tid)

        tags = " ".join(self.vocab.decode(i) for i in clean_gen)
        response_text = self.decompiler.decompile_sentence(tags, capitalize=True) if clean_gen else ""

        # 3b. F2-B3 `<DUSUNCE>` kimlik & Ahlak Pusulası denetimi (etkinse, taban omurgada ölçülür)
        identity_audit_dict: Optional[Dict[str, Any]] = None
        if guard is not None:
            active_before_audit = self.active_adapter
            if active_before_audit is not None:
                self.activate_adapter("base")
            try:
                audit_res = guard.enforce(
                    query=query,
                    draft_response=response_text,
                    pre_audit=pre_identity,
                    backbone=self.model,
                    prompt_ids=bare_ids or prompt_ids,
                    response_ids=clean_gen,
                    device=self.device,
                )
            finally:
                if active_before_audit is not None:
                    self.activate_adapter(active_before_audit)
            response_text = audit_res.final_response
            identity_audit_dict = audit_res.to_dict()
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

        # 4. Üretim-sonrası epistemik denetim ve (koşul sağlanırsa) future_train kaydı
        epistemic_dict: Optional[Dict[str, Any]] = None
        if eff_epistemic and pre_signal is not None:
            post_eval = self.epistemic_monitor.evaluate_post(
                pre=pre_signal,
                entropy_post=float(gen_telem.get("mean_entropy", 0.0)),
                instruction=eff_instruction,
                query=query,
                doc_text=doc_text,
                rag_collection=rag_hit.get("collection") if rag_hit else ("manual" if doc_text else None),
                rag_score=float(rag_hit.get("score", 0.0)) if rag_hit else (1.0 if doc_text else 0.0),
                morpheme_output=tags,
                decompiled_text=response_text,
                grounding_4gram=grounding_4gram,
                force_record=record_epistemic,
            )
            epistemic_dict = post_eval.to_dict()

        elapsed = time.time() - t0
        result: Dict[str, Any] = {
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
            "rag_dense_score": round(float(rag_hit.get("dense_score", 0.0)), 4) if rag_hit else None,
            "rag_doc_snippet": (doc_text[:280] if doc_text else None),
            "grounding_4gram_overlap": round(grounding_4gram, 4) if grounding_4gram is not None else None,
            "fsm_enabled": eff_fsm,
            "fsm_stats": fsm_proc.stats() if fsm_proc is not None else None,
            "embedder_backend": self.embedder_backend,
            "epistemic": epistemic_dict,
            "identity_audit": identity_audit_dict,
        }
        if route_decision is not None:
            result["route"] = route_decision.to_dict()
        return result

    def close(self) -> None:
        for vm in self._memories.values():
            try:
                vm.close()
            except Exception:
                pass
        self._memories.clear()
