"""Anka v2.2 — Faz 2: Epistemik Merak (`CuriosityEngine`) ve Sürekli Öğrenme Gözlemcisi.

Mevcut Kristal `CuriosityEngine` (`src/rag/merak.py`) bileşenini `AnkaV2Model`
üzerine sıfır-çifte-hesap (`return_hidden=True`) ile bağlar:
1. Ön-tarama (`measure_pre`): RAG'sız sorgu üzerinde Shannon entropisi `H(z)_pre`,
   `needs_retrieval` kararı, `q_merak` (768-d) ve `prompt_hidden` (768-d) üretir.
   NOT: `merak.py`'deki varsayılan `unk_token_id=1` (`<PAD>`) hatasını düzeltir
   ve açıkça `vocab.encode("<UNK>")` (`0`) kimliğini kullanır.
2. Son-denetim (`evaluate_post`): Belge bağlamı verildikten sonra üretim
   entropisi `H(z)_post`, `ΔH = H_post - H_pre`, 4-gram alıntı sadakati ve
   belirsizlik ifadeleri üzerinden "Model Anlamaz?!" (`epistemic_failure`)
   tespitini yapar.
3. Kütük Kaydı (`record_future_train`): `tests/test_future_train_vector_schema.py`
   içindeki 14 alanlı `YAZICI_SEMASI` sözleşmesine birebir uyumlu kayıtları
   `future_train_vector.jsonl` dosyasına thread-safe biçimde ekler.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.llm.anka_v2 import AnkaV2Model
from src.llm.prompt_contract import build_rag_input
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from src.rag.merak import CuriosityEngine

UNCERTAINTY_PHRASES: tuple[str, ...] = (
    "bilgi yok",
    "bulunamaz",
    "bilinmiyor",
    "belgede yer almamaktadır",
)


@dataclass
class PreEpistemicSignal:
    entropy_pre: float
    needs_retrieval: bool
    has_unk: bool
    q_merak: torch.Tensor
    prompt_hidden: torch.Tensor


@dataclass
class PostEpistemicEvaluation:
    entropy_pre: float
    entropy_post: float
    delta_h: float
    needs_retrieval: bool
    epistemic_failure: bool
    failure_reason: Optional[str]
    future_train_recorded: bool
    future_train_path: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entropy_pre": round(self.entropy_pre, 4),
            "entropy_post": round(self.entropy_post, 4),
            "delta_h": round(self.delta_h, 4),
            "needs_retrieval": self.needs_retrieval,
            "epistemic_failure": self.epistemic_failure,
            "failure_reason": self.failure_reason,
            "future_train_recorded": self.future_train_recorded,
            "future_train_path": self.future_train_path,
        }


def _sanitize_doc_text(doc_text: str) -> str:
    """Eğitim hedefine ham CoT veya bozuk önek sızmasını engeller."""
    clean = " ".join((doc_text or "").split()).strip()
    if not clean:
        return ""
    try:
        from src.gateway.pedagogical_supervisor import sanitize_teacher_card

        sanitized = sanitize_teacher_card(clean)
        if sanitized and sanitized.strip():
            return sanitized.strip()
    except Exception:
        pass
    return clean


class AnkaV2EpistemicMonitor:
    """Anka v2 için `CuriosityEngine` tabanlı epistemik boşluk algılayıcı ve kütük yazıcısı."""

    def __init__(
        self,
        vocab: Vocabulary,
        tokenizer: KristalTokenizer,
        hidden_dim: int = 768,
        tau: float = 2.5,
        trigger_signal: str = "entropy",
        tau_aux: float = 2.25,
        tau_primary: float = -0.75,
        similarity_threshold: float = 0.72,
        min_grounding_overlap: float = 0.12,
        future_train_path: str = "data/future_train_vector.jsonl",
        record_failures: bool = False,
        device: str | torch.device = "cpu",
        curiosity_engine: Optional[CuriosityEngine] = None,
    ) -> None:
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.unk_token_id = int(vocab.encode("<UNK>"))
        self.tau = float(tau)
        self.similarity_threshold = float(similarity_threshold)
        self.min_grounding_overlap = float(min_grounding_overlap)
        self.future_train_path = future_train_path
        self.record_failures = bool(record_failures)
        self.device = torch.device(device)

        self.curiosity_engine = curiosity_engine or CuriosityEngine(
            hidden_dim=hidden_dim,
            curiosity_dim=hidden_dim,
            tau=tau,
            trigger_signal=trigger_signal,
            tau_aux=tau_aux,
            tau_primary=tau_primary,
        )
        self.curiosity_engine.to(self.device)
        self.curiosity_engine.eval()

        self._write_lock = threading.Lock()
        self.total_queries = 0
        self.total_retrieval_triggers = 0
        self.total_epistemic_failures = 0

    @torch.no_grad()
    def measure_pre(
        self,
        model: AnkaV2Model,
        prompt_ids: Sequence[int],
    ) -> PreEpistemicSignal:
        """Tek forward geçişle ön-entropi, merak vektörü `q_merak` ve prompt gizli temsilini hesaplar."""
        if not prompt_ids:
            zeros = torch.zeros(1, model.config.n_embd, device=self.device)
            return PreEpistemicSignal(
                entropy_pre=0.0,
                needs_retrieval=False,
                has_unk=False,
                q_merak=zeros,
                prompt_hidden=zeros,
            )

        trimmed = list(prompt_ids[-model.config.block_size :])
        x = torch.tensor([trimmed], dtype=torch.long, device=self.device)
        logits, _, hidden = model(x, use_cache=False, return_hidden=True)

        last_hidden = hidden[:, -1, :].float()
        prompt_hidden = hidden.float().mean(dim=1)
        last_logits = logits[:, -1, :].float()
        has_unk = self.unk_token_id in trimmed

        # Ön-taramada trigger_signal='entropy' üzerinden mutlak H(z)_pre ölçülür
        orig_signal = self.curiosity_engine.trigger_signal
        try:
            if orig_signal in ("delta_h", "aux_aware"):
                self.curiosity_engine.trigger_signal = "entropy"
            ent_t, needs_t, q_merak = self.curiosity_engine(
                last_hidden.to(self.curiosity_engine.q_proj.weight.dtype),
                last_logits,
                has_unk=has_unk,
                unk_token_id=self.unk_token_id,
            )
        finally:
            self.curiosity_engine.trigger_signal = orig_signal

        entropy_pre = float(ent_t.squeeze().item())
        needs_retrieval = bool(needs_t.squeeze().item())
        self.total_queries += 1
        if needs_retrieval:
            self.total_retrieval_triggers += 1

        return PreEpistemicSignal(
            entropy_pre=entropy_pre,
            needs_retrieval=needs_retrieval,
            has_unk=has_unk,
            q_merak=q_merak.detach(),
            prompt_hidden=prompt_hidden.detach(),
        )

    def build_future_train_record(
        self,
        instruction: str,
        query: str,
        doc_text: str,
        collection: Optional[str],
        rag_score: float,
        morpheme_output: str,
        decompiled_text: str,
        entropy_pre: float,
        entropy_post: float,
        reason: str = "epistemic_gap_unresolved_high_similarity",
    ) -> Dict[str, Any]:
        """14 alanlı `YAZICI_SEMASI` (`test_future_train_vector_schema.py`) uyumlu kayıt oluşturur."""
        clean_doc = _sanitize_doc_text(doc_text) or doc_text
        augmented_input = build_rag_input(clean_doc, query) if clean_doc else query
        clean_target_ids = self.tokenizer.encode(clean_doc) if clean_doc else []
        eos_id = self.vocab.encode("<EOS>")
        bos_id = self.vocab.encode("<BOS>")
        target_tags = " ".join(
            self.vocab.decode(i)
            for i in clean_target_ids
            if i not in (bos_id, eos_id)
        ).strip()
        if not target_tags:
            target_tags = morpheme_output

        return {
            "instruction": instruction,
            "input": augmented_input,
            "output": target_tags,
            "model_failed_output": morpheme_output,
            "decompiled_output": decompiled_text,
            "rag_document": clean_doc,
            "retrieval_collection": collection or "manual",
            "similarity_score": float(round(float(rag_score), 4)),
            "similarity_threshold": float(self.similarity_threshold),
            "entropy_pre": float(round(float(entropy_pre), 4)),
            "entropy_post": float(round(float(entropy_post), 4)),
            "tau": float(self.tau),
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def record_future_train(self, record: Dict[str, Any]) -> str:
        """Kaydı `future_train_vector.jsonl` kütüğüne atomik kilitle ekler."""
        parent = os.path.dirname(os.path.abspath(self.future_train_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._write_lock:
            with open(self.future_train_path, "a", encoding="utf-8") as f:
                f.write(line)
        return self.future_train_path

    def evaluate_post(
        self,
        pre: PreEpistemicSignal,
        entropy_post: float,
        instruction: str,
        query: str,
        doc_text: Optional[str],
        rag_collection: Optional[str],
        rag_score: Optional[float],
        morpheme_output: str,
        decompiled_text: str,
        grounding_4gram: Optional[float],
        force_record: Optional[bool] = None,
    ) -> PostEpistemicEvaluation:
        """Üretim-sonrası epistemik başarısızlığı ölçer ve koşul sağlanırsa kütüğe yazar."""
        delta_h = float(entropy_post) - float(pre.entropy_pre)
        eff_score = float(rag_score) if rag_score is not None else (1.0 if doc_text else 0.0)
        is_high_sim = bool(doc_text) and (eff_score >= self.similarity_threshold)

        high_post_ent = float(entropy_post) >= self.tau
        low_text = (decompiled_text or "").lower().strip()
        expresses_unc = (
            not low_text
            or any(p in low_text for p in UNCERTAINTY_PHRASES)
            or morpheme_output.count("<UNK>") >= 2
        )
        poor_grounding = (
            grounding_4gram is not None
            and grounding_4gram < self.min_grounding_overlap
            and high_post_ent
        )

        epistemic_failure = False
        reason: Optional[str] = None
        if is_high_sim and (high_post_ent or expresses_unc or poor_grounding):
            epistemic_failure = True
            if expresses_unc:
                reason = "epistemic_gap_uncertainty_phrase"
            elif poor_grounding:
                reason = "epistemic_gap_low_grounding_high_entropy"
            else:
                reason = "epistemic_gap_unresolved_high_similarity"
            self.total_epistemic_failures += 1

        should_record = self.record_failures if force_record is None else bool(force_record)
        recorded = False
        rec_path: Optional[str] = None
        if epistemic_failure and should_record and doc_text:
            rec = self.build_future_train_record(
                instruction=instruction,
                query=query,
                doc_text=doc_text,
                collection=rag_collection,
                rag_score=eff_score,
                morpheme_output=morpheme_output,
                decompiled_text=decompiled_text,
                entropy_pre=pre.entropy_pre,
                entropy_post=entropy_post,
                reason=reason or "epistemic_gap_unresolved_high_similarity",
            )
            rec_path = self.record_future_train(rec)
            recorded = True

        return PostEpistemicEvaluation(
            entropy_pre=pre.entropy_pre,
            entropy_post=float(entropy_post),
            delta_h=delta_h,
            needs_retrieval=pre.needs_retrieval,
            epistemic_failure=epistemic_failure,
            failure_reason=reason,
            future_train_recorded=recorded,
            future_train_path=rec_path,
        )

    def get_pending_backlog_count(self) -> int:
        if not self.future_train_path or not os.path.exists(self.future_train_path):
            return 0
        with open(self.future_train_path, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def status_dict(self) -> Dict[str, Any]:
        return {
            "tau": self.tau,
            "trigger_signal": self.curiosity_engine.trigger_signal,
            "similarity_threshold": self.similarity_threshold,
            "unk_token_id": self.unk_token_id,
            "record_failures": self.record_failures,
            "future_train_path": self.future_train_path,
            "pending_backlog": self.get_pending_backlog_count(),
            "total_queries": self.total_queries,
            "total_retrieval_triggers": self.total_retrieval_triggers,
            "total_epistemic_failures": self.total_epistemic_failures,
        }
