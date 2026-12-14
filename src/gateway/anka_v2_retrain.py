"""Anka v2.2 — Faz 2: Karpathy Sürekli Öğrenme LoRA Yama Hattı (`AnkaV2RetrainPipeline`).

`future_train_vector.jsonl` kütüğünde biriken epistemik başarısızlık örneklerini
donmuş 110M `AnkaV2Model` tabanına DOKUNMADAN, hafif LoRA adaptör yaması olarak
`IndexedSFTDataset` biçiminde derler, eğitir ve başarılı eğitim sonrası arşive taşır.

Fail-closed sözleşmesi (T-0087 / T-0148):
- `base_checkpoint`, `vocab_path`, `roots_path` ve `save_lora_path` açıkça verilir;
  eksik veya mevcut olmayan taban checkpoint ile sessiz başlatma yapılmaz.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from scripts.train_anka_v2_sft import parse_args as parse_sft_args, train_sft
from src.compiler.core import CrystalCompiler
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.llm.prompt_contract import render_example
from src.llm.tokenizer import KristalTokenizer, Vocabulary


class AnkaV2RetrainPipeline:
    """Anka v2 için `future_train_vector.jsonl` -> IndexedSFT -> LoRA Yama boru hattı."""

    def __init__(
        self,
        base_checkpoint: Optional[str] = None,
        save_lora_path: Optional[str] = None,
        vocab_path: Optional[str] = None,
        roots_path: str = "data/lexicon/roots.tsv",
        future_train_path: str = "data/future_train_vector.jsonl",
        archive_path: str = "data/future_train_archive.jsonl",
        device: str = "cpu",
    ) -> None:
        self.base_checkpoint = base_checkpoint
        self.save_lora_path = save_lora_path
        self.vocab_path = vocab_path
        self.roots_path = roots_path
        self.future_train_path = future_train_path
        self.archive_path = archive_path
        self.device = device

    @staticmethod
    def _require(value: Optional[str], name: str, example: str) -> str:
        if not value:
            raise RuntimeError(
                f"DURDURULDU (fail-closed): {name} belirtilmedi. Açıkça verin, ör. {name}={example}"
            )
        return value

    def get_pending_count(self) -> int:
        if not os.path.exists(self.future_train_path):
            return 0
        with open(self.future_train_path, "r", encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())

    def compile_backlog_to_sft_dir(
        self,
        out_dir: str,
        block_size: int = 512,
        oversample_factor: int = 6,
        replay_jsonl: Optional[str] = None,
        replay_samples: int = 12,
    ) -> Tuple[str, int]:
        """`future_train_vector.jsonl` kayıtlarını `IndexedSFTDataset` (.bin + .npy) biçimine derler."""
        vocab_path = self._require(
            self.vocab_path, "vocab_path", "'data/rebuild/vocab_anka_r1_33114.json'"
        )
        if not os.path.exists(self.future_train_path):
            raise FileNotFoundError(f"Backlog dosyası bulunamadı: {self.future_train_path}")

        vocab = Vocabulary()
        vocab.load(vocab_path, freeze=True)
        lex = LexiconManager()
        lex.load_from_tsv(self.roots_path)
        compiler = CrystalCompiler(lex, build_default_graph(), vocab=vocab)
        tokenizer = KristalTokenizer(
            compiler, vocab, literal_entity_mode=True, zero_oov_lower=True
        )
        output_start_id = vocab.encode("<OUTPUT>")

        def _encode_pair(inst: str, inp: str, out_text: str) -> Optional[Tuple[List[int], int]]:
            rendered = render_example(inst, inp, out_text)
            ids = tokenizer.encode(rendered)
            if output_start_id not in ids:
                return None
            out_pos = ids.index(output_start_id)
            prompt_len = out_pos + 1
            if len(ids) > block_size:
                # Yanıtı korumaya çalış, prompt'u baştan kırpma yerine uzunluğu sığdır
                ids = ids[:block_size]
                if prompt_len >= len(ids) - 1:
                    return None
            if len(ids) - prompt_len < 2:
                return None
            return ids, prompt_len

        backlog_examples: List[Tuple[List[int], int]] = []
        with open(self.future_train_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                inst = str(row.get("instruction") or "Belgeye dayanarak yanıtla.").strip()
                inp = str(row.get("input") or "").strip()
                # Saf metin hedefi (rag_document varsa ondan, yoksa output'tan)
                target_text = str(row.get("rag_document") or row.get("output") or "").strip()
                if not target_text:
                    continue
                pair = _encode_pair(inst, inp, target_text)
                if pair is not None:
                    backlog_examples.append(pair)

        if not backlog_examples:
            raise ValueError(
                f"'{self.future_train_path}' içinde geçerli SFT örneği bulunamadı."
            )

        replay_examples: List[Tuple[List[int], int]] = []
        if replay_jsonl and os.path.exists(replay_jsonl) and replay_samples > 0:
            with open(replay_jsonl, "r", encoding="utf-8") as rf:
                for line in rf:
                    if len(replay_examples) >= replay_samples:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    inst = str(row.get("instruction") or "Soruyu yanıtla.").strip()
                    inp = str(row.get("input") or row.get("soru") or "").strip()
                    out_t = str(row.get("output") or row.get("cevap") or "").strip()
                    if not out_t:
                        continue
                    pair = _encode_pair(inst, inp, out_t)
                    if pair is not None:
                        replay_examples.append(pair)

        os.makedirs(out_dir, exist_ok=True)
        train_examples: List[Tuple[List[int], int]] = []
        for _ in range(max(1, oversample_factor)):
            train_examples.extend(backlog_examples)
        train_examples.extend(replay_examples)
        val_examples = list(backlog_examples)

        def _write_split(prefix: str, items: List[Tuple[List[int], int]]) -> None:
            flat: List[int] = []
            idx_rows: List[Tuple[int, int, int]] = []
            offset = 0
            for ids, p_len in items:
                flat.extend(ids)
                idx_rows.append((offset, p_len, len(ids)))
                offset += len(ids)
            np.asarray(flat, dtype=np.uint16).tofile(os.path.join(out_dir, f"{prefix}_tokens.bin"))
            np.save(os.path.join(out_dir, f"{prefix}_index.npy"), np.asarray(idx_rows, dtype=np.int64))

        _write_split("train", train_examples)
        _write_split("val", val_examples)

        meta = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "backlog_samples": len(backlog_examples),
            "replay_samples": len(replay_examples),
            "train_examples": len(train_examples),
            "val_examples": len(val_examples),
            "block_size": block_size,
            "oversample_factor": oversample_factor,
        }
        with open(os.path.join(out_dir, "sft.meta.json"), "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)

        return out_dir, len(backlog_examples)

    def run_lora_retrain(
        self,
        steps: int = 20,
        batch_size: int = 2,
        grad_accum: int = 1,
        lr: float = 1e-4,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        block_size: int = 512,
        oversample_factor: int = 6,
        replay_jsonl: Optional[str] = None,
        dtype: str = "auto",
        archive_on_success: bool = True,
    ) -> Dict[str, Any]:
        """Backlog'dan donmuş taban üstüne hafif LoRA yaması eğitir ve başarıda arşive taşır."""
        base_ckpt = self._require(
            self.base_checkpoint, "base_checkpoint", "'data/anka_v2/anka_v2_sft_v2_best.pt'"
        )
        save_lora = self._require(
            self.save_lora_path, "save_lora_path", "'data/anka_v2/anka_v2_lora_epistemic.pt'"
        )
        vocab_path = self._require(
            self.vocab_path, "vocab_path", "'data/rebuild/vocab_anka_r1_33114.json'"
        )
        if not os.path.exists(base_ckpt):
            raise FileNotFoundError(
                f"DURDURULDU (fail-closed): base_checkpoint mevcut değil: {base_ckpt}"
            )

        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="anka_v2_retrain_") as tmp_sft_dir:
            _, sample_count = self.compile_backlog_to_sft_dir(
                out_dir=tmp_sft_dir,
                block_size=block_size,
                oversample_factor=oversample_factor,
                replay_jsonl=replay_jsonl,
            )
            eff_dtype = "fp32" if (dtype == "auto" and self.device == "cpu") else dtype
            args = parse_sft_args(
                [
                    "--init-from",
                    base_ckpt,
                    "--sft-dir",
                    tmp_sft_dir,
                    "--save-path",
                    save_lora,
                    "--vocab",
                    vocab_path,
                    "--roots",
                    self.roots_path,
                    "--device",
                    self.device,
                    "--dtype",
                    eff_dtype,
                    "--steps",
                    str(steps),
                    "--batch-size",
                    str(batch_size),
                    "--grad-accum",
                    str(grad_accum),
                    "--lr",
                    str(lr),
                    "--warmup-steps",
                    str(max(1, steps // 5)),
                    "--eval-every",
                    str(steps),
                    "--save-every",
                    str(steps),
                    "--eval-batches",
                    "2",
                    "--lora-r",
                    str(lora_r),
                    "--lora-alpha",
                    str(lora_alpha),
                    "--allow-frozen-write",
                ]
            )
            summary = train_sft(args)

        if archive_on_success:
            self._archive_processed_records()

        return {
            "status": "success",
            "samples_trained": sample_count,
            "steps": steps,
            "duration_sec": round(time.time() - t0, 3),
            "base_checkpoint": base_ckpt,
            "save_path": summary["save_path"],
            "best_path": summary["best_path"],
            "archived": archive_on_success,
        }

    def _archive_processed_records(self) -> None:
        if not os.path.exists(self.future_train_path):
            return
        with open(self.future_train_path, "r", encoding="utf-8") as sf:
            content = sf.read()
        if content.strip():
            parent = os.path.dirname(os.path.abspath(self.archive_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self.archive_path, "a", encoding="utf-8") as df:
                df.write(content)
        with open(self.future_train_path, "w", encoding="utf-8") as sf:
            sf.write("")
