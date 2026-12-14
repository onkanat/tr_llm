#!/usr/bin/env bash
# Anka v2 — Faz 4a: 512-Blok SFT + RAG-Alıntı + Değerlendirme Hattı
#
# Kullanım (192.168.1.107 içinde tmux ile):
#   bash scripts/run_anka_v2_phase4a_sft.sh
#
# Aşama 1 (CPU, strata çalışırken güvenli): SFT + RAG-Alıntı veri setini derle
# Aşama 2 (GPU 1 = RTX 2080 Ti): strata'yı durdur, hedef-maskeli SFT + %15 replay eğit
# Aşama 3 (GPU 1): eval_anka_v2.py ile SFT hüküm raporunu üret
# Çıkışta (EXIT trap): strata-qwen4-2080ti.service otomatik yeniden başlatılır.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="${REPO_DIR}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

SFT_TR_DIR="${SFT_TR_DIR:-/mnt/g/veri/egitim/sft_tr}"
SFT_OUT="${SFT_OUT:-data/anka_v2/sft_v1}"
BASE_CKPT="${BASE_CKPT:-data/anka_v2/anka_v2_1b_best.pt}"
SAVE_CKPT="${SAVE_CKPT:-data/anka_v2/anka_v2_sft_v1.pt}"
STEPS="${STEPS:-2000}"

if [[ ! -f "$BASE_CKPT" ]]; then
  echo "[HATA] Taban checkpoint bulunamadı: $BASE_CKPT" >&2
  exit 1
fi

echo "=== [AŞAMA 1] SFT + RAG-Alıntı Veri Derlemesi (CPU) ==="
PREP_ARGS=(
  --out-dir "$SFT_OUT"
  --block-size 512
  --workers 8
  --rag-synth-count 8000
  --legal-dir data/legal_korpus
  --gts-txt data/kulliyat_v2/gts_definitions.txt
  --jsonl "data/pedagogy/rag_alinti_sft.jsonl::4::0"
  --jsonl "data/pedagogy/pure_base_sft_v4.jsonl::2::0"
  --jsonl "data/pedagogy/legal_canonical_sft_v3.jsonl::1::0"
  --jsonl "data/pedagogy/marangoz_canonical_sft.jsonl::1::0"
  --jsonl "data/pedagogy/bahcivan_canonical_sft.jsonl::1::0"
)

if [[ -f "${SFT_TR_DIR}/AlicanKiraz0__Turkish-SFT-Dataset-v1.0/TR-part1-261025_v1-fixed.jsonl" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/AlicanKiraz0__Turkish-SFT-Dataset-v1.0/TR-part1-261025_v1-fixed.jsonl::1::15000")
fi
if [[ -f "${SFT_TR_DIR}/barandinho_verified/original_sft_verified/train.jsonl.gz" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/barandinho_verified/original_sft_verified/train.jsonl.gz::1::12000")
fi
if [[ -f "${SFT_TR_DIR}/barandinho_verified/ifeval_verified/train.jsonl.gz" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/barandinho_verified/ifeval_verified/train.jsonl.gz::1::8000")
fi
if [[ -f "${SFT_TR_DIR}/barandinho_verified/systemchat_original_verified/train.jsonl.gz" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/barandinho_verified/systemchat_original_verified/train.jsonl.gz::2::0")
fi
if [[ -f "${SFT_TR_DIR}/TFLai__Turkish-Alpaca/data.json" ]]; then
  PREP_ARGS+=(--alpaca-json "${SFT_TR_DIR}/TFLai__Turkish-Alpaca/data.json::25000")
fi
if [[ -f "${SFT_TR_DIR}/merve__turkish_instructions/instructions.csv" ]]; then
  PREP_ARGS+=(--csv "${SFT_TR_DIR}/merve__turkish_instructions/instructions.csv::25000")
fi
if [[ -f "${SFT_TR_DIR}/oztrkoguz__Open_Math_Instruct_Turkish/data/train-00000-of-00001.parquet" ]]; then
  PREP_ARGS+=(--parquet "${SFT_TR_DIR}/oztrkoguz__Open_Math_Instruct_Turkish/data/train-00000-of-00001.parquet::5000")
fi

if [[ "${FORCE_PREP:-0}" == "1" || ! -f "${SFT_OUT}/sft.meta.json" ]]; then
  "$PY" scripts/prepare_anka_v2_sft.py "${PREP_ARGS[@]}" --allow-frozen-write
else
  echo "  [ATLANDI] ${SFT_OUT}/sft.meta.json zaten mevcut (yeniden derlemek için FORCE_PREP=1)."
fi

STRATA_WAS_ACTIVE=0
restore_strata() {
  if [[ "$STRATA_WAS_ACTIVE" -eq 1 ]]; then
    echo "=== [TRAP] strata-qwen4-2080ti.service yeniden başlatılıyor ==="
    systemctl start strata-qwen4-2080ti.service || true
  fi
}
trap restore_strata EXIT

if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet strata-qwen4-2080ti.service; then
  echo "=== [AŞAMA 2] strata-qwen4-2080ti.service geçici durduruluyor ==="
  STRATA_WAS_ACTIVE=1
  systemctl stop strata-qwen4-2080ti.service
  sleep 3
fi

echo "=== [AŞAMA 2] Anka v2 Faz 4a Hedef-Maskeli SFT + %15 Replay Eğitimi ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$PY" scripts/train_anka_v2_sft.py \
  --init-from "$BASE_CKPT" \
  --sft-dir "$SFT_OUT" \
  --save-path "$SAVE_CKPT" \
  --replay-bin data/anka_v2/full_1b/train.bin \
  --replay-ratio 0.15 \
  --val-lm-bin data/anka_v2/full_1b/val.bin \
  --device cuda \
  --dtype auto \
  --steps "$STEPS" \
  --batch-size 8 \
  --grad-accum 8 \
  --lr 3e-5 \
  --min-lr 3e-6 \
  --warmup-steps 100 \
  --eval-every 200 \
  --save-every 400 \
  --run-probes \
  --allow-frozen-write

BEST_SFT="${SAVE_CKPT%.pt}_best.pt"
echo "=== [AŞAMA 3] Faz 4a SFT Değerlendirme ve Hüküm Raporu ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$PY" scripts/eval_anka_v2.py \
  --checkpoint "$BEST_SFT" \
  --val-bin data/anka_v2/full_1b/val.bin \
  --label anka_v2_sft_v1 \
  --device cuda \
  --dtype auto \
  --out-json data/eval/anka_v2_sft_v1_eval.json \
  --out-md data/eval/anka_v2_sft_v1_hukum.md

echo "=== FAZ 4a SFT HATTI TAMAMLANDI ==="
