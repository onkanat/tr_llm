#!/usr/bin/env bash
# Anka v2 — Tur 2: Hedefli SFT v2 Cilalama (Sayısal-Sadakat RAG + Türkçe Genel Bilgi + Alan RAG Kartları)
#
# Kullanım (192.168.1.107 içinde tmux ile):
#   bash scripts/run_anka_v2_round2_sft_v2.sh
#
# Aşama 1 (CPU): data/anka_v2/sft_v2 veri setini derler
# Aşama 2 (GPU 1 = RTX 2080 Ti): strata'yı geçici durdurur, sft_v1_best -> sft_v2 (1200 adım + %15 replay)
# Aşama 3 (GPU 1): eval_anka_v2.py ile K1/K2/K3 hüküm raporunu üretir
# Çıkışta (EXIT trap): strata-qwen4-2080ti.service otomatik yeniden başlatılır.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="${REPO_DIR}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

SFT_TR_DIR="${SFT_TR_DIR:-/mnt/g/veri/egitim/sft_tr}"
SFT_OUT="${SFT_OUT:-data/anka_v2/sft_v2}"
BASE_CKPT="${BASE_CKPT:-data/anka_v2/anka_v2_sft_v1_best.pt}"
SAVE_CKPT="${SAVE_CKPT:-data/anka_v2/anka_v2_sft_v2.pt}"
STEPS="${STEPS:-1200}"

if [[ ! -f "$BASE_CKPT" ]]; then
  echo "[HATA] Taban SFT v1 checkpoint bulunamadı: $BASE_CKPT" >&2
  exit 1
fi

echo "=== [TUR 2 / AŞAMA 1] SFT v2 Veri Derlemesi (CPU) ==="
PREP_ARGS=(
  --out-dir "$SFT_OUT"
  --block-size 512
  --workers 8
  --rag-synth-count 3000
  --numeric-rag-count 5000
  --domain-rag-jsonl "data/pedagogy/tr_genel_bilgi_v1.jsonl"
  --domain-rag-jsonl "data/pedagogy/high_school_foundation_dataset.jsonl"
  --domain-rag-jsonl "data/pedagogy/marangoz_canonical_sft.jsonl"
  --domain-rag-jsonl "data/pedagogy/bahcivan_arena.jsonl"
  --domain-rag-count 3000
  --legal-dir data/legal_korpus
  --gts-txt data/kulliyat_v2/gts_definitions.txt
  --jsonl "data/pedagogy/tr_genel_bilgi_v1.jsonl::8::0"
  --jsonl "data/pedagogy/high_school_foundation_dataset.jsonl::3::0"
  --jsonl "data/pedagogy/rag_alinti_sft.jsonl::4::0"
  --jsonl "data/pedagogy/pure_base_sft_v4.jsonl::1::0"
  --jsonl "data/pedagogy/legal_canonical_sft_v3.jsonl::1::0"
  --jsonl "data/pedagogy/marangoz_canonical_sft.jsonl::1::0"
  --jsonl "data/pedagogy/bahcivan_canonical_sft.jsonl::1::0"
  --jsonl "data/pedagogy/bahcivan_arena.jsonl::1::0"
)

if [[ -f "${SFT_TR_DIR}/AlicanKiraz0__Turkish-SFT-Dataset-v1.0/TR-part1-261025_v1-fixed.jsonl" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/AlicanKiraz0__Turkish-SFT-Dataset-v1.0/TR-part1-261025_v1-fixed.jsonl::1::8000")
fi
if [[ -f "${SFT_TR_DIR}/barandinho_verified/original_sft_verified/train.jsonl.gz" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/barandinho_verified/original_sft_verified/train.jsonl.gz::1::6000")
fi
if [[ -f "${SFT_TR_DIR}/barandinho_verified/ifeval_verified/train.jsonl.gz" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/barandinho_verified/ifeval_verified/train.jsonl.gz::1::4000")
fi
if [[ -f "${SFT_TR_DIR}/barandinho_verified/systemchat_original_verified/train.jsonl.gz" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/barandinho_verified/systemchat_original_verified/train.jsonl.gz::1::0")
fi
if [[ -f "${SFT_TR_DIR}/TFLai__Turkish-Alpaca/data.json" ]]; then
  PREP_ARGS+=(--alpaca-json "${SFT_TR_DIR}/TFLai__Turkish-Alpaca/data.json::12000")
fi
if [[ -f "${SFT_TR_DIR}/merve__turkish_instructions/instructions.csv" ]]; then
  PREP_ARGS+=(--csv "${SFT_TR_DIR}/merve__turkish_instructions/instructions.csv::12000")
fi
if [[ -f "${SFT_TR_DIR}/oztrkoguz__Open_Math_Instruct_Turkish/data/train-00000-of-00001.parquet" ]]; then
  PREP_ARGS+=(--parquet "${SFT_TR_DIR}/oztrkoguz__Open_Math_Instruct_Turkish/data/train-00000-of-00001.parquet::3000")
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
  echo "=== [TUR 2 / AŞAMA 2] strata-qwen4-2080ti.service geçici durduruluyor ==="
  STRATA_WAS_ACTIVE=1
  systemctl stop strata-qwen4-2080ti.service
  sleep 3
fi

echo "=== [TUR 2 / AŞAMA 2] Anka v2 SFT v2 Hedefli Cilalama Eğitimi (${STEPS} adım) ==="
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
  --lr 1.5e-5 \
  --min-lr 2e-6 \
  --warmup-steps 60 \
  --eval-every 200 \
  --save-every 400 \
  --run-probes \
  --allow-frozen-write

BEST_SFT="${SAVE_CKPT%.pt}_best.pt"
echo "=== [TUR 2 / AŞAMA 3] SFT v2 Değerlendirme ve Hüküm Raporu ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$PY" scripts/eval_anka_v2.py \
  --checkpoint "$BEST_SFT" \
  --val-bin data/anka_v2/full_1b/val.bin \
  --label anka_v2_sft_v2 \
  --device cuda \
  --dtype auto \
  --max-new-tokens 80 \
  --out-json data/eval/anka_v2_sft_v2_eval.json \
  --out-md data/eval/anka_v2_sft_v2_hukum.md

echo "=== TUR 2 SFT v2 HATTI TAMAMLANDI ==="
