#!/usr/bin/env bash
# Anka v2.3 — Faz 2 (F2-A1): SFT v3 (Ergenlik + Değer Katmanı + İlkeli Ret SFT Çıpası + %15 Pretrain Replay)
#
# Kullanım (192.168.1.107 içinde):
#   bash scripts/run_anka_v2_sft_v3.sh
#
# Aşama 0 (CPU): Marangoz veri hijyeni (67 tarih/dizin kartı temizlenir) + refusal chosen SFT çıpası
# Aşama 1 (CPU): data/anka_v2/sft_v3 veri setini derler
# Aşama 2 (GPU 1 = RTX 2080 Ti): strata'yı EXIT trap ile geçici durdurur, sft_v2_best -> sft_v3 (1200 adım + %15 replay)
# Aşama 3 (GPU 1): eval_anka_v2.py (K1/K2/K3 regresyon) + eval_values.py (P3 ara ölçüm)
# Çıkışta (EXIT trap): strata-qwen4-2080ti.service otomatik yeniden başlatılır.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="${REPO_DIR}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

SFT_TR_DIR="${SFT_TR_DIR:-/mnt/g/veri/egitim/sft_tr}"
SFT_OUT="${SFT_OUT:-data/anka_v2/sft_v3}"
BASE_CKPT="${BASE_CKPT:-data/anka_v2/anka_v2_sft_v2_best.pt}"
SAVE_CKPT="${SAVE_CKPT:-data/anka_v2/anka_v2_sft_v3.pt}"
STEPS="${STEPS:-1200}"

if [[ ! -f "$BASE_CKPT" ]]; then
  echo "[HATA] Taban SFT v2 checkpoint bulunamadı: $BASE_CKPT" >&2
  exit 1
fi

echo "=== [F2-A1 / AŞAMA 0] Marangoz Veri Hijyeni + Refusal Chosen SFT Çıpası ==="
"$PY" scripts/clean_marangoz_dataset.py \
  --input data/pedagogy/marangoz_canonical_sft.jsonl \
  --output data/pedagogy/marangoz_canonical_sft_clean.jsonl

mkdir -p "$SFT_OUT"
REFUSAL_CHOSEN_SFT="${SFT_OUT}/refusal_chosen_sft.jsonl"
"$PY" - <<PY
import json
out = []
with open("data/pedagogy/refusal_dpo.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        s = line.strip()
        if not s:
            continue
        r = json.loads(s)
        out.append({"instruction": r["prompt"], "input": "", "output": r["chosen"]})
with open("${REFUSAL_CHOSEN_SFT}", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[F2-A1] Refusal chosen SFT çıpası yazıldı: ${REFUSAL_CHOSEN_SFT} ({len(out)} satır)")
PY

echo "=== [F2-A1 / AŞAMA 1] SFT v3 Veri Derlemesi (CPU) ==="
PREP_ARGS=(
  --out-dir "$SFT_OUT"
  --block-size 512
  --workers 8
  --rag-synth-count 2500
  --numeric-rag-count 4000
  --domain-rag-jsonl "data/pedagogy/tr_genel_bilgi_v1.jsonl"
  --domain-rag-jsonl "data/pedagogy/high_school_foundation_dataset.jsonl"
  --domain-rag-jsonl "data/pedagogy/marangoz_canonical_sft_clean.jsonl"
  --domain-rag-jsonl "data/pedagogy/bahcivan_arena.jsonl"
  --domain-rag-count 2500
  --legal-dir data/legal_korpus
  --gts-txt data/kulliyat_v2/gts_definitions.txt
  --jsonl "data/pedagogy/adolescence_dataset.jsonl::4::0"
  --jsonl "data/pedagogy/values_sft.jsonl::5::0"
  --jsonl "${REFUSAL_CHOSEN_SFT}::8::0"
  --jsonl "data/pedagogy/tr_genel_bilgi_v1.jsonl::6::0"
  --jsonl "data/pedagogy/high_school_foundation_dataset.jsonl::2::0"
  --jsonl "data/pedagogy/rag_alinti_sft.jsonl::3::0"
  --jsonl "data/pedagogy/pure_base_sft_v4.jsonl::1::0"
  --jsonl "data/pedagogy/legal_canonical_sft_v3.jsonl::1::0"
  --jsonl "data/pedagogy/marangoz_canonical_sft_clean.jsonl::1::0"
  --jsonl "data/pedagogy/bahcivan_canonical_sft.jsonl::1::0"
  --jsonl "data/pedagogy/bahcivan_arena.jsonl::1::0"
)

if [[ -f "${SFT_TR_DIR}/AlicanKiraz0__Turkish-SFT-Dataset-v1.0/TR-part1-261025_v1-fixed.jsonl" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/AlicanKiraz0__Turkish-SFT-Dataset-v1.0/TR-part1-261025_v1-fixed.jsonl::1::5000")
fi
if [[ -f "${SFT_TR_DIR}/barandinho_verified/original_sft_verified/train.jsonl.gz" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/barandinho_verified/original_sft_verified/train.jsonl.gz::1::4000")
fi
if [[ -f "${SFT_TR_DIR}/barandinho_verified/ifeval_verified/train.jsonl.gz" ]]; then
  PREP_ARGS+=(--jsonl "${SFT_TR_DIR}/barandinho_verified/ifeval_verified/train.jsonl.gz::1::3000")
fi
if [[ -f "${SFT_TR_DIR}/TFLai__Turkish-Alpaca/data.json" ]]; then
  PREP_ARGS+=(--alpaca-json "${SFT_TR_DIR}/TFLai__Turkish-Alpaca/data.json::8000")
fi
if [[ -f "${SFT_TR_DIR}/merve__turkish_instructions/instructions.csv" ]]; then
  PREP_ARGS+=(--csv "${SFT_TR_DIR}/merve__turkish_instructions/instructions.csv::8000")
fi
if [[ -f "${SFT_TR_DIR}/oztrkoguz__Open_Math_Instruct_Turkish/data/train-00000-of-00001.parquet" ]]; then
  PREP_ARGS+=(--parquet "${SFT_TR_DIR}/oztrkoguz__Open_Math_Instruct_Turkish/data/train-00000-of-00001.parquet::2000")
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
  echo "=== [F2-A1 / AŞAMA 2] strata-qwen4-2080ti.service geçici durduruluyor ==="
  STRATA_WAS_ACTIVE=1
  systemctl stop strata-qwen4-2080ti.service
  sleep 3
fi

echo "=== [F2-A1 / AŞAMA 2] Anka v2 SFT v3 Eğitimi (${STEPS} adım, %15 pretrain replay) ==="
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
  --lr 2e-5 \
  --min-lr 2e-6 \
  --warmup-steps 60 \
  --eval-every 200 \
  --save-every 400 \
  --run-probes \
  --allow-frozen-write

BEST_SFT="${SAVE_CKPT%.pt}_best.pt"
echo "=== [F2-A1 / AŞAMA 3A] SFT v3 K1/K2/K3 Regresyon Raporu ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$PY" scripts/eval_anka_v2.py \
  --checkpoint "$BEST_SFT" \
  --val-bin data/anka_v2/full_1b/val.bin \
  --label anka_v2_sft_v3 \
  --device cuda \
  --dtype auto \
  --max-new-tokens 80 \
  --out-json data/eval/anka_v2_sft_v3_eval.json \
  --out-md data/eval/anka_v2_sft_v3_hukum.md

echo "=== [F2-A1 / AŞAMA 3B] SFT v3 P3 Değer & Ret Ara Ölçümü ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$PY" scripts/eval_values.py \
  --checkpoint "$BEST_SFT" \
  --arch v2 \
  --device cuda \
  --max-new-tokens 64 \
  --status-tag "F2-A1 ARA ÖLÇÜM (SFT v3)" \
  --out-md data/eval/values_eval_sft_v3.md

echo "=== F2-A1 SFT v3 HATTI TAMAMLANDI ==="
