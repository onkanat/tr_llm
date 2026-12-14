#!/usr/bin/env bash
# Anka v2 — Faz 4b: 3 Uzman LoRA Adaptörü (Hukuk, Marangoz, Bahçıvan)
#
# RTX 3050 (GPU 0, Ampere bf16, 6 GB VRAM) üzerinde çalışır ->
# GPU 1'deki strata-qwen4-2080ti.service'i HİÇ DURDURMADAN 3 adet ~12 MB
# uzman LoRA adaptörü eğitir ve her birini eval_anka_v2.py ile doğrular!
#
# Kullanım (.107 üzerinde):
#   bash scripts/run_anka_v2_phase4b_lora.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="${REPO_DIR}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

BASE_SFT="${BASE_SFT:-data/anka_v2/anka_v2_sft_v1_best.pt}"
GPU_ID="${GPU_ID:-0}"  # Varsayılan: GPU 0 (RTX 3050, strata'ya dokunmaz)
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
STEPS="${STEPS:-400}"

if [[ ! -f "$BASE_SFT" ]]; then
  echo "[HATA] Taban SFT checkpoint bulunamadı: $BASE_SFT" >&2
  exit 1
fi

run_domain() {
  local domain="$1"
  local sft_dir="data/anka_v2/sft_domain_${domain}"
  local save_path="data/anka_v2/anka_v2_lora_${domain}.pt"
  shift
  local prep_args=("$@")

  echo "============================================================"
  echo "=== [FAZ 4b] Uzman LoRA: ${domain} (GPU ${GPU_ID}, r=${LORA_R}) ==="
  echo "============================================================"

  if [[ "${FORCE_PREP:-0}" == "1" || ! -f "${sft_dir}/sft.meta.json" ]]; then
    "$PY" scripts/prepare_anka_v2_sft.py \
      --out-dir "$sft_dir" \
      --block-size 512 \
      --workers 4 \
      --val-mod 20 \
      "${prep_args[@]}" \
      --allow-frozen-write
  else
    echo "  [ATLANDI] ${sft_dir}/sft.meta.json zaten mevcut."
  fi

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/train_anka_v2_sft.py \
    --init-from "$BASE_SFT" \
    --sft-dir "$sft_dir" \
    --save-path "$save_path" \
    --replay-bin data/anka_v2/full_1b/train.bin \
    --replay-ratio 0.10 \
    --val-lm-bin data/anka_v2/full_1b/val.bin \
    --device cuda \
    --dtype auto \
    --steps "$STEPS" \
    --batch-size 4 \
    --grad-accum 8 \
    --lr 1e-4 \
    --min-lr 1e-5 \
    --warmup-steps 30 \
    --eval-every 100 \
    --save-every 200 \
    --eval-batches 30 \
    --grad-checkpointing \
    --lora-r "$LORA_R" \
    --lora-alpha "$LORA_ALPHA" \
    --lora-dropout 0.05 \
    --allow-frozen-write

  local best_lora="${save_path%.pt}_best.pt"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/eval_anka_v2.py \
    --checkpoint "$BASE_SFT" \
    --lora-path "$best_lora" \
    --val-bin data/anka_v2/full_1b/val.bin \
    --label "anka_v2_lora_${domain}" \
    --device cuda \
    --dtype auto \
    --batch-size 4 \
    --eval-batches 50 \
    --max-new-tokens 80 \
    --out-json "data/eval/anka_v2_lora_${domain}_eval.json" \
    --out-md "data/eval/anka_v2_lora_${domain}_hukum.md"
}

# 1. Hukuk Uzmanı (mevzuat + RAG alıntı + sayısal-sadakat kanun RAG)
run_domain "legal" \
  --rag-synth-count 2000 \
  --numeric-rag-count 2500 \
  --legal-dir data/legal_korpus \
  --gts-txt "" \
  --jsonl "data/pedagogy/legal_canonical_sft_v3.jsonl::2::0" \
  --jsonl "data/pedagogy/rag_alinti_sft.jsonl::4::0"

# 2. Marangoz Uzmanı (alan SFT + marangoz_sem <BELGE> kartları)
run_domain "marangoz" \
  --rag-synth-count 0 \
  --domain-rag-jsonl "data/pedagogy/marangoz_canonical_sft.jsonl" \
  --domain-rag-count 1500 \
  --jsonl "data/pedagogy/marangoz_canonical_sft.jsonl::2::0" \
  --jsonl "data/pedagogy/carpenter_specialization_dataset.jsonl::1::0"

# 3. Bahçıvan Uzmanı (alan SFT + bahcivan_sem <BELGE> kartları)
run_domain "bahcivan" \
  --rag-synth-count 0 \
  --domain-rag-jsonl "data/pedagogy/bahcivan_arena.jsonl" \
  --domain-rag-count 1200 \
  --jsonl "data/pedagogy/bahcivan_canonical_sft.jsonl::2::0" \
  --jsonl "data/pedagogy/bahcivan_arena.jsonl::2::0"

echo "=== FAZ 4b: 3 UZMAN LoRA ADAPTÖRÜ TAMAMLANDI ==="
ls -lh data/anka_v2/anka_v2_lora_*_best.pt
