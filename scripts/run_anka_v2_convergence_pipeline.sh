#!/usr/bin/env bash
# Anka v2.2 — Kristal-Vektörel Geri-Yakınsama Tam GPU Eğitim & Qdrant Göç Boru Hattı
#
# Kullanım (192.168.1.107 içinde tmux ile):
#   bash scripts/run_anka_v2_convergence_pipeline.sh
#
# Aşamalar:
#   1. TriModalRouter eğitimi       -> data/anka_v2/anka_v2_trimodal_router.pt
#   2. Morfolojik Bi-Encoder (InfoNCE) -> data/anka_v2/anka_v2_biencoder_lora_best.pt
#   3. A/B Retriever Kıyaslama (Anka Bi-Encoder vs E5-base) -> data/eval/anka_v2_biencoder_ab.json
#   4. Paralel *_kristal Qdrant indeksleme (donmuş v1 ve *_sem koleksiyonlarına DOKUNMAZ!)
#
# Çıkışta (EXIT trap): strata-qwen4-2080ti.service durdurulduysa otomatik yeniden başlatılır.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="${REPO_DIR}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="${REPO_DIR}/venv/bin/python"
fi
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

BASE_CKPT="${BASE_CKPT:-data/anka_v2/anka_v2_sft_v2_best.pt}"
ROUTER_OUT="${ROUTER_OUT:-data/anka_v2/anka_v2_trimodal_router.pt}"
BIENCODER_OUT="${BIENCODER_OUT:-data/anka_v2/anka_v2_biencoder_lora_best.pt}"
BIENCODER_VAL="${BIENCODER_VAL:-data/anka_v2/biencoder_val_pairs.jsonl}"
QDRANT_URL="${QDRANT_URL:-http://192.168.1.22:6333}"
GPU_ID="${GPU_ID:-1}"
BI_STEPS="${BI_STEPS:-1000}"
INDEX_KRISTAL="${INDEX_KRISTAL:-1}"
export HF_HOME="${HF_HOME:-/mnt/g/cache/huggingface}"

if [[ ! -f "$BASE_CKPT" ]]; then
  echo "[HATA] Taban Anka v2 SFT v2 checkpoint bulunamadı: $BASE_CKPT" >&2
  exit 1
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
  echo "=== [HAZIRLIK] strata-qwen4-2080ti.service geçici durduruluyor ==="
  STRATA_WAS_ACTIVE=1
  systemctl stop strata-qwen4-2080ti.service
  sleep 3
fi

echo "=== [AŞAMA 1/4] TriModalRouter Eğitimi (GPU ${GPU_ID}) ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/train_anka_v2_router.py \
  --checkpoint "$BASE_CKPT" \
  --save-path "$ROUTER_OUT" \
  --max-per-domain 800 \
  --epochs 30 \
  --batch-size 32 \
  --device cuda

echo "=== [AŞAMA 2/4] Anka v2 Morfolojik Bi-Encoder (InfoNCE) Eğitimi (${BI_STEPS} adım, GPU ${GPU_ID}) ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/train_anka_v2_biencoder.py \
  --checkpoint "$BASE_CKPT" \
  --save-path "$BIENCODER_OUT" \
  --val-out "$BIENCODER_VAL" \
  --val-size 256 \
  --lora-r 16 \
  --lora-alpha 32 \
  --steps "$BI_STEPS" \
  --batch-size 32 \
  --lr 2e-4 \
  --eval-every 100 \
  --grad-checkpoint \
  --device cuda

echo "=== [AŞAMA 3/4] Anka Bi-Encoder vs. E5-base Sızıntısız A/B Kıyaslaması ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/eval_anka_v2_retriever.py \
  --checkpoint "$BASE_CKPT" \
  --biencoder "$BIENCODER_OUT" \
  --pair-jsonl "$BIENCODER_VAL" \
  --eval-size 256 \
  --compare-e5 \
  --out-json data/eval/anka_v2_biencoder_ab.json \
  --device cuda

if [[ "$INDEX_KRISTAL" == "1" ]]; then
  echo "=== [AŞAMA 4/4] Paralel *_kristal Qdrant Koleksiyonları İndeksleniyor (${QDRANT_URL}) ==="
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/index_anka_biencoder_qdrant.py \
    --checkpoint "$BASE_CKPT" --biencoder "$BIENCODER_OUT" \
    --qdrant-url "$QDRANT_URL" --collection kanun_madde_kristal --mode legal --recreate --device cuda

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/index_anka_biencoder_qdrant.py \
    --checkpoint "$BASE_CKPT" --biencoder "$BIENCODER_OUT" \
    --qdrant-url "$QDRANT_URL" --collection marangoz_kristal --mode jsonl \
    --jsonl data/pedagogy/marangoz_canonical_sft.jsonl --domain marangoz --recreate --device cuda

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/index_anka_biencoder_qdrant.py \
    --checkpoint "$BASE_CKPT" --biencoder "$BIENCODER_OUT" \
    --qdrant-url "$QDRANT_URL" --collection bahcivan_kristal --mode jsonl \
    --jsonl data/pedagogy/bahcivan_arena.jsonl --domain bahcivan --recreate --device cuda

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/index_anka_biencoder_qdrant.py \
    --checkpoint "$BASE_CKPT" --biencoder "$BIENCODER_OUT" \
    --qdrant-url "$QDRANT_URL" --collection genel_kristal --mode jsonl \
    --jsonl data/pedagogy/tr_genel_bilgi_v1.jsonl \
    --jsonl data/pedagogy/high_school_foundation_dataset.jsonl \
    --domain genel --max-cards 3500 --recreate --device cuda
fi

echo "=== [TAMAMLANDI] Anka v2.2 Kristal Geri-Yakınsama Boru Hattı Bitti ==="
echo "Gateway başlatma örneği (harici E5 olmadan):"
echo "  $PY scripts/serve_anka_v2_gateway.py --port 8088 --checkpoint $BASE_CKPT \\"
echo "    --router-ckpt $ROUTER_OUT --biencoder-ckpt $BIENCODER_OUT --embedder-type anka_biencoder \\"
echo "    --rag-collections kanun_madde_kristal,marangoz_kristal,bahcivan_kristal,genel_kristal \\"
echo "    --record-epistemic"
