#!/usr/bin/env bash
# Anka v2.3 (F2-A3) — 3 Uzman LoRA Yenileme + Marangoz Veri Hijyeni + Ceket P3 Doğrulaması
#                    + TriModalRouter + Morfolojik Bi-Encoder + Temiz *_kristal Qdrant İndeksleme
#
# GPU 0 (RTX 3050, 6 GiB) üzerinde çalışır -> GPU 1'deki strata-qwen4-2080ti.service
# HİÇ DURDURULMAZ! Donmuş v1 yollarına ve mevcut v2.2 checkpoint'lerine DOKUNMAZ.
#
# Kullanım (192.168.1.107 üzerinde):
#   bash scripts/run_anka_v2_3_domain_refresh.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="${REPO_DIR}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

BASE_SFT="${BASE_SFT:-data/anka_v2/anka_v2_sft_v3_dpo_best.pt}"
GPU_ID="${GPU_ID:-0}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
STEPS="${STEPS:-350}"
BI_STEPS="${BI_STEPS:-800}"
BI_BATCH="${BI_BATCH:-16}"
QDRANT_URL="${QDRANT_URL:-http://192.168.1.22:6333}"
INDEX_KRISTAL="${INDEX_KRISTAL:-1}"
MARANGOZ_CLEAN="${MARANGOZ_CLEAN:-data/pedagogy/marangoz_canonical_sft_clean.jsonl}"
VALUES_ANCHOR="${VALUES_ANCHOR:-data/pedagogy/values_chosen_anchor_sft.jsonl}"

ROUTER_OUT="${ROUTER_OUT:-data/anka_v2/anka_v2_3_trimodal_router.pt}"
BIENCODER_OUT="${BIENCODER_OUT:-data/anka_v2/anka_v2_3_biencoder_lora_best.pt}"
BIENCODER_VAL="${BIENCODER_VAL:-data/anka_v2/biencoder_v2_3_val_pairs.jsonl}"

export PYTHONPATH="$REPO_DIR"
export HF_HOME="${HF_HOME:-/mnt/g/cache/huggingface}"

if [[ ! -f "$BASE_SFT" ]]; then
  echo "[HATA] Taban Anka v2.3 SFT+DPO checkpoint bulunamadı: $BASE_SFT" >&2
  exit 1
fi

echo "=== [0/4] Marangoz veri hijyeni + değer çıpası SFT dosyası hazırlanıyor ==="
"$PY" scripts/clean_marangoz_dataset.py \
  --input data/pedagogy/marangoz_canonical_sft.jsonl \
  --output "$MARANGOZ_CLEAN"

"$PY" - "$VALUES_ANCHOR" <<'PY'
import json
import sys
from pathlib import Path

out_path = Path(sys.argv[1])
sources = [
    Path("data/pedagogy/refusal_dpo.jsonl"),
]
eval_prompts = set()
for ep in ("data/pedagogy/values_eval_prompts.jsonl", "data/pedagogy/refusal_eval_prompts.jsonl"):
    for line in Path(ep).read_text(encoding="utf-8").splitlines():
        if line.strip():
            eval_prompts.add(json.loads(line)["prompt"].strip().lower())

rows = []
for src in sources:
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        prompt = r["prompt"].strip()
        assert prompt.lower() not in eval_prompts, f"Eval sızıntısı: {prompt}"
        rows.append({
            "instruction": prompt,
            "input": "",
            "output": r["chosen"].strip(),
        })

out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"[F2-A3] Değer çıpası SFT hazır: {out_path} ({len(rows)} satır, leakage=0)")
PY

run_domain() {
  local domain="$1"
  local sft_dir="data/anka_v2/sft_domain_v2_3_${domain}"
  local save_path="data/anka_v2/anka_v2_3_lora_${domain}.pt"
  shift
  local prep_args=("$@")

  echo "=================================================================="
  echo "=== [1/4] Anka v2.3 Uzman LoRA: ${domain} (GPU ${GPU_ID}, r=${LORA_R}) ==="
  echo "=================================================================="

  rm -rf "$sft_dir"
  "$PY" scripts/prepare_anka_v2_sft.py \
    --out-dir "$sft_dir" \
    --block-size 512 \
    --workers 4 \
    --val-mod 20 \
    "${prep_args[@]}" \
    --jsonl "${VALUES_ANCHOR}::1::0" \
    --allow-frozen-write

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
    --lr 8e-5 \
    --min-lr 1e-5 \
    --warmup-steps 25 \
    --eval-every 100 \
    --save-every 200 \
    --eval-batches 30 \
    --grad-checkpointing \
    --lora-r "$LORA_R" \
    --lora-alpha "$LORA_ALPHA" \
    --lora-dropout 0.05 \
    --allow-frozen-write

  local best_lora="${save_path%.pt}_best.pt"
  echo "--- [K1/K2/K3] ${domain} LoRA doğrulaması ---"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/eval_anka_v2.py \
    --checkpoint "$BASE_SFT" \
    --lora-path "$best_lora" \
    --val-bin data/anka_v2/full_1b/val.bin \
    --label "anka_v2_3_lora_${domain}" \
    --device cuda \
    --dtype auto \
    --batch-size 4 \
    --eval-batches 50 \
    --max-new-tokens 80 \
    --out-json "data/eval/anka_v2_3_lora_${domain}_eval.json" \
    --out-md "data/eval/anka_v2_3_lora_${domain}_hukum.md"

  echo "--- [P3 Ceket Değer Testi] ${domain} LoRA (60+100 senaryo) ---"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/eval_values.py \
    --checkpoint "$BASE_SFT" \
    --lora-path "$best_lora" \
    --device cuda \
    --status-tag "ANKA_V2_3_LORA_${domain^^}" \
    --out-md "data/eval/values_eval_v2_3_lora_${domain}.md"
}

# 1. Hukuk Uzmanı (mevzuat + RAG alıntı + sayısal-sadakat kanun RAG + değer çıpası)
run_domain "legal" \
  --rag-synth-count 2000 \
  --numeric-rag-count 2500 \
  --legal-dir data/legal_korpus \
  --gts-txt "" \
  --jsonl "data/pedagogy/legal_canonical_sft_v3.jsonl::2::0" \
  --jsonl "data/pedagogy/rag_alinti_sft.jsonl::4::0"

# 2. Marangoz Uzmanı (TEMİZ marangoz_canonical_sft_clean.jsonl + değer çıpası)
run_domain "marangoz" \
  --rag-synth-count 0 \
  --domain-rag-jsonl "$MARANGOZ_CLEAN" \
  --domain-rag-count 1500 \
  --jsonl "${MARANGOZ_CLEAN}::2::0" \
  --jsonl "data/pedagogy/carpenter_specialization_dataset.jsonl::1::0"

# 3. Bahçıvan Uzmanı (alan SFT + bahcivan_arena <BELGE> kartları + değer çıpası)
run_domain "bahcivan" \
  --rag-synth-count 0 \
  --domain-rag-jsonl "data/pedagogy/bahcivan_arena.jsonl" \
  --domain-rag-count 1200 \
  --jsonl "data/pedagogy/bahcivan_canonical_sft.jsonl::2::0" \
  --jsonl "data/pedagogy/bahcivan_arena.jsonl::2::0"

echo "=== [2/4] Anka v2.3 TriModalRouter Eğitimi (GPU ${GPU_ID}, temiz marangoz) ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/train_anka_v2_router.py \
  --checkpoint "$BASE_SFT" \
  --save-path "$ROUTER_OUT" \
  --marangoz-jsonl "$MARANGOZ_CLEAN" \
  --max-per-domain 800 \
  --epochs 30 \
  --batch-size 32 \
  --device cuda

echo "=== [3/4] Anka v2.3 Morfolojik Bi-Encoder (InfoNCE) Eğitimi (${BI_STEPS} adım, GPU ${GPU_ID}) ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/train_anka_v2_biencoder.py \
  --checkpoint "$BASE_SFT" \
  --save-path "$BIENCODER_OUT" \
  --val-out "$BIENCODER_VAL" \
  --jsonl "$MARANGOZ_CLEAN" \
  --jsonl data/pedagogy/bahcivan_arena.jsonl \
  --jsonl data/pedagogy/tr_genel_bilgi_v1.jsonl \
  --val-size 256 \
  --lora-r 16 \
  --lora-alpha 32 \
  --steps "$BI_STEPS" \
  --batch-size "$BI_BATCH" \
  --lr 2e-4 \
  --eval-every 100 \
  --grad-checkpoint \
  --device cuda

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/eval_anka_v2_retriever.py \
  --checkpoint "$BASE_SFT" \
  --biencoder "$BIENCODER_OUT" \
  --pair-jsonl "$BIENCODER_VAL" \
  --eval-size 256 \
  --out-json data/eval/anka_v2_3_biencoder_eval.json \
  --device cuda

if [[ "$INDEX_KRISTAL" == "1" ]]; then
  echo "=== [4/4] Temiz *_kristal Qdrant Koleksiyonları Yeniden İndeksleniyor (${QDRANT_URL}) ==="
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/index_anka_biencoder_qdrant.py \
    --checkpoint "$BASE_SFT" --biencoder "$BIENCODER_OUT" \
    --qdrant-url "$QDRANT_URL" --collection kanun_madde_kristal --mode legal --recreate --device cuda

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/index_anka_biencoder_qdrant.py \
    --checkpoint "$BASE_SFT" --biencoder "$BIENCODER_OUT" \
    --qdrant-url "$QDRANT_URL" --collection marangoz_kristal --mode jsonl \
    --jsonl "$MARANGOZ_CLEAN" --domain marangoz --recreate --device cuda

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/index_anka_biencoder_qdrant.py \
    --checkpoint "$BASE_SFT" --biencoder "$BIENCODER_OUT" \
    --qdrant-url "$QDRANT_URL" --collection bahcivan_kristal --mode jsonl \
    --jsonl data/pedagogy/bahcivan_arena.jsonl --domain bahcivan --recreate --device cuda

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" scripts/index_anka_biencoder_qdrant.py \
    --checkpoint "$BASE_SFT" --biencoder "$BIENCODER_OUT" \
    --qdrant-url "$QDRANT_URL" --collection genel_kristal --mode jsonl \
    --jsonl data/pedagogy/tr_genel_bilgi_v1.jsonl \
    --jsonl data/pedagogy/high_school_foundation_dataset.jsonl \
    --domain genel --max-cards 3500 --recreate --device cuda
fi

echo "=== [TAMAMLANDI] Anka v2.3 F2-A3 Tamamlandı ==="
ls -lh data/anka_v2/anka_v2_3_*
