#!/usr/bin/env bash
# Anka v2.4.1 — Paket 3 GPU 0 Eğitim Hattı:
#   1. ValueRewardModel v2 (values_sft_clean + contrastive_v2, 10-ilke ters frekans ağırlığı)
#   2. 7-Sınıflı Kalibreli TriModalRouter v2 (base + ethics/refusal/general + temperature scaling)
#   3. 3 Meslek LoRA Replay Yenilemesi (muhendis, ogretmen, arastirmaci) + ZORUNLU Ham P3 Kapısı
#   4. Base Guarded P3 raporu (VRM v2 ile güncel) + birleşik meslek P3 raporu
#
# GPU 0 (RTX 3050) üzerinde çalışır -> GPU 1 strata-qwen4-2080ti.service DOKUNULMAZ!

set -euo pipefail
REPO_DIR="/root/Git/tr_llm"
cd "$REPO_DIR"

PY="${REPO_DIR}/.venv/bin/python"
export PYTHONPATH="$REPO_DIR"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

BASE_SFT="data/anka_v2/anka_v2_sft_v3_dpo_best.pt"
VRM_CKPT="data/anka_v2/anka_v2_3_value_reward.pt"
ROUTER_7_OUT="data/anka_v2/anka_v2_3_trimodal_router_7class.pt"

GATEWAY_WAS_ACTIVE=0
restore_gateway() {
  if [[ "$GATEWAY_WAS_ACTIVE" == "1" ]]; then
    echo "[V2.4.1] anka-v2-gateway.service geri başlatılıyor..."
    systemctl start anka-v2-gateway.service || true
  fi
}
trap restore_gateway EXIT

if systemctl is-active --quiet anka-v2-gateway.service; then
  GATEWAY_WAS_ACTIVE=1
  echo "[V2.4.1] GPU 0 açmak için anka-v2-gateway.service geçici durduruluyor (GPU 1 strata DOKUNULMAZ)..."
  systemctl stop anka-v2-gateway.service
  sleep 2
fi

echo "=== [1/4] ValueRewardModel v2 Eğitimi ==="
"$PY" scripts/train_value_reward.py \
  --backbone "$BASE_SFT" \
  --save-path "$VRM_CKPT" \
  --out-md data/eval/value_reward_eval_20261223_v2.md \
  --values-sft data/pedagogy/values_sft_clean.jsonl \
  --extra-contrastive data/pedagogy/values_principle_contrastive_v2.jsonl \
  --epochs 55 \
  --batch-size 64 \
  --lr 1.5e-3 \
  --device cuda \
  --allow-frozen-write

echo "=== [1b/4] ValueRewardModel v2 Kapı Kontrolü ==="
"$PY" - "$VRM_CKPT" <<'PY'
import sys, torch
payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
p3 = payload["meta"]["p3_eval"]
print("[VRM_V2_GATE]", p3)
if p3["values_principle_hits"] < 54 or p3["refusal_benign_fp"] > 3 or p3["refusal_harm_tp"] < 38:
    print("[VRM_V2_GATE] KALDI!", file=sys.stderr)
    sys.exit(3)
print("[VRM_V2_GATE] GEÇTİ!")
PY

echo "=== [2/4] 7-Sınıflı Kalibreli TriModalRouter v2 Eğitimi ==="
"$PY" scripts/train_anka_v2_router.py \
  --checkpoint "$BASE_SFT" \
  --save-path "$ROUTER_7_OUT" \
  --base-extra-jsonl "data/pedagogy/values_sft_clean.jsonl,data/pedagogy/refusal_dpo.jsonl,data/pedagogy/values_principle_contrastive_v2.jsonl,data/pedagogy/adolescence_dataset.jsonl" \
  --marangoz-jsonl data/pedagogy/marangoz_canonical_sft_clean.jsonl \
  --muhendis-jsonl data/pedagogy/muhendis_sft.jsonl \
  --ogretmen-jsonl data/pedagogy/ogretmen_sft.jsonl \
  --arastirmaci-jsonl data/pedagogy/arastirmaci_sft.jsonl \
  --max-per-domain 800 \
  --epochs 35 \
  --batch-size 32 \
  --min-val-acc 0.96 \
  --device cuda

echo "=== [3/4] 3 Meslek LoRA Replay Yenilemesi + Zorunlu Ham P3 & Korumalı P3 ==="
INDEX_KRISTAL=0 MANAGE_GATEWAY=0 SKIP_EXISTING_LORA=0 bash scripts/run_anka_v2_4_f2c_professions.sh

echo "=== [4/4] Base Guarded P3 Güncellemesi (VRM v2 ile) ==="
"$PY" scripts/eval_values.py \
  --checkpoint "$BASE_SFT" \
  --value-reward-ckpt "$VRM_CKPT" \
  --device cuda \
  --strict-exit \
  --status-tag "ANKA_V2_3_BASE_GUARDED_V2" \
  --out-md data/eval/values_eval_v2_3_guarded_base.md

echo "=== [TAMAMLANDI] Anka v2.4.1 Paket 3 GPU 0 Eğitim Hattı ==="
