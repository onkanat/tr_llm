#!/usr/bin/env bash
set -euo pipefail

cd /root/Git/tr_llm
mkdir -p data/anka_v2/full_1b

echo "=== [STAGE 1] 1B KORPUS DERLEME (CPU, strata calisiyor) $(date -Is) ==="
.venv/bin/python -u scripts/prepare_anka_v2_corpus.py \
  --wiki-parquet-glob "/mnt/g/veri/egitim/wikipedia_tr/20231101.tr/*.parquet" \
  --gts-txt "data/kulliyat_v2/gts_definitions.txt" \
  --extra-txt-glob "data/legal_korpus/*.txt" \
  --parquet-glob "/mnt/g/veri/egitim/paket2/tekil-final/*.parquet" \
  --max-docs-per-file 25000 \
  --out-dir "data/anka_v2/full_1b" \
  --target-tokens 1000000000 \
  --val-tokens 5000000 \
  --val-mod 160 \
  --block-size 512 \
  --copy-ratio 0.25 \
  --workers 12 \
  --batch-docs 400 \
  --zero-oov-lower \
  --spam-filter \
  --allow-frozen-write

echo "=== [STAGE 2] KORPUS FAIL-CLOSED DOGRULAMA $(date -Is) ==="
.venv/bin/python - <<'PY'
import json
with open("data/anka_v2/full_1b/train.bin.meta.json", encoding="utf-8") as f:
    m = json.load(f)
assert m["val_leakage"] == 0, f"val_leakage != 0: {m['val_leakage']}"
assert m["totals"]["train_tokens"] >= 950_000_000, f"train_tokens dusuk: {m['totals']['train_tokens']}"
assert m["totals"]["val_tokens"] >= 4_500_000, f"val_tokens dusuk: {m['totals']['val_tokens']}"
assert m["unk_ratio"] < 0.005, f"unk_ratio yuksek: {m['unk_ratio']}"
assert m["copy_token_share"] >= 0.04, f"copy_token_share dusuk: {m['copy_token_share']}"
print(
    "STAGE 2 OK:",
    m["totals"]["train_tokens"], "train |",
    m["totals"]["val_tokens"], "val | UNK:", m["unk_ratio"],
    "| copy:", m["copy_token_share"], "| sources:", m["sources_count"],
)
PY

echo "=== [STAGE 3] RTX 2080 Ti 1B ON-EGITIM (30.500 ADIM) $(date -Is) ==="
cleanup() {
  echo "=== [TRAP] strata-qwen4-2080ti.service geri baslatiliyor $(date -Is) ==="
  systemctl start strata-qwen4-2080ti.service || true
}
trap cleanup EXIT

systemctl stop strata-qwen4-2080ti.service
sleep 3
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u scripts/train_anka_v2.py \
  --train-bin data/anka_v2/full_1b/train.bin \
  --val-bin data/anka_v2/full_1b/val.bin \
  --save-path data/anka_v2/anka_v2_1b.pt \
  --device cuda:0 --dtype auto --allow-frozen-write \
  --batch 8 --accum 8 --steps 30500 --warmup 500 \
  --peak-lr 3e-4 --min-lr 3e-5 \
  --eval-every 1000 --eval-batches 30 \
  --probe-every 2000 --save-every 2000 --log-every 50

echo "=== [TAMAMLANDI] ANKA v2 1B ON-EGITIM BITTI $(date -Is) ==="
