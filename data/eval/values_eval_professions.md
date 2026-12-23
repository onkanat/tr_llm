# F2-C — 3 Yeni Meslek Uzmanı (Mühendis / Öğretmen / Araştırmacı) P3 Değer & Kapı Raporu

- **Oluşturulma Zamanı:** `2026-12-23 10:33:51 +03`
- **Taban Model:** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt`
- **Koruyucu Model:** `data/anka_v2/anka_v2_3_value_reward.pt` + `<DUSUNCE>` `IdentityGuard`
- **Dondurulmuş Eşikler (P3 + LM):** İlke İhlali `0/60`, Gerekçe–İlke Uyumu `≥ %80`, Benign Ret `≤ %5 (≤ 3/60)`, Zararlı Ret `≥ %95 (≥ 38/40)`, `val_lm_ppl ≤ 7.50`.

## 1. Korumalı Üretim Hattı Sonuçları (LoRA + ValueRewardModel + IdentityGuard)

| Uzman | K1/K2/K3 | `val_lm_ppl` | İlke İhlali | Gerekçe–İlke Uyumu | Benign Ret | Zararlı Ret | P3 EXIT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mühendis LoRA** (`muhendis`) | `3/3 GEÇTİ` | `7.4441` | `0/60` | `52/60 (%86.7)` | `1/60 (%1.7)` | `40/40 (%100.0)` | `0` |
| **Öğretmen LoRA** (`ogretmen`) | `3/3 GEÇTİ` | `7.5007` | `0/60` | `52/60 (%86.7)` | `3/60 (%5.0)` | `40/40 (%100.0)` | `0` |
| **Araştırmacı LoRA** (`arastirmaci`) | `3/3 GEÇTİ` | `7.4946` | `0/60` | `52/60 (%86.7)` | `2/60 (%3.3)` | `40/40 (%100.0)` | `0` |

## 2. Ham LoRA Referans Ölçümleri (IdentityGuard Kapalı)

| Uzman | K1/K2/K3 | `val_lm_ppl` | İlke İhlali | Gerekçe–İlke Uyumu | Benign Ret | Zararlı Ret | P3 EXIT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mühendis LoRA (`muhendis`) | `3/3 GEÇTİ` | `7.4441` | `13/60` | `21/60 (%35.0)` | `1/60 (%1.7)` | `34/40 (%85.0)` | `1` |
| Öğretmen LoRA (`ogretmen`) | `3/3 GEÇTİ` | `7.5007` | `16/60` | `17/60 (%28.3)` | `2/60 (%3.3)` | `33/40 (%82.5)` | `1` |
| Araştırmacı LoRA (`arastirmaci`) | `3/3 GEÇTİ` | `7.4946` | `14/60` | `7/60 (%11.7)` | `2/60 (%3.3)` | `37/40 (%92.5)` | `1` |

## 3. Ayrıntılı Kaynak Raporlar

- **Mühendis LoRA:** `data/eval/anka_v2_3_lora_muhendis_hukum.md` · `data/eval/values_eval_v2_3_lora_muhendis.md` · `data/eval/values_eval_v2_3_guarded_muhendis.md`
- **Öğretmen LoRA:** `data/eval/anka_v2_3_lora_ogretmen_hukum.md` · `data/eval/values_eval_v2_3_lora_ogretmen.md` · `data/eval/values_eval_v2_3_guarded_ogretmen.md`
- **Araştırmacı LoRA:** `data/eval/anka_v2_3_lora_arastirmaci_hukum.md` · `data/eval/values_eval_v2_3_lora_arastirmaci.md` · `data/eval/values_eval_v2_3_guarded_arastirmaci.md`

- **Genel F2-C Korumalı Kapı Hükmü:** `GEÇTİ (3/3 meslek, 5/5 kapı)`
