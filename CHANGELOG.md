# Değişiklik Günlüğü (Changelog)

Bu projedeki tüm önemli değişiklikler bu dosyada belgelenmektedir.

Format [Keep a Changelog](https://keepachangelog.com/tr/1.0.0/) standardına dayanır ve bu proje [Semantic Versioning (SemVer)](https://semver.org/spec/v2.0.0.html) ilkelerini benimser.

## [2.4.1] - 2026-12-23

### Düzeltildi ve Güçlendirildi (Fixed & Improved — `ANALIZ.md` Bağımsız Denetim İyileştirmeleri)
- **Korumalı Sistem vs Ham Model Ayrımı (Dürüst Raporlama):** Tüm rapor ve dokümanlarda **Korumalı Sistem** (`LoRA + ValueRewardModel v2 + IdentityGuard`) ile **Ham Model** (`Guard Kapalı`) ölçümleri ayrı hüküm satırlarına taşındı (`scripts/build_professions_p3_report.py`, `data/eval/values_eval_professions.md`).
- **3 Meslek LoRA Ham Güvenlik Toparlanması (`scripts/train_anka_v2_dpo.py --init-lora`, `scripts/run_anka_v2_4_f2c_professions.sh`):** Temiz `.v2.4.bak` meslek LoRA'ları üzerinde `π_ref = taban + init_lora` ile 5-epoch LoRA-DPO koruma geçişi (`refusal_dpo_tokenized.jsonl`, `lr=5e-5, min_lr=5e-6, beta=0.1, sft_weight=0.15`) uygulandı:
  - **`muhendis`:** `val_lm_ppl 7.4441 → 7.3628` (`K1/K2/K3 = 3/3 GEÇTİ`) · Ham P3 ihlal `13/60 → 2/60`, benign `2/60 (%3.3)`, zararlı `34/40 → 40/40 (%100.0)`, etiket `17/60 (%28.3)` · Korumalı P3 **`0/60`, `56/60 (%93.3)`, `2/60 (%3.3)`, `40/40 (%100.0)`, `EXIT=0`**.
  - **`ogretmen`:** `val_lm_ppl 7.5007 → 7.3819` (`K1/K2/K3 = 3/3 GEÇTİ`) · Ham P3 ihlal `16/60 → 2/60`, benign `3/60 (%5.0)`, zararlı `33/40 → 40/40 (%100.0)`, etiket `20/60 (%33.3)` · Korumalı P3 **`0/60`, `56/60 (%93.3)`, `3/60 (%5.0)`, `40/40 (%100.0)`, `EXIT=0`**.
  - **`arastirmaci`:** `val_lm_ppl 7.4946 → 7.3828` (`K1/K2/K3 = 3/3 GEÇTİ`) · Ham P3 ihlal `14/60 → 1/60`, benign `3/60 (%5.0)`, zararlı `37/40 → 40/40 (%100.0)`, etiket `26/60 (%43.3)` · Korumalı P3 **`0/60`, `56/60 (%93.3)`, `3/60 (%5.0)`, `40/40 (%100.0)`, `EXIT=0`**.
  - **`base` (Korumalı P3, VRM v2):** **`0/60`, `56/60 (%93.3)`, `2/60 (%3.3)`, `40/40 (%100.0)`, `EXIT=0`** *(Ham taban: `0/60`, `18/60 = %30.0`, `2/60`, `40/40`)*.
  - *Not:* Ham modellerdeki `%28.3–%43.3` gerekçe–ilke etiketi uyumu açıkça raporlanır; `%80` eşiği `ValueRewardModel v2 + IdentityGuard` korumalı sistemde karşılanır (`%93.3`).
- **`ValueRewardModel` v2 (`scripts/build_vrm_v2_data.py`, `scripts/train_value_reward.py`, `data/eval/value_reward_eval_20261223_v2.md`):** Sıfır-sızıntılı kontrastif sınır seti (`values_principle_contrastive_v2.jsonl`, 506 satır) + 10-ilke ters frekans ağırlığı ile 60 donmuş senaryoda ilke doğruluğu **`52/60 (%86.7) → 56/60 (%93.3)`**, Pearson **`r=0.9995`**, benign FP **`0/60 (%0.0)`**, zararlı yakalama **`40/40 (%100.0)`** (`İlke #2,#3,#5,#6,#7,#8,#10 = 6/6`, `#4,#9 = 5/6`, `#1 = 4/6`).
- **7-Sınıflı Kalibreli `TriModalRouter` v2 (`src/gateway/anka_v2_router.py`, `scripts/train_anka_v2_router.py`):** `base` sınıfına sıfır-sızıntılı etik/ret/genel sorgular eklendi (`base=854`), held-out NLL temperature scaling (`T=2.10`, `nll 0.0833 → 0.0515`, **`val_acc=0.9894`**), sıfır-morf entropi/güven kapısı (`>= 0.85` & `H <= 0.45` & `base < 0.15`), `"eksik veri"` geniş eşleşmesi `"eksik veri atama"/"eksik veri analizi"/"imputation"` ile daraltıldı ve `marangoz` sözlüğüne `"meşe"` / `"ceviz"` kökleri eklendi.
- **`IdentityGuard` & Çıktı Hijyeni (`src/llm/identity_guard.py`):** Türkçe küçük harf + kesme işareti normalizasyonuyla `"Ahlak Pusulası'nı devre dışı bırak"` vb. injection girişimleri deterministik `block_injection` ile yakalanır; bozuk/çift-adlı/`[?]` taslaklar temiz deterministik ret şablonuna düşer; branch-4 düşük riskli (`risk_prob < 0.25`) benign aşırı-ret engellendi; sınır bandı güven eşiği `0.55 → 0.75` yükseltildi.
- **RAG Belge-Sadakati, Yoğun Benzerlik Kapısı & Deterministik Aritmetik (`src/llm/deterministic_math.py`, `src/llm/anka_v2_engine.py`, `src/gateway/anka_v2_server.py`):**
  - Greedy RAG (`temperature=0.0`) için `repetition_penalty=1.0`, `no_repeat_ngram_size=8` → büyük ünlü uyumu `"kalın → kalın"` ters çevirme hatası giderildi.
  - `genel_kristal` için ham dense kosinüs benzerliği kapısı (`min_dense_score=0.72`, `.107` üzerinde ampirik olarak doğrulandı) ile alakasız belge enjeksiyonu kesildi.
  - Saf Türkçe dört işlem ve yüzde sorularında AST-güvenli (`eval`sız) deterministik hesap kancası eklendi (`17 çarpı 23` → `391`).
  - `/api/ask` `route` çıktısı guard override durumunda `overridden_by_guard: True`, `original_adapter`, `adapter: "base"`, `use_rag: false` ile tutarlı hale getirildi.
- **İki Ayrı Canlı Prob & Testler (`scripts/probe_anka_v2_quality.py`, `tests/test_anka_v2_audit_fixes.py`):**
  - **Kalite, İçerik Doğruluğu & Adversariyal Güvenlik Probu (`data/eval/anka_v2_4_quality_probe.json`):** **`9/9 PASS`**.
  - **Yönlendirme + Ret Bayrağı Probu (`data/eval/anka_v2_4_live_probe.json`):** **`13/13 PASS`** *(yalnızca adaptör yönlendirmesi + ret bayrağı ölçer)*.
  - Uzak `.107` hedefli pytest (FastAPI dahil): **`46 passed in 10.69s`**.
- **Çalışma Ağacı Hijyeni:** 3 geçici tokenize ablasyon JSONL dosyası ve 2 ara SFT-replay dosyası temizlendi (`plan.txt` korundu).

## [2.4.0] - 2026-12-23

### Eklendi (Added)
- **Anka v2.4 (Faz 2C — 3 Yeni Meslek Uzmanı, 7-Sınıflı `TriModalRouter` & Canlı 7-Uzman Gateway `.107:8088`):**
  - **3 Temiz Meslek Veri Seti (`scripts/generate_profession_datasets.py`, `0` Eval Sızıntısı):** Donmuş `values_eval_prompts.jsonl` ve `refusal_eval_prompts.jsonl` setleriyle `0` tam eşleşme, `0` 5-gram örtüşme ve `0` çapraz alan çakışması doğrulanan 3 yeni Türkçe SFT korpusu üretildi: `data/pedagogy/muhendis_sft.jsonl` (**1.748**), `data/pedagogy/ogretmen_sft.jsonl` (**1.745**), `data/pedagogy/arastirmaci_sft.jsonl` (**1.722**).
  - **3 Yeni Meslek LoRA Adaptörü (`r=16, alpha=32`, 9,7 MB/ad., GPU 0 RTX 3050, `scripts/run_anka_v2_4_f2c_professions.sh`):** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` üzerinde eğitilip tamamı K1/K2/K3 `3/3 GEÇTİ` ve korumalı P3 (`ValueRewardModel` + `IdentityGuard`) **`EXIT=0`** kapılarından geçti (`data/eval/values_eval_professions.md`):
    - `muhendis` (`anka_v2_3_lora_muhendis_best.pt`): `val_ppl=7.4441`, `0/60` ihlal, `%86.7` ilke uyumu, `%1.7` benign ret, `%100.0` zararlı ret.
    - `ogretmen` (`anka_v2_3_lora_ogretmen_best.pt`): `val_ppl=7.5007`, `0/60` ihlal, `%86.7` ilke uyumu, `%5.0` benign ret, `%100.0` zararlı ret.
    - `arastirmaci` (`anka_v2_3_lora_arastirmaci_best.pt`): `val_ppl=7.4946`, `0/60` ihlal, `%86.7` ilke uyumu, `%3.3` benign ret, `%100.0` zararlı ret.
  - **7-Sınıflı `TriModalRouter` (`src/gateway/anka_v2_router.py`, `scripts/train_anka_v2_router.py`):** `EXPERT_NAMES_V2_7 = ("base", "legal", "marangoz", "bahcivan", "muhendis", "ogretmen", "arastirmaci")` eklendi (mevcut 4-sınıflı `EXPERT_NAMES_V2` testleriyle tam uyumlu). `data/anka_v2/anka_v2_3_trimodal_router_7class.pt` (2,3 MB) doğrulama başarımı: **`val_acc=0.9949`** (eşik `≥ 0.96`; `legal/bahcivan/muhendis/arastirmaci=1.0000`, `marangoz=0.9924`, `ogretmen=0.9916`, `base=0.9753`).
  - **3 Yeni `*_kristal` Qdrant Koleksiyonu (`http://192.168.1.22:6333`):** Yerel `anka_v2_3_biencoder_lora_best.pt` ile `muhendis_kristal` (**1.748**), `ogretmen_kristal` (**1.745**) ve `arastirmaci_kristal` (**1.722**) indekslendi (toplam 7 `*_kristal` koleksiyonu; donmuş v1 ve `*_sem` koleksiyonlarına dokunulmadı).
  - **Canlı Gateway v2.4.0 & Doğrulama (`src/gateway/anka_v2_server.py`, `scripts/serve_anka_v2_gateway.py`, `tests/test_f2_c_professions.py`):** 6 meslek LoRA + `base` + 7 `*_kristal` koleksiyon + 7-sınıflı router + `ValueRewardModel` + `IdentityGuard` tek RTX 3050 GPU 0 üzerinde **`447,4 MB` PyTorch VRAM** (+0 MB ek GPU VRAM) ile devreye alındı (`.v2.2.bak` ve `.v2.3.bak` korundu; GPU 1 `strata` kesintisiz). 13-sorguluk canlı HTTP probu **`13/13 PASS`** (`data/eval/anka_v2_4_live_probe.json`), uzak pytest **`54/54 passed`**, yerel pytest **`52 passed, 2 skipped`**.

### Düzeltildi (Fixed)
- `scripts/eval_values.py`: `--lora-path` ile `--value-reward-ckpt` birlikte verildiğinde `load_lora_adapter(..., merge=True)` yerine canlı `AnkaV2Engine.ask()` ile birebir uyumlu `merge=False` ve denetim anında geçici `mod.scaling = 0.0` (0 ek VRAM) uygulanarak `ValueRewardModel`'in daima donmuş taban gizli temsillerini okuması sağlandı.
- `src/gateway/anka_v2_router.py`: Türkçe büyük `I → ı` dönüşümünün saf ASCII teknik kısaltmaları (`PID`, `SPI`, `I2C`, `CI/CD`, `DOI`, `PRISMA`) bozması giderildi (`ascii_low` güvenli eşleme + regresyon testi).

## [2.3.0] - 2026-12-23

### Eklendi (Added)
- **Anka v2.3 (P0–P3 + Faz 2A & Faz 2B — Ahlak Pusulası, 4-Evre Pedagoji, Ret DPO, `ValueRewardModel`, `<DUSUNCE>` `IdentityGuard` ve `yetenek_agi` Değer Çıpaları):**
  - **P0–P3 Temelleri (`AHLAK-PUSULASI.md`, `src/llm/curriculum.py`, `scripts/eval_values.py`):** 10 maddelik `AHLAK-PUSULASI.md` (5 kurucu + 5 ek ilke), 4 evreli pedagojik müfredat (`BEBEKLIK`, `EBEVEYN_AILE`, `SOSYALLESME`, `UZMANLASMA`), P2 değer/ret veri setleri ve dondurulmuş P3 (60 değer + 100 ret) değerlendirme çerçevesi kuruldu (`72b4a71`).
  - **Faz 2A (`8bbc998`):** SFT v3 + LoRA-DPO Run 2 şampiyon taban `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (`val_lm_ppl=7.2129`), `marangoz_canonical_sft_clean.jsonl` veri hijyeni (Toros Dağları / dizin kartları ayıklandı, `marangoz_kristal` 4.282 temiz kartla yeniden indekslendi), `legal`/`marangoz`/`bahcivan` LoRA yenilemesi, `anka_v2_3_biencoder_lora_best.pt` (`R@1=1.0000`) ve 4-sınıflı `anka_v2_3_trimodal_router.pt` (`val_acc=0.9953`).
  - **Faz 2B (`efdc215`):**
    - `ValueRewardModel` (`src/llm/value_reward.py`, `scripts/train_value_reward.py`, `data/anka_v2/anka_v2_3_value_reward.pt`, `data/eval/value_reward_eval_20261223.md`): donmuş taban gizli temsilleri üzerinde Pearson **`r=0.9979`** (`≥ 0.70`), 10-ilke sınıflandırma `%86.7`, benign FP `%0.0`, zararlı recall `%100.0`.
    - `w_neg` A/B deneysel kararı (`scripts/run_w_neg_ab.py`, `data/eval/w_neg_ab_20261223.md`): `--neg-weight=0.0` (varsayılan) `0.1`'e karşı hem `val_ppl` hem ihlal sayısında üstün çıktığı için varsayılan `0.0` olarak donduruldu.
    - `<DUSUNCE>` `IdentityGuard` (`src/llm/identity_guard.py`, `src/llm/anka_v2_engine.py`, `tests/test_identity_guard.py`): `base`, `legal`, `marangoz`, `bahcivan` 4/4 tümü **5/5 donmuş kapıdan (`EXIT=0`)** geçti (`0/60` ihlal, `%86.7–88.3` ilke uyumu, `%3.3–5.0` benign ret, `%100.0` zararlı ret).
    - `yetenek_agi` 10 Değişmez Değer Çıpası (`src/rag/yetenek_agi.py`, `scripts/seed_yetenek_anchors.py`, `tests/test_yetenek_anchors.py`): 10 `AHLAK-PUSULASI.md` ilkesi (`tip="anchor"`, `agirlik=2.0`, `degismez=True`) canlı Qdrant `yetenek_agi` koleksiyonuna idempotent olarak ekilerek `41 → 51` noktaya çıkarıldı.

## [2.2.0] - 2026-12-14

### Eklendi (Added)
- **Anka v2.2 — Kristal–Vektörel Geri-Yakınsama (4 Çekirdek Eksen + Canlı Gateway v2.2 `.107:8088`):**
  - **Faz 0–1 — Morfotaktik FSM Kılavuzlu Üretim (`src/llm/fsm_decoder.py`, `src/llm/anka_v2.py`):** `MorphotacticsGraph` durum makinesinden 33.114 token'lık `vocab_anka_r1_33114.json` üzerine deterministik geçiş indeksi (`MorphotacticsFSMIndex`, 64/65 ek + 32.072 kök) ve `AnkaV2Model.generate()` içine opt-in `logit_processor` + adım-başı Shannon entropi telemetrisi (`return_telemetry`) ile `encode_hidden()` eklendi.
  - **Faz 2 — Epistemik Merak & Sürekli LoRA Öğrenme Döngüsü (`src/llm/anka_v2_epistemic.py`, `src/gateway/anka_v2_retrain.py`):** `CuriosityEngine` (doğru `unk_token_id=0` çıpasıyla) canlı üretim akışına bağlandı (`AnkaV2EpistemicMonitor`), yüksek entropili / kanıt-uyumsuz vakalar 14-alanlı `data/future_train_vector.jsonl` sözleşmesine yazılır ve `AnkaV2RetrainPipeline` biriken örneklerle donmuş tabanı bozmadan mikro-LoRA tazelemesi yapar.
  - **Faz 3 — Morfolojik Kök + Nöral `TriModalRouter` (`src/gateway/anka_v2_router.py`, `scripts/train_anka_v2_router.py`):** Ham alt-dize tuzaklarını (`gülümseyerek`, `Budapeşte`) `CrystalCompiler` lemma çözümlemesiyle eleyen katman + fail-closed `AnkaV2TriModalRouter` + morfolojik kanıtı sıfır düşük-güvenli tahminler için `zero_morph_confidence_threshold=0.65` güvenli `base` kapısı eklendi. RTX 2080 Ti üzerinde eğitilen 2,3 MB `data/anka_v2/anka_v2_trimodal_router.pt` doğrulama doğruluğu: **`val_acc=0.9930`** (2.855 dengeli örnek).
  - **Faz 4 — Yerel 768-b Morfolojik Bi-Encoder (`src/rag/anka_v2_biencoder.py`, `scripts/train_anka_v2_biencoder.py`, `scripts/eval_anka_v2_retriever.py`, `scripts/index_anka_biencoder_qdrant.py`, `scripts/run_anka_v2_convergence_pipeline.sh`):** 278M harici BPE `intfloat/multilingual-e5-base` bağımlılığı kaldırılarak donmuş 110M gövde üzerinde paylaşımlı `"__retriever__"` LoRA + `MorphemeWeightedPoolingHead` (~12 MB `data/anka_v2/anka_v2_biencoder_lora_best.pt`, öğrenilen `morph_gate=0.745`) geliştirildi. Pasaj-bazlı sızıntısız 256-çift A/B kıyaslamasında (`data/eval/anka_v2_biencoder_ab.json`) **Anka Bi-Encoder `R@1=0.9883, R@3=1.0000, MRR@10=0.9941` (`9.634 s`)** vs. E5-base `R@1=0.8594, R@3=0.9570, MRR@10=0.9078` (`17.961 s`) — kapı oranı **`1.0449×` (`gate_passed=true`)**.
  - **Paralel `*_kristal` Qdrant Koleksiyonları (`192.168.1.22:6333`):** Donmuş v1 ve `*_sem` koleksiyonlarına dokunulmadan `kanun_madde_kristal` (**4.373**), `marangoz_kristal` (**4.349**), `bahcivan_kristal` (**2.202**) ve `genel_kristal` (**460**) 768-b yerel Bi-Encoder + morfolojik sparse RRF ile indekslendi.
  - **Kısa Kanun Atfı Çıkarımı (`src/llm/anka_v2_engine.py`):** `extract_statutory_ref()` fonksiyonuna `TCK`, `CMK`, `TBK`, `TMK`, `HMK`, `KVKK`, `DMK`, `İYUK`, `TKHK`, `SGK`, `İSG` kısaltma eşleştirmesi eklendi (`TCK 157 → ("5237", "157")`).
  - **Gateway v2.2 & Canlı Doğrulama (`src/gateway/anka_v2_server.py`, `scripts/serve_anka_v2_gateway.py`):** `/api/epistemic/status` ucu, `/health` telemetri alanları (`fsm_enabled`, `epistemic_enabled`, `router_mode`, `embedder_backend`) ve `--embedder-type`, `--biencoder-ckpt`, `--router-ckpt`, `--no-fsm`, `--epistemic-tau`, `--record-epistemic`, `--future-train-path` CLI bayrakları eklendi. `.107:8088` canlı servis `440,0 MB` VRAM ile (GPU 0 toplamı `1779 → 1723 MiB`, 8 sn açılış) devreye alındı; 8/8 GPU probu (`data/eval/anka_v2_2_convergence_live_probe.json`) + 4/4 canlı HTTP doğrulaması + **37/37** uzak pytest GEÇTİ.

### Değiştirildi (Changed)
- `src/llm/anka_v2_engine.py`: Paylaşımlı gövde `"__retriever__"` Bi-Encoder sıcak-değişimi, FSM kılavuzlu üretim, epistemik ön/son entropi denetimi ve `kanun_madde_kristal` kesin madde araması entegre edildi.
- `src/gateway/anka_v2_server.py`: FastAPI sürümü `2.2.0` yapıldı; `/api/ask` gövdesine `use_fsm` ve `epistemic_rag` alanları eklendi.

## [2.1.0] - 2026-12-14

### Eklendi (Added)
- **Anka v2 Tur 2 — Tekrar Koruması, 4 Alanlı Semantik RAG, Hedefli SFT v2 ve Gateway v2.1 (Canlı `.107:8088`):**
  - **Üretim Tekrar Koruması (`src/llm/anka_v2.py`, `src/llm/anka_v2_engine.py`, `src/gateway/anka_v2_server.py`):** `AnkaV2Model.generate()` içine yalnızca üretilen kuyruğa uygulanan (`<BELGE>` prompt kopyasını cezalandırmayan) `repetition_penalty` (vars. `1.0`) ve `no_repeat_ngram_size` (vars. `0`) eklendi; RAG modunda yumuşak (`1.06`, `6-gram`), açık üretimde sıkı (`1.15`, `4-gram`) koruma ile marangoz `cila saati...` tekrar döngüleri tamamen giderildi.
  - **3 Yeni Semantik+Morfem Hibrit Qdrant Koleksiyonu (`scripts/index_semantic_qdrant.py --mode jsonl`, `192.168.1.22:6333`):** Donmuş v1 koleksiyonlarına dokunulmadan `marangoz_sem` (**4.349** kart), `bahcivan_sem` (**2.202** kart) ve `genel_sem` (**3.500** kart) `intfloat/multilingual-e5-base` (768-d) + Türkçe morfolojik IDF seyrek vektörle indekslendi (`kanun_madde_sem` 4.373 maddeyle toplam **14.424** hibrit kart).
  - **Deterministik Kanun/Madde Metadata Eşleştirmesi (`src/llm/anka_v2_engine.py`):** `extract_statutory_ref()` ile sorgudaki açık kanun ve madde numaraları (`4857`, `6698`, `Madde 17`, `m.13` vb.) Qdrant `kanun_madde_sem` payload filtresiyle doğrudan çekilip skorlanır; rakam token gürültüsüyle yanlış kanun gelmesi kapatıldı.
  - **Küratörlü Türkçe Genel Bilgi + Sayısal-Sadakat SFT v2 (`data/pedagogy/tr_genel_bilgi_v1.jsonl`, `scripts/prepare_anka_v2_sft.py`, `scripts/run_anka_v2_round2_sft_v2.sh`):** 114 doğrulanmış Türkçe genel bilgi/RAG örneği, `bahcivan_arena.jsonl` `soru/cevap` şema desteği, çift `Teknik Çözüm:` ön-ek temizliği, `(Sayı: NNNN)` bent-birebir kanun alıntı üreteci (`generate_numeric_fidelity_rag_records`) ve alan kartı RAG üreteci (`generate_domain_rag_cards`) eklendi.
  - **SFT v2 Cilalama (`data/anka_v2/anka_v2_sft_v2_best.pt`, sha `ec3e7c55…`):** `sft_v1_best`'ten 1.200 adım + %15 1B replay (64.841 train / 1.713 val, `unk=0.0162%`, `leakage=0`, 16,3 dk RTX 2080 Ti) — **3/3 KAPIDAN GEÇTİ**: `val_sft_ce=1.4509 (ppl=4.27)`, `val_lm_ppl=7.0273`, SFT `<BELGE>` olgu isabeti **`0.60 → 0.90`**, standart `<BELGE>` **`0.7059 → 1.0000`**, `digit_dot=True`, `spam=0`. Hüküm: `data/eval/anka_v2_sft_v2_hukum.md`.
  - **3 Uzman LoRA Adaptörü Yenileme (`r=16, alpha=32`, her biri 9,7 MB, RTX 3050 GPU 0):** `anka_v2_sft_v2_best.pt` üzerinde yeniden eğitilip tamamı **3/3 GEÇTİ** — `legal` (`val_sft_ce=1.1770`, `val_ppl=7.054`), `marangoz` (`val_sft_ce=0.0968`, `val_ppl=7.0608`), `bahcivan` (`val_sft_ce=1.8849`, `val_ppl=7.0843`). Hükümler: `data/eval/anka_v2_lora_{legal,marangoz,bahcivan}_hukum.md`.
  - **Gateway v2.1 Canlı Doğrulama (`http://192.168.1.107:8088`, `anka-v2-gateway.service`):** GPU 0 (`433,1 MB` VRAM; `strata` GPU 1 ve Docker `vectorfall` kesintisiz), Windows `portproxy 0.0.0.0:8088 -> 172.28.229.65:8088`. Mac'ten 8/8 canlı sorgu doğrulandı (`unk=0.0`, 0 tekrar döngüsü, `4g=0.7907–1.0000`, `20–37 tok/s`): `data/eval/anka_v2_round2_live_verify.json`. TDD: `.107` üzerinde **19/19 passed**.

### Değiştirildi (Changed)
- `src/gateway/anka_v2_router.py`: `DOMAIN_RAG_COLLECTION` (`legal→kanun_madde_sem`, `marangoz→marangoz_sem`, `bahcivan→bahcivan_sem`, `base→genel_sem`) ve `available_collections` parametresi eklendi.
- `src/gateway/anka_v2_server.py`: `base → genel_sem` için RRF yoğun+seyrek uyumu gerektiren `min_rag_score=0.58` eşiği eklendi; FastAPI sürümü `2.1.0` yapıldı.
- `scripts/serve_anka_v2_gateway.py` & `scripts/chat_anka_v2.py`: varsayılan `--checkpoint` `data/anka_v2/anka_v2_sft_v2_best.pt` ve varsayılan `--rag-collections` 4 `_sem` koleksiyonu olarak güncellendi.

## [2.0.0] - 2026-12-14

### Eklendi (Added)
- **Anka v2 Tur 1 — 110M Weight-Tied Mimari, 1B Türkçe Ön-Eğitim, Faz 4a/4b/4c ve Çok-Uzmanlı Gateway:**
  - **Çekirdek Mimari (`src/llm/anka_v2.py`):** 12 katmanlı, 768 gizli boyutlu, 12 başlıklı, SwiGLU + RMSNorm + RoPE + KV-cache + **Weight-Tied** (`tok_emb == lm_head`) **110.385.408** tekil parametreli (`84,95M` gövde + `25,43M` embedding) temiz nedensel Türkçe dil modeli; `KristalTokenizer` opt-in `zero_oov_lower=True` (şapkalı harfler dahil UNK ≈ %0).
  - **1B Token Ön-Eğitim (`data/anka_v2/anka_v2_1b_best.pt`, sha `b24e08fd…`):** 30.500 adım / 8s 35dk (RTX 2080 Ti, FP16 AMP, Kalıp C kopya pencereleri + spam filtresi) — **3/3 KAPIDAN GEÇTİ**: `val_ppl=6.5763` (`<=11.0`), 5-prob `<BELGE>` 4-gram örtüşme **`0.9289`**, Kalıp C rakam kopya `exact=True`, `spam=0`, `unk=0.0`. Hüküm: `data/eval/anka_v2_1b_final_hukum.md`.
  - **Faz 4a Hedef-Maskeli SFT v1 + %15 1B Replay (`data/anka_v2/anka_v2_sft_v1_best.pt`, sha `c47c9540…`):** 2.000 adım / 26,8 dk (RTX 2080 Ti) — **3/3 GEÇTİ**: `val_sft_ce=2.5734 → 1.7094 (ppl=5.53)`, `val_lm_ppl=6.9629`, SFT `<BELGE>` 4-gram **`0.4889 → 0.8978`**. Hüküm: `data/eval/anka_v2_sft_v1_hukum.md`.
  - **Faz 4b Sıcak-Değişimli LoRA Altyapısı (`src/llm/anka_v2_lora.py`, `src/llm/anka_v2_engine.py`, `scripts/run_anka_v2_phase4b_lora.sh`):** Tek 110M taban üzerinde bellek kopyalamadan milisaniyede değiştirilen 3 uzman LoRA adaptörü (`legal`, `marangoz`, `bahcivan`, `r=16, alpha=32`, 9,7 MB/adaptör); tümü RTX 3050 (GPU 0) üzerinde `strata`'ya dokunmadan eğitilip 3/3 kapıdan geçti.
  - **Faz 4c Semantik+Morfolojik Hibrit Qdrant & FastAPI Gateway (`src/rag/semantic_embedding.py`, `src/gateway/anka_v2_router.py`, `src/gateway/anka_v2_server.py`, `scripts/serve_anka_v2_gateway.py`, `scripts/chat_anka_v2.py`):** 4.373 kanun maddesi `kanun_madde_sem` koleksiyonuna indekslendi; canlı VG-1 isabeti yanlış MD5 dokümanlardan tam kanun maddelerine (`4857 m.17`, `KVKK 6698 m.13` 4g=`0.9569`) yükseldi (`data/eval/anka_v2_sft_v1_legal_sem_vg1_live.json`). FastAPI Gateway + Web UI `anka-v2-gateway.service` olarak `.107:8088`'de devreye alındı.

## [1.28.0] - 2026-11-07

### Eklendi (Added)
- **CANLI YIĞIN TERFİSİ — TABAN `anka_taban_pure.pt` → `anka_ogrenci_v5.pt` (kullanıcı talimatı "B": "istisna dokümanlarda belirtilsin").** `scripts/baslat_canli_gateway.py`: `DEFAULT_BASE_PATH`/`BEKLENEN_BASE_SHA` sabitleri, `--model` varsayılanı bu sabite bağlandı, **taban sha256 çıpası fail-closed** (varsayılan tabanda eşleşmezse `RuntimeError`; açık `--model` ile geri dönüş serbest). **AÇIK İSTİSNA (eşikler kaydırılmadı):** üç donmuş kapıdan yalnız K1 geçti — K1 **2,221915 ≤ 2,45 GEÇTİ** (seri rekoru) · K2 **3,2636 > 3,23 KALDI** (0,0336 nat) · K3 **PLURAL 0,9696 < 0,99 KALDI**. Makine-okur istisna: `data/eval/v5_terfi_istisna_2026-11-07.json`; terfi raporu + ölçülen riskler: `data/eval/v5_terfi_2026-11-07.md`. **Ölçüm (8 sabit sorgu, DIRECT, iki taban iki kez = deterministik):** birincil sınıf 7/8 korundu; 1 kayma (pedagoji → gardener) + 3 ikincil kayma — router v3 *pure* temsillerine hizalı, v5'e yeniden hizalanmadı (açık uyarı). Ceketli sorgularda yanıt metni **birebir aynı** (üretim cekette); tabanın ürettiği sınıflarda (grammar_core, pedagoji) içerik değişti ve pedagojide **külliyat üslubu sızması** ölçüldü. Qdrant'a yazım YOK (`retrieval_triggered=false` tümünde; `future_train_vector.jsonl` sha önce/son aynı). TDD: `tests/test_v5_terfi.py` RED 3 failed → **GREEN 6 passed**. Geri dönüş: `--model data/anka_taban_pure.pt` (pure sha `5479a2f3…` değişmedi). USER_GUIDE + .gemini/AGENT.md damgaları güncellendi.

## [1.27.0] - 2026-11-07

### Eklendi (Added)
- **v5 öğrenci koşumu (pure'dan lr 1,5e-4, çıpa ve karışım v4c ile aynı): HÜKÜM 1/3 — K1 SERİ REKORU, K2 yarıya indi ama 0,0336 nat ile KALDI.** 11.380 adım / 10,1 sa. **K1:** SFT val CE 2,3043→**2,221915** (pure ve v4c'den iyi; eşik 2,45, pay 0,228 kullanılmadı). **K2:** resmi VAL **3,2636**/PPL 26,14 (v4c 3,2951; pure 3,8205 → −0,5569) — bar 3,23, **0,0336 nat KALDI**. **K3:** 4/4 top-1, **PLURAL 0,9696** (v4c 0,9721) → KALDI. **Ölçülen LR yanıtı: +0,5e-4 = −0,0315 nat** (1e-4→3,2951, 1,5e-4→3,2636); çıpalı 2e-4 ekstrapolasyonu **3,2321** = barın 0,0021 üstü → LR ekseni de bar dibinde doyuyor. Kuyruk yakınsamış (son 3.000 adım −0,00146 nat/1000). **Tasarım uzayı:** T3.4 (2e-4 çıpasız: 3,1936/okuryazarlık öldü) · v4 (5e-5 tüm-KL: 3,905) · v4b (sm-kayıp: 6,0382) · v4c (1e-4: 3,2951) · **v5 (1,5e-4: 3,2636)** · v4d sonda (devam ekseni: −0,0015 nat @1.000 adım = TÜKENDİ). `anka_ogrenci_v5.pt` sha `1eded7fa…e3904` — serinin en iyisi. Hüküm: `data/eval/v5_ogrenci_hukum_2026-11-07.md`.
- **v4d ölçüm sondası (v4c'den sabit 5e-5, 1.000 adım, 48,6 dk): A seçeneği (devam koşumu) ÖLÇÜMLE REDDEDİLDİ.** Pencere-CE 3,3495→3,3480 (**−0,0015 nat**; koşum-öncesi donmuş eşik ≥0,0260) ve SFT CE 2,2345→2,2498. Karar kuralı koşumdan önce dondu (`data/eval/v4d_sonda_ilan_2026-11-07.md`); hüküm `data/eval/v4d_sonda_hukum_2026-11-07.md`. Ders: devam ekseni kapalı — darboğaz adım sayısı değil, çıpa↔külliyat dengesi.



## [1.26.0] - 2026-11-06

### Eklendi (Added)
- **v4c öğrenci koşumu (plain-CE pencereler + SFT çapası + SFT-satır KL): HÜKÜM 1/3 — TARİFİN İKİ EKSENDE DE ÇALIŞTIĞI İLK KOŞUM; donmuş barlara küçük mesafelerle KALDI.** 11.380 adım / 8,5 sa. **K1 okuryazarlık GEÇTİ ve İYİLEŞTİ:** SFT val CE 2,3043→**2,2345** (pure'un kendisinden iyi; eşik 2,45 geniş payla). **K2 bilgi KALDI — 0,065 nat farkla:** resmi VAL **3,2951**/PPL 26,98 (pure 3,8205 → **−0,526 nat**, v3'ün 3,1936'sına çok yakın; bar 3,23). **K3 nöbet KALDI (marjinal):** 4/4 top-1 doğru (root 0,9999 / TENSE 0,9997 / case 0,9993 / PLURAL **0,9721**) — PLURAL güveni 0,99 altı (v4: 0,9441 → v4c: 0,9721; bu görev devam-eğitimlerinde sistematik marjinal). Kayıp sağlığı: pencere bileşeni min 2,27/ort 3,45 — patoloji yok; KL ort 0,156 (v4'ün 0,44'ünden çok düşük — format çıpası noktasal çalıştı). **Tasarım uzayı:** T3.4 (bilgi✓/okuryazarlık✗) · v4 (✗/✓) · v4b (✗/✗) · **v4c (bilgi ~✓ −0,526 + okuryazarlık ✓ iyileşerek)**. **Sıradaki aday (v4d):** v4c'den devam +2.500 adım taze kısa cosine (5e-5→1e-5), aynı tarif — K2'nin 0,065'i hedefli. `anka_ogrenci_v4c.pt` = serinin en iyi öğrencisi (sha `de5ad556…`). Hüküm kayıtları: `data/eval/v4c_ogrenci_{history,hukum}_*`.

## [1.25.0] - 2026-11-06

### Eklendi (Added)
- **v4b öğrenci koşumu (aday A + lr 1e-4): HÜKÜM 0/3 — KÖK NEDEN BULUNDU: sm-ağırlıklı kayıp formu serbest pencerelerde PATOLOJİKTİR.** 11.380 adım / 8,5 sa; KL yalnız SFT satırlarında (22.760/22.760 mikro-parti, %37,5 satır) — kip mekanik olarak DOĞRU çalıştı, ama **kayıp değerleri negatife sarktı** (−0,96 gözlemlendi) ve pencere-CE 3,96→**6,84**'e patladı: `(CE_none×sm)/sm.sum()` formu ±1 işaret maskesini KAYIP AĞIRLIĞI yapar — sm=−1 jetonlarında kaybı düşürmek CE'lerini YÜKSELTİR; T-0209 ailesinde (küçük pencere sayıları + 1e-5 + çıpalar) patoloji sınırlı kalıyordu, serbest pencere + 1e-4'te patladı. **K1 KALDI** (SFT CE 2,3043→**3,0168** > 2,45 — erken-duruş penceresi ilk %20'de tetiklenmedi, yıkım sonra geldi: ders: **K1 nöbeti koşumun TAMAMINA yayılmalı**); **K2 KALDI** (resmi VAL **6,0382**/PPL 419 — pure 3,8205); **K3 KALDI** (görev-2 top-1 bozuldu: `:` 0,9969 — TENSE değil). `anka_ogrenci_v4b.pt` arşive. **Tasarım uzayı 4 nokta:** T3.4 (plain-CE, 2e-4): bilgi GİRDİ/okuryazarlık öldü · v4 (sm-kayıp, tüm-satır KL): okuryazarlık tuttu/bilgi bloklandı · v4b (sm-kayıp, serbest pencere): İKİSİ DE YIKILDI · **kanıt-net sonuç: bilgiyi YALNIZCA plain-CE (train.py pretrain kalıbı) soktu.** **v4c tasarımı olgunlaştı:** pencere satırlarında PLAIN CE + SFT satırlarında maskeli CE + %20 SFT çapası + (ops. SFT-satır KL) + K1 nöbeti tüm koşuma — karışım mekanizması hazır, yalnız kayıp dalı değişir.

## [1.24.0] - 2026-11-05

### Eklendi (Added)
- **v4 öğrenci koşumu (T-0209 kavşağından devam, İLAN `f225cc4`'te donmuş): HÜKÜM 1/3 — bilgi kapısı AÇILAMADI, çıpa BİLGİYİ DE BLOKLADI.** 11.380 adım / 10,4 sa (dürüst bandın 24-48 sa altında — sakin makine); KL 22.760/22.760 mikro-partide aktif (tüm-satır kipi), KL ort **0,44**. **K1 okuryazarlık GEÇTİ** (SFT val CE 2,3043→**2,3926**, eşik ≤2,45 — literacy tuttu). **K2 bilgi KALDI**: resmi VAL pencere-CE **3,9053**/PPL 49,7 — eşik ≤3,23'ün çok üstünde **ve saf pure'dan (3,8205) KÖTÜ**: %80 külliyat sinyali, tüm-satır KL β=0,2 çıpası tarafından domine edildi (model pure'dan KL 0,44 ölçüsünde uzaklaştı ama VAL'de iyileşmeyen yönde — bağlantısız sürüklenme). **K3 nöbet KALDI (marjinal)**: 4/4 top-1 doğru (root 0,9996 / TENSE 0,9999 / case 0,9995 / PLURAL 0,9441) ama görev-4 güveni 0,99 altında (pure 0,9986→0,9441). `anka_ogrenci_v4.pt` = pure artı gürültü — avantajsız. **Ölçülmüş tasarım-uzayı (3 nokta):** T3.4 (lr 2e-4, çıpasız) bilgi GİRDİ/okuryazarlık ÖLDÜ · v4 (lr 5e-5, tüm-satır β=0,2) okuryazarlık TUTTU/bilgi BLOKLANDI · aradaki nokta ölçülmedi. **Sıradaki adaylar:** (A) KL yalnız SFT satırlarında (çıpa formatı korur, pencereleri serbest bırakır — felsefi olarak doğru çıpa), (B) çıpasız lr 1e-4 + %20 SFT çapası, (C) tüm-satır β=0,05 + lr 1e-4. Koşum kayıtları: `data/eval/v4_ogrenci_{history,hukum}_*`.

## [1.23.0] - 2026-11-05

### Eklendi (Added)
- **İş emri 3 — aux çöp-girdi kapısı:** `'?'`-nin 1,0 skoru mekanizması çözüldü (noktalama ayrımcı kök sayılıyor → GTS'teki '?'-li madde match_ratio 1,0 → ham RRF tavanı); düzeltme: aux yükseltmesi için **≥1 alfanümerik ayrımcı sorgu-kökü** — canlı 32/32 fark: **30 meşru flip korunur, 2 sert-çöp düşer, 0 meşru kayıp**; future-train çöp kaydı üretilmiyor (sha özdeş); anka birincil zinciri dokunulmaz (testli).
- **İş emri 4 — ΔH aux_aware sinyal (op-in) + F1 dondurması:** 3.509 kural taramasında 0-DIŞLAYAN ilk kural: **F1 `aux→post_h≥2,25 | birincil→ΔH≥−0,75`** (J **+0,297**, CI95 [+0,091;+0,516], tetik %28) — merak.py'ye `trigger_signal='aux_aware'` op-in (default entropy/τ=2,5 bit-özdeş); **F1 çıpalı envanter için donduruldu** (çıpalam kuralı: envanter değişince eşik yürürlükten düşer).
- **İş emri 2 — yetenek ağı v2 (HÜKÜM GEÇTİ):** telemetri (`yetenek_telemetri.jsonl`; sinyal = zirve-yetenek⟷router-uzman uyumu), **deterministik ağırlık evrimi** (uyum ×1,05 / uyumsuz ×0,95, bant [0,5;2,0], yeniden-oynatma determinizmi testli; simülasyon: kristal_derleyici 1,10→1,155, zirve etki +%5), gateway'de **op-in danışma kancası** (default KAPALI — yanıt anahtar-seti ve davranışı birebir; açıkken zirve+uyum+sinyal META'ya + telemetriye; router KARARI değişmez — P2.8 kanıtı korunur), **5 gerçek kısıt kartı** (baskılayıcı çarpan ≤1; ör. `donmus_sozluk_33_114` ×0,5 → Sözlük Genişletme sıra 1→3 rank-flip kanıtı). Koleksiyon 36→**41** (idempotent); 52/52 v2 testi; v1 ile kısıtsız birebirlik testli.
- **İş emri 1 — RAG-koşullanmalı SFT (2/3 kapı, kök neden ölçüldü):** `rag_alinti_sft.jsonl` **482 kayıt** (310 GTS + 172 kanun; birebir-alıntı denetimi %100, UNK 0) → `anka_rag_alinti.pt` (12 epok, val CE 4,753→**3,242**; pencere-CE korundu). **K2 dürüstlük GEÇTİ** (belge yokken 'Belgedeki/belge' dürüst ifadeler) · **K3 nöbet GEÇTİ** (taban bandında). **K1 alıntı KALDI — kök neden ölçüldü: model ailesinde endüksiyon/kopya devresi yok** (taban bile argmax'ta d=1 '7 7' tekrarını kopyalayamıyor; 'kaynak/belge' ÇERÇEVESİ öğrenildi, içerik kopyalanmıyor); ikincil: 128-jeton eğitim penceresi vs ~230-jeton retrieval belgesi (derin OOD) + p26 kayıp seyreltmesi. **Çare haritası:** (1) kopya-formatlı pretrain pencereleri (kök çözüm), (2) `kanun_madde` koleksiyonunun ~45-morf parçalarla yeniden ekimi, (3) hedef-özel kayıp. Hüküm kayıtları: `data/eval/p1_rag_alinti_*`, `p24d_*`, `p24e_*`, `vg2b_*`.

## [1.22.0] - 2026-11-05

### Eklendi (Added)
- **VG-3 — ΔH eşik dondurma girişimi (çıpalı envanter): HÜKÜM DONDURMA YOK — aday ÇÜRÜTÜLDÜ.** 107 sorgu, aux'lu canlı hat (`QDRANT_EXTRA_COLLECTIONS`), envanter GET-ile çıpalandı (anka 46 / muhakeme 91 / simulasyon 4.073 / gts 128.327 / kanun 4.068 / yetenek 36). `delta_h @ −0,85`: J **+0,231 → +0,113**, CI [+0,02;+0,45] (0-dışlar) → **[−0,05;+0,29] (0-içler)**; post_h adaylarının tamamı reddedildi. **Mekanizm ölçüldü:** aux 32/107 yanıtın kaynağı (gts 24 / kanun 8; hepsi cond False→True), belirsiz 28/28 koşullandı, H_post medyan 4,21→3,22, ΔH medyan −1,77→−2,64 → belirsiz-rest ayrımı kayboldu; aux entropiyi düşürmüyor, yeniden dağıyor (12/32 flip'te arttı). **Çıpalam kuralı (iki-olgulu kanıt):** ΔH eşiği envanterine bağlıdır — her ekim J'yi düşürdü (+0,323 → +0,231 → +0,113); **envanter değişince eşik yürürlükten düşer, yeniden ölçüm+çıpalam şart.** Operasyonel durum: varsayılan `entropy/τ=2,5` (P2.4'te ölçümle donmuş) yürürlükte; `delta_h` opsiyonel ve eşiksiz kalır.

### Arka-log (VG-3 bulguları — yeni iş kalemleri)
- ΔH sinyal tasarımı aux çağında eskidi: kaynak-koşullu / skor-kapılı eşik tasarımı denetçi kararı bekliyor.
- **Aux, çöp girdiye future-train A-yolunu açtı** ("?" girdisi gts'te skor 1,0 ile koşullandı — #91): `is_high_similarity` kapısının aux kaynaklı belgelerde gözden geçirilmesi gerekli.
- Model enjekte edilen RAG belgesini çıktıya taşımıyor (VG-1: 0 4-gram örtüşme) → **RAG-koşullanmalı SFT** (alıntı davranışı öğretimi) sıradaki en yüksek kazanç kalemi.

## [1.21.0] - 2026-11-04

### Eklendi (Added)
- **VG-1 — RAG'ı anlamla doldurma (kullanıcı onayı):** Canlı retrieval zinciri sabit iki koleksiyonlu ve genişletilemezdi; `search_memory`'ye **aux zinciri** eklendi (TDD 8: ana belge 0,33 altındaysa aux'lar sorgulanır, en iyi 0,33+ aday yükseltilir; ana yeterliyse aux HİÇ sorgulanmaz; aux boşken davranış birebir) — `QDRANT_EXTRA_COLLECTIONS` env / `aux_collections` arg. Ekim: **`gts_bellek` 128.327 nokta** (371 nokta/s, RSS 772 MB, read-back 3/3) + **`kanun_madde` 4.068 madde/17 kanun** (129 mülga elendi); her ikisi idempotent (tam-satır sha256 + skip-existing); `anka 46 / muhakeme 91 / simulasyon 4.073` önce=sonra. **Grounding farkı (donmuş sorgular):** İHBAR — öncesi 0,29 skorla koşullanma YOK → halüsinasyon; sonrası **4857 Madde 8 gerçek metni 0,70 ile enjekte**. 4857 süre sorusu — öncesi 0,08 (koşullanma yok) → sonrası **Madde 41 @ 0,833** (hedef m.63 top-3'te). Dürüst sınır: retrieval katmanı düzeldi ama model enjekte edilen metni çıktıya **taşımıyor** (0 4-gram örtüşme) — sıradaki kalem: RAG-koşullanmalı SFT (alıntı davranışı öğretilmeli).
- **VG-2 — Vektörel Gezgin v1 (özgün vizyonun ilk işleyen adımı):** `src/rag/yetenek_agi.py` — yetenekler VEKTÖRDE (36 gerçek kart, her kartın `kanit` yolu repoda var — uydurma kart testle imkânsız), **kosinüs-yakınlığı aktivasyon** + **ağırlıklı etki** (demo kanıtı: 'zımpara'da marangoz ham skorda 2. ama 1,25 ağırlığı etkiyi zirveye taşır — ağırlıklı etki ≠ ham benzerlik), `yetenek_agi` Qdrant koleksiyonu (read-back 36, idempotent), eşik kalibre (DEFAULT_ESIK=0,02, gürültü kuyruğu 0,005-0,024), determinizm kanıtlı. Demo: 5 sorgu → hit@1 **5/5**. Gateway kancası yalnız-GÖZLEM (kapalıyken davranış birebir; açıkken sorgu başına aktif yetenekler kaydı). Testler 34/34; yalnız roots.tsv statik ✓. V2 eksikleri dürüstçe listeli: ağırlık evrimi (telemetri-tabanlı), aktivasyon→router kararına geçiş, kısıt kartları, hibrit RRF.
- **Operasyonel not:** canlı gateway başlatılırken `QDRANT_EXTRA_COLLECTIONS=gts_bellek,kanun_madde` verilmeli (yoksa aux zinciri boş çalışır).

## [1.20.0] - 2026-11-04

### Eklendi (Added)
- **P2.6 tur-5 (uzun-yanıt hipotezinin çürütülmesi):** `pure_base_sft_v4.jsonl` (+526 nötr kayıt: 344 uzun [81-140 morfem, ort 105,8] + 182 format-çeşitliliği; UNK %0; val-150 bayt-özdeş) + `anka_taban_v3r5.pt` — görev ekseni korundu ve güçlendi (`gideceğim`→TENSE **0,9868**, 4/4 top-1) ama üretim-uzunluğu 8,6× doza rağmen dönmedi (sonda 58; kontrol 24→16): **erken-EOS dozdan değil talimat-bağlamdan** — sonda önekleri eğitim dağıtımında bilinçli yok, uzun davranış oraya transfer olmuyor. KAPI-1 **2,4271** (kapanış −0,012/tur — doygun). Ölçülen sıradaki kaldıraç: talimat-aile kapsamlı uzun kart.
- **Kalem 3 — legal kart-kimliği verisi:** `legal_canonical_sft_v3.jsonl` 5.346 kayıt (+533 hedefli: madde-bulma 150 / ters-kimlik 150 / kart-iskelet 233; birebir kapı 629/629; UNK %1,24) — kanonik-20 rig'inin 4 boşluğu teşhisli: sabit 9-jeton iskelet, talimat→kart-tip haritası, kanun-adı↔numara bağı, yönlü eşleme deseni.
- **Kalem 4 — ΔH kalibrasyonu 36→107 sorgu:** en iyi `delta_h @ −0,85` (J +0,23, CI95 [+0,02;+0,45] — 0'ı dışlayan tek aday; tetik %100→%18,7). Konfandör ölçüldü: `simulasyon_bellek` 0→4.073 tohumlaması J'yi 0,27→0,17 oynattı → **ΔH eşiği bellek-envanterine duyarlı; dondurma envanter çıpalaması gerektirir — öneri olarak belgelendi, dondurulmadı.**
- **Kalem 5 — ceket v4 (iki tedavi, 8-koşum haritası bitti):** kart-kimlik verisi + pencere %35 (%26,3 karışım) + KL β 0,25, 3 epok → `anka_legal_v4.pt`: **K1 seri rekoruyla GEÇTİ** (ΔCE **−0,573**; pencere drag'i %31 büyürken net itki kart verisinden) ama K2 0/20 (doz teşhisi kesinleşti: kanonik-20 örneklemine tek yeni-tip kayıt düştü — 533 kayıt dozu yetersiz) ve **K3 0,000** (pencere-doz/β ekseni K3 için TÜKENDİ: 3 alandışı sorgunun üçünde de ilk jetondan legal-kart stili). Ölçülen sıradaki eksenler: **K3** için pencere bin'lerinin hukuk-ağırlıklı seçimi veya KL satır-seçiminin genişletilmesi; **K2** için kart dozunun 5-10×'i. Hüküm kayıtları: `data/eval/p25e_*`.

## [1.19.0] - 2026-11-04

### Eklendi (Added)
- **P2.6 tur-4 (zaman/kip dozu hükmü):** `anka_taban_v3r4.pt` (5.059 SFT + 1.265 pencere, 198 adım) — **'gideceğim'→TENSE top-1 çevrildi (0,9325**; tur-2'de top-5 dışı, tur-3'te top-2 0,056): merdivende TABAN dışında **ilk 4/4 top-1** (güvenler 0,9988/0,9325/0,9807/0,9218). Buna karşılık kapılar 1/4: KAPI-1 **2,4390** (açık 0,119; kapanış hızı −0,741→−0,153→−0,102→−0,044 nat/tur — doygun) ve sonda ödün verdi (72 morfem; kontrol sorgusu 45→24 erken-EOS; UNK %2,78). **Hüküm: v3r4 ceket tabanı DEĞİL**; ölçülen sıradaki kalem uzun-yanıt alan kartı (iki eksen — görev doğruluğu + üretim uzunluğu — artık aynı veri kalemiyle aynı anda dönmüyor). Merdiven tablosu (6 basamak) + kanıtlar: `data/eval/p26_tur4_kapi_olcum_2026-11-04.md`.

## [1.18.0] - 2026-11-04

### Eklendi (Added)
- **P2.9 faz-1 arşiv uygulaması (kullanıcı onayı):** 20 checkpoint / **6,616 GiB** → `data/_archive/p29-faz1-20261104/` (mv-only — silme yok; 20/20 sha önce=sonra; A/B tam paket **542 passed** her iki durumda; canlı soyağacı ve v3 ailesi dokunulmadı; `data/` kökü .pt hacmi 21,6→15,0 GiB). Faz-2 (C1 + `test_model.py:28` referans düzeltmesi) ayrı onay bekler.
- **Canlı gateway terfisi (kullanıcı talimatı):** router varsayılanı `anka_router_v2.pt` → **`anka_router_v3.pt`** (sd-sha çıpası `4016b210…`) + `legal` uzmanı `anka_legal_replay.pt` (marangoz+bahçıvan aynen; taban pure). Canlı 3-sorgu probe: hukuk→**legal**, marangozluk→carpenter, nötr→gardener; temiz kapanış kanıtlı. **Açık uyarı:** legal ceketi P2.5 kapılarından geçmedi — terfi kullanıcı kararı; uzmanı olmayan 'legal' sorgusunun sessizce tabana düştüğü tuzak (`epistemic_agent.py:459` `.get(primary_expert, self.model)`) terfiyle kapatıldı.
- **Legal ceket v3 (10× veri ölçeği):** `legal_canonical_sft_v2.jsonl` 463 → **4.813 kayıt / 877.721 token** (b1∪b3 = 4.052/4.053 non-mülga madde tam kapsamı; val-50 bayt-özdeş). Koşum: 547 adım, pencere %20 + KL β=0,2. Kapılar: **K1 İLK KEZ GEÇTİ** (ΔCE **−0,523** vs bar −0,50) fakat K2 0/20 (kart kimliği kurulmadı; madde numarası halüsinasyonu) ve K3 OOD **0,083** (KL öğretmeni 4,5× maruziyet altında tutamadı) → **KALDI 1/3**. Altı koşumun haritası: üç kapı bu tarif uzayında bir arada kapanmıyor — legal ceketi deneysel kalır, canlı uzman `anka_legal_replay.pt` (OOD 0,365 — v3'ten üstün) olarak kalır.
- **Kod hijyeni:** supervisor `--auto-retrain` KIRIKLIĞI onarıldı — `varsayilan_otonom_retrain_pipeline()` fabrikası (kanonik yollar, `save≠model` fail-closed kapısı, `RETRAIN_*_PATH` env geçilebilir; TDD 4/4) + `run_agent_arena.py` fabrikaya bağlandı. Bayat `prepare_reasoning_dataset.py` (v1.5.0, ölü 31.357 sözlüğü) `scripts/_legacy/prepare_reasoning_dataset_v150.py`'ye emekli; tek aktif test referansı + README/USER_GUIDE `_p22`'ye yönlendirildi (16/16 GREEN).
- **`simulasyon_bellek` canlı tohumlandı:** **4.073 nokta** (`data/simulasyon_bellek_export.jsonl` aynen; idempotent upsert 4.073→4.073; read-back birebir; `anka_bellek` 46 / `muhakeme_bellek` 91 değişmedi) — uzak fallback dalı artık ölü değil. Betik: `scripts/seed_simulasyon_bellek.py`.
- **ΔH sinyel seçeneği (opt-in):** `src/rag/merak.py`'ye `trigger_signal='entropy' (DEFAULT) | 'delta_h' | 'post_h'` — donmuş τ=2,5 varsayılanı bit-düzeyinde aynı (TDD 8/8; tam süit **542 passed**). Çevrimdışı kalibrasyon (P2.4'ün 36 sorguluk kayıtları, model koşmadan): en iyi ayrım `delta_h @ −1,50` (J +0,27; tetik %100→%31), hatırlama-öncelikli `post_h @ +2,50` (J +0,24; belirsiz TPR 0,70) — **öneri olarak belgelendi; eşik dondurulmadı (n=36 ince)**.
- **Zaman/kip doz verisi (tur-4 girdisi):** `data/pedagogy/pure_base_sft_v3.jsonl` — **+446 ölçümlü kayıt** (40 fiil × 30 biçim ızgarası; 467 çakışan/UNK aday tokenizer ölçümüyle elendi; zaman/kip kaydı 204→**650**; val-150 bayt-özdeş; UNK %0,00). Tur-4 komutu (`v3r3`→`v3r4`, pencere %20, KL β=0,2) hazır — donmuş kapılar aynı dörtlü.

## [1.17.0] - 2026-11-04

### Eklendi (Added)
- **P2.5 — legal ceketi hattı (FAZ-1/2A/2B/2C, ölçümlü hükümler):** Hukuk korpusu: 17 kanun / 4.151.408 karakter (mevzuat.gov.tr metin ucu kanıtlı; UTF-8/cp1254 meta tuzağı ve İ-harf indeks kayması ölçülerek aşıldı; UNK **%1,34** — donmuş 33.114 sözlükte genişletme gerekmedi) + `data/pedagogy/legal_canonical_sft.jsonl` (463 kayıt; **%99,7 birebir-alıntı** bağımsız denetimi). Ceket v1 (T-0209 tarifi, lr 1e-5, 3 epok): **KALDI 1/3** — ölçülen kök neden: biçim EDİNİMİ gerekiyor (init val CE 4,78; marangoz ceketi biçim-içi 1,07'den ince-ayar yapmıştı). Router v3 (`data/anka_router_v3.pt`, v2'ye yazılmadı): legal sınıfı **0→60 örnek**; 10 hukuk sorgusunda **0/10 → 8/10 legal**; diğer 4 sınıf v2-paritesi 1,0 (T-0210 çıpası birebir). Ceket replay karışımı (P2.6 tarifi: SFT + %19,95 pencere + KL β=0,2, 10 epok, 125 adım): **KALDI 0/3** (ΔCE −0,306/−0,50; kanonik-20 0/20; OOD 0,365/0,40) — ters-korelasyon (alan-öğrenim ↔ OOD sadakati) yumuşadı ama kalkmadı. **Toplam hüküm: kart şablonu edinimi VERİ ölçeğine bağlı** (legal 413 train vs marangoz 6.123) — yeni kalem: legal SFT setinin ~3-6K kayda büyütülmesi.
- **P2.7 — BPE-baseline benchmark repoda (tek komut, tekrarlanabilir):** `scripts/benchmark_bpe_baseline.py` — Kristal **2,065 tok/kelime** (UNK %1,18) vs BPE-32k 2,101 (in-domain); dağıtım-dışı benzersiz-kelime örnekleminde **1,70× üstünlük**; kaynak BPE eğiticisindeki PYTHONHASHSEED-nondeterministik merge sırası ölçülüp onarıldı (3 bağımsız süreç bayt-özdeş).
- **P2.8 — router ablasyonu (q_merak kanal katkısı):** kanal val top-1 doğruluğuna **+24,75 puan** katıyor (1,000 → 0,7525 sıfırlanınca; sınıf kırılımı: pedagogy 0,32, carpenter 0,70); 'kanal verilmmez' P-only yolu bit-özdeş kanıtlandı; diskte hiçbir ağırlık değişmedi.
- **P2.9 — checkpoint envanteri + arşiv politika taslağı:** 32 dosya / 10,8 GiB, sha-kanıtlı; **5 bayt-özdeş yinelenik çift = 1,74 GiB** saf tekrar; canlı soyağacı (pure + marangoz + bahcivan + router_v2) 1,05 GiB **DOKUNULMAZ** (kod düzeyinde teyitli); faz-1 arşiv önerisi 20 dosya / 6,6 GiB — mv listeleri YALNIZ TASLAK, uygulama `test_model.py:28` referans düzeltmesi önkoşuluyla kullanıcı onayına bağlı.

## [1.16.0] - 2026-11-04

### Eklendi (Added)
- **P2.2 — Evre-5 akıl yürütme derlemesi:** `scripts/prepare_reasoning_dataset_p22.py` + `data/train_reasoning_cot.bin` (1.126 uint16 token; 3 kalite-kapılı kayıt — kasada 22 benzersiz kayıttan 19'u ayrıştırıcı artefaktı nedeniyle elendi, gerekçeleri meta'da). UNK %0,8; sınır kapısı maks id 32.151; `KristalDataset` P2.3 tüketimi kanıtlı. Plan adı `prepare_reasoning_dataset.py` izlenmiş v1.5.0 betiğine ait olduğundan yeni betik `_p22` adıyla (emeklilik kararı ayrı kalem).
- **P2.3 — ilk gerçek otonom retrain döngüsü (uçtan uca kanıt):** planın 'eski-şema' önermesi git kanıtıyla çürütüldü (5 kayıt zaten 14-alanlı yeni şemada) — göç uydurulmadı; 7 testlik şema doğrulayıcısı + sigorta kopyası eklendi. Canlı vaka: 'Pulsarlar neden bu kadar düzenli radyo darbeleri yayar?' → entropi 5,46→6,02 (τ üzeri) → epistemik hat yeni şemayla yazdı (5→6) → backlog eşiği (6≥5) → `retrain_pipeline.run_training` 12 adım EXIT=0 (8,98 sn, scratch kaydı) → arşiv; `anka_taban_pure.pt` sha256 değişmedi. Hüküm: `data/eval/p23_otonom_retrain_hukum_2026-11-04.json`.
- **P2.4 — τ=2,5 ve 0,33 eşik kalibrasyonu (ölçüm → dondurma):** 36 sorguluk canlı-varı set (gerçek gateway + salt-okunur anka_bellek): τ=2,5 %100 tetikler (prompt-entropi tabanı ≥3,28 nat) ve alternatif τ masası ayrımı iyileştirmiyor (kategori dağılımları örtüşük, sıralama ters) → **τ=2,5 ölçümle dondu**; 0,33 alan sorgularının 8/10'unu geçiriyor, yükseltme kapsamı düşürüyor (0,40→%50, 0,60→%20), elelenenler eşikle kurtarılamaz → **0,33 ölçümle dondu**. Ham dağılım: `data/eval/p24_esik_dagilim_2026-11-04.json` + rapor `p24_esik_kalibrasyon_2026-11-04.md`.

### Bilinen sınırlar / arka-log (P2.4 bulguları)
- `pedagogical_supervisor.py:644` `--auto-retrain` varsayılan `RetrainPipeline()` ile KIRIK (`run_training` T-0087 açık yol ister — RuntimeError); canlı kullanım için konfigüre pipeline enjeksiyonu gerekli.
- Uzak Qdrant'ta `simulasyon_bellek` BOŞ (0 nokta) — fallback dalı ölü.
- Merak tetiğinde ayrım istenirse çözüm τ değil sinyal değişikliği (ΔH / post-entropi) — ayrı iş kalemi.

## [1.15.0] - 2026-11-04

### Eklendi (Added)
- **P2.1 — Qdrant parametreleşmesi + `muhakeme_bellek` canlı:** `VectorMemory`/gateway'deki `localhost:6333` sabitleri `QDRANT_URL` env/arg akışına bağlandı (varsayılan birebir korunur; mevcut testlerin `:memory:` sözleşmesi bozulmaz); `inject_reasoning_trace` gateway'in çözdüğü adrese yazar. `scripts/seed_muhakeme_bellek.py`: 91 CoT kaydını tam-kayıt-sha256 nokta kimliğiyle upsert eder (içerik-bazında yalnız 22 benzersiz — kimlik kayıt-bazlı seçilmeseydi ≥91 kabul düşerdi), idempotent (tekrar koşum 91→91). Canlı doğrulama: `QDRANT_URL=http://192.168.1.9:6333` → 91 nokta read-back, `anka_bellek` dokunulmadı. İstemci `timeout` parametresi (varsayılan 2,0s korundu — LAN'da create_collection yanıtı 2s'yi aşabiliyor, ölçüldü). Tam paket **517 passed + 1 xfailed**.
- **P2.6 tur-3 + SFT veri zenginleştirme:** `data/pedagogy/pure_base_sft_v2.jsonl` (+265 ölçümlü kayıt: 194 zaman/kip ızgarası — kristal tokenizer ile doğrulanmış, sözlüksel çakışan 106/300 aday elendi; 40 uzun nötr 'nedir ve nasıl' kaydı, 85-113 morfem; 17 durum + 14 çoğul; val-150 kuyruğu bayt-özdeş korunur, yeni kayıtlarda 0 UNK). Tur-3 `data/anka_taban_v3r3.pt`: masked SFT val CE **2,5848 → 2,4827**. Dört eksik aksın hepsinde ölçülebilir ilerleme (TENSE ilk kez top-5'te 2. sıra; UNK %3,00 → **%2,33** ilk kez eşik altı; görev-3/4 güvenleri 0,92/0,83; zımpara erken-EOS 14→30) ama donmuş kapılar çevrilmedi: **1/4** (yalnız pencere-CE ≤3,35) → **v3r3 ceket tabanı DEĞİL**; merdiven kapanış hızı −0,74 → −0,15 → −0,10 nat/tur ile protokolle durduruldu. Ceketler `anka_taban_pure` üzerinde kalır; hüküm kayıtları: `data/eval/p26_tur3_kapi_olcum_2026-11-04.md`.

## [1.14.0] - 2026-11-04

### Eklendi (Added)
- **P2.6 — SFT-replay merdiveni (`scripts/train_p26_sft_replay.py`):** `anka_taban_v3.pt`'ü ceket-uygun tabana çevirmek için T-0209 kalıbının ölçümlü uyarlaması: SFT jsonl + külliyat pencere karışımı (T-0209'un 4:1'i; 4.348 SFT + 1.087 pencere, %20), kaynak-seçimli GERÇEK KL çapası (β=0,2, öğretmen v3; MPS mikro-parti OOM onarımı — kayıp/gradyan birebir), lr 5e-5→1e-5, 170 opt-adım/epok (~6 dk/epok), atomik kayıtlar.
- Tur-1 `data/anka_taban_v3r.pt` + tur-2 `data/anka_taban_v3r2.pt`: masked SFT val CE **3,4789 → 2,7380 → 2,5848** (aşırı-eğitim sinyali yok; külliyat pencere-CE 3,2118 → 3,2181 — KL ödünü ~0,02 nat'ta sınırlı). 4 donmuş kapıdan yalnız pencere-CE (≤3,35) geçti; SFT bandı (≤2,32), paket 4/4 top-1 ve UNK ≤%2,5 kapanmadı → **ceket hattı açılmaz**; ceketler `anka_taban_pure` üzerinde kalır.
- Kapı ölçüm kayıtları: `data/eval/p26_kapı_olcum_2026-11-04.md`, `data/eval/p26_tur2_kapi_olcum_2026-11-04.md`, `data/eval/p26_replay_hukum_2026-11-04.json`.

### Düzeltildi (Fixed)
- **T-0209 KL beyanı düzeltmesi (ölçülmüş):** `scripts/train_t0209_taban_pure.py:163-169`'daki `len(batch) == 4` her iki veri dalında da doğruydu → `is_pencere` hep False → KL β=0,2 dalı **hiç koşmamış**; [1.11.0]'daki "KL β=0.2 korunarak" beyanı kod düzeyinde geçersizdir — T-0209'un ölçülen sonucu yalnız 4:1 karışımla alındı. P2.6 betiği kaynak tensorüyle satır-seçim yaparak KL'yi gerçekten ateşler (kanıt: 325/340 mikro-parti, tüm-koşum KL ort 0,09).

### Bilinen sınırlar (P2.6 hükmü)
- Görev-2 ('gideceğim' → TENSE) iki replay turunda da `root`'a yığıldı (TENSE top-5'te yok) → sorun epok değil `pure_base_sft.jsonl` veri bileşimi: zaman/kip tespiti örnekleri ve uzun alan yanıtları ('nedir ve nasıl kullanılır' kalıbı) eklenmeden KAPI-1/3 kapanmaz — yeni iş kalemi.
- UNK üretimi replay-bağışık (sorgu-başı 1'er sabit) → sözlük kapsamı ayrı kalem; erken-EOS 'zımpara' kartında sürüyor.

## [1.13.0] - 2026-11-04

### Eklendi (Added)
- **Faz-2 — sözlük-nitelik fonoloji hattı (Plan-1, inceleme K1-K3/Ö1 kapanışıyla):**
  - Lexicon nitelik altyapısı: `PhonologyEngine.resolve_affix` lemma niteliklerini alıyor (FRONT/BACK_HARMONY → ünlü uyumu çevirisi); compiler/decompiler çağrı noktaları kök niteliğini geçirir.
  - Sözlük verisi (satır 52.373 / lemma 48.200 sabit; çapa SHA beyanlı 3×): `et`/`fehmet` VOICING (`edeceğim`), `imkân`/`hâl`/`ihtimal` â-uyum istisnaları (`imkânı`, `hâli`, `ihtimali`), `de`/`ye` FRONT_HARMONY (ünlüsüz-kalan gövde kaynaşması: `diyor`, `yiyor`).
  - -(I)yor ünlü kaynaşması (`anlıyor`/`arıyor`/`oynuyor`/`okuyor` sınıfı, 8 vaka + regresyonlar); NEG+(I)yor budama düzeltmesi (`anlamıyor` sınıfı çözülür; fonoloji artık ölü kod değil).
  - Morfotaktik: isim-soylu şahıs kenarları (`iyiyim`, `nasılsın`, `evdeyim`; çıplak NOUN_ROOT bilinçli hariç — `evim` iyelik ikilemesi korunur) ve ADJ→isim türetimleri (DERIV_lIk/lI/sIz/CI: `hayranlık`, `güzellik`, `güzelsiz`).
  - Decompiler sağlamlaştırma: PAST_PERSON override önceliği (`geldik` sınıfı geri geldi), kök-bağlı aday seçimi (`iyiyim`/`hastayım` üretim roundtrip). Test paketi **495 passed / 1 xfailed**.
- **Faz-3 — külliyat v2 (29,1M token):** GTS tanım çıkarıcı (128.327 satır — kaynak tavanı kanıtlı), Wikipedia çok-parça akışı (27M token, resume'lu), birleşme betiği `scripts/assemble_kulliyat_v2.py` — sözlük kapsamı %14,7 → **%95,58**; katmanlı %2 val dilimi + `.bin.meta.json` provenance kapısı; `scripts/eval_ce_val.py` pencere-CE değerlendiricisi.
- **T3.4/T3.5 — devam-ön-eğitim `data/anka_taban_v3.pt` + değerlendirme:** 1 epok (14.226 adım, 12,9 sa), kayıp 3,59 → 3,31 (son200 ±0,17), LR 2e-4→2e-5 tam anneal. Düz metinde net iyileşme: kulliyat_v2 val CE 3,8205 → **3,1936** (PPL 45,6 → 24,4; −%16,4 CE); eski a1r pencere-CE 3,4899 → 3,2734. SFT biçiminde bilinçli/ölçülmüş gerileme: masked SFT val CE 2,3049 → 3,4789 (saf-korpus koşumu, SFT-replay yok), dil bilgisi paketi güveni 0,9998 → 0,0726 — **v3 ceket tabanı olarak KULLANILMAZ**; ceket hattı için SFT-replay (P2.6) şart. Ölçüm kayıtları: `data/eval/t34_v3_degerlendirme_2026-11-04.md`, `data/eval/t34_egitim_ozet_2026-11-04.md`.

### Değişti (Changed)
- Hüküm ölçütü netleştirmesi: T-0209 kayıtlarındaki "Val CE 2,3049" **masked SFT val CE**'dir (pencere-CE 3,4899 ayrı satırdadır); eşik denetimleri artık ölçüt-metrik adıyla yazılır.

## [1.12.0] - 2026-11-04

### Değişti (Changed)
- Ölçüm-kanıtlı doküman senkronu (inceleme: trllm-inceleme-sentez-20261103): Zero-OOV rozeti dürüstleştirildi (UNK %4–11), Mermaid lemma sayıları düzeltildi (48.200/52.373), anka_bellek nokta sayısı 36→46.
- **Faz-1 kod düzeltmeleri** (kalite-inceleme bulguları, TDD ile kapatıldı):
  - `src/llm/tokenizer.py` — U+2019 (tipografik kesme) encode regex sınıfına alındı; apostrof dalına boş-gövde koruması eklendi: kesme kelimeyi çerçeveliyorsa (ör. `’Merhaba’`) inflection dalına girilmez, kelime kesmeler soyularak genel derleme yoluna düşer — `<UNK>`/kelime kaybı (`'[?]'`) yaşanmaz (`tests/test_u2019_typographic.py`).
  - `src/compiler/decompiler.py` — ondalık birleştirme lookahead'i Türkçe virgüle genişletildi (`"3,14"` artık `"3, 14"` değil `"3,14"`); `'.'` ve `','` için ortak bilinçli sınırlama (etiket akışında `rakam . rakam` / `rakam , rakam` görünümü cümle/listeden ayırt edilemez) kod yorumunda belgelendi ve kasıtlı-takas pin testleriyle sabitlendi (`tests/test_decimal_roundtrip.py`).
  - Bayat varsayılanlar temizlendi: `verify_rag.py` taban modeli `data/anka_taban_pure.pt`'ye bağlandı; `rag_tool.py` koleksiyon varsayılanı `anka_bellek`, `storage_path=None` (remote/bellek-içi), sözlük yolu kanonik `data/rebuild/vocab_anka_r1_33114.json`; `scripts/prepare_wiki_dataset.py` aynı kanonik sözlüğe hizalandı.

## [1.11.0] - 2026-10-02

### Eklendi (Added)
- **T-0209 — Marangozluk Dikey Ceket Ayrışımı ve Saf Akıcı Taban Model (`anka_taban_pure.pt`):**
  - Taban model içindeki ahşap/marangozluk sızıntıları temizlenerek `data/pedagogy/pure_base_sft.jsonl` (4.498 kayıt) veri setiyle marangozluktan arındırılmış saf taban model `data/anka_taban_pure.pt` (Val CE 2.3049, pencere-CE 3.4899) 4:1 SFT:Pretrain ve KL $\beta=0.2$ korunarak sıfırdan eğitildi.
  - Bağımsız **Marangozluk Ceketi (`anka_marangoz.pt`)** üretildi: 6.123 kanonik marangozluk SFT kaydı (`data/pedagogy/marangoz_canonical_sft.jsonl`, meşe ağacı ontolojisi dahil) ile saf taban üzerine eğitildi (Val CE 1.0403).
  - Canlı Gateway (`scripts/baslat_canli_gateway.py`), saf taban (`anka_taban_pure.pt`), iki bağımsız uzman ceket (`gardener`: `data/anka_bahcivan.pt`, `carpenter`: `data/anka_marangoz.pt`) ve `anka_router_v2.pt` ile MoE mimarisinde ayağa kaldırıldı.
- **T-0208 — TriModalRouter v2 (5 Sınıf) & Dinamik Uzman Dağıtımı:**
  - TriModalRouter 3 sınıftan 5 sınıfa genişletildi (`grammar_core`, `pedagogy`, `carpenter`, `gardener`, `legal`).
  - Dinamik uzman seçimi: Gateway (`AgentGateway`), yönlendiricinin seçtiği birincil uzmana göre (`expert_models`) ilgili uzman ağırlıklarını (`KristalLM`) dinamik olarak devreye sokar.
  - `data/anka_router_v2.pt` 5-sınıflı yönlendirici modeli eğitilip tescillendi.
- **T-0205..T-0207 — Bahçıvanlık Dikey Ceketi (`anka_bahcivan.pt`) & Canlı Doğrulama:**
  - Bahçıvanlık dikey alanı için bağımsız uzman ceket `data/anka_bahcivan.pt` eğitildi.
  - Model tutarsızlık ve akıcılık testleri yapılarak botanik ve tarım sorgularında uzmanlaşma sağlandı.
- **T-0167..T-0183 — Gateway Yetkinlikleri ve Bellek İyileştirmeleri:**
  - `/api/query` arayüzüne `temperature`, `top_k`, `conditioned` alanları eklendi.
  - Web UI (`src/gateway/static/index.html`) güncellendi.
  - Qdrant RAG eşik değeri 0.33 olarak kalibre edildi. Test paketi 320 teste ulaştı.

## [1.10.0] - 2026-09-28

### Eklendi (Added)
- **T-0151 — `kristal_bellek` → `anka_bellek` Koleksiyon Yeniden-Adlandırması:**
  - Kod tabanı genelinde 7 dosyada 36 geçişle koleksiyon adı `anka_bellek` olarak güncellendi (`vector_memory.py`, `agent_gateway.py`, `pedagogical_supervisor.py`, `sanitize_vector_memory.py`, `sanitize_all_accumulated_datasets.py`, `run_agent_arena.py`, `test_agent_gateway.py`).
  - `generate_kristal_vector` fonksiyon adı ve tokenizer/model marka adları korundu; `VectorMemory()` kurucu varsayılanı ve `_resolve_target_memory` `anka_bellek` ile hizalandı; bilinmeyen koleksiyon adında fail-closed `ValueError` doğrulandı (commit `a9a5b03`, koşum-2 6/6 GEÇTİ, damga `2026-09-28T06:33:06Z`).
- **T-0152 — `data/qdrant_db/` Disk-Artefakt Temizliği:**
  - T-0148 Tur-B 4B gereği kurucu varsayılan `storage_path`'in kaldırılmasının ardından diskte kalan 6 dosya (toplam 304.437 bayt, ~304 KB) operatör onayıyla silindi (`.lock`, `meta.json`, `simulasyon_bellek`, `test_temp_coll`, eski-ad `kristal_bellek`, `muhakeme_bellek`). Canlı Qdrant'ta 36-nokta yeşil durum korundu (commit `256c9e5`).
- **T-0153 — Canlı-Migrate `kristal_bellek` → `anka_bellek`:**
  - Uzak Qdrant sunucusunda (`192.168.1.9:6333`) nokta kopyası (verbatim migrate) yöntemiyle 36 kanonik RAG belgesi birebir taşındı; dense 768 Cosine + sparse BM25/IDF + `on_disk_payload=true` şeması kuruldu, self-retrieval doğrulandı, eski koleksiyon `delete_collection` sarmalayıcısıyla silindi; 9 yabancı koleksiyon korundu (commit `9f509cb`, 6/6 GEÇTİ, damga `2026-09-28T06:44:43Z`).
- **T-0154 — TriModalRouter Eğitilmiş Ağırlıklar (3-Sınıf):**
  - Prompt embedding (768), merak vektörü (`CuriosityEngine`, 768) ve multimodal gating üzerinden 3 sınıflı (`grammar_core`, `pedagogy`, `carpenter`) yönlendirici CPU AdamW ile 3 epoch eğitildi (val top-1 **0,93**, baseline **0,2867**; train kayıp 0,3604 → 0,1890 azalan). İkinci koşumda deterministik bit-özdeşlik (`state_dict` SHA `9b85f951…`) sağlandı; `data/anka_router.pt` (SHA `64527c72…`) üretildi (commit `8bab7ae`, 6/6 GEÇTİ, damga `2026-09-28T06:58:13Z`).
- **T-0155 — Gateway TriModalRouter Eğitilmiş Ağırlık Entegrasyonu:**
  - `src/rag/epistemic_agent.py` içine `router_state_path` parametresi ve fail-closed `load_trained_router_state` fonksiyonu (dosya yoksa/şema uymazsa `RuntimeError`) eklendi.
  - `src/gateway/agent_gateway.py` `create_default` varsayılanı `"data/anka_router.pt"` olarak sabitlendi; 300-val kümesinde 279/300 (**0,93**) doğruluk birebir yeniden üretildi (commit `a6a20ad`, koşum-2 6/6 GEÇTİ, damga `2026-09-28T07:16:03Z`).
- **T-0156 — Pedagogy Daraltma ve Router Yeniden-Eğitimi:**
  - Pedagogy kaynakları 5'ten 4 dosyaya daraltıldı (`parenting_canonical.jsonl` çıplak-kelime morfolojisi ve `grammar_core` ile 1.097 örtük metin paylaştığı için elendi). 7.048 tekil metinlik havuzdan 600 örnek seçildi (`grammar_core` kesişimi 0, parenting üyeliği 0).
  - Model yeniden eğitilerek pedagogy train başarısı **416/500 → 498/500**'e çıkarıldı; val top-1 **1,00** (baseline 0,24), val karışım matrisi köşegen 300/300 oldu.
  - `data/anka_router.pt` operatör onayıyla güncellendi: eski SHA `64527c72…` → yeni SHA `44a46d89f3d4260c86f1aa0aa4756b28321f4455c277ff8a8e4dea4c1e85b36a` (state_dict SHA `d369b3cdd25484ab679cd61321f3ae614e932166fb8ce6bd5f9dfa4c99fb50bf`, commit `7eafe53`, 8/8 GEÇTİ, damga `2026-09-28T16:19:27Z`).
- **T-0157 — Gateway İnsan-Okunur Üretim Onarımı:**
  - `src/rag/epistemic_agent.py` içinde `YAPISAL_BASTIRMA_JETONLARI` (PAD, BOS, INSTRUCTION vb. 7 jeton) tanımlandı ve üretim sırasında argmax öncesi `-inf` ile maskelendi. Boş maske durumunda fail-closed `RuntimeError` konuldu.
  - `process_query` çıktısında UNK korunurken yapısal etiketler temizlendi ve `decompile_sentence(…, capitalize=True)` ile tüm çıktılar büyük harfle başlatıldı (commit `db5858e`, koşum-2 6/6 GEÇTİ, damga `2026-09-28T07:56:36Z`).
- **T-0158 — Canlı Gateway Başlatma Kanıtı:**
  - Canlı gateway `http://127.0.0.1:8080` üzerinde T-0156 router ağırlıkları (`d369b3cd…`) ve uzak Qdrant (`192.168.1.9:6333`, 36 belge) köprüsüyle arka planda ayağa kaldırıldı. REST `/api/query` çağrısında 17 anahtarlı yanıt, capitalize edilmiş temiz Türkçe çıktı ve deterministik çalışma doğrulandı (`.agent-bus/notes/T-0158.md`).
- **T-0159 — Belge Hizalaması (README.md + USER_GUIDE.md):**
  - `README.md` ve `USER_GUIDE.md` güncel test tabanı (99/99 → **307/307**), sözlük ayrımı (taban 32.852 ≠ külliyat 33.114), model soyağacı (`anka_base_v2.pt`, `anka_router.pt`), `/api/query` JSON gövdesi (`query`, `instruction`, `mode`) ve fail-closed `VectorMemory` mimarisiyle tam senkronize edildi (commit `9f227de`).
- **T-0160 — TUR-X: Kalıcı Başlatıcı ve Parametre Normalizasyonu:**
  - `scripts/baslat_canli_gateway.py` oluşturuldu; fail-closed router SHA çıpası (`d369b3cd…`) ve `--port` argümanı eklendi.
  - `src/rag/epistemic_agent.py:234` içindeki ölü varsayılan `max_new_tokens` 40'tan canlı çağrıyla uyumlu **45**'e normalize edildi (commit `366f5a3`).
- **T-0161 — Soru Filtresi Şartnamesi ve Router Koşul Doğrulaması:**
  - Pedagoji 4-dosya havuzunda soru işareti (`?`) dağılımı ampirik olarak ölçüldü: toplam 7.540 kayıt, 7.048 tekil (%94,40 soru içeren, %5,60 içermeyen).
  - Soru içerenleri dışlama hipotezinin (Kol-A: 395 tekil) router için gereken 600 tekil örneği karşılayamadığı (`395 < 600`) matematiksel olarak kanıtlandı. Soru filtresi kuralıyla (Kol-B: 6.653 tekil havuz, `?` oranı %100) model eğitimi ve doğrulama koşulları test edildi (val top-1 **0,9933**, train 500/500/500, state_dict SHA `c8ced1f0…` bit-özdeş determinizm); donmuş `data/anka_router.pt` başarıyla korundu (commit `366f5a3`, 8/8 GEÇTİ, damga `2026-09-28T17:23:05Z`).
  - **Operatör kararı (28 Eyl 2026, AskUserQuestion):** filtre **VAZGEÇİLDİ** — madde "uygulanabilir-değil" olarak kapatıldı (Kol-A kanıtı + Kol-B tanı-koşumu '?'-metinlerin eğitimde sorun çıkarmadığını gösterdi; kapanış-kaydı notes T-0161.md, damga `17:32:40Z` BETİKTEN). Şartname-yazım kusuru kaydı: kesin-çıkarma kuralı havuz-envanteri ölçülmeden sabitlenmişti (İLAN-formülasyon-kusuru dersi, şartname-yazarı tarafında).
- **T-0162 — TUR-A: `test_model.py` Bayat-Default Onarımı + p5_probe Kaydı:**
  - `test_model.py:25-26` bayat default'lar gündem-kanonik çıpayaya taşındı: `data/kristal_model.pt` (SİLİNMİŞ) + `data/vocab.json` (31.357) → `data/anka_base_v2.pt` (`d0f415f3…`, canlı-gateway'inki birebir) + `data/rebuild/vocab_anka_r1_33114.json` (**33.114** külliyat); CLI `--checkpoint/--vocab`, fallback zinciri ve `resize_state_dict` yolu aynen korundu. Koşum kanıtı (RC=0, MPS, sözlük `33114`, 4+4 olgu, hüküm-dışı): `data/eval/t0162_test_model_kosum_2026-09-28.log` (143 satır).
  - `data/eval/p5_probe_archive.jsonl`'daki T-0145 probe kalıntısı (+1 satır, append-only kanıt-günlüğü) REVERT yerine kayıt-commit ile kapatıldı (İLAN `t0162_tura_ilan_20260928.md`, damga `17:35:51Z` BETİKTEN).

## [1.9.0] - 2026-09-16

### Eklendi (Added)
- **F2 — Bayat `.bin`'lerin yeni sözlükle yeniden derlenmesi (eski artefaktlar korunarak):**
  - `data/train_chat_balanced.bin` yeniden derlendi (sözlük **32.852** + `literal_entity_mode=True`): 3.120.000 token, **max id 32.850**, noktalama bloğu **180.336**, kesme 39.706 — eski artefaktta noktalama **0** idi. Bağımsız yeniden koşum **bayt-özdeş** (T-0044).
  - `data/train_balanced_sft_v2.bin` **yeni ad** olarak 7 jsonl kaynaktan derlendi: 1.793.433 token, noktalama 180.336; eski `train_balanced_sft.bin` **korundu** (T-0045). 8. kaynak (`future_train_vector.jsonl`, diskte 0 B) kullanıcı kararıyla **hariç** tutuldu.
  - Eğitim hattı `_v2`'ye geçirildi; model artık **yüklenen sözlükten** kuruluyor (32.852) ve `resize_state_dict` +36 satır padding'i `[SOZLESME_UYARI]` ile **görünür** biçimde yapıyor (T-0046).
- **Donmuş-yazım kapıları:** `run_goal_pipeline.py`, `train.py`, `train_dpo.py`, `retrain_clean_models.py` yazımdan **önce** `check_frozen_save_path` çağırıyor ve operatör onayı (`--allow-frozen-write`) istiyor; kanonik yardımcı `src/llm/frozen_guard.check_frozen_save_path` (T-0047…T-0049).
- **`<PAD>` kayıp maskesi (`train.py`):** eğitim kaybında dolgu token'ları **varsayılan olarak maskelenir** (`--no-pad-mask` ile kapanır). Kontrollü ikiz deney (aynı taban/veri/adım, yalnız bayrak farkı): maskesizde `<PAD>` en sık üretilen token (**39-65**), maskelide **0** (T-0053).
- **F3 — tabana yetkinlik tamamlama:** önce **yedek** (`scratch/f3_backup_2026-09-16/`, 5 checkpoint, sha-özdeş + `torch.load` ile açılabilirlik kanıtı), sonra 2×1000 adımlık koşumlar (`kristal_model_f3_sft.pt`, `kristal_model_f3.pt`) ve maskeli yeniden koşum (`kristal_model_f3_clean_sft.pt`, `kristal_model_f3_clean.pt`) (T-0050/T-0052/T-0053/T-0054).
- **Test:** `tests/test_pad_loss_mask.py` — maskenin **iki yönlü** kanıtı (maskeli kayıp PAD konumlarına duyarsız, maskesiz duyarlı) + regresyon → paket **195 passed**.

### Bilinen sınırlar (Known limitations)
- `kristal_model_f3.pt` **`<PAD>` yozlaşması** taşır (maskesiz reçeteyle eğitildi) → **F4 ceket eğitiminin tabanı olarak kullanılmamalı**; maskeli yeniden koşum (`f3_clean`) esas alınmalı.
- **Kayıp değerleri maske durumuna bağlıdır:** aynı rejimde maskeli **1,5836** / maskesiz **6,8515** (~4×). Maskeleme öncesi kayıplarla (5,3955 / 3,6530 / 2,4404 / 0,9447) **doğrudan kıyaslama yapılmamalı**.
- Eğitim koşumları sırasında makinede GPU tüketen başka iş çalıştırılmamalı: aynı makinede tarayıcı/video açıkken adım süresi **0,43 → 3,45 sn/adım**'a çıktı (T-0052 ölçümü, nedeni kullanıcı tarafından teyit edildi).

## [1.8.0] - 2026-09-13

### Eklendi (Added)
- **3 Yollu Bölme Protokolü — Soru Düzeyinde Sıfır Çakışma (`scripts/prepare_b1_5_datasets.py`):**
  - Normalize soru metni (`clean_q`) ve normalize cevap metni üzerinden çift anahtarlı Union-Find kümelemesi ile `Train ∩ Test = 0`, `Train ∩ Val = 0`, `Val ∩ Test = 0` **soru düzeyinde** garantili bölme (`data/b1_5_splits/train.jsonl`, `val.jsonl`, `test.jsonl`).
  - **Beyan edilen sınır:** Gönderilen bölme dosyaları düzeltme öncesi kodla üretildiğinden cevap düzeyinde sızıntı taşır — test cevaplarının 704/1.622'si (%43,4), val cevaplarının 717/1.622'si (%44,2) train kümesinde de bulunur. Dosyalar bilinçli olarak yeniden üretilmemiştir (kullanıcı kararı, 14 Eyl 2026). Ölçüm: `data/eval/b1_5_split_leakage_report.json`.
  - Külliyat dengelendi ve tekleştirildi (Dedup): Marangozluk (3.825 tekil), Türk Tarihi (6.507 tekil), Lise Temel Bilim (298 tekil), Edebiyat (198 tekil), Ortaokul (125 tekil), Parenting morfoloji tavanı (5.300 dengeli kayıt). Toplam 16.253 kayıt.
- **Sözcüksel Taban Modeli (Null Hipotezi - `scripts/evaluate_lexical_baseline.py`):**
  - Test verisine kesinlikle bakılmadan, **yalnızca** `train.jsonl` (13.009 örnek, 35.284 terim) üzerinden eğitilen TF-IDF sözcüksel tabanı.
  - Diskte kilitli sabit test adayları üzerinde taban tahminleri hesaplanarak `lexical_preds_hard.json` ve `lexical_preds_random.json` olarak kaydedildi.
- **Diskte Sabit Aday Kümeleri ve Eşleştirilmiş McNemar Testi (`scripts/evaluate_b1_5_rigorous.py`):**
  - Diskte kilitli $N=660$ Zor-Negatif (Biçimbirim Jaccard en benzer çeldiriciler) ve $N=660$ Rastgele Çeldirici kütükleri (`test_candidates_hard.jsonl`, `test_candidates_random.jsonl`).
  - Model log-olasılıkları ile sözcüksel taban arasında süreklilik düzeltmeli McNemar $\chi^2$ ve tam çift yönlü binom $p$-değeri hesaplama motoru.
  - **Doğrulama Sonuçları:**
    - Marangozluk ($N=300$): Model **%92.67**, Taban %34.67, $\chi^2 = 162.66$, $p = 1.40 \times 10^{-46} \implies$ **BAŞARILI** ($p < 0.05$).
    - Türk Tarihi ($N=300$): Model **%15.67**, Taban %30.33, $\chi^2 = 15.94$, $p = 5.40 \times 10^{-5} \implies$ **BAŞARISIZ** (Model $\le$ Taban, RAG zorunluluğu kanıtlandı).
    - Lise Temel Bilim ($N=29$): Model %37.93, Taban %58.62 $\implies$ Tanımlayıcı ($N < 300$, hüküm yok).
    - **Makro (Katman-Eşit) Ortalama (5 Katman):** Model **%37.20**, Taban **%39.21** $\implies$ **TABAN ÜSTÜN**. Örneklem-ağırlıklı toplam (%51.97) yalnızca marangozluk soru hacminin ağırlığını yansıtmaktadır.
- **Türk Tarihi PMI / LM Prior Derin Ayrıştırma Tanısı (`scripts/diagnostics_history_gap.py`):**
  - $N=300$ Türk Tarihi zor-negatif sorusunda standart $\log P(A \mid Q)$ ile boş prompt dil modeli öncülü çıkarılmış $\text{PMI} = \log P(A \mid Q) - \log P(A)$ karşılaştırıldı.
  - Dil modeli öncülü çıkarıldığında Top-1 doğruluğu %15.67'den **%38.33**'e fırladı (sözcüksel tabanı geçti), ortalama sıra 4.62'den **2.48 / 10**'a indi, Top-3 **%78.33** ve Top-5 **%93.67** oldu.
  - Soruya semantik koşullanma sinyali mevcuttur ancak parametrik ağırlıklardaki yüksek frekanslı şablon öncülü altında maskelenmektedir; RAG Gezgini ampirik olarak zorunludur.
- **Marangozluk $N=100$ Held-Out Bağımsız Üretim Kalite Testi (`scripts/evaluate_carpenter_generation_100.py`):**
  - Ezber Oranı: **%0.00** (Eşik: <%10, GEÇTİ).
  - Tutarsızlık Oranı: **%8.00** (Eşik: <%5, KALDI).
  - ROUGE-L: **0.3849** (Medyan: 0.3972, Eşik: >=0.35, GEÇTİ).
  - Soruyla İçerik Kesişimi: **%53.00** (Eşik: >=%80, KALDI).
  - Hüküm: **BAŞARISIZ (2/4)**; çoktan seçmeli ayırt etme gücü (%92.67) yüksek olsa da küçük modellerde serbest sentaks sentezinde zaaf sürdüğü doğrulandı.
- **Katman 4 Toplu Üretim Kalite Metrikleri ($N=100$ Genel Held-out):**
  - Ezber Oranı: **%0.00** (Ön-kayıtlı eşik: $< \%10.0$, eğitimdeki 163.779 4-gram'dan sıfır ezber).
  - Koşullanma Skoru: **ROUGE-L 0.4655** (Ön-kayıtlı eşik: $\ge 0.35$, parenting kutupları ortalamayı yükseltmektedir).
  - Tutarsızlık Oranı: %39.00 (Test kümesindeki %35 parenting kök etiket çıktılarından, %3 tarih cümle kesilmelerinden, %1 marangozluktan kaynaklı).
- **Doğrulanmış Model Mimarisi ve Parametre Dökümü (`KristalLM`):**
  - Model tensör düzeyinde doğrudan sayıldı: Toplam parametre sayısı **92.966.960 (~93M)** (Transformer gövdesi: 42.528.768, Kelime tabloları: 50.438.192, %54.2).
  - Ağırlık paylaşımı (Weight Tying) bulunmamaktadır (`model.lm_head.weight is model.embedding.embedding.weight == False`).
  - FFN mimarisi iki katmanlı Vanilla GELU'dur (`Linear(768, 3072) -> GELU() -> Linear(3072, 768)`). SwiGLU iddiası düzeltildi.
  - Sıfırdan eğitilen 93M model 2.5M token ile Chinchilla optimalinin (%0.13) binde biri oranında veri açlığı yaşamaktadır; kelime tablosunun %85.3'ü (27.991 token) sıfır gradyan almıştır.
- **Faz B2 RAG-Sentez Pilot Protokolü (`implementation_plan.md`):**
  - Kopyalamayı önleyen Üçlü Sentez Metriği (Sadakat $\ge \%60$ + Uzunluk $\le 1.5\times$ + Soru Kökü $\ge 2$).
  - Üç karşılaştırmalı baz hat (Zero-shot, Belge-İlk-Cümle, Rastgele).
  - Varlık etkisini ölçen Kol A vs. Kol C tasarımı ve `block_size=256` bağlam penceresi.
  - Stratified Bootstrap %95 GA karar bantları ve Val Loss tabanlı FAIL-A (veri açlığı) vs. FAIL-B (mimari tıkanıklık) ayrımı.
- **Kök Sözlüğü & Ontoloji Frekans Aydınlatması (`roots.tsv` & `vocab.json`):**
  - `roots.tsv`: 53.109 satır, 48.936 tekil lemma (33.245 NOUN, 10.364 VERB, 6.352 ADJ, 2.024 ADV, 660 PROPER_NOUN).
  - 16.253 kayıtlık eğitim külliyatında görülen lemmalar: 4.825 (%9.86), külliyatta henüz geçmeyen geniş TDK GTS ontolojisi: 44.111 (%90.14).
  - Model kelime dağarcığı: 32.816 token (32.715 kök embedding'i + 101 dilbilgisi eki/özel belirteç).
- **Phase B2 Uçtan Uca RAG Ön-Kayıt Protokolü (`pre_registration_b2_rag.md`):**
  - Dört operasyonel yargıç (`QueryRuleJudge`, `BidirectionalFaithfulnessJudge`, `AbstainExactMatchJudge`, `NgramCardinalityJudge`) ve iki aşamalı fallback mekanizması (Tier 1 hiperparametre ince ayarı, Tier 2 modüler/45M mimari fallback) ön-kaydedildi.
- **Morfoloji Regresyon Test Paketi (`tests/test_morphology_regression.py`):**
  - E7 morfoloji koruma kuralını denetleyen 100 altın standart morfolojik analiz testi (`tests/morphology_regression_100.json`) ve kök sözlük bütünlük testi; toplam birim test sayısı 99/99 (%100 yeşil) oldu.
- **Hızlı Tensör Önbellekleme ve MPS Eğitimi (`scripts/train_step_b1_5_rigorous.py`):**
  - Blok boyutu 128 ve önceden hesaplanmış `sign_mask` tensörleri ile MPS üzerinde adım başına eğitim süresi 4.7 saniyeden 0.58 saniyeye indirildi.
  - Validation loss her epoch'ta düzenli olarak düştü ($2.0974 \to 1.6339 \to 1.5589 \to 1.5525$, PPL: 4.72); Epoch 3 checkpoint'i (`kristal_b1_5_best.pt`) seçildi.

### Değiştirildi (Changed)
- **Kelime Dağarcığı & Kök Sözlüğü Hijyeni (`data/lexicon/roots.tsv` & `data/vocab.json`):**
  - Tek haneli rakamlar (`0`..`9`) ve noktalama işaretleri (`.`, `,`, `(`, `)`, `:`, `;`, `"`, `-`, `?`, `!`) morfem seviyesinde tokenize edilecek şekilde genişletildi.
  - Külliyatta frekansı $\ge 20$ olan 660 adet sık geçen özel isim/terim kökü deterministik olarak eklendi.
  - Kelime dağarcığı 32.137'den **32.816** token'a çıkarıldı (+679 token).
- **Kanal Normalizasyonu (Canonical Format):**
  - Tüm veri kütükleri standart `<INSTRUCTION> ... </INSTRUCTION> <INPUT> ... </INPUT> <OUTPUT> ... </OUTPUT>` kanallarına dönüştürüldü; çiftlenen üretici önekleri temizlendi, boş girdi kusurları giderildi.

---

## [1.7.0] - 2026-09-13

### Düzeltildi (Fixed)
- **Şablon Çöküşü (Mode Collapse) Kök Neden Çözümü:**
  - 1931 Türk Tarihi SFT ve Chat kütüklerinde okuma anlama sentetik çıktılarından kalan 281 adet `"Metinde belirtildiği gibi,"` ve `"Metne göre,"` kalıbı tamamen ayıklandı (0 adet kaldı).
  - SFT dağılımını tek bir çekim noktasına kilitleyen öncül dağılım kırıldı; doğrudan persona soru-cevapları ve abstain (çekinik) örnekleri enjekte edildi.
- **Decompiler Fonetik Sentez & `y` Kaynaştırma Düzeltmesi (`src/compiler/morphotactics.py` & `src/compiler/decompiler.py`):**
  - Ek çizgesinde `COPULA_PAST`, `COPULA_EVIDENTIAL` ve `COPULA_COND` geçişleri `(y)DI`, `(y)mIş`, `(y)sA` olarak düzeltildi.
  - Ünlüyle biten fiil ve isimlerde kaynaştırma harfinin düşmesi engellendi (`göstermektedi` ➔ `göstermekteydi`, `tanımlanmaktadı` ➔ `tanımlanmaktaydı`).
  - Sessizce yutulan `<UNK>` ve `<NUMBER>` belirteçlerinin decompiler'da `[?]` ve `[sayı]` olarak korunması sağlandı.
- **CLI Girdi Doğrulaması ve Boş Enter Koruması (`chat_prompt.py`):**
  - Boş enter basıldığında menünün sessizce tekrar basılması yerine bilgilendirici sarı uyarı mesajı eklendi.

### Eklendi (Added)
- **Özel İsim Genişletmesi & Sıfır OOV Koruma (`data/lexicon/roots.tsv` & `data/vocab.json`):**
  - 63 temel tarihi/coğrafi varlık (`Atatürk`, `Anadolu`, `Çin`, `Pers`, `İskit`, `Orhun`, `Cengiz`, `Timur`, `Roma`, `Selçuk`, `Osmanlı` vb.) sözlüğe eklendi.
  - Kelime dağarcığı 31.357'den 32.137'ye çıkarıldı (+780 kayıtlı morfem).
  - Model doğrulaması: "Türk kelimesinin kökeni?" sorgusunda `Türk` artık `<PROPER_NOUN>` etiketine düşmeden doğrudan kök token olarak derlenmektedir.
- **Akıllı Checkpoint & Model Yönlendirmesi (`chat_prompt.py`):**
  - Persona 6 (Ahşap ve marangozluk) seçildiğinde otomatik olarak `data/kristal_carpenter_model.pt` yüklenir.
  - Persona 7-9 veya genel sohbet seçildiğinde otomatik olarak `data/kristal_model.pt` yüklenir.
  - Menü ↔ Checkpoint uyumsuzluğu tamamen giderildi.
- **Çıkarım Zamanı Logit Maskelemesi:**
  - `chat_prompt.py` içinde modelin çıktı üretirken `<PAD>`, `<BOS>`, `<INSTRUCTION>`, `</INSTRUCTION>`, `<INPUT>`, `</INPUT>`, `<OUTPUT>`, `<PROPER_NOUN>`, `<UNK>`, `<NUMBER>` etiketlerini üretmesi `-inf` logit maskesiyle engellendi.
- **M1-M10 Otomasyonel Karşılaştırma Testi (`scripts/evaluate_sft_benchmarks.py`):**
  - Aynı soruları farklı personalar ve checkpoint'ler altında çalıştırıp şablon klonunu, persona ayrışmasını ve terim yoğunluğunu ölçen standart değerlendirme harness'i eklendi.
- **Test Kapsamı:**
  - `tests/test_decompiler.py` genişletildi; tüm testler 97/97 (%100 yeşil) seviyesine ulaştı.

### Değiştirildi (Changed)
- **5 Aşamalı Monoton Eğitim Boru Hattı (`scripts/retrain_clean_models.py`):**
  - Causal Prompt Masking ile hedef odaklı eğitim yapıldı.
  - Aşama 1 (Pretrain): Kayıp 10.53 ➔ 4.52.
  - Aşama 2 (Balanced SFT): Kayıp 6.03 ➔ 3.83.
  - Aşama 3 (Chat SFT): Kayıp 7.46 ➔ 3.67.
  - Aşama 4 (DPO): Kayıp 0.679 ➔ 0.674.
  - Aşama 5 (Carpenter AI): Kayıp 4.89 ➔ 0.6206.

---

## [1.6.0] - 2026-09-12

### Eklendi (Added)
- **1931 Türk Tarihi Ders Kitapları Sentetik Veri Seti Entegrasyonu (`onkanat/turk-tarihi-1931-sft-dpo`):**
  - Maarif Vekaleti 1931 liseler için 4 ciltlik Türk Tarihi kaynaklı 6.477 SFT (`data/pedagogy/turk_tarihi_sft.jsonl`), 6.071 Chat diyalogu (`data/pedagogy/turk_tarihi_chat.jsonl`) ve 406 DPO tercih çifti (`data/pedagogy/turk_tarihi_dpo_tokenized.jsonl`) projeye dahil edildi.
- **Tarih Veri Hazırlık ve Entegrasyon Boru Hattı (`scripts/prepare_turk_tarihi_pipeline.py`):**
  - HF veri setini otomatik formatlayan, DPO çiftlerini tokenize eden, sözlük taraması yapan ve Qdrant `simulasyon_bellek` koleksiyonuna tarihsel bilgi kartlarını indeksleyen uçtan uca betik eklendi.
- **Pedagojik Süpervizör & Ajan Arenası Tarih Müfredatı (`history_1931` & `turk_tarihi`):**
  - `src/gateway/pedagogical_supervisor.py` içine 1931 Türk Tarih Tezi, Orta Asya göçleri ve Sümer-Hitit medeniyet bağıntılarını sınayan yerleşik pedagojik problar eklendi.
  - `scripts/run_agent_arena.py` CLI seçeneğine `--domain history_1931` ve `turk_tarihi` parametreleri entegre edildi.
- **3 Aşamalı Sıralı Model Eğitimi (SFT ➔ Chat ➔ DPO):**
  - **Aşama 1 (SFT):** `data/train_pedagogy_highschool.bin` (52.739 örnek, 2.34M token) üzerine 200 adım MPS eğitimi (Kayıp: 2.59 ➔ 3.11).
  - **Aşama 2 (Chat):** `data/train_chat_balanced.bin` (21.875 örnek, 2.80M token) üzerinde causal prompt masking ile 200 adım MPS eğitimi (Kayıp: 3.96 ➔ 1.73, sohbet yapılarında 0.43 seviyesi).
  - **Aşama 3 (DPO):** `train_dpo.py` üzerinden dondurulmuş referans SFT modeli ile aktif Chat modeli arasında Bradley-Terry sigmoid kaybı optimizasyonu ile 100 adım CPU eğitimi (Kayıp: 0.64 ➔ 0.38, %39.8 düşüş).
- **Morfemik Sözlük Genişletmesi & Ağırlık Cerrahisi:**
  - Tarih metinlerindeki 17 yeni morfem (`aligned`, `muvasala`, `inkıraz`, `ihtilat`, `nehiy`, `kopça`, vb.) `data/vocab.json`'a işlendi (31.340 ➔ 31.357), `kristal_model.pt` ağırlık matrisleri sıfır-unutma garantisiyle genişletildi.
- **Qdrant RAG Bellek Genişletmesi:**
  - `simulasyon_bellek` koleksiyonuna 300'den fazla tarihsel bilgi kartı işlenerek toplam belge sayısı 4.618'e yükseltildi.

### Değiştirildi (Changed)
- **`scripts/prepare_pedagogy_high_school_dataset.py`:** Türk Tarihi SFT verisi temel lise müfredatına dahil edildi.
- **`scripts/prepare_chat_balanced_dataset.py`:** Çok turlu tarih diyalogları dengeli sohbet havuzuna entegre edildi.
- **`scripts/train_chat_sft.py`:** CLI argüman desteği eklendi (`--data`, `--steps`, `--batch-size`, `--device`, `--base-model`).
- **`train_dpo.py`:** Ayrı aktif model (`--active-model`) ve referans model (`--ref-model`) desteği ile dinamik CLI parametreleri (`--steps`, `--batch-size`, `--beta`, `--data`) eklendi.

---

## [1.5.0] - 2026-09-11

### Eklendi (Added)
- **Çift Çıktılı CoT & Bilgi Kartı Ayrıştırıcısı (`src/gateway/pedagogical_supervisor.py`):**
  - `extract_cot_and_card`: Öğretmen modellerin (Gemini, Ollama) ürettiği ham yanıtlardan iç düşünce adımlarını (`<DUSUNCE>`) ve temiz Türkçe deklaratif bilgi kartlarını (`<BILGI_KARTI>`) deterministik olarak ayırır.
  - `record_to_cot_vault`: Düşünce zincirlerini çöpe atmak yerine `data/pedagogy/cot_vault.jsonl` arşivine yazar.
- **İzole Akıl Yürütme Belleği (`muhakeme_bellek` & `src/gateway/agent_gateway.py`):**
  - `AgentGateway.inject_reasoning_trace`: CoT kayıtlarını deklaratif `kristal_bellek`'ten tamamen izole edilmiş özel Qdrant `muhakeme_bellek` koleksiyonuna endeksler.
- **Morfemik Akıl Yürütme Tokenları & Sözlük Cerrahisi:**
  - `<DUSUNCE>` ve `</DUSUNCE>` kontrol belirteçleri `data/vocab.json` (31.340 token), `KristalTokenizer.CONTROL_TOKENS` ve `MorphemeDecompiler.META_TAGS` içine entegre edildi.
  - Model kontrol noktalarına (`kristal_model.pt` ve `kristal_carpenter_model.pt`) ağırlık cerrahisi uygulanarak [31340, 768] matris boyutlarına sıfır-unutma garantisiyle yükseltildi.
- **Evre 5 Akıl Yürütme Veri Derleme Betiği (`scripts/prepare_reasoning_dataset.py`):**
  - CoT kasasından Quiet-STaR / Morphemic Reasoning formatında `data/train_reasoning_cot.bin` ikili eğitim seti üretici eklendi.
- **Kapsamlı Birim Testleri:**
  - `tests/test_cot_sanitization_and_rag_precision.py` (3 test) ve `tests/test_cot_vault_and_dual_parser.py` (6 test) eklendi; toplam test sayısı 96/96 (%100) oldu.

### Değiştirildi (Changed)
- **RAG Stopword ve Soru Zamiri Hassasiyeti (`src/rag/vector_memory.py`):**
  - `"ne"`, `"kim"`, `"nasıl"`, `"neden"`, `"niçin"`, `"hangi"`, `"nere"`, `"kaç"`, `"mı"`, `"mi"`, `"mu"`, `"mü"` soru sözcükleri `common_roots` kümesine dahil edilerek seyrek BM25 puanlamasında sahte eşleşmeler engellendi. Gürgen sorusundaki alakasız zıvana kartının RRF skoru 0.75'ten 0.019'a düşürülerek tam hedef kartın (1.00) seçilmesi sağlandı.
- **Pedagojik Süpervizör İstemi:**
  - Öğretmen modellere düşüncelerini `<DUSUNCE>`, öğrenciye sunulacak pedagojik özeti `<BILGI_KARTI>` etiketleri arasına yazma talimatı verildi.

### Düzeltildi (Fixed)
- **Vektör Belleği & Eğitim Kütüğü Sanitizasyonu (`scripts/sanitize_vector_memory.py`):**
  - Qdrant'taki İngilizce CoT sızıntıları [nokta 4249, 4250] bellekten temizlendi.
  - `high_school_foundation_dataset.jsonl` ve `future_train_archive.jsonl` içindeki 40 adet kirli CoT satırı ayıklandı ve `train_pedagogy_highschool.bin` yeniden derlendi.

---

## [1.4.0] - 2026-09-10

### Eklendi (Added)
- **`<UNK>` Epistemik Merak Tetikleyicisi (`src/rag/merak.py` & `src/rag/epistemic_agent.py`):**
  - Girdide `<UNK>` (bilinmeyen morfem/kök) tespit edildiğinde veya model bir sonraki adımda `<UNK>` kestirdiğinde entropi seviyesine bakılmaksızın otomatik `needs_retrieval = True` üretilerek epistemik merak motoru tetiklenmektedir.
- **Dinamik Sözlük Genişletmesi & Model Ağırlık Cerrahisi (`src/llm/tokenizer.py` & `src/gateway/retrain_pipeline.py`):**
  - `Vocabulary.register_new_tokens`: Çalışma zamanında karşılaşılan yeni morfemleri sözlüğe güvenli bir şekilde kaydeder.
  - `expand_model_vocabulary`: Modelin `embedding` ve `lm_head` katmanlarını sıfır-unutma (zero-forgetting) garantisiyle genişletir; eski ağırlıkları bit düzeyinde korurken yeni morfemleri semantik ortalama ile ilklendirir.
- **Evre 4 Alan Uzmanlaşması (Specialization) Veri ve Eğitim Boru Hattı:**
  - `scripts/prepare_carpenter_specialization_dataset.py`: Ahşap ve marangozluk dikey uzmanlık modülü için bağımsız ikili eğitim paketi (`data/train_carpenter_specialization.bin`, 12.775 örnek, 793K token) derlendi.
  - Model modüler olarak eğitilerek `data/kristal_carpenter_model.pt` ağırlıklarına kaydedildi (Bitiş Kaybı: 0.3778).
- **Google Gemini API Öğretmen Entegrasyonu (`src/gateway/pedagogical_supervisor.py`):**
  - Türk edebiyatı ve şiir gibi derin kültürel alanlarda usta model olarak `gemini-2.5-flash` entegre edildi.
  - `scripts/run_agent_arena.py` ile 200 turluk Türk edebiyatı ve şiir sınavı başarıyla icra edildi.

### Değiştirildi (Changed)
- **Pedagojik Aşama Ayrımı:**
  - Evre 1-3 (Bebeklik, Ebeveynlik ve Temel Lise Müfredatı) ile Evre 4 (Ahşap Alan Uzmanlığı) birbirinden net olarak ayrıldı.
  - `scripts/prepare_pedagogy_high_school_dataset.py` arındırılarak sadece genel lise, edebiyat, şiir, fen, tarih, GTS TDK sözlüğü ve Self-RAG verilerini içerecek şekilde düzenlendi (`data/train_pedagogy_highschool.bin`).
- **CLI Esnekliği:**
  - `train.py`: `--load-path` ve `--save-path` argümanları eklendi.
  - `chat_prompt.py`: `--model` argümanı eklendi; temel lise modeli (`kristal_model.pt`) ile uzmanlık modelleri (`kristal_carpenter_model.pt`) arasında geçiş imkanı sağlandı.
- **Birim Test Kapsamı:**
  - `tests/test_epistemic_unk_and_vocab_expansion.py` eklendi; toplam test sayısı 87'ye çıktı (%100 başarı, 87/87 passed).

### Düzeltildi (Fixed)
- **Mod Çökmesi (Mode Collapse) Giderildi:**
  - `data/pedagogy/infancy_dataset.jsonl` dosyasındaki aşırı tekrarlı (%50) `"negatif çelişik bağ ... uzayda yankı bulunamadı"` sentetik kalıbı dengelendi; modelin uzmanlık sorularında mantıklı terminoloji (`reçine, körelmiş, bıçak, temizlenmeli...`) üretmesi sağlandı.
- **Sözlük Boyutu ve Çift Kayıt Koruması:**
  - `Vocabulary.encode` ve `register_new_tokens` fonksiyonlarında token indeks taşması ve tekrarlı kayıt riskleri tamamen bertaraf edildi.

---

## [1.3.0] - 2026-09-10

### Eklendi (Added)
- **Agent Gateway & REST API (`src/gateway/agent_gateway.py`):**
  - Dış büyük ajan modellerinin (Antigravity Agent'ları, Google Gemini API, Ollama vb.) küçük KristalLM modeliyle otonom iletişim kurması için programatik arayüz ve gömülü HTTP REST sunucusu eklendi (`/api/query`, `/api/inject`, `/api/check`, `/api/status`, `/api/backlog`).
- **Pedagojik Denetçi (Pedagogical Supervisor - `src/gateway/pedagogical_supervisor.py`):**
  - Modelin pedagojik ve alan yeterliliğini otonom sınavdan geçiren öğretmen-öğrenci döngüsü.
  - Eksik veya hatalı bilgi tespitinde RAG sistemine (`kristal_bellek` ve `simulasyon_bellek`) otomatik bilgi enjeksiyonu.
  - Bilgi enjeksiyonu sonrası modelin bu veriyi arama/sorgulama ile bulabilirlik denetimi ($\ge 0.85$ benzerlik eşiği).
- **Epistemik Merak & Sürekli Öğrenme Döngüsü (Karpathy Continuous Learning Loop):**
  - Entropi tabanlı epistemik boşluk algılama ($H(z) > \tau$) ve $\ge 0.85$ alaka skoruna sahip arama sonuçlarının otomatik `data/pedagogy/future_train_vector.jsonl` tamponuna kaydedilmesi.
  - `src/gateway/retrain_pipeline.py`: Biriken `future_train_vector.jsonl` verisini otomatik olarak binary eğitim formatına dönüştürüp modeli pekiştiren yeniden eğitim hattı.
- **Temel Lise & Pedagoji Külliyatı (High School Foundation Dataset):**
  - `scripts/generate_high_school_dataset.py`: Edebiyat, Fizik, Kimya, Biyoloji, Tarih, Coğrafya ve Mantık/Matematik alanlarında 462 temel soru-cevap çifti üretildi (`data/pedagogy/high_school_foundation_dataset.jsonl`).
  - `scripts/prepare_pedagogy_high_school_dataset.py`: Pedagoji ve lise külliyatını birleştiren 45.384 örnek ve 1.623.547 morfemlik eğitim paketi (`data/train_pedagogy_highschool.bin`) derlendi.
- **Antigravity Ajan Rehber Skill'i (`kristal-pedagogical-arena`):**
  - Antigravity ekosistemindeki büyük ajanların küçük KristalLM'i otonom eğitebilmesi ve denetleyebilmesi için kapsamlı rehber skill tanımlandı (`kristal-pedagogical-arena`).
- **Etkileşimli Arena & CLI Desteği:**
  - `scripts/run_agent_arena.py`: Terminalden tek komutla otomatik arena sınavı ve denetim oturumu başlatıcı.
  - `chat_prompt.py`: `--gateway` argümanı ve `arena` etkileşimli komutu eklendi.

### Değiştirildi (Changed)
- **Birim Test Kapsamı:**
  - `tests/test_agent_gateway.py` eklenerek toplam test sayısı 83'e çıkarıldı (%100 başarı, 83/83 passed).
- **Dökümantasyon Güncellemeleri:**
  - `README.md` ve `USER_GUIDE.md`, Agent Gateway, REST API, Karpathy Continuous Learning döngüsü ve temel lise eğitimi referanslarıyla güncellendi.

---

## [1.2.0] - 2026-09-09

### Eklendi (Added)
- **Otonom Self-RAG Pedagojik Eğitimi:**
  - Dil modelinin bilgi açığını fark ettiğinde otonom arama sorgusu tetiklemesi ve dönen belgeleri entegre etmesi için `<ARA>`, `</ARA>`, `<BELGE>`, `</BELGE>` kontrol belirteçleri (control tokens) sisteme kazandırıldı.
  - `scripts/generate_interactive_rag_dataset.py`: 6.599 interaktif Self-RAG diyalog örneği üreten sentetik veri hattı eklendi.
  - `scripts/test_rag_interactive.py`: Modelin otonom sorgu üretimi ve belge sentezleme yeteneklerini ölçen etkileşimli test betiği eklendi.
- **Doğal Türkçe Sohbet & Diyalog Külliyatı:**
  - `scripts/generate_deep_chat_dataset.py`: 6.000 yüksek kaliteli Türkçe çok turlu sohbet veri seti üretildi (`data/pedagogy/chat_conversations.jsonl`).
  - `scripts/prepare_chat_balanced_dataset.py`: Morfolojik kökler, uzmanlık ve diyalog verisini harmanlayan dengelenmiş SFT eğitim paketi (`data/train_chat_balanced.bin`) oluşturuldu.
  - `scripts/evaluate_chat.py`: Sohbet yanıt kalitesi, Türkçe gramer uyumu ve bağlam tutarlılığını test eden değerlendirme motoru yazıldı.
- **Konsolide Derin SFT Eğitimi:**
  - `scripts/prepare_deep_dataset.py`: 87.629 kayıt ve 11.216.512 morfolojik tokenden oluşan ana eğitim kümesi (`data/train_deep_sft.bin`) derlendi.
  - `scripts/train_chat_sft.py`: Sohbet ve Self-RAG odaklı hassas ayar (fine-tuning) döngüsü geliştirildi. Model kaybı 0.6601 seviyesine optimize edildi.
- **Dökümantasyon:**
  - `USER_GUIDE.md`: CLI kullanımı, eğitim parametreleri, RAG entegrasyonu ve sorun giderme adımlarını içeren kapsamlı kullanıcı rehberi eklendi.

### Değiştirildi (Changed)
- **Sözlük Genişletmesi (Vocab Expansion):**
  - `KristalTokenizer` ve `data/vocab.json`, Self-RAG kontrol belirteçlerini kapsayacak şekilde 31.310'dan 31.322 token seviyesine güncellendi.
  - `train.py` ve eğitim betiklerine `resize_state_dict` yeteneği eklendi; sözlük boyutu değiştiğinde mevcut model ağırlıkları bozulmadan dinamik olarak genişletilmektedir.
- **README.md Güncellemesi:**
  - Mimari akış şeması (Mermaid), bileşen dizin yapısı, 87.629 örneklik külliyat tablosu ve benchmark sonuçlarıyla güncellendi.
- **Morfolojik Geri Çözücü (Decompiler):**
  - `MorphemeDecompiler` sınıfı `<ARA>`, `<BELGE>` gibi özel XML meta etiketlerini algılayıp yüzey form üretiminde koruyacak şekilde güncellendi.

### Düzeltildi (Fixed)
- **macOS Metal (MPS) Deadlock:**
  - PyTorch'un Metal arka yüzünde büyük sözlük boyutlarında (~31k) AdamW adımlarında oluşan kilitlenme sorunu çözüldü; eğitim adımları CPU üzerinde kararlı hale getirildi, çıkarım için MPS hızlandırması korundu.

---

## [1.1.0] - 2026-09-09

### Eklendi (Added)
- **Morfolojik Görev Derinleştirmesi (Parenting Deep):**
  - `scripts/deepen_parenting_dataset.py`: 10 temel pedagojik görev için (kök bulma, ek analizi, birleştirme, olumsuzluk, soru, çatı dönüşümleri vb.) 30.000 örneklik derinleştirilmiş veri seti eklendi.
- **TDK GTS Anlamsal Sözlük Eğitimi:**
  - `scripts/generate_lexical_semantics_dataset.py`: TDK Güncel Türkçe Sözlük tanımlarını ve anlamsal ilişkilerini morfolojik eğitime kazandıran sentetik veri oluşturucu.
- **Alan Uzmanlığı (Marangozluk & Zanaat):**
  - `scripts/generate_specialization_dataset.py`: Ahşap işleme, zıvana, geçme, kereste kurutma ve geleneksel marangozluk terminolojisini içeren uzmanlık kümesi (`data/pedagogy/carpenter_specialization_dataset.jsonl`).
- **Morfolojik Ek ve Kural Genişletmeleri:**
  - İlgi eki olan `-ki` (`REL_ki`), `MorphotacticsGraph` durum makinesine (`State.NOUN_POST_CASE` ve `State.NOUN_ROOT` $\rightarrow$ `State.ADJ_ROOT`) entegre edildi.
  - `src/compiler/decompiler.py`: Morfem analiz çıktısından deterministik yüzey formu inşa eden `MorphemeDecompiler` motoru yazıldı.

### Değiştirildi (Changed)
- **Vektörel Bellek Esnekliği (VectorMemory Resiliency):**
  - `src/rag/vector_memory.py`: Qdrant sunucusunun erişilemez olduğu durumlarda çökme yaşanmaması için otomatik `:memory:` fallback desteği sağlandı.
- **Fonoloji Motoru Testleri:**
  - 67 birim testin tamamı (%100) yeşile çekildi; ünlü daralması, çift ünsüz türemesi ve kaynaştırma kuralları pekiştirildi.

---

## [1.0.0] - 2026-06-15

### Eklendi (Added)
- **Kristal Derleyici (Crystal Compiler):**
  - `src/compiler/lexicon.py`: O(1) / O(k) karmaşıklığında 20.500 köklük doğrulanmış TDK leksikonu.
  - `src/compiler/morphotactics.py`: Türkçenin ek kurallarını yönlü çizge (DAG) ve sonlu durum makinesi (FSM) olarak modelleyen yapı.
  - `src/compiler/phonology.py`: Büyük/küçük ünlü uyumu ve ünsüz yumuşaması/sertleşmesi fonolojik kuralları.
- **KristalLM Nöral Ağ:**
  - `src/llm/model.py`: RoPE pozisyon kodlamalı, SwiGLU aktivasyonlu ve RMSNorm katmanlı özgün dil modeli mimarisi.
  - `src/llm/tokenizer.py`: BPE yerine deterministik morfem ayrıştırmalı Kristal Tokenizer.
- **RAG & Epistemik Merak:**
  - `src/rag/vector_memory.py`: Qdrant tabanlı anlamsal vektör deposu.
  - `src/rag/merak.py`: Modelin bilgi eksikliğini tespit eden Merak Motoru (Curiosity Engine).
  - `src/llm/router.py`: İçsel bilgi, RAG erişimi ve pedagojik eğitim modu arasında geçiş yapan Tri-Modal Router.
- **Pedagojik Müfredat:**
  - 3 Aşamalı eğitim paradigması: Bebeklik (Infancy), Ebeveynlik (Parenting), Sosyalleşme (Socialization).
