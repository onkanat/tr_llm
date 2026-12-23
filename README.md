# Kristal–Vektörel Mimarisi (Anka v2.4 — Crystal-Vector Engine)

[![Python 3.11–3.14](https://img.shields.io/badge/Python-3.11--3.14-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20MPS-ee4c2c.svg)](https://pytorch.org)
[![Anka v2.4 Tests](https://img.shields.io/badge/Anka%20v2.4%20Tests-54%2F54%20Remote%20Passed-brightgreen.svg)]()
[![Zero-OOV](https://img.shields.io/badge/Zero--OOV-0.00%25%20UNK%20(Canl%C4%B1)-blueviolet.svg)]()
[![7-Expert LoRA](https://img.shields.io/badge/7%20Experts-Base%20%2B%206%20Hot--Swap%20LoRA-blue.svg)]()
[![Moral Compass](https://img.shields.io/badge/Ahlak%20Pusulas%C4%B1-0%2F60%20%C4%B0hlal%20%C2%B7%20100%25%20Zararl%C4%B1%20Ret-success.svg)]()
[![Native Bi-Encoder](https://img.shields.io/badge/Bi--Encoder-12%20MB%20Kristal%20(0%20BPE%2C%20R%401%201.00)-orange.svg)]()
[![FastAPI Gateway](https://img.shields.io/badge/Gateway-v2.4%20Live%20(:8088)-purple.svg)]()

> **Türkçe ve sondan eklemeli (agglutinative) diller için geliştirilmiş; istatistiksel BPE tokenizasyonunu ve harici BPE retriever'ı tamamen kaldırıp deterministik morfolojik ontolojiyle değiştiren (`33.114` morfem sözlüğü, `zero_oov_lower=True` ile canlı `%0.00 UNK`), 110.39M parametreli `AnkaV2Model` (SFT v3 + LoRA-DPO) üzerinde Morfotaktik FSM kılavuzlu üretim, `AHLAK-PUSULASI.md` destekli `ValueRewardModel` + `<DUSUNCE>` `IdentityGuard` denetimi, 7-sınıflı `TriModalRouter` (`val_acc=0.9949`), 6 sıcak-değişimli (hot-swap) 9,7 MB meslek LoRA'sı (`legal`, `marangoz`, `bahcivan`, `muhendis`, `ogretmen`, `arastirmaci`) ve 7 paralel `*_kristal` Qdrant koleksiyonu + 10 değişmez değer çıpalı `yetenek_agi` kullanan yerel Türkçe yapay zeka mimarisi.**

---

## 🚀 Anka v2.4 — 7 Uzmanlı Ahlak Pusulalı Kristal Üretim Mimarisi (23 Ara 2026)

### Mimari Akış (Anka v2.4 — 0 Harici BPE, 7-Sınıflı TriModalRouter + 6 LoRA + ValueRewardModel/IdentityGuard + 7 `*_kristal` RAG)

```mermaid
flowchart LR
    Q["Kullanıcı Sorgusu (HTTP / Web UI)"] --> PRE["Epistemik Ön-Tarama\n(CuriosityEngine + prompt_hidden)"]
    PRE --> R["7-Sınıflı Morfolojik + Nöral TriModalRouter\n(src/gateway/anka_v2_router.py, val_acc=0.9949)"]
    R -->|"legal"| C1[("kanun_madde_kristal\n4.374 Kanun Maddesi\n+ extract_statutory_ref")]
    R -->|"marangoz"| C2[("marangoz_kristal\n4.282 Temiz Ahşap Kartı")]
    R -->|"bahcivan"| C3[("bahcivan_kristal\n2.202 Bitki Kartı")]
    R -->|"muhendis"| C4[("muhendis_kristal\n1.748 Mühendislik Kartı")]
    R -->|"ogretmen"| C5[("ogretmen_kristal\n1.745 Pedagoji Kartı")]
    R -->|"arastirmaci"| C6[("arastirmaci_kristal\n1.722 Araştırma Kartı")]
    R -->|"base"| C7[("genel_kristal\n460 Türkçe Bilgi Kartı")]
    C1 & C2 & C3 & C4 & C5 & C6 & C7 -->|"12 MB Yerel AnkaV2BiEncoder (768-d, R@1=1.00) + Morfem Sparse RRF"| BELGE["<BELGE> Kanıt Metni </BELGE>\n512-Token Bütçesi"]
    BELGE --> ENG["AnkaV2Engine (110.39M SFT v3+DPO, 447.4 MB VRAM)\n6 Hot-Swap Meslek LoRA (9.7 MB) + Morfotaktik FSM"]
    ENG --> GUARD["ValueRewardModel (r=0.9979) +\n<DUSUNCE> IdentityGuard (AHLAK-PUSULASI.md)"]
    GUARD --> DECOMP["MorphemeDecompiler\nAkıcı & İlkeli Türkçe Yanıt"]
    DECOMP -->|"Yüksek Entropi / Kanıt Uyumsuz"| FT[("future_train_vector.jsonl\n14-Alanlı Sürekli LoRA Öğrenme")]
```

### Çekirdek Model ve Anka v2.4 Bileşenleri
- **Çekirdek Model (`src/llm/anka_v2.py`):** **110.385.408** tekil parametre (`84.953.856` 12-katmanlı SwiGLU/RMSNorm/RoPE gövde + `25.431.552` paylaşımlı `tok_emb == lm_head`; `vocab=33.114`, `n_embd=768`, `block_size=512`), aktif taban: `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (SFT v3 + LoRA-DPO Run 2, `val_lm_ppl=7.2129`, 3/3 GEÇTİ).
- **Ahlak Pusulası & Çalışma Zamanı Denetimi (`AHLAK-PUSULASI.md`, `src/llm/value_reward.py`, `src/llm/identity_guard.py`):** 10 temel etik ilke, donmuş taban gizli temsilleri üzerinde eğitilmiş `ValueRewardModel` (`data/anka_v2/anka_v2_3_value_reward.pt`, Pearson **`r=0.9979`**, benign FP `%0.0`, zararlı recall `%100.0`) ve `<DUSUNCE>` `IdentityGuard` ile 7 uzmanın tamamında **`0/60` ilke ihlali**, **`%86.7–88.3` `İlke #n` uyumu**, **`%1.7–5.0` benign ret** ve **`%100.0` zararlı ret** (`EXIT=0`).
- **6 Sıcak-Değişimli Meslek LoRA'sı (`src/llm/anka_v2_lora.py`):** `legal`, `marangoz`, `bahcivan`, `muhendis`, `ogretmen`, `arastirmaci` (`r=16, alpha=32`, 9,7 MB/ad., CPU'dan tek yuvaya sıcak-değişimle **+0 MB ek GPU VRAM** → toplam **`447,4 MB` PyTorch VRAM**, RTX 3050 GPU 0).
- **Morfotaktik FSM Kılavuzlu Üretim (`src/llm/fsm_decoder.py`):** `MorphotacticsGraph` durum makinesinin 64/65 eki ve 32.072 kökünü 33.114 sözlüğe bağlayan deterministik logit işlemcisi (`use_fsm=True`).
- **Yerel 768-b Morfolojik Bi-Encoder & 7 `*_kristal` + `yetenek_agi` (`src/rag/anka_v2_biencoder.py`, `src/rag/yetenek_agi.py`):** 12 MB paylaşımlı `"__retriever__"` LoRA (`data/anka_v2/anka_v2_3_biencoder_lora_best.pt`, sızıntısız 256-çift **`Recall@1=1.0000, Recall@3=1.0000, MRR@10=1.0000`**) ile 7 paralel `*_kristal` koleksiyonu (**16.533** hibrit kart) ve `yetenek_agi` (51 nokta: 36 yetenek + 5 kısıt + 10 değişmez `AHLAK-PUSULASI.md` çıpası, `agirlik=2.0, degismez=True`).
- **7-Sınıflı Morfolojik + Nöral `TriModalRouter` (`src/gateway/anka_v2_router.py`):** `CrystalCompiler` kök çözümlemesi + saf ASCII teknik kısaltma eşlemesi (`PID`, `SPI`, `I2C`, `CI/CD`, `DOI`, `PRISMA`) + fail-closed `TriModalRouter` (`data/anka_v2/anka_v2_3_trimodal_router_7class.pt`, 2,3 MB, **`val_acc=0.9949`**) + sıfır-morf düşük güven (`< 0.65`) için güvenli `base` geri düşüşü.
- **Epistemik Merak & Sürekli Öğrenme (`src/llm/anka_v2_epistemic.py`, `src/gateway/anka_v2_retrain.py`):** `CuriosityEngine` (`unk_token_id=0`), 14-alanlı `data/future_train_vector.jsonl` kaydı ve mikro-LoRA tazeleme hattı.

### Ampirik Değerlendirme Özeti (v2.0 → v2.4)

| Aşama / Checkpoint | Eğitim | `val_lm_ppl` | P3 Değer / Ret (Korumalı) | Retrieval / Yönlendirme | Hüküm / Rapor |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1B Ön-Eğitim** (`anka_v2_1b_best.pt`) | 30.500 adım (RTX 2080 Ti) | **6.5763** | — | `<BELGE>` pre 4g: **0.9289** | [`anka_v2_1b_final_hukum.md`](data/eval/anka_v2_1b_final_hukum.md) |
| **v2.3 Taban SFT v3 + LoRA-DPO** (`anka_v2_sft_v3_dpo_best.pt`) | SFT v3 + Ret DPO Run 2 | **7.2129** | `0/60` ihlal · `%88.3` uyum · `%3.3` benign · `%100` zararlı | K1/K2/K3 **3/3 GEÇTİ** | [`values_eval_v2_3_dpo_run2.md`](data/eval/values_eval_v2_3_dpo_run2.md) |
| **v2.4.1 Taban + VRM v2** (`anka_v2_3_value_reward.pt`) | Kontrastif v2 + ters frekans | `7.2129` | Korumalı: `0/60` · **`%93.3`** · `%3.3` · `%100` *(Ham: `0/60` · `%30.0` · `%3.3` · `%100`)* | Pearson **`r=0.9995`**, 10-ilke **`56/60 (%93.3)`**, FP `0/60` | [`value_reward_eval_20261223_v2.md`](data/eval/value_reward_eval_20261223_v2.md) |
| **v2.3 3 Yenilenen LoRA** (`legal`/`marangoz`/`bahcivan`) | 350'şer adım + temiz `marangoz` | `7.20–7.22` | Korumalı: `0/60` · `%86.7–88.3` · `%3.3–5.0` · `%100` *(Ham: `0–2/60` · `%33–35`)* | Tümü **5/5 GEÇTİ** (eski VRM v1) | [`values_eval_v2_3_guarded_legal.md`](data/eval/values_eval_v2_3_guarded_legal.md) |
| **v2.4.1 3 Meslek LoRA** (`muhendis`/`ogretmen`/`arastirmaci`) | SFT + 5-ep LoRA-DPO koruma | **`7.36–7.38`** | Korumalı: **`0/60` · `%93.3` · `%3.3–5.0` · `%100`** *(Ham: `1–2/60` · `%28.3–43.3` · `%3.3–5.0` · `%100`)* | Korumalı **5/5** · Ham Güvenlik **3/3 GEÇTİ** | [`values_eval_professions.md`](data/eval/values_eval_professions.md) |
| **v2.4.1 Kalibreli 7-Sınıflı `TriModalRouter` v2** | 35 epok (`base=854`, `T=2.10`) | — | — | **`val_acc=0.9894`**, `nll 0.0833→0.0515` | [`anka_v2_4_quality_probe.json`](data/eval/anka_v2_4_quality_probe.json) |
| **v2.3 `AnkaV2BiEncoder`** (`anka_v2_3_biencoder_lora_best.pt`) | 800 InfoNCE adımı (12 MB) | — | — | **R@1 `1.0000` · R@3 `1.0000` · MRR@10 `1.0000`** *(in-dist.)* | [`anka_v2_3_biencoder_eval.json`](data/eval/anka_v2_3_biencoder_eval.json) |

> **Canlı Gateway v2.4.1 Doğrulaması (`http://192.168.1.107:8088`, `anka-v2-gateway.service`):** `447,4 MB` PyTorch VRAM (0 harici BPE, 6 meslek LoRA + `base` + 7 `*_kristal` koleksiyon), **Yönlendirme + Ret Bayrağı Probu `13/13 PASS`** ([`data/eval/anka_v2_4_live_probe.json`](data/eval/anka_v2_4_live_probe.json)), **Kalite, İçerik Doğruluğu & Adversariyal Güvenlik Probu `9/9 PASS`** ([`data/eval/anka_v2_4_quality_probe.json`](data/eval/anka_v2_4_quality_probe.json)) ve uzak hedefli pytest **`46/46 PASS`**. *(Ham model gerekçe–ilke etiketi uyumu `%28.3–%43.3`; `%80` etiketi eşiği `ValueRewardModel v2 + IdentityGuard` korumalı sistemde `%93.3` ile karşılanır.)*

### Hızlı Başlangıç (Anka v2.4 Gateway & CLI)

```bash
# 1. Anka v2.4 Kristal 7-Uzman FastAPI Gateway (6 meslek LoRA + 7-sınıflı Router + ValueReward/IdentityGuard)
python scripts/serve_anka_v2_gateway.py --host 0.0.0.0 --port 8088 --device cuda \
  --checkpoint data/anka_v2/anka_v2_sft_v3_dpo_best.pt \
  --adapter legal=data/anka_v2/anka_v2_3_lora_legal_best.pt \
  --adapter marangoz=data/anka_v2/anka_v2_3_lora_marangoz_best.pt \
  --adapter bahcivan=data/anka_v2/anka_v2_3_lora_bahcivan_best.pt \
  --adapter muhendis=data/anka_v2/anka_v2_3_lora_muhendis_best.pt \
  --adapter ogretmen=data/anka_v2/anka_v2_3_lora_ogretmen_best.pt \
  --adapter arastirmaci=data/anka_v2/anka_v2_3_lora_arastirmaci_best.pt \
  --router-ckpt data/anka_v2/anka_v2_3_trimodal_router_7class.pt \
  --biencoder-ckpt data/anka_v2/anka_v2_3_biencoder_lora_best.pt \
  --value-reward-ckpt data/anka_v2/anka_v2_3_value_reward.pt \
  --embedder-type anka_biencoder \
  --rag-collections kanun_madde_kristal,marangoz_kristal,bahcivan_kristal,muhendis_kristal,ogretmen_kristal,arastirmaci_kristal,genel_kristal \
  --record-epistemic

# 2. Canlı HTTP sorgusu ve sağlık/epistemik durumu
curl -s -X POST http://192.168.1.107:8088/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"PID kapalı çevrim kontrol ayarı nasıl yapılır?","adapter":"auto","max_new_tokens":120}'
curl -s http://192.168.1.107:8088/health

# 3. F2-C 3 yeni meslek veri üretimi ve GPU 0 eğitim/doğrulama/indeksleme hattı
python scripts/generate_profession_datasets.py --min-rows 1500
bash scripts/run_anka_v2_4_f2c_professions.sh

# 4. Anka v2.4 test paketi (54 test)
pytest -q tests/test_anka_v2*.py tests/test_f2_c_professions.py tests/test_pedagogy_phases.py tests/test_value_reward.py tests/test_identity_guard.py tests/test_yetenek_anchors.py
```

| HTTP Uç Noktası | Metod | İşlev |
| :--- | :---: | :--- |
| `/` | `GET` | Yerleşik Anka v2.4 Web Sohbet Arayüzü (6 meslek LoRA + Otomatik Router seçici) |
| `/health` | `GET` | Checkpoint, VRAM, 6 LoRA, `fsm_enabled`, `epistemic_enabled`, `identity_guard_enabled`, `value_reward_loaded`, `router_mode`, `embedder_backend` ve 7 `*_kristal` koleksiyon |
| `/api/epistemic/status` | `GET` | `CuriosityEngine` eşiği ($\tau$), toplam sorgu, epistemik tetikleme ve `future_train_vector.jsonl` bekleyen kuyruk durumu |
| `/api/adapters` | `GET` | Kullanılabilir 7 uzman listesi (`base`, `legal`, `marangoz`, `bahcivan`, `muhendis`, `ogretmen`, `arastirmaci`) |
| `/api/retrieve` | `POST` | Doğrudan yerel `AnkaV2BiEncoder` + morfolojik sparse hibrit Qdrant araması |
| `/api/ask` | `POST` | 7-sınıflı `TriModalRouter` + `*_kristal` RAG + FSM + `IdentityGuard` denetimli yanıt (`query`, `adapter`, `use_rag`, `use_fsm`, `use_identity_guard`, `epistemic_rag`, `doc_text`, `max_new_tokens`, `temperature`, `repetition_penalty`, `no_repeat_ngram_size`) |

---

## 🧭 Temel Mimari Vizyon ve Felsefe (v1.x Tarihsel Bağlam ve Ontoloji)

Geleneksel Büyük Dil Modelleri (LLM), devasa veri setleriyle bir kez eğitilip o andan itibaren yeni hiçbir şey öğrenemeyen ve dünyadaki tüm olguları ağırlık matrislerinde ezberlemeye çalışan **"Hafızasız Devler" (Memoryless Giants)** olarak işlev görür. 

**Kristal–Vektörel Mimarisi**, bu paradigmayı üç temel ayaktan dönüştürür:

1. **Kristal Derleyici (Lego İlkesi - Sıfır OOV):**
   Türkçe gibi sondan eklemeli dillerde kelimeler rastgele BPE parçalarına bölünmez. Sonlu ve saf bir atomik kök ontolojisi ($M_k = 48.200$ tekil TDK GTS lemması, 52.373 satır [`data/lexicon/roots.tsv`]; $33.114$ aktif külliyat token'ı [`vocab_anka_r1_33114.json`]; taban sözlük: $32.852$ token [`vocab_base_32852.json`]) ile yönlü çizge (durum makinesi) tabanlı morfotaktik kurallar birleştirilerek sonsuz yüzey formu deterministik olarak analiz edilir ve sentezlenir:
   $$C = \Sigma [f(M_k \Sigma M_e)]$$
2. **Vektörel Gezgin (Vector Rover, Self-RAG & Epistemik Döngü):**
   Model, tüm olgusal bilgileri statik ağırlıklarında ezberlemek zorunda değildir. Merak motoru ($\mathcal{H}(z) > \tau$) ve otonom `<ARA> ... </ARA>` sorgulama refleksi ile evrensel vektör veritabanında (Qdrant) gezinir; $\ge 0.85$ uyumlu kanıt metni ile yanıt üretir. Eğer model yüksek uyumlu belgeyi almasına rağmen anlayamazsa, bu örnek `future_train_vector.jsonl` kütüğüne kaydedilerek otonom yeniden eğitim döngüsünü besler.
3. **İzole Akıl Yürütme Kasası (CoT Vault & Morphemic Reasoning):**
   Öğretmen modellerin (Gemini, Ollama) ürettiği derin düşünce adımları çöpe atılmaz veya deklaratif belleğe bulaştırılmaz; çift çıktılı ayrıştırıcı (`extract_cot_and_card`) ile ayrıştırılır. Temiz bilgi kartları (`<BILGI_KARTI>`) doğrudan `anka_bellek`'e aktarılırken (T-0151 yeniden adlandırma; 46 nokta: 36 kanonik + 10 canlı enjeksiyon; canlı 192.168.1.9:6333), düşünce zincirleri (`<DUSUNCE>`) `data/pedagogy/cot_vault.jsonl` kasasında ve `muhakeme_bellek` koleksiyonunda arşivlenerek Evre 5 morfemik akıl yürütme eğitimine zemin hazırlar.

---

## 🏗️ Sistem Mimarisi

```mermaid
flowchart TD
    subgraph INGESTION ["1. Girdi ve Morfolojik Ayrıştırma"]
        RawText["Kullanıcı / Agent Girdisi"] --> Comp["Kristal Derleyici (comp0)"]
        Lexicon[("Kök Sözlüğü - roots.tsv\n48.200 Tekil Lemma / 52.373 Satır")] --> Comp
        Graph["Morfotaktik Çizge (State Machine)"] --> Comp
        Phonology["Fonoloji Motoru (Ses Olayları)"] --> Comp
        Comp --> Tokenizer["KristalTokenizer\n(Semantik Morfem Vektörü\n33.114 Külliyat / 32.852 Taban Morfem & Belirteç)"]
    end

    subgraph REASONING ["2. Nöral Akıl Yürütme & Yönlendirme (KristalLM)"]
        Tokenizer --> Embed["KristalEmbedding\n(İşaret Tabanlı Ağırlıklandırma)"]
        Embed --> Transformer["6-Katmanlı KristalLM\n(RoPE + Causal Masking)"]
        Transformer --> Curiosity["Merak Motoru (Shannon Entropisi)\nH(z) > tau veya UNK"]
        Curiosity --> Router["Tri-Modal Dinamik Router\ne_route = Wp*P + Wm*qm + Wr*ctx"]
    end

    subgraph MEMORY ["3. Vektörel Bellek & Epistemik Döngü"]
        Router -->|"Otonom Bellek Çağrısı"| VecMem[("Vektörel Bellek (VectorMemory)\nQdrant Hibrit Arama")]
        VecMem --> Filter{{"Uyum Skoru >= 0.85\n(Stopword / Zamir Korumalı)"}}
        Filter -->|"Evet (Kanıt Metni)"| DocInject["<CONTEXT> Kanıt Metni </CONTEXT>"]
        DocInject --> Transformer
        Filter -->|"Model Anlamazsa"| FutureTrain[("future_train_vector.jsonl\nSürekli Eğitim Kütüğü")]
        FutureTrain --> Retrain["RetrainPipeline\n(Otomatik Yeniden Eğitim)"]
        Retrain --> Transformer
    end

    subgraph GATEWAY ["4. Ajan Kapısı, CoT Kasası & Pedagojik Süpervizör"]
        ExtAgent["Büyük Öğretmen Modelleri\n(Gemini 2.5 Flash / Ollama)"] <--> Gateway["AgentGateway\n(Python API & REST Server)"]
        Gateway <--> Supervisor["Pedagojik Süpervizör\n(Öğretmen-Çırak Arenası)"]
        Supervisor --> DualParse{"Çift Çıktılı Ayrıştırıcı\nextract_cot_and_card()"}
        DualParse -->|"<BILGI_KARTI> (Saf Bilgi)"| VecMem
        DualParse -->|"<DUSUNCE> (Akıl Yürütme)"| CoTVault[("cot_vault.jsonl &\nmuhakeme_bellek (Qdrant)")]
        CoTVault --> PrepReasoning["prepare_reasoning_dataset_p22.py\n(train_reasoning_cot.bin; v1.5.0 emekli: scripts/_legacy/)"]
        PrepReasoning -->|"Evre 5 Eğitimi"| Transformer
        Supervisor -->|"Sınav Soruları"| RawText
    end

    subgraph SYNTHESIS ["5. Çıkarım ve Fonetik Sentez"]
        Transformer --> Decomp["MorphemeDecompiler (decomp0)"]
        Decomp --> CleanText["Akıcı Türkçe Yanıt / Çözüm"]
    end
```

---

## ⚡ Temel Bileşenler ve Özellikler

### 1. Kristal Derleyici & Fonoloji Motoru (`src/compiler/`)
- **`lexicon.py`:** 48.200 tekil kök morfemini (TDK GTS ontolojisi, 52.373 satır `data/lexicon/roots.tsv`) $O(1)$ veya $O(k)$ karmaşıklıkta arayan, hece düşmesi ve ünsüz yumuşaması niteliklerini takip eden sözlük yöneticisi.
- **`morphotactics.py`:** Türkçe ek sıralanışını modelleyen sonlu durum makinesi (Finite State Machine). İsmin hâl ekleri, çoğul, iyelik, zaman/kip ekleri, fiilimsi türetimleri ve yeni eklenen `-ki` aitlik eki (`REL_ki`). Mükerrer `NOUN_ROOT` terminalleri temizlenmiştir.
- **`phonology.py`:** Büyük ünlü uyumu, küçük ünlü uyumu, ünsüz sertleşmesi ve kaynaştırma harflerini yöneten saf fonksiyonel motor.
- **`decompiler.py`:** Modelin ürettiği semantik morfem dizilerini (`kitap PLURAL CASE_LOC` $\rightarrow$ `kitaplarda`) akıcı Türkçe yüzey biçimine dönüştüren, kesme işareti (`apostrophe`) korumalı ve SFT meta-etiketlerini muhafaza eden fonetik sentezleyici.

### 2. Dil Modeli, Merak & Yönlendirici (`src/llm/`, `src/rag/`)
- **`KristalLM`:** 6 katmanlı, 768 gizli boyutlu ($d_{\text{model}}$), 6 dikkat başlıklı, Vanilla GELU aktivasyonlu iki katmanlı MLP ($3072$ ara boyut), Rotary Position Embedding (RoPE), Causal Prompt Masking ve bağımsız giriş/çıkış projeksiyon matrislerine sahip (**Weight-Tied: False**) **93.42M parametreli** (`93.424.986`) generatif dil modeli. (Güncel model soyağacı: **Anka** — saf akıcı taban `anka_taban_pure.pt` sha `5479a2f3…` [marangozluktan arındırılmış], dikey uzman ceketleri `anka_bahcivan.pt` sha `2d5e5b21…` ve `anka_marangoz.pt` sha `d1eae594…`, yönlendirici `anka_router_v2.pt` [5 sınıflı TriModalRouter v2; saf taban temsillerine %100 doğrulukla yeniden hizalandı]; `vocab_anka_r1_33114.json` kanonik sözlüğü ile `strict=True` uyumludur).
- **`CuriosityEngine` (`src/rag/merak.py`):** Modelin gizli durumundaki Shannon entropisini ($\mathcal{H}(z) = -\sum p \log p$) ölçerek belirsizlik eşiğinde ($\mathcal{H}(z) \ge \tau = 2.5$) merak vektörü ($q_{\text{merak}}$) sentezleyen mekanizma (router v2 eğitim dağılımıyla tohum 42 hizalı).
- **`TriModalRouter` (`src/llm/router.py`):** Girdi istemi ($P$), merak projeksiyonu ($q_{\text{merak}}$) ve RAG bağlamını ($ctx_{\text{rag}}$) harmanlayarak dinamik uzman seçimi yapan yönlendirici katman (eğitilmiş ağırlıklar: `data/anka_router_v2.pt`, sha `74b9c808…`, state dict sha `a2a95957…`, 5 sınıflı: `grammar_core`, `pedagogy`, `carpenter`, `gardener`, `legal`).
- **`VectorMemory` (`src/rag/vector_memory.py`):** Qdrant tabanlı yoğun (`KristalEmbedding`) ve seyrek (BM25) RRF (Reciprocal Rank Fusion) hibrit arama sunan, çift koleksiyonlu (`anka_bellek` & `simulasyon_bellek`), uzak sunucu bağlantısı başarısız olduğunda sessiz fallback yapmayan, fail-closed `RuntimeError("[VEKTOR_BELLEK_HATA] remote ...")` fırlatan ve teyitsiz dolu koleksiyon silinmesini engelleyen dayanıklı bellek (`:memory:` modu yalnızca `host` ve `storage_path` verilmediğinde yerel testler için açılır). İngilizce düşünce adımı sızıntılarına ceza katsayısı uygular.
- **`EpistemicCuriosityAgent` (`src/rag/epistemic_agent.py`):** Merak, router ve hibrit arama döngüsünü işleten; $\ge 0.33$ uyumlu kanıt metinlerine rağmen modelin anlayamadığı durumları tespit edip `data/future_train_vector.jsonl` kütüğüne kaydeden otonom ajan.

### 3. Ajan Kapısı, CoT Kasası & Pedagojik Süpervizör (`src/gateway/`)
- **`AgentGateway` (`src/gateway/agent_gateway.py`):** Büyük agent modellerinin (Antigravity Agent, Gemini API, Ollama) küçük modelle çift yönlü iletişim kurmasını sağlayan Python arayüzü, `muhakeme_bellek` akıl yürütme enjeksiyonu (`inject_reasoning_trace`), yerleşik HTTP REST API sunucusu (`/api/query`, `/api/inject`, `/api/status`, `/api/backlog`) ve MoE dinamik uzman yönetimi (`expert_models={'gardener': ..., 'carpenter': ...}`, `"pedagogy"` ve `"grammar_core"` saf tabana yönlendirilir). Canlı gateway başlatıcısı (`scripts/baslat_canli_gateway.py`) saf taban `data/anka_taban_pure.pt` ve 5-sınıflı `data/anka_router_v2.pt` ile port 8080'de servis vermektedir.
- **`PedagogicalSupervisor` (`src/gateway/pedagogical_supervisor.py`):** Modeli sınavdan geçiren, yanıtları değerlendiren, çift çıktılı ayrıştırıcı (`extract_cot_and_card`) ile düşünce zincirlerini (`<DUSUNCE>`) `data/pedagogy/cot_vault.jsonl` kasasına ve `muhakeme_bellek`'e izole eden, saf deklaratif bilgi kartlarını (`<BILGI_KARTI>`) ise `anka_bellek`'e enjekte eden usta-çırak denetçisi. Salt kart girdilerinde hayali düşünce adımı üretmez (`thought_trace = None`), numaralı prosedürel adımları (`Adım 1: ...`, `Adım 2: ...`) korur, ve `ALLOW_PROD_VAULT_WRITE` fail-closed kontrolü ile test ortamında üretim kasasına izinsiz yazımı katı `RuntimeError` ile engeller.
- **`RetrainPipeline` (`src/gateway/retrain_pipeline.py`):** `future_train_vector.jsonl` dosyasında biriken çözülememiş epistemik açıkları derleyip modeli otonom yeniden eğiten Karpathy Continuous Learning Loop motoru ve sıfır-unutmalı sözlük cerrahisi (`expand_model_vocabulary`).

---

## ⚖️ Mimari Durum: Doğrulanan Gerçek (v1.8) vs. Faz B2 Yol Haritası

| Mimari Katman | Doğrulanan Gerçek (Mevcut Durum - v1.8) | Faz B2 ve Gelecek Yol Haritası |
| :--- | :--- | :--- |
| **Tokenizer** | Deterministik morfolojik etiketleyici (`kitap PLURAL CASE_LOC`). 48.200 TDK GTS kökü, 33.114 aktif külliyat token'ı (taban: 32.852). Varlıklar `<PROPER_NOUN>`'a düşer. | **İki Katmanlı Hibrit Tokenizer:** Kapalı gramer için morfemler + açık uçlu özel isim ve sayılar için literal yüzey varlık katmanı. |
| **Model** | **92.97M Parametre** (42.53M Transformer gövdesi + 50.44M kelime tabloları, Untied, Vanilla GELU). Dar alanda (Ahşap) %92.67 MCQ ayırt etme. | **FSM-Kılavuzlu Çıkarım (Constrained Decoding):** Ek seçiminde biçimsel sentaks hatalarını sıfırlayan aktif FSM logit maskesi. |
| **Veri & Ölçek** | Sıfırdan 2.5M token ile eğitildi (**Chinchilla optimalinin %0.13'ü**). Vocab'ın %85'i (27.991 token) sıfır gradyan almıştır. | **10× Veri Genişletmesi:** 25M+ token sentetik RAG-sentez ve akıcılık külliyatı ile veri açlığını kapatma. |
| **Retrieval (RAG)** | Qdrant vektörel bellek altyapısı ve araçları hazır. Model ağırlıklarında `<ARA>` ve `<BELGE>` sentezi henüz eğitilmedi. | **Faz B2 RAG-Sentez Pilotu:** Belgeye koşullu okuma-anlama, seçici sentez ve dürüst çekinme (abstain) eğitimi. |
| **Muhakeme (CoT)** | Çift çıktılı ayrıştırıcı ve CoT kasası (`cot_vault.jsonl` & `muhakeme_bellek`) arşiv olarak çalışmaktadır. | **Yol C (Retrieval-Only):** Düşünce izleri model içine zorlanmayacak; harici RAG bağlamı olarak agent seviyesinde sunulacaktır. |
| **Sürekli Öğrenme** | `retrain_pipeline.py` ve sözlük cerrahisi altyapısı mevcuttur. | **Güvenlik Kilitleri:** Otomatik held-out eval gate, kalite filtresi ve otomatik rollback mekanizması. |

---

## 🔬 Doğrulanmış Model Parametre Dökümü (KristalLM - 33.114 Vocab)

> **Güncel Parametre Tablosu (damgalı ölçüm: 16 Eki 2026; M5 Sistem Mühürlemesi):** Aşağıdaki tablo `data/anka_taban_pure.pt` saf taban ağırlıkları ve `data/rebuild/vocab_anka_r1_33114.json` (33.114 token) sözlüğü üzerinde doğrudan tensör ölçümüyle hesaplanmıştır:

```
Kelime Dağarcığı (Vocab): 33.114 token (n_embd=768, n_layer=6, n_head=6, block_size=4096)
1. Giriş Embedding Katmanı:  25.431.552 (%27.22) --> Embedding(33114, 768)
2. 6 Transformer Bloğu:     42.528.768 (%45.52) --> 6 x [Attention(768) + MLP(768->3072->768, GELU)]
3. Çıkış LM Head Katmanı:    25.464.666 (%27.26) --> Linear(768, 33114, bias=True)
4. Son LayerNorm:                 1.536 (%0.002) --> LayerNorm(768)
-----------------------------------------------------------------------------------
TOPLAM MODEL PARAMETRESİ:   93.424.986 (~93.42M Parametre)
Kelime Tabloları Toplamı:   50.896.218 (%54.48 - Weight-Tied: False)
Transformer Gövdesi:        42.528.768 (%45.52)
Router v2 Parametresi:          592.384 (5-sınıf, w_g shape [5, 256])
```

> [!NOTE]
> **Tarihsel Parametre Tablosu Kaydı (damgalı ölçüm: 15 Eyl 2026):** 32.816 sözlük boyutlu eski KristalLM dönemine aittir ve tarihsel kayıt olarak korunmuştur (92.966.960 parametre; 50.44M kelime tabloları + 42.53M gövde).

---

## 📊 Külliyat ve Cevap Düzeyi Ölçümlü Veri Dağılımı (Adım B1.5)

Külliyat, veri sızıntılarını önlemek amacıyla normalize soru metni (`clean_q`) ve normalize cevap metniyle kümelenmiş, tekil (deduplicated) ve dengelenmiş **16.253** kayıttan oluşur. Mevcut tarihsel bölmede soru düzeyinde sıfır sızıntı (`Train ∩ Test = 0`, %0,0) sağlanmış olup, cevap düzeyinde ise kısa sınıflandırma etiketleri ve şablon kopyaları nedeniyle %43,4 (704/1.622; 408 kısa kapalı-sınıf etiketi, 296 şablon içerik cevabı) örtüşme ölçülmüştür:

| Alt Veri Kümesi (Katman) | Toplam Tekil Kayıt | Train (Eğitim) | Val (Doğrulama) | Test (Held-Out) | Pedagojik Odak |
|---|:---:|:---:|:---:|:---:|---|
| **Türk Tarihi 1931** | 6.507 | 5.207 | 650 | 650 | 1931 Maarif Vekaleti 4 Ciltlik Lise Tarihi |
| **Ebeveynlik (Parenting Morfoloji)** | 5.300 | 4.240 | 530 | 530 | Kök, çoğul, hâl ve kip morfolojik talimleri (Dengelenmiş tavan) |
| **Marangozluk (Carpenter)** | 3.825 | 3.061 | 382 | 382 | Ahşap teknolojisi, aletler, geleneksel geçmeler |
| **Lise Temel Bilim (Foundation)** | 298 | 240 | 29 | 29 | Lise fen, mantık ve temel bilimler |
| **Türk Edebiyatı & Şiir** | 198 | 160 | 19 | 19 | Divan edebiyatı, aruz ve nazım biçimleri |
| **Ortaokul Türkçe & Sosyal** | 125 | 101 | 12 | 12 | Ortaokul düzey kazanımlar |
| **TOPLAM (b1_5_splits)** | **16.253** | **13.009** | **1.622** | **1.622** | **Soru Sızıntısız (%0 Leakage) Kanonik Külliyat** |

> *Not:* Önceki sürümlerde yer alan bozuk Chat (6.000 kayıtta yalnızca 55 eşsiz yanıt) ve yankı üreten RAG kütükleri B1.5 eğitimine dahil edilmemiştir; Phase B2 öncesinde bağımsız olarak yeniden üretilecektir.

---

## 📈 Model Başarım ve Doğrulama Metrikleri (B1.5 Ölçüm Raporu)

| Görev / Değerlendirme Alanı | Başarı Oranı | Ölçüm ve Durum Açıklaması |
|---|:---:|---|
| **Makro (Katman-Eşit) Ortalama** | **Model %37.20 vs. Taban %39.21** | 5 katman eşit ağırlıklandırıldığında sözcüksel taban üstündür (**Taban Üstün**). Örneklem-ağırlıklı toplam (%51.97) yalnızca marangozluk ağırlığını yansıtır. |
| **Marangozluk Alan Uzmanlığı (Zor-Negatif)** | **%92.67** ($N=300$) | Sıfır sızıntılı held-out testte sözcüksel tabana (%34.67) karşı istatistiksel üstünlük (McNemar $\chi^2 = 162.66, p = 1.40 \times 10^{-46}$, **BAŞARILI**). |
| **Marangozluk Serbest Üretim Kalitesi ($N=100$)** | **Ezber %0, Tutarsızlık %8, ROUGE 0.385, Kesişim %53** | Held-out $N=100$ üretim testinde ezber (<%10) ve ROUGE (>=0.35) geçildi; ancak tutarsızlık (%8 > %5) ve kesişim (%53 < %80) eşik altı kaldı (**BAŞARISIZ**; terim ayrıştırma yüksek olsa da serbest sentaks sentezinde zaaf sürüyor). |
| **Türk Tarihi Parametrik Bellek (Zor-Negatif)** | **%15.67** ($N=300$) | Sözcüksel tabanın (%30.33) altında kaldı (McNemar $p = 5.40 \times 10^{-5}$, **BAŞARISIZ**). Modelin geniş ansiklopedik veriyi ağırlıklarında tutamadığını gösterir. |
| **Türk Tarihi PMI Tanısı ($\Delta \log P$, $N=300$)** | **Top-1: %38.33 / Ortalama Sıra: 2.48** | Boş prompt altındaki dil modeli öncülü çıkarıldığında ($\text{PMI} = \log P(A \mid Q) - \log P(A)$) Top-1 %15.67'den **%38.33**'e fırlamakta (sözcüksel tabanı geçer), ortalama sıra **2.48 / 10**'a inmekte, Top-3 **%78.33** ve Top-5 **%93.67** olmaktadır. Semantik sinyal mevcuttur ancak yüksek frekanslı LM prior altında maskelenmektedir; RAG ampirik olarak zorunludur. |
| **İsmin Hâl, İyelik ve Çoğul Tespiti** | **%100.00** | Temel morfolojik çekim ve ek tespiti görevleri tam başarıyla sürdürülmektedir. |
| **Morfolojik Sentez & Segmentasyon** | **%75.00** | `bölge POSS_3PL CASE_ABL_N` $\rightarrow$ `bölgelerinden` (E7 regresyon paketi korunuyor). |
| **Toplu Üretim Ezber Oranı (Held-Out)** | **%0.00** ($N=100$) | Eğitimdeki 163.779 4-gram'dan sıfır ezber; model şablon kopyalamamaktadır. |
| **Toplu Üretim Tutarsızlık & Sentez (Karma)** | **%39.00 / ROUGE 0.4655** | Ağırlıklı ortalama tutarsızlığın %35'i parenting kök çıktılarından kaynaklanır; ROUGE 0.4655 parenting kutupları nedeniyle yüksektir (Tarih serbest üretim ROUGE: 0.0830). |
| **Otonom RAG & Vector Rover (Adım B2)** | *Ön-Kayıt Tamamlandı* | `pre_registration_b2_rag.md` kütüğünde operasyonel yargıçlar (`QueryRuleJudge`, `BidirectionalFaithfulnessJudge`) ve iki aşamalı fallback ön-kaydedildi. |
| **Birim ve Entegrasyon Testleri** | **%100.0 (430/431)** | (Damga: 16 Eki 2026; M5 sistem mühürleme koşumu) 430 passed, 1 xfailed, 0 failure, 0 error (161.97 sn). Kök sözlüğü, durum makinesi, fonoloji, decompiler, iki katmanlı sıfır-OOV tokenizer, fail-closed Qdrant vektörel bellek, RRF hibrit arama, Shannon merak motoru, MoE 5-sınıflı router v2 dinamik yönlendirmesi, extract_cot_and_card çift çıktılı ayrıştırıcı ve CoT vault kasa güvenliği. |

---

## 🚀 Hızlı Başlangıç (Quickstart)

### 1. Kurulum ve Ortam Hazırlığı
```bash
git clone https://github.com/onkanat/tr_llm.git
cd tr_llm

# Sanal ortam oluşturma ve bağımlılıkları yükleme
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Tam Sistem Test Paketini Çalıştırma
```bash
# 430 passed, 1 xfailed (0 failures, 0 errors in ~162s):
./venv/bin/pytest tests/
```

### 3. Çıkarım Sondasını Doğrulama (Fail-Closed)
```bash
# GA (DAL A sesli durur), GB (DAL B strict=True temiz), GC (dejenere değil) doğrulaması:
./venv/bin/python scratch/anka_r7_cikarim_sondasi.py
```

### 4. Canlı MoE Gateway Sunucusunu Başlatma
```bash
# Saf taban model (anka_taban_pure.pt), 5-sınıflı router v2 ve uzman ceketler ile HTTP REST sunucusu:
./venv/bin/python scripts/baslat_canli_gateway.py --port 8080
```

### 5. Etkileşimli CLI Arayüzü ile Sohbet & Ajan Arenası
```bash
# `--vocab` ve `--model` ZORUNLUDUR (varsayilan YOK; T-0087):
./venv/bin/python chat_prompt.py \
  --vocab data/rebuild/vocab_anka_r1_33114.json --model data/anka_taban_pure.pt
# Doğrudan terminalden 'arena' yazarak pedagojik süpervizör moduna geçebilirsiniz.
```

### 6. Otonom Ajan Arenasını Çalıştırma
```bash
# 1931 Türk Tarihi müfredatında 3 turluk otonom pedagojik sınav ve RAG doğrulama:
./venv/bin/python scripts/run_agent_arena.py --domain history_1931 --rounds 3 --device cpu \
  --model data/anka_taban_pure.pt --vocab data/rebuild/vocab_anka_r1_33114.json

# Ahşap alanında 2 turluk otonom pedagojik sınav ve RAG enjeksiyonu:
./venv/bin/python scripts/run_agent_arena.py --domain carpenter --rounds 2 \
  --model data/anka_taban_pure.pt --vocab data/rebuild/vocab_anka_r1_33114.json
```

> [!TIP]
> **Güncel Taban Model ve Ceketler Notu (damgalı ölçüm: 2 Eki 2026):** Çıkarım, testler ve canlı gateway için saf taban ağırlıkları **`data/anka_taban_pure.pt`** (sha `5479a2f3…`), yönlendirici **`data/anka_router_v2.pt`** ve dikey uzman ceketler **`data/anka_bahcivan.pt`** ile **`data/anka_marangoz.pt`** (sha `d1eae594…`) modelleri kullanılmaktadır. `--model data/anka_taban_pure.pt` yolu varsayılan olarak verilebilir.

### 5. 3 Aşamalı Sıralı Model Eğitimi (SFT ➔ Chat ➔ DPO)
```bash
# 0. Veri Hazırlık ve Entegrasyon Boru Hattını Çalıştırma:
./venv/bin/python scripts/prepare_turk_tarihi_pipeline.py

# 1. Aşama (SFT): Temel Lise ve 1931 Tarih Külliyatı Eğitimi (Metal GPU / MPS):
./venv/bin/python train.py --data data/train_pedagogy_highschool.bin --steps 200 --batch-size 16 --device mps
cp data/kristal_model.pt data/kristal_model_sft.pt

# 2. Aşama (Chat): Çok Turlu Tarih ve Dengeli Sohbet İnce Ayarı:
./venv/bin/python scripts/train_chat_sft.py --data data/train_chat_balanced.bin --steps 200 --batch-size 16 --device mps

# 3. Aşama (DPO): Direct Preference Optimization (Bradley-Terry Sigmoid Kaybı):
./venv/bin/python train_dpo.py --data data/pedagogy/turk_tarihi_dpo_tokenized.jsonl --steps 100 --batch-size 4 --beta 0.1
```

> [!IMPORTANT]
> **Güncel veri hattı ve eğitim kapıları (16 Eyl 2026):**
> - Eğitim hattı (`train.py` ile çağrılan `train_scientific_sft.py`, `retrain_clean_models.py`, `run_goal_pipeline.py`, `evaluate_sft_benchmarks.py`) artık **`data/train_balanced_sft_v2.bin`** okur; sözlük **TABAN** olarak `data/rebuild/vocab_base_32852.json` (32.852) alınır, ancak güncel A1-r külliyatı için **33.114 girişli** `data/rebuild/vocab_anka_r1_33114.json` **`--vocab` ile AÇIKÇA verilmelidir** (T-0088: sözlük artık gömülü bir sabit değil, parametredir ve tüm eğitim aşamalarına geçilir). Checkpoint'ler `resize_state_dict` ile hizalanır ve uyumsuzluk `[SOZLESME_UYARI]` satırıyla **görünür** biçimde basılır.
> - **Donmuş yola yazım operatör onayı ister:** dört eğitim girişi yazmadan önce `check_frozen_save_path` çağırır; onay `--allow-frozen-write` ile verilir ve hedef `writes[]`'te beyan edilip üst dizin kiralanmalıdır.
> - **`<PAD>` kayıp maskesi** varsayılan olarak aktiftir ve kayıp **ölçeğini** değiştirir → maskeleme öncesi/sonrası kayıp değerleri kıyaslanmamalıdır.
> - Eğitim koşumları sırasında makinede GPU tüketen başka iş çalıştırılmamalıdır (ölçüldü: adım süresi 0,43 → 3,45 sn/adım).
> - **Yukarıdaki 3 aşamalı eğitim bloğu TARİHSELDİR (güncelleme: 2 Eki 2026):** içindeki `data/kristal_model.pt` ve `data/kristal_model_sft.pt` **artık yoktur** — Kristal checkpoint zinciri 18 Eyl 2026'da operatör kararıyla silinmiştir (diskte de git'te de yok). **2 Eki 2026 itibariyle** güncel Anka soyağacı: saf akıcı taban **`data/anka_taban_pure.pt`**, taban v2 **`data/anka_base_v2.pt`**, yönlendirici **`data/anka_router_v2.pt`** ve bağımsız dikey uzman ceketler **`data/anka_bahcivan.pt`** ve **`data/anka_marangoz.pt`** modelleridir. Blok **o dönemin kaydı olarak korunmuştur**; güncel karşılığı **doğrulanmadığı için yazılmamıştır**.

---

## 🛠️ CLI Komutları ve Parametreleri

| Betik / Komut | Önemli Parametreler | Açıklama |
|---|---|---|
| `train.py` | `--data <dosya.bin>`, `--load-path <model.pt>`, `--save-path <model.pt>`, `--steps <sayı>`, `--batch-size <sayı>`, `--device <cpu\|mps\|cuda>`, **`--allow-frozen-write`**, **`--no-pad-mask`** | Modeli SFT, causal masking ve modüler uzmanlık ağırlıklarıyla eğitir. Donmuş `data/*.pt` hedefine yazmak için `--allow-frozen-write` **zorunludur** (aksi halde `RuntimeError`); `<PAD>` kayıp maskesi **varsayılan aktif**tir (`--no-pad-mask` ile kapanır). |
| `scripts/train_chat_sft.py` | `--data <dosya.bin>`, `--steps <sayı>`, `--batch-size <sayı>`, `--device <cpu\|mps>`, `--base-model <model.pt>` | Causal prompt masking ile sohbet ve diyalog yeteneklerini dengeli biçimde ince ayarlar. |
| `train_dpo.py` | **`--vocab <sozluk.json>`**, **`--ref-model <pt>`**, **`--active-model <pt>`** (üçü de **ZORUNLU**), `--data <dosya.jsonl>`, `--steps <sayı>`, `--batch-size <sayı>`, `--beta <sayı>`, `--save-path <pt>` | Dondurulmuş referans model ile aktif model arasında Bradley-Terry DPO optimizasyonu yürütür. Üç zorunlu bayraktan biri eksikse ya da verilen yol yoksa koşum **başlamadan `rc=2` ile durur**; sözlük ile checkpoint'in satır sayısı uyuşmazsa da durur (T-0089). Varsayılanı olan tek girdi `--data`'dır ve o da yoksa koşum durur. |
| `scripts/prepare_turk_tarihi_pipeline.py` | Yok | HF 1931 Türk Tarihi veri setini indirip derler, sözlüğü genişletir ve Qdrant'a indeksler. |
| `scripts/run_agent_arena.py` | **`--model <pt>`**, **`--vocab <sozluk.json>`** (ikisi de **ZORUNLU**; T-0088), `--domain <history_1931\|carpenter\|pedagogy\|literary\|…>`, `--rounds <sayı>`, `--repetitions <sayı>`, `--device <cpu\|mps>`, `--auto-retrain`, `--retrain-model <pt>`, `--retrain-save <pt>`, `--retrain-vocab <sozluk.json>` (üçü kanonik varsayılanlı; P2.3), `--server`, `--port <sayı>` | Usta-çırak pedagojik döngüsünü (Gemini/Ollama) veya HTTP REST API Gateway sunucusunu başlatır. `--model`/`--vocab` verilmezse ya da verilen yol/uyum yoksa arena **koşmadan durur**. `--auto-retrain` eşikte `--retrain-save`'e (tabandan AYRI çıktı) yazar; `--retrain-save` tabanla aynı dosyaysa koşmadan durur. |
| `chat_prompt.py` | **`--vocab <sozluk.json>`**, **`--model <model.pt>`** (ikisi de **ZORUNLU**; T-0087), `mode` (SFT/Normal/RAG), `arena`, `--gateway` | Terminal üzerinden çekirdek veya uzmanlaşmış modelle gerçek zamanlı interaktif diyalog sağlar. Zorunlu iki bayraktan biri eksikse ya da verilen yol yoksa sohbet **başlamadan `rc=2` ile durur**; sözlük ile checkpoint satır sayısı uyuşmazsa da durur (T-0087/T-0090). |
| `rag_tool.py` | `add`, `search`, `list`, `status`, `reset` | Vektörel belleğe (anka_bellek) harici TXT, MD, PDF veya JSON belge ekler ve yönetir (T-0151). |
| `scripts/prepare_reasoning_dataset_p22.py` | `--vault <yol>`, `--output <yol>`, `--vocab <yol>`, `--lexicon <yol>`, `--limit <sayı>`, `--no-dedup`, `--kalite-kapisi-yok`, `--unk-esik <%>`, `--dry-run` | CoT kasasındaki düşünce zincirlerini Evre 5 için `train_reasoning_cot.bin` olarak derler (kanonik anka_r1_33114 sözlüğü; içerik-tekilleştirme + yapısal kart + UNK kapıları). v1.5.0 öncülü bayat sözlüğe derlediği için `scripts/_legacy/prepare_reasoning_dataset_v150.py`'ye emekliye ayrıldı (P2.2/P2.3). |
| `scripts/sanitize_vector_memory.py` | `--db-path <yol>`, `--clean-points`, `--seed-woods` | Qdrant vektörel belleğini CoT sızıntılarından arındırır ve saf ağaç/marangozluk kartlarını indeksler. |
| `scripts/prepare_pedagogy_high_school_dataset.py` | Yok | Bebeklik, morfoloji, edebiyat ve 1931 Tarih SFT verisini `train_pedagogy_highschool.bin` olarak derler. |
| `scripts/prepare_chat_balanced_dataset.py` | Yok | Chat + Self-RAG + 1931 Tarih diyalogları odaklı `train_chat_balanced.bin` dosyasını derler. |
| `scripts/prepare_carpenter_specialization_dataset.py` | Yok | Evre 4 Ahşap & Marangozluk dikey uzmanlık kümesini `train_carpenter_specialization.bin` olarak derler. |
| `scripts/prepare_b1_5_datasets.py` | Yok | Soru ve cevap normalize kümeleme ile soru düzeyinde %0 sızıntılı (cevap düzeyi ölçümlü) Train/Val/Test bölmesi ve disk-tabanlı aday kümelerini üretir. |
| `scripts/evaluate_lexical_baseline.py` | Yok | Yalnızca `train.jsonl` üzerinden TF-IDF sözcüksel tabanını eğitir ve sabit disk adaylarını puanlar (Null Hipotezi). |
| `scripts/train_step_b1_5_rigorous.py` | Yok | Hızlı tensör önbellekleme (`train_fast_ds.pt`) ve `sign_mask` ile MPS üzerinde 3 epoch titiz eğitim yürütür. |
| `scripts/evaluate_b1_5_rigorous.py` | Yok | Diskteki kilitli zor-negatif/rastgele adaylar üzerinde eşleştirilmiş McNemar testini ve Katman 4 toplu üretim kalite metriklerini hesaplar. |
| `scripts/diagnostics_history_gap.py` | Yok | Türk Tarihi $N=300$ zor-negatif sorularında koşullu $\log P$, boş prompt dil modeli öncülü ve PMI ($\Delta \log P$) ayrıştırma tanısını yürütür. |
| `scripts/evaluate_carpenter_generation_100.py` | Yok | Marangozluk $N=100$ held-out test verisinde ezber, tutarsızlık, ROUGE-L ve soru içerik kesişimi metriklerini bağımsız ölçer. |
| `scripts/evaluate_chat.py` | Yok | 12 farklı senaryoda diyalog çıkarımlarını test eder ve decompile eder. |
| `scripts/test_rag_interactive.py` | Yok | `<ARA>` sorgusu üretimi, belgeden çıkarım ve bilgi yok itirafını test eder. |
| `scripts/baslat_canli_gateway.py` | `--port <sayı>`, `--model <pt>`, `--router <pt>` | Canlı MoE AgentGateway HTTP REST sunucusunu `anka_taban_pure.pt`, `anka_router_v2.pt` ve uzman ceketlerle başlatır. |
| `scratch/anka_r7_cikarim_sondasi.py` | Yok | Kanonik çıkarım sondası; GA (sesli durma), GB (strict=True temizlik) ve GC (dağılım dejenere değil) kapılarını doğrular. |

---

## 📖 Dökümantasyon Bağlantıları

- 📘 [Kullanıcı ve Geliştirici Kılavuzu (USER_GUIDE.md)](file:///Users/hakankilicaslan/Git/tr_llm/USER_GUIDE.md)
- 📝 [Değişiklik Günlüğü (CHANGELOG.md)](file:///Users/hakankilicaslan/Git/tr_llm/CHANGELOG.md)
- 🧠 [Proje Wiki ve Kavramsal Dökümanlar (wiki/index.md)](file:///Users/hakankilicaslan/Git/tr_llm/wiki/index.md)
- 🔬 [Test ve Çıkarım Özetleri (walkthrough.md)](file:///Users/hakankilicaslan/.gemini/antigravity/brain/a6ba6c9c-dd9c-480a-a4ad-583f375c98cd/walkthrough.md)

---

## 📜 Lisans ve Katkı
Bu proje Apache 2.0 lisansı altında sunulmaktadır. Katkıda bulunmak için lütfen pull request açmadan önce birim testlerinin tamamının geçtiğinden (`pytest`) emin olunuz.
