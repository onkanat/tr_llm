---
tags: [log]
date: 2026-12-14
sources: [scripts/, src/llm/, src/gateway/, src/rag/, data/eval/]
status: active
---

# Geliştirme Günlüğü (wiki/log.md)

Bu dosya, Kristal-Vektörel Mimarisi projesindeki kodlama adımlarını, eğitim fazlarını ve test sonuçlarını kronolojik olarak kayıt altında tutar.

---

## 📅 Kronolojik Loglar

### 2026-12-14: Anka v2.2 — Kristal–Vektörel Geri-Yakınsama (FSM + Epistemik Döngü + TriModalRouter + Yerel Bi-Encoder + `*_kristal` Qdrant)
* **Faz 0–1 (Morfotaktik FSM Kılavuzlu Üretim):** `src/llm/fsm_decoder.py` (`MorphotacticsFSMIndex` + `MorphotacticsLogitProcessor`) 64/65 `MorphotacticsGraph` ekini 33.114 sözlüğe bağladı ve `AnkaV2Model.generate()` içine adım-başı entropi telemetrisiyle entegre edildi.
* **Faz 2 (Epistemik Merak & Sürekli LoRA Öğrenme):** `src/llm/anka_v2_epistemic.py` (`CuriosityEngine` `unk_token_id=0` düzeltmesiyle + 14-alanlı `data/future_train_vector.jsonl` kütüğü) ve `src/gateway/anka_v2_retrain.py` (mikro-LoRA sürekli öğrenme hattı) devreye alındı; `/api/epistemic/status` ucu açıldı.
* **Faz 3 (`TriModalRouter` + Morfolojik Kök Yönlendirici):** `src/gateway/anka_v2_router.py` `CrystalCompiler` kök çözümlemesi + fail-closed `AnkaV2TriModalRouter` + `zero_morph_confidence_threshold=0.65` güvenli `base` düşüşü ile yükseltildi; `scripts/train_anka_v2_router.py` RTX 2080 Ti üzerinde **`val_acc=0.9930`** (`data/anka_v2/anka_v2_trimodal_router.pt`, 2,3 MB) ile eğitildi.
* **Faz 4 (Yerel 768-b Morfolojik Bi-Encoder & `*_kristal` Qdrant — 0 Harici BPE):** `src/rag/anka_v2_biencoder.py` (`"__retriever__"` LoRA + `MorphemeWeightedPoolingHead`, 12 MB `data/anka_v2/anka_v2_biencoder_lora_best.pt`, `morph_gate=0.745`) RTX 2080 Ti üzerinde 1.000 InfoNCE adımıyla eğitildi (`scripts/run_anka_v2_convergence_pipeline.sh`). Sızıntısız 256-çift A/B kıyaslamasında (`data/eval/anka_v2_biencoder_ab.json`) **Anka Bi-Encoder `R@1=0.9883, R@3=1.0000, MRR@10=0.9941` (`9.634 s`)** ile 278M BPE `multilingual-e5-base`'i (`R@1=0.8594, R@3=0.9570, MRR@10=0.9078`, `17.961 s`) **`1.0449×`** geçti. 4 paralel `*_kristal` koleksiyonu (`kanun_madde_kristal` 4.373, `marangoz_kristal` 4.349, `bahcivan_kristal` 2.202, `genel_kristal` 460) indekslendi; eski v1 ve `*_sem` koleksiyonları korundu.
* **Canlı Geçiş (`anka-v2-gateway.service` v2.2.0, `.107:8088`):** `extract_statutory_ref` kısa kanun atfı (`TCK 157`, `TBK m.49` vb.) eklendi; servis **8 sn**'de **`440,0 MB` VRAM** ile canlıya alındı (8/8 GPU 0 probu `data/eval/anka_v2_2_convergence_live_probe.json`, 4/4 canlı HTTP kontrolü, **37/37** uzak pytest GEÇTİ).

### 2026-12-14: Anka v2 Tur 1 (1B Ön-Eğitim + Faz 4a/4b/4c) ve Tur 2 (SFT v2 + 4 Alan Semantik RAG + Gateway v2.1)
* **Anka v2 Çekirdek ve 1B Ön-Eğitim (`anka_v2_1b_best.pt`):** 12-katmanlı SwiGLU/RMSNorm/RoPE weight-tied **110.385.408** parametreli `AnkaV2Model` (`src/llm/anka_v2.py`) ve `zero_oov_lower=True` tokenizer ile 30.500 adım (8s 35dk, RTX 2080 Ti) ön-eğitim tamamlandı; 3/3 kapı geçti (`val_ppl=6.5763`, 5-prob `<BELGE>` 4g=`0.9289`, Kalıp C rakam kopya `exact=True`, `spam=0`, `unk=0.0`; rapor: `data/eval/anka_v2_1b_final_hukum.md`).
* **Faz 4a SFT v1 + Faz 4b 3 LoRA Uzmanı + Faz 4c `kanun_madde_sem`:** `anka_v2_sft_v1_best.pt` (2.000 adım + %15 replay, `val_sft_ce=1.7094`, `val_lm_ppl=6.9629`, SFT `<BELGE>` 4g=`0.8978`; rapor: `data/eval/anka_v2_sft_v1_hukum.md`), 3 sıcak-değişimli LoRA (`legal`, `marangoz`, `bahcivan`, 9,7 MB/adaptör), `kanun_madde_sem` (4.373 kanun maddesi, `multilingual-e5-base` 768-d + Türkçe morfem IDF) ve FastAPI Gateway (`anka-v2-gateway.service`, `.107:8088`) devreye alındı.
* **Tur 2 İyileştirmeleri (`v2.1.0`):**
  * `AnkaV2Model.generate()` içine üretim-özel `repetition_penalty` + `no_repeat_ngram_size` eklenerek açgözlü tekrar döngüleri (`cila saati...`) giderildi.
  * 3 yeni alan koleksiyonu indekslendi: `marangoz_sem` (4.349), `bahcivan_sem` (2.202), `genel_sem` (3.500); `kanun_madde_sem` için deterministik `extract_statutory_ref()` metadata eşleştirmesi eklendi.
  * Küratörlü `data/pedagogy/tr_genel_bilgi_v1.jsonl` (114 kayıt), `bahcivan_arena.jsonl` `soru/cevap` desteği, çift `Teknik Çözüm:` temizliği ve sayısal-sadakat/alan RAG üreteçleriyle `anka_v2_sft_v2_best.pt` (1.200 adım + %15 replay) eğitildi — **3/3 GEÇTİ** (`val_sft_ce=1.4509`, `val_lm_ppl=7.0273`, SFT `<BELGE>` olgu isabeti `0.60 → 0.90`; rapor: `data/eval/anka_v2_sft_v2_hukum.md`).
  * 3 LoRA adaptörü `sft_v2` üzerinde yenilendi (tümü 3/3 GEÇTİ: `data/eval/anka_v2_lora_{legal,marangoz,bahcivan}_hukum.md`), Gateway v2.1 `.107:8088` üzerinde Mac'ten 8/8 canlı sorguyla doğrulandı (`data/eval/anka_v2_round2_live_verify.json`, `unk=0.0`, `4g=0.7907–1.0000`, `20–37 tok/s`; 19/19 pytest).

### 2026-09-28: anka_bellek Taşınması, TriModalRouter Eğitimi, Gateway Entegrasyonu ve Soru Filtresi Şartnamesi (T-0151 .. T-0161)
* **T-0151 (anka_bellek Yeniden Adlandırma):** `kristal_bellek` adı kod tabanında 7 dosya ve 36 geçişle `anka_bellek` olarak güncellendi; `generate_kristal_vector` fonksiyon adı korundu; `VectorMemory()` ve `_resolve_target_memory` anka_bellek varsayılanıyla hizalandı (commit `a9a5b03`, koşum-2 6/6 GEÇTİ, damga `06:33:06Z`).
* **T-0152 (qdrant_db Temizliği):** P4 koşumundan diskte kalan 6 adet yerel sqlite ve kilit dosyası (304.437 bayt, ~304 KB) operatör onayıyla silindi; uzak sunucuda 36 nokta yeşil durum korundu (commit `256c9e5`).
* **T-0153 (Canlı Migrate):** Uzak Qdrant sunucusunda (`192.168.1.9:6333`) nokta kopyasıyla 36 kanonik RAG belgesi `anka_bellek` koleksiyonuna taşındı (dense 768 Cosine + sparse BM25/IDF + on_disk_payload); eski koleksiyon silindi; 9 yabancı koleksiyon korundu (commit `9f509cb`, 6/6 GEÇTİ, damga `06:44:43Z`).
* **T-0154 (TriModalRouter Eğitilmiş Ağırlıklar):** Prompt embedding (768), merak vektörü (`CuriosityEngine`, 768) ve multimodal gating üzerinden 3 sınıflı (`grammar_core`, `pedagogy`, `carpenter`) yönlendirici eğitildi (val top-1 0,93, baseline 0,2867); deterministik bit-özdeşlik sağlandı; `data/anka_router.pt` (`64527c72…`) üretildi (commit `8bab7ae`, 6/6 GEÇTİ, damga `06:58:13Z`).
* **T-0155 (Gateway Router Entegrasyonu):** `src/rag/epistemic_agent.py` içine fail-closed `load_trained_router_state` eklendi; `agent_gateway.py` `create_default` varsayılanı `data/anka_router.pt` yapıldı; 300-val kümesinde 279/300 (0,93) doğruluk birebir yeniden üretildi (commit `a6a20ad`, koşum-2 6/6 GEÇTİ, damga `07:16:03Z`).
* **T-0156 (Pedagogy Daraltma ve Router Yeniden Eğitimi):** Pedagoji kaynakları `parenting_canonical.jsonl` elenerek 4 dosyaya daraltıldı (7.048 tekil metin, `grammar_core` kesişimi 0). Model yeniden eğitilerek pedagogy train başarısı 416/500'den 498/500'e çıkarıldı; val top-1 1,00 oldu; `data/anka_router.pt` güncellendi (eski `64527c72…` → yeni `44a46d89…`, state_dict SHA `d369b3cd…`, commit `7eafe53`, 8/8 GEÇTİ, damga `16:19:27Z`).
* **T-0157 (Gateway İnsan-Okunur Üretim Onarımı):** `src/rag/epistemic_agent.py` içine `YAPISAL_BASTIRMA_JETONLARI` eklendi, argmax öncesi -inf ile maskelendi; UNK korunurken yapısal etiketler temizlendi ve `decompile_sentence(…, capitalize=True)` ile tüm çıktılar büyük harfe dönüştürüldü (commit `db5858e`, koşum-2 6/6 GEÇTİ, damga `07:56:36Z`).
* **T-0158 (Canlı Gateway Başlatma Kanıtı):** Canlı gateway `http://127.0.0.1:8080` üzerinde T-0156 router ağırlıkları (`d369b3cd…`) ve uzak Qdrant (`192.168.1.9:6333`, 36 belge) ile çalıştırıldı; 17 anahtarlı REST yanıtı ve temiz Türkçe üretim doğrulandı (`.agent-bus/notes/T-0158.md`).
* **T-0159 (Belge Hizalaması):** `README.md` ve `USER_GUIDE.md` 307/307 test sayısı, Anka soyağacı, sözlük ayrımı (32.852 / 33.114), güncel cURL gövdesi ve fail-closed `VectorMemory` ile hizalandı (commit `9f227de`).
* **T-0160 (TUR-X: Kalıcı Başlatıcı ve max_new_tokens):** `scripts/baslat_canli_gateway.py` oluşturuldu; `epistemic_agent.py:234` ölü varsayılan `max_new_tokens` 40'tan 45'e normalize edildi (commit `366f5a3`).
* **T-0161 (Soru Filtresi Şartnamesi):** 4 pedagogy dosyasında soru işareti dağılımı ölçüldü (6.653 soru içeren %94,40; 395 soru içermeyen %5,60). '?' içerenleri eleme kuralının havuz yetersizliğine (395 < 600) yol açtığı kanıtlandı; soru filtresi (Kol-B: 6.653 tekil havuz) ile router eğitim koşulu test edildi (val top-1 0,9933, train 500/500/500, state_dict SHA `c8ced1f0…` bit-özdeş determinizm; commit `366f5a3`, 8/8 GEÇTİ, damga `17:23:05Z`).

### 2026-09-15: agent-bus Koordinasyonu, Sözleşme Kapanışları ve Mimari Doğrulamalar (T-0001 .. T-0030)
* **T-0001..T-0011 (agent-bus Altyapısı):** Çift etmenli (Claude/Antigravity) koordinasyon protokolü, MCP stdio araçları, kiralama mekanizması ve `.agent-bus/frozen.json` değişmezleri devreye alındı.
* **T-0012 (B1.5 Bölme Sözleşmesi):** Kapalı-sınıf iskelet anahtarlarının analiziyle eğitim ve test arasındaki cevap düzeyinde veri sızıntısı tespit edildi; ayrık kök sözleşmesi tanımlandı (`data/eval/f0_identity_scope_2026-09-15.json`).
* **T-0013 & T-0015 (Kanonik İstem Zarfı ve Çift BOS Çözümü):** Değerlendirme kodlarında istem başına fazladan eklenen çift `<BOS>` belirteci kapatıldı; tüm sistem [prompt_contract.py](file:///Users/hakankilicaslan/Git/tr_llm/src/llm/prompt_contract.py) içindeki tekil `render_prompt` fonksiyonuna bağlandı ve kanarya testleri eklendi.
* **T-0016..T-0019 (Exp C ve Ezber Tanılaması):** Kanonik zarfla MPS üzerinde Exp C temel çizgisi diske kaydedildi; modelin C1'i neden ezberlemediğine dair teacher-forcing kanıtları ve soykütüğü analiz edildi (`data/eval/t0018_why_no_memorization.json`).
* **T-0020 & T-0021 (Sözlük Restorasyonu):** Noktalama bloğunun genişletilmiş modellerde tam olarak 32.137 indeksinde başladığı saptandı ve Exp C modelin gerçek kelime dağarcığıyla yeniden ölçüldü (`data/eval/vocab_restore_recheck_2026-09-15.json`).
* **T-0022 & T-0024 (F0 Envanter ve Kapsam Boşluğu):** Kapsam boşluğu tanımlandı ve süpürme seçim kuralı yazıldı.
* **T-0023 (cot_vault İzolasyonu):** Birim testlerin üretim kasasına (`data/pedagogy/cot_vault.jsonl`) sahte kayıt yazması engellendi; geçici test kasası izolasyonu sağlandı ve SHA-256 bütünlük çıpası konuldu.
* **T-0025 & T-0026 (Kanonik Boyutlandırma ve Sessiz Kırpma Yasağı):** [resize_state_dict](file:///Users/hakankilicaslan/Git/tr_llm/src/llm/prompt_contract.py) fonksiyonu tek kanonik kapı haline getirildi; sessiz kırpma yasaklanarak açık `ValueError` fırlatması sağlandı; mutant testleri eklendi.
* **T-0027 (Model Durumu ve Çıkarım Envanteri):** 23 checkpoint incelendi; bit-özdeş gruplar ve 4096^2 maske tamponları belgelendi; 4 model üzerinden deterministik çıkarım kanıtlandı (`data/eval/t0027_model_state_2026-09-15.json`).
* **T-0028 & T-0029 (Talimat Yüzeyi Hizalaması ve docs_update Genişletmesi):** KOD KAZANIR ilkesiyle tüm talimatlar (`CLAUDE.md`, `GEMINI.md`, `llmcoder.md`, `AGENT.md`, `skills/`) güncellendi; kök (48.200) ile kelime dağarcığı (31.357 / 32.816) ayrıldı; Skill_7 DPO çelişkisi giderildi; repo dışı `/docs_update` yeteneğine talimat taraması eklendi (`data/eval/t0028_instruction_alignment_2026-09-15.json`, `data/eval/t0029_v1_v6_reconciliation_2026-09-15.json`).
* **T-0030 (Wiki Canlandırma):** 22 Haziran'dan beri dondurulan `wiki/` dizini Eylül 2026 mimari çalışmalarıyla (8 yeni konsept/varlık sayfası) eşitlendi; `llmcoder.md` Kural 2 canlı hale getirildi.

### 2026-06-18: Ortaokul Sohbet SFT Hizalama Eğitimi ve Hata Çözümleri
* **Olay:** Modelin ortaokul düzeyinde samimi bir sohbet üslubu kazanması amacıyla 125 özgün sohbet çifti (`middle_school_chat.jsonl`) içeren veri kümesi derlendi. Ebeveynlik ve Bilimsel SFT veri kümeleri ile dengelenerek `data/train_chat_sft.bin` derlendi.
* **Olay (Hata Çözümü):** Yeni eklenen morfemlerin (`"bıkma"`) diske kaydedilmemesinden kaynaklanan `IndexError: index out of range` hatası, [prepare_chat_fine_tune_dataset.py](file:///Users/hakankilicaslan/Git/tr_llm/scripts/prepare_chat_fine_tune_dataset.py) dosyasına `vocab.save()` eklenerek ve antrenmanda `resize_state_dict` entegre edilerek çözüldü.
* **Olay (Optimizasyon):** CPU eğitim süresini kısaltmak için diyalog uzunlukları analiz edilerek `block_size` 512'den **128**'e düşürüldü ve CPU eğitim hızı **11 kat artırıldı** (adım başına ~16.57sn -> ~1.45sn).
* **Olay (Hata Çözümü):** Boş pencerelerdeki maskeleme nedeniyle oluşan ve eğitimi bozan `NaN` loss hatası, `active_targets > 0` olana kadar mini-batch'leri yeniden örnekleyen bir döngü ile tamamen giderildi.
* **Sonuç:** CPU üzerinde 500 adımlık sohbet ince ayar eğitimi başarıyla tamamlandı. Model, interaktif testlerde morfolojik olarak hatasız kanka diliyle sohbet çıktıları üretti ve decompiler entegrasyonuyla anlamlı Türkçe yüzey formuna geri dönüştü.

### 2026-06-18: DPO Tercih Hizalama Eğitimi Tamamlanması ve Doğrulama
* **Olay:** CPU üzerinde unconstrained sequence uzunluğundan kaynaklı yavaşlık (~130s/adım) giderilerek DPO eğitim dizisi uzunluğu **768 token** ile sınırlandırıldı. Bu sayede eğitim adım başına **~16 kat hızlanarak** ~9sn'ye indirildi.
* **Olay:** DPO eğitimi (`train_dpo.py`) 1000 adımda CPU üzerinde başarıyla tamamlandı. DPO kaybı (loss) **0.724567**'den **0.303739**'a düşürüldü ve ağırlıklar `data/kristal_model.pt` olarak kaydedildi.
* **Olay:** `test_model_decompiler.py` ile doğrulama yapıldı. Modelin SFT talimat takip yeteneğinin hatasız çalıştığı ve morfolojik çıktıları tam uyumlulukla Türkçe kelimelere geri dönüştürebildiği gözlemlendi. 61/61 pytest testi başarıyla geçti.

### 2026-06-17: Decompiler Entegrasyonu ve Model Çıktısı Doğrulama Testi
* **Olay:** Morfem dizilerini Türkçe kelimelere ve cümlelere dönüştüren `decompile_sentence` yöntemi `MorphemeDecompiler` sınıfına ([tests/test_decompiler.py](file:///Users/hakankilicaslan/Git/tr_llm/tests/test_decompiler.py)) eklendi.
* **Olay:** `simulate.py` içindeki kelime birleştirme döngüsü refaktör edilerek doğrudan `decompile_sentence` metodunu kullanacak şekilde sadeleştirildi.
* **Olay:** Model çıktısı (morfem seviyesinde) üreten ve bu morfemleri anlamlı Türkçe cümlelere geri döndüren `test_model_decompiler.py` test betiği yazıldı.
* **Olay:** `tests/test_decompiler.py` test betiği `pytest` ile otomatik çalıştırılacak şekilde standart test formatına dönüştürüldü.
* **Sonuç:** Modelin hem serbest üretim (completion) hem de SFT talimatı sonrasında ürettiği morfem dizilerinin (örn. `git TENSE_FUT PERSON_1SG`) Türkçe yüzey formuna (`gideceğim`) hatasız ve deterministik şekilde geri dönüştürülebildiği doğrulandı. Tüm pytest testleri (61/61) başarıyla geçti.

### 2026-06-16: Çoklu Bilimsel Veri Seti Eğitimi (SFT ve DPO Sosyalleşme)
* **Olay:** 13 adet bilimsel, HPC ve Linux odaklı DPO veri seti (208 MB JSONL) analiz edildi. Unicode `NFC` normalizasyonu `KristalTokenizer`'a entegre edildi.
* **Olay:** OOV oranını düşürmek için en sık geçen 1.900 adet teknik/bilimsel kök `roots.tsv` tablosuna NOUN olarak eklendi; sözlük **28.261** token'a genişletildi.
* **Olay:** 13 veri setindeki 5.792 tercih çifti derlenerek `data/train_all_chosen.bin` (**18.097.297 token**) ve `data/pedagogy/dpo_all_tokenized.jsonl` oluşturuldu.
* **Olay:** SFT ağırlıkları yeni sözlüğe göre boyutlandırılarak (`scripts/train_scientific_sft.py`) GPU üzerinde 3.000 adım eğitildi. Bitiş kaybı (loss) **2.66**'ya düşürüldü.
* **Olay:** DPO eğitimi (`train_dpo.py`) 4096 bağlam uzunluğuyla, GPU bellek limiti (MPS OOM) nedeniyle CPU üzerinde 1500 adımda arka planda başlatıldı.
* **Sonuç:** Faz 1, 2 ve 3 başarıyla tamamlandı. Modelin bilimsel kelime haznesi genişletildi ve SFT uyumu sağlandı. Faz 4 DPO tercih hizalama eğitimi CPU üzerinde stabil olarak çalışmaya devam etmektedir.

### 2026-06-15: Pedagojik Faz 2 (Parenting SFT İnce Ayar) Aşaması
* **Olay:** Wikipedia baskınlığını gidermek ve modelin talimat izleme yeteneğini mükemmelleştirmek amacıyla Stage-2 SFT İnce Ayar betiği (`scripts/train_sft_fine_tuning.py`) yazıldı ve çalıştırıldı.
* **Olay:** Bebeklik ve Ebeveynlik veri kümeleri birleştirilerek (791,017 token) RoPE mimarili model `lr=1e-4` ile 1,500 adım eğitildi.
* **Olay:** Uzak yapay zeka (Ollama) ve Qdrant veritabanı bağlantı kararsızlıkları/oturum stabilitesi sorunları analiz edilerek [Google Patent TW201018092A/en](https://patents.google.com/patent/TW201018092A/en) kalibrasyon metodolojisi doğrultusunda çözümler/fallback yapıları incelendi ve `session_stability_report.md` oluşturuldu.
* **Olay:** Komut satırından etkileşimli morfem çıkarımı ve SFT testleri yapmayı sağlayan `chat_prompt.py` betiği ve ilgili `wiki/entities/chat_prompt.md` dokümantasyonu oluşturuldu.
* **Sonuç:** Eğitim bitiş kaybı (loss) **0.198322** seviyesine düşürüldü. Model, SFT doğrulama görevlerinde (kök bulma, çoğul tespiti, hâl tespiti vb.) **%100.00 kesin doğruluk** elde etti. Pytest testleri (60/60) başarıyla tamamlandı. Bağlantı kesintileri yedekli yapılarla kontrol altına alındı.

### 2026-06-14: Wikipedia Entegrasyonu ve 10,000 Adımlık MPS Eğitimi
* **Olay:** Türkçe Wikipedia Markdown veri kümesinden 5,000 makale tokenize edilip `train_wiki.bin` (8.20M token) derlendi.
* **Olay:** Sözlük (vocab) 15,601 tokenden **25,665** tokene genişletildi.
* **Olay:** Külliyat, Bebeklik, Ebeveynlik, DPO ve Wikipedia'yı birleştiren **5 Fazlı Derleme** betiği (`scripts/prepare_all_phases_with_wiki.py`) oluşturuldu ve `data/train.bin` (10,761,665 token) derlendi.
* **Olay:** Model Apple Metal GPU (MPS) hızlandırmasıyla **10,000 adım** eğitildi. Ortalama kayıp (loss) **4.189** değerine düşürüldü.
* **Olay:** Vektörel Gezgin için uçtan uca RAG akış yöneticisi (`src/rag/rag_pipeline.py`) oluşturuldu ve Qdrant hibrit belleği ile `KristalLM` dil modelinin entegrasyonu sağlandı.
* **Olay:** Model mimarisine Döner Konumsal Kodlama (**RoPE**) eklendi ve mutlak `pos_embedding` kaldırıldı. Bağlam penceresi (`block_size`) **32'den 64'e** çıkarıldı. Model Metal GPU (MPS) üzerinde 5,000 adım eğitilerek bitiş kaybı **3.069** seviyesine çekildi.
* **Sonuç:** SFT talimatı sonrasında çıktı etiketine geçiş yapma olasılığı **%98 - %99** seviyesine ulaştı. 60/60 pytest testi başarıyla geçti. RAG çıkarım entegrasyonu başarıyla doğrulandı. RoPE entegrasyonu sonrasında SFT doğrulukları ve negatif örnek yanlılığı (PLURAL bias) **%99.82** başarı oranıyla tamamen çözüldü.

### 2026-06-11: SFT Maskeleme ve DPO Entegrasyonu (Sprint 3)
* **Olay:** Causal Prompt Masking (İstem Maskeleme) mekanizması `train.py`'a başarıyla entegre edildi. SFT görevlerinin yalnızca çıktı kısmının eğitilmesi sağlandı.
* **Olay:** DPO (Direct Preference Optimization) Chosen veri kümesi `train_dpo_chosen.bin` (1.17M token) olarak derlendi.
* **Olay:** 4 Fazlı Derleme betiği (`scripts/prepare_all_phases_with_dpo.py`) oluşturuldu ve `data/train.bin` (2.55M token) derlendi.
* **Sonuç:** Modelin tüm SFT görevlerinin çıktılarının bir `<PROPER_NOUN>` ile başlaması gerektiği öğrenildi.

### 2026-06-21: RAG Hizalama Eğitimi, Tokenizer OOV Çözümü ve Performans İyileştirmesi
* **Olay:** Tokenizer seviyesinde morfem etiketlerinin Türkçe kelime gibi derlenip `<PROPER_NOUN>` etiketine dönüştürülmesini engelleyen kontrol entegre edildi. `B:` ve `S:` önekleri `belge:` ve `sorgu:` Türkçe kelimeleriyle değiştirildi.
* **Olay:** `scripts/generate_rag_dataset.py` betiği ile Qdrant üzerindeki 4.000 adet GTS verisinden 11.963 adet sentetik RAG SFT kopyalama çifti (tekil, morfem öbekli ve tam döküman) oluşturuldu.
* **Olay:** Sohbet SFT, Parenting SFT, Bilimsel SFT ve 6.000 RAG çiftini birleştiren `data/train_chat_sft.bin` (1.232.000 padded token) derlendi.
* **Olay (Hata Çözümü):** Sözlük boyutu daraldığında oluşan dilimleme hatası `resize_state_dict` fonksiyonuna `min()` sınırlayıcıları eklenerek giderildi.
* **Olay:** Model, Apple Metal (MPS) GPU üzerinde 3 aşamalı fine-tuning işlemine tabi tutuldu (toplam 2.400 adım). SFT kaybı (Loss) son fazda **2.00**'den **0.058** seviyesine düşürüldü.
* **Olay:** Çoklu tekrarlı kelimelerin attention-sink etkisiyle kopyalama esnasında döngü oluşturmasını engellemek için kod tabanındaki tüm generator/decoder modüllerine kayan pencereli (window=12) **Repetition Penalty (1.5)** entegre edildi.
* **Sonuç:** Model RAG modunda ortaokul sohbet jargonunu tamamen bırakarak döküman kopyalama yapısına geçti. Çok uzun/tekrarlı sorgu senaryoları ve temiz test durumlarında (Clean Case) **%100 kopyalama doğruluğuna ve loop önlemeye** ulaşıldı. 61/61 pytest testi başarıyla geçti.

### 2026-09-15: RAG Pipeline Kanonik Dikişi ve Eşik Kapısı Devreye Alma (T-0032)
* **Olay:** `src/rag/rag_pipeline.py` monolitik betikten saf, import edilebilir modüler birimlere (`build_query_vectors`, `retrieve_context`, `is_context_usable`, `build_rag_prompt_tokens`, `greedy_decode`, `RagPipeline`, `build_from_disk`) dönüştürüldü.
* **Olay:** Eşik kapısı `RAG_MATCH_THRESHOLD = 0.40` adlandırılmış sabiti tanımlandı; `epistemic_agent.py` çıplak 0.40 eşiği yerine kanonik fonksiyona bağlandı ve bit-özdeşlik korundu.
* **Olay:** `tests/test_rag_pipeline.py` oluşturularak 6 zorunlu vaka (eşik 0.39, 0.41, sınır 0.40, determinizm, EOS durma / max_len, None bellek) test edildi; mutant probe (0.0 kırmızı -> 0.40 yeşil) doğrulandı.
* **Olay:** `tests/test_phase2.py` içindeki yanıltıcı test adı `test_vector_memory_and_tokenizer_integration` olarak güncellendi; `wiki/entities/rag_pipeline.md` senkronize edildi.
* **Sonuç:** RAG boru hattı simülasyonu monolitik betik olmaktan çıkarılarak test edilebilir ve güvenli biçimde devreye alındı. Eşik kapısı sayesinde eşleşme skoru < 0.40 olan belgelerde modelin halüsinasyon görmesi ve gürültüye maruz kalması engellendi.

### 2026-09-16: F2 Veri Yeniden Derleme, Donmuş-Yazım Kapıları ve F3 Tabana Yetkinlik Tamamlama (T-0032 .. T-0054)
* **Olay (F2, T-0044/T-0045):** Bayat `.bin`'ler yeni sözlükle (32.852) ve `literal_entity_mode=True` ile yeniden derlendi. `data/train_chat_balanced.bin`: 3.120.000 token, **max id 32.850**, noktalama bloğu **180.336**, kesme **39.706** (eski artefaktta noktalama **0**). `data/train_balanced_sft_v2.bin`: **yeni ad** olarak 7 jsonl kaynaktan, 1.793.433 token. Eski artefaktlar korundu; her ikisinin de kanonikliği **bağımsız yeniden koşumla bayt-özdeş** olarak doğrulandı.
* **Olay (Hat geçişi, T-0046):** `train_scientific_sft.py`, `retrain_clean_models.py`, `run_goal_pipeline.py`, `evaluate_sft_benchmarks.py` artık `_v2` okuyor; sözlük 32.852 ve model `resize_state_dict` ile hizalanıyor (`[SOZLESME_UYARI]` ile **görünür** +36 satır padding).
* **Olay (Donmuş-yazım kapıları, T-0047…T-0049):** Dört eğitim girişi (`run_goal_pipeline.py`, `train.py`, `train_dpo.py`, `retrain_clean_models.py`) donmuş desenlere yazmadan önce kapı çağırıyor ve `--allow-frozen-write` onayı istiyor; kanonik yardımcı `src/llm/frozen_guard.check_frozen_save_path`. Her tur **iki bağımsız mutantla** (sayı + sıra) non-vakum olduğu kanıtlandı.
* **Olay (F3, T-0050/T-0052):** Önce beş checkpoint'in **yedekleri** alındı (`scratch/f3_backup_2026-09-16/`, sha-özdeş + `torch.load` ile açılabilirlik kanıtı). Ardından 2×1000 adımlık koşum: `kristal_model_f3_sft.pt` (A: sft_v2) ve `kristal_model_f3.pt` (B: chat_balanced), MPS'te.
* **Olay (BULGU — `<PAD>` yozlaşması, T-0052/T-0053):** İnce ayar sonrası modelin **en sık ürettiği token `<PAD>`** oldu (tabanda ilk 5'te yok). Kontrollü **ikiz deney** (aynı taban/veri/adım, yalnız `--no-pad-mask` farkı): maskesizde PAD **39-65 (en sık 1.)**, maskelide **0** → `train.py`'ye `<PAD>` kayıp maskesi eklendi (varsayılan **aktif**). Ayrıca kayıp **ölçeğinin** maske durumuna bağlı olduğu ölçüldü (aynı rejimde 1,5836 vs 6,8515) → eski kayıp değerleriyle kıyaslama geçersiz.
* **Olay (Test):** `tests/test_pad_loss_mask.py` — maskenin iki yönlü kanıtı + regresyon; paket **195 passed** (sandbox dışında).
* **Sonuç:** Hat `_v2` ile çalışıyor ve donmuş yazımlar kapılı; `kristal_model_f3.pt` **F4 tabanı olarak kullanılmamalı** (maskesiz reçete), maskeli yeniden koşum (`f3_clean`) esas alınmalı. Ölçülmüş operasyonel ders: eğitim koşumları sırasında makinede GPU tüketen başka iş çalıştırılmamalı (adım süresi 0,43 → 3,45 sn/adım).
