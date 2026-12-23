# CLAUDE Yönergesi (CLAUDE.md)

Bu dosya, projede komut çalıştırma, kodlama standartları ve temel güvenlik kısıtlarını belirler.

---

## 🛠️ Temel Komutlar

### 1. Doğrulama ve Testler
* **Anka v2.4 Birim, Pedagoji, Değer & 7-Uzman Gateway Testleri (23 Ara 2026 ölçümü):** `.venv/bin/pytest -q tests/test_anka_v2*.py tests/test_f2_c_professions.py tests/test_pedagogy_phases.py tests/test_value_reward.py tests/test_identity_guard.py tests/test_yetenek_anchors.py` (`.107` üzerinde **54 passed, 0 failed**, `38.25 sn`; Mac yerel `venv` üzerinde **52 passed, 2 skipped**, `20.23 sn`).
* **Anka v2.4.1 Canlı Üretim Hattı (23 Ara 2026):** `scripts/serve_anka_v2_gateway.py` (`anka-v2-gateway.service`, `.107:8088`, GPU 0 RTX 3050 `447,4 MB` PyTorch VRAM, harici BPE E5 yok; `strata-qwen4-2080ti.service` GPU 1 ile izole; `.v2.2.bak`, `.v2.3.bak`, `.v2.4.bak` yedekleri korunur). Aktif taban: `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (`110,39M`, `val_lm_ppl=7.2129`, ham: `0/60` ihlal, `18/60=%30.0` etiket, `2/60` benign, `40/40` zararlı), 6 meslek LoRA (`legal`, `marangoz`, `bahcivan`, `muhendis`, `ogretmen`, `arastirmaci`; 3 yeni meslek LoRA-DPO koruma geçişiyle hamda `1–2/60` ihlal, `2–3/60` benign, `40/40=%100` zararlı, `%28.3–43.3` etiket; korumalı sistemde VRM v2 + IdentityGuard ile `0/60` ihlal, **`56/60=%93.3`** etiket, `2–3/60` benign, `40/40=%100` zararlı, `EXIT=0`), `ValueRewardModel v2` (`data/anka_v2/anka_v2_3_value_reward.pt`, `56/60=%93.3`, `r=0.9995`, `0/60` benign FP, `40/40` zararlı recall), kalibreli 7-sınıflı `TriModalRouter v2` (`val_acc=0.9894`, `T=2.10`, `base=854`), `deterministic_math.py` (AST-güvenli aritmetik), `genel_kristal` ham `dense_score >= 0.72` kapısı ve greedy RAG `repetition_penalty=1.0`. İki ayrı canlı prob: **Yönlendirme + Ret Bayrağı `13/13 PASS`** (`data/eval/anka_v2_4_live_probe.json`) ve **Kalite, İçerik Doğruluğu & Adversariyal Güvenlik `9/9 PASS`** (`data/eval/anka_v2_4_quality_probe.json`). Donmuş v1 ve `*_sem` koleksiyonlarına dokunulmaz.
* **Tarihsel Tam Paket Testi:** `venv/bin/pytest` (**2 Eki 2026 ölçümü: 320 passed, 0 failed** — koşum `task-10205`, sandbox DIŞI, 133,83 sn. Sandbox **içinde** koşulursa `tests/test_agent_gateway.py::TestAgentGateway::test_gateway_http_server_endpoints` `socketserver` `PermissionError` ile düşebilir — sandbox soket yasağı. Sayı her koşumda yeniden ölçülür, buradaki değer **damgalıdır** ve bayatlayabilir.)
* **Model Çıkarım Testi:** `venv/bin/python test_model.py`
  > [!NOTE]
  > `test_model.py` default'ları T-0162 ile **güncel-kanonik çıpa** yapıldı (RC=0, MPS, 33.114): model `data/anka_base_v2.pt`, sözlük `data/rebuild/vocab_anka_r1_33114.json`. Eski `data/vocab.json` (31.357) boyut-uyușmazlığı uyarısı **BAYATTIR** — silinmiştir.
  > **Kristal zinciri SİLİNDİ** (operatör kararı, 18 Eyl 2026): `kristal_model.pt` ve türevleri artık yoktur; model **Anka**'dır ve checkpoint'ler `data/anka_*.pt` altındadır (güncel: saf taban `anka_taban_pure.pt`, taban v2 `anka_base_v2.pt`, uzman ceketler `anka_bahcivan.pt` ve `anka_marangoz.pt`, yönlendirici `anka_router_v2.pt` — 2 Eki 2026 `ls` ölçümü).
  > **Taban sözlük ile külliyat sözlüğü AYRI şeylerdir (ölçüldü, 19 Eyl 2026).** *Taban:* `data/rebuild/vocab_base_32852.json` = **32.852** giriş — ve `train.py`'ın **varsayılanıdır** (`train.py:153`, 28 Eyl 2026 `grep` ölçümü; `33114` bu dosyada taban-vocab bağlamında geçmez). *Külliyat:* güncel A1-r külliyatı `data/rebuild/vocab_anka_r1_33114.json` = **33.114** giriş ister ve **`--vocab` ile açıkça verilmelidir**. Sözlük külliyat için küçük kalırsa `train.py:112-116` `RuntimeError` ile **yüksek sesle durur** (bu yol sessiz DEĞİL); kardeş `<bin>.meta.json` varsa digest/giriş cross-check'i de yapılır (bayat `.bin` sınıfı). Checkpoint `resize_state_dict` ile hizalanır — uyumsuzluk `[SOZLESME_UYARI]` satırıyla **görünür** basılır, sessiz kırpma yoktur (T-0046).

### 2. Derleme ve Eğitim
* **Wikipedia Veri Kümesini Hazırla:** `venv/bin/python scripts/prepare_wiki_dataset.py`
* **5 Fazlı Birleşik Veri Kümesini Derle:** `venv/bin/python scripts/prepare_all_phases_with_wiki.py`
* **Modeli Eğit (MPS GPU):** `venv/bin/python train.py --pretrain --vocab <sözlük.json> --device mps --data <bin> --steps N --load-path <ckpt> --save-path <yeni-ad> --allow-frozen-write --loss-report`
  > [!WARNING]
  > **`--pretrain` ZORUNLU — sessiz sıfır-kayıp tuzağı (D1, T-0081'nin en pahalı maddesi):** düz metin külliyatta SFT kayıp maskesi her pencereyi maskeler ⇒ gradyan 0 olur ve **MPS hata VERMEZ, `0,0000` basar**; 12,6 saatlik koşu tek bir uyarı bile vermeden boşa gider (T-0073/T-0074). **Canlılık kapısı:** **sıfırdan** koşumda ilk kayıp ≈ `ln V` olmalı (33.114 için ≈ 10,4076); **devam** koşumunda bu bant geçerli DEĞİLDİR — imza **koşum moduna bağlıdır** (T-0077).
  > **`--loss-report` ile kayıp referansı bir SAYI değil DAĞILIMDIR:** `Bitiş Kaybı` tek adımın örneklemidir; karşılaştırma `son60` ort ± std ile yapılır (T-0078).
  > **`--vocab` külliyatla eşleşmelidir:** varsayılan 32.852'dir ama güncel A1-r külliyatı **33.114** ister (yukarıdaki sözlük notu). Eşleşmezse koşum **başlamadan durur** — sessiz değil.
  > **Donmuş yola yazım operatör onayı ister:** `train.py`, `train_dpo.py`, `run_goal_pipeline.py` ve `retrain_clean_models.py` `data/*.pt` gibi donmuş desenlere yazmadan önce `check_frozen_save_path` çağırır; onay verilmezse `RuntimeError` ile **durur**. Onay `--allow-frozen-write` ile açıkça verilir ve hedef `writes[]`'te beyan edilip üst dizin kiralanmalıdır (T-0047…T-0049).
  > **`<PAD>` kayıp maskesi varsayılan olarak AKTİF:** hizalama dolgusu eğitim hedefi sayılmaz (`--no-pad-mask` ile kapanır). Maskeleme kayıp **ölçeğini** değiştirir (aynı rejimde ~1,58 vs ~6,85) → eski kayıp değerleriyle kıyaslama yapılmamalıdır (T-0053).
  > **Koşum sırasında makinede GPU tüketen başka iş çalıştırmayın:** aynı makinede tarayıcı/video açıkken adım süresi 0,43 → 3,45 sn/adım'a çıktı (T-0052).

---

## 🛡️ Proje Güvenlik Kısıtları ve Sözleşme Çıpası

Bu projenin en sert kısıtları canlı sözleşme belgesi olan [`.agent-bus/SPEC.md`](.agent-bus/SPEC.md) üzerinde tanımlıdır. Çift başlılık ve kural sapmalarını önlemek için standartlar burada yinelenmez; yürütücüler aşağıdaki kurallara kesin olarak uymakla yükümlüdür:

1. **Yazmadan Önce Kiralama Zorunluluğu (SPEC.md Kural 1):** Bir görevin `writes[]` listesinde olmayan veya `bus_acquire_lease` ile kiralanmamış hiçbir dosya/dizin değiştirilemez.
2. **Donmuş Yollar Salt-Okunurdur (SPEC.md Kural 2):** [`.agent-bus/frozen.json`](.agent-bus/frozen.json) içindeki **10 desen** (`data/realistic_rag/**`, `data/b1_5_splits/**`, `data/pedagogy_canonical/**`, `data/lexicon/**`, `data/*.pt`, `data/*.bin`, `data/vocab.json`, `data/vocab_entity.json`, `src/llm/tokenizer.py`, `src/compiler/**`) asla izinsiz ve kiralamasız değiştirilemez. Liste `frozen.json` ile **iki yönlü** hizalanmıştır; kaldırılan geniş `data/vocab…json` kalıbı yerine **iki açık girdi** yazılmıştır (D5, T-0081) — çünkü o kalıp, `frozen.json`'da **karşılığı olmayan** `data/vocab_<başka>.json` dosyalarını da donmuş *sayardı*. Yetki kuralı: donmuş bir **dosya** kiralanamaz ⇒ **üst dizinini** kirala ve dosyayı `writes[]`'te beyan et.
3. **Veri Dizini Koruma:** `data/**` altındaki tüm yollar salt-okunurdur; tek istisna değerlendirme ve ölçüm raporlarının yazıldığı `data/eval/` dizinidir.
4. **Git Bütünlüğü:** `git add -A` veya `git add .` kullanımı kesinlikle YASAKTIR (büyük ve izlenmeyen veri dosyalarının sahnelenmesini engellemek için). Yetkisiz commit veya push yapılamaz.
5. **Onay-Kapısı (T-0170/T-0171):** `awaiting_approval` durumundaki görev devralınamaz (`bus_claim_task` → `ok: false`); onay-geçişi (`awaiting_approval → open`) **yalnız danışman (claude) kanalından** yapılır, diğer ajanlardan `post_task` düzeyinde `ValueError` ile DUR (fail-closed) ve `task_approved` denetim-olayı yazılır. Ayrıntı: [`.agent-bus/SPEC.md`](.agent-bus/SPEC.md) §şema.
6. **Canlı-Gateway Başlatıcı (T-0160):** `venv/bin/python scripts/baslat_canli_gateway.py` — `http://127.0.0.1:8080` (MPS; router sd-digest çıpası başlangıçta BETİKTEN doğrulanır; Qdrant köprüsü `192.168.1.9:6333 anka_bellek`). Web-chat statik yüzeyi `src/gateway/static/index.html` (T-0168). Canlı sunucu koşumu sandbox DIŞINDA çalıştırılır (sandbox MPS'i gizler).

---

## ✒️ Kodlama Standartları

* **Tip Güvenliği:** Python type hints (`List`, `Dict`, `Any`, `str` vb.) kullanılması zorunludur.
* **Fonksiyon Tasarımı:** Sistem modülleri global durum (mutable state) barındırmayan saf fonksiyonlar (pure functions) olarak yazılmalıdır.
* **Hata Yönetimi:** Beklenmeyen durumlar ve OOV (Out-of-Vocabulary) hataları sessizce geçiştirilmemeli, loglanmalı ve uygun varsayılan değerler dönmelidir.
* **Kararlılık (Determinism):** Algoritmalar deterministik çalışmalı, olasılıksal yaklaşımlar yerine kural tabanlı yapılar tercih edilmelidir.
