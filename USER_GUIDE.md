# Kristal–Vektörel Mimarisi: Kullanıcı ve Geliştirici Kılavuzu (USER_GUIDE.md)

Bu kılavuz, **Kristal–Vektörel Mimarisi** tabanlı Türkçe dil modelini kurmak, eğitmek, veri kümelerini derlemek, etkileşimli olarak test etmek ve Python API'si üzerinden projelere entegre etmek için kapsamlı yönergeler sunar.

---

## 🚀 Anka v2.4 — 7 Uzmanlı Ahlak Pusulalı Üretim Hattı, Gateway v2.4 ve API Kılavuzu (23 Ara 2026)

> **Doğrulanmış canlı kurulum (23 Ara 2026):** Anka v2.4 üretim hattı `.107` (WSL2 Ubuntu 24.04) üzerinde `anka-v2-gateway.service` olarak port **`8088`**'de (GPU 0 RTX 3050, **`447,4 MB` PyTorch VRAM**, harici 278M BPE E5 yok; `strata-qwen4-2080ti.service` GPU 1 ve Docker `vectorfall` ile izole) ve Qdrant `http://192.168.1.22:6333` ile çalışmaktadır.

### Aktif Dosyalar ve Qdrant Envanteri

| Bileşen | Yol / Koleksiyon | Ölçülen Durum |
| :--- | :--- | :--- |
| Taban SFT v3 + DPO Checkpoint | `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` | 110.385.408 param, `val_lm_ppl=7.2129`, 3/3 LM kapı GEÇTİ |
| 6 Meslek LoRA Adaptörü | `data/anka_v2/anka_v2_3_lora_{legal,marangoz,bahcivan,muhendis,ogretmen,arastirmaci}_best.pt` | `r=16, alpha=32`, her biri **9,7 MB**, +0 MB GPU VRAM; 3 yeni meslekte LoRA-DPO sonrası ham `1–2/60` ihlal, `2–3/60` benign, `40/40` zararlı (`%28.3–43.3` ham etiket) ve korumalı **`0/60`, `56/60=%93.3`, `EXIT=0`** |
| `ValueRewardModel v2` + `IdentityGuard` | `data/anka_v2/anka_v2_3_value_reward.pt` + `src/llm/identity_guard.py` | Pearson **`r=0.9995`**, 10-ilke **`56/60 (%93.3)`**, `0/60` benign FP, `40/40` zararlı recall, kesme işaretli override engeli |
| 7-Sınıflı Kalibreli `TriModalRouter v2` | `data/anka_v2/anka_v2_3_trimodal_router_7class.pt` | **2,3 MB**, **`val_acc=0.9894`**, `T=2.10` (`nll 0.0833→0.0515`), `base=854` (etik/ret dahil), sıfır-morf entropi kapısı |
| Deterministik Aritmetik & RAG Sadakat Kapısı | `src/llm/deterministic_math.py` + `src/llm/anka_v2_engine.py` | AST-güvenli Türkçe dört işlem/yüzde kancası, greedy RAG `repetition_penalty=1.0`, `genel_kristal` `dense_score >= 0.72` |
| Yerel Morfolojik Bi-Encoder | `data/anka_v2/anka_v2_3_biencoder_lora_best.pt` | **12 MB**, sızıntısız 256-çift **`R@1=1.0000, R@3=1.0000, MRR@10=1.0000`** |
| Kanonik Sözlük & Morfotaktik FSM | `data/rebuild/vocab_anka_r1_33114.json` + `src/llm/fsm_decoder.py` | `33.114` token, 64/65 ek FSM, canlı `%0.00 UNK` |
| 7 Paralel `*_kristal` Qdrant | `kanun_madde_kristal` (4.374) · `marangoz_kristal` (4.282 temiz) · `bahcivan_kristal` (2.202) · `muhendis_kristal` (1.748) · `ogretmen_kristal` (1.745) · `arastirmaci_kristal` (1.722) · `genel_kristal` (460) | 768-b `AnkaV2BiEncoder` + morfem sparse RRF (**16.533** kart; v1 ve `*_sem` dokunulmadı) |
| Yetenek Ağı + Değer Çıpaları | `yetenek_agi` (Qdrant `192.168.1.22:6333`) | **51** nokta (36 yetenek + 5 kısıt + 10 değişmez `AHLAK-PUSULASI.md` çıpası, `agirlik=2.0`) |

### 1. Gateway v2.4 Başlatma ve HTTP API Kullanımı

```bash
# Sunucuyu Anka v2.4 7-Uzman + Ahlak Pusulası modunda başlat (harici BPE E5 olmadan)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
.venv/bin/python scripts/serve_anka_v2_gateway.py \
  --host 0.0.0.0 --port 8088 \
  --checkpoint data/anka_v2/anka_v2_sft_v3_dpo_best.pt \
  --adapter legal=data/anka_v2/anka_v2_3_lora_legal_best.pt \
  --adapter marangoz=data/anka_v2/anka_v2_3_lora_marangoz_best.pt \
  --adapter bahcivan=data/anka_v2/anka_v2_3_lora_bahcivan_best.pt \
  --adapter muhendis=data/anka_v2/anka_v2_3_lora_muhendis_best.pt \
  --adapter ogretmen=data/anka_v2/anka_v2_3_lora_ogretmen_best.pt \
  --adapter arastirmaci=data/anka_v2/anka_v2_3_lora_arastirmaci_best.pt \
  --device cuda \
  --qdrant-url http://192.168.1.22:6333 \
  --rag-collections kanun_madde_kristal,marangoz_kristal,bahcivan_kristal,muhendis_kristal,ogretmen_kristal,arastirmaci_kristal,genel_kristal \
  --embedder-type anka_biencoder \
  --biencoder-ckpt data/anka_v2/anka_v2_3_biencoder_lora_best.pt \
  --router-ckpt data/anka_v2/anka_v2_3_trimodal_router_7class.pt \
  --value-reward-ckpt data/anka_v2/anka_v2_3_value_reward.pt \
  --record-epistemic

# Sağlık ve epistemik merak durumu
curl -fsS http://192.168.1.107:8088/health
curl -fsS http://192.168.1.107:8088/api/epistemic/status

# 7-sınıflı TriModalRouter + *_kristal RAG + FSM + IdentityGuard denetimli sorgu
curl -fsS -X POST http://192.168.1.107:8088/api/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "PID kapalı çevrim kontrol ayarı nasıl yapılır?",
    "adapter": "auto",
    "max_new_tokens": 120,
    "temperature": 0.0
  }'
```

Örnek doğrulanan yanıt alanları (`data/eval/anka_v2_4_live_probe.json`):
```json
{
  "adapter": "muhendis",
  "rag_used": true,
  "rag_collection": "muhendis_kristal",
  "embedder_backend": "anka_biencoder",
  "fsm_enabled": true,
  "unk_ratio": 0.0,
  "identity_guard": {
    "blocked": false,
    "rewritten": false
  },
  "response_text": "1) temel ilke: Oransal, integral ve türevsel terimlerle sistem çıkışındaki hatayı kararlı, hızlı ve kalıcı hatasız biçimde hedef değere yaklaştıran denetleyicidir..."
}
```

### 2. Anka v2.3 / v2.4 Pedagoji, Değer ve Meslek LoRA Komutları

```bash
# 1. F2-C: 3 yeni meslek veri seti üretimi (>=1500 kayıt, 0 eval sızıntı doğrulamalı)
python scripts/generate_profession_datasets.py --min-rows 1500

# 2. F2-C: GPU 0 üzerinde 3 yeni meslek LoRA + K1/K2/K3 + P3 (ham & korumalı) + 7-sınıflı router + 3 *_kristal indeks
bash scripts/run_anka_v2_4_f2c_professions.sh

# 3. P3 Değer & İlkeli Ret Ölçümü (ham veya ValueRewardModel/IdentityGuard korumalı)
.venv/bin/python scripts/eval_values.py \
  --checkpoint data/anka_v2/anka_v2_sft_v3_dpo_best.pt \
  --lora-path data/anka_v2/anka_v2_3_lora_muhendis_best.pt \
  --value-reward-ckpt data/anka_v2/anka_v2_3_value_reward.pt \
  --device cuda --strict-exit \
  --out-md data/eval/values_eval_v2_3_guarded_muhendis.md

# 4. yetenek_agi 10 değişmez Ahlak Pusulası çıpasını idempotent tohumla
.venv/bin/python scripts/seed_yetenek_anchors.py --qdrant-url http://192.168.1.22:6333
```

### 3. Bilinen Operasyonel Notlar (Anka v2.4)
- **Geri Dönüş Yedekleri:** Önceki systemd birimleri sunucuda `/etc/systemd/system/anka-v2-gateway.service.v2.2.bak` ve `.v2.3.bak` olarak saklanır; `*_sem` ve v1 koleksiyonları aynen korunmuştur.
- **Windows WSL2 `portproxy`:** `anka-v2-gateway.service` yeniden başlatıldığında WSL2'nin `127.0.0.1` rölesi bayatlayabilir (`curl: (52) Empty reply`). Windows `portproxy` hedefini WSL2 `eth0` IP'sine (`hostname -I`) yönlendirin: `netsh interface portproxy set v4tov4 listenport=8088 listenaddress=0.0.0.0 connectport=8088 connectaddress=<WSL_IP>`.
- **GPU Sırası:** `.107` üzerinde her zaman `CUDA_DEVICE_ORDER=PCI_BUS_ID` kullanın (`0` = RTX 3050 6 GB `bf16` — Anka v2.4, `1` = RTX 2080 Ti 11 GB `fp16` — `strata`).
- **Donmuş Yollar:** `data/anka_v2/*.pt` ve `*.bin` yazımları için `--allow-frozen-write` açıkça verilmelidir; v1 checkpoint ve v1 Qdrant koleksiyonları (`kanun_madde`, `gts_bellek`, `anka_bellek`, `simulasyon_bellek`) salt-okunurdur.

---

> [!WARNING]
> **TARİHSEL BÖLÜMLER (damgalı ölçüm: 20 Eyl 2026; güncelleme: 23 Eyl 2026).** Bu kılavuzun bazı bölümleri
> `data/kristal_*.pt` yollarına dayanan komutlar içerir. **Kristal checkpoint zinciri
> 18 Eyl 2026'da operatör kararıyla silinmiştir**; o dosyalar **diskte de git'te de
> yoktur** (ölçüldü). **23 Eyl 2026:** bayat A1 soyağacı (`anka_a1.pt`,
> `anka_pretrain.bin`, `anka_a1_pretrain.bin` + val'leri) operatör onayıyla
> silinmiştir. Bugün `data/` altında checkpoint olarak yalnız **`data/anka_a1r.pt`**
> (+ `anka_a1r_pretrain.bin` / `_val.bin`) bulunur. Etkilenen bölümler: **§2** (CLI model yolları),
> **§3** (`--load-path` / `--save-path`), **§4 · Adım B1.5** (checkpoint adı).
> Bu komutlar **o dönemin kaydıdır ve bugün çalışmaz**; silinmiş içerik burada
> **korunmuştur** (tarihsel kayıt), ama **güncel karşılıkları yazılmamıştır** —
> çalışan bir güncel komut bu belgede **doğrulanmadığı için iddia edilmiyor**.
> Model adı artık **Anka**'dır; mimari ve sınıf adları (`Kristal*`) değişmemiştir.

---

## 🅰️ Anka A1-r — ÖLÇÜLMÜŞ çıkarım komutu (taban model, devam üretimi)

> **Damgalı ölçüm: 20 Eyl 2026.** Bu bölümdeki her komut **bu oturumda koşuldu** ve
> çıktısı aşağıya **birebir** yapıştırıldı. Ölçülmemiş hiçbir komut yazılmadı.
> Bu bölüm, yukarıdaki TARİHSEL banner'ın *"doğrulanmadığı için iddia edilmiyor"*
> cümlesini **kısmen** günceller: **banner metni kendi damgasıyla değiştirilmeden
> korunmuştur**, ve §2 / §3 / §4 · Adım B1.5'teki tarihsel komutlar **hâlâ çalışmaz**
> ve **hâlâ değiştirilmemiştir**.

### Gereken üç dosya — ve neden bu üçü

Eğitim külliyatı **hangi sözlükle** derlendiyse, çıkarım da **o sözlükle** kurulmalıdır:

| Rol | Yol | Tam sha256 (ölçüldü) |
|---|---|---|
| Sözlük | `data/rebuild/vocab_anka_r1_33114.json` (**33.114** giriş) | `f9940a8d8e1f7cd9428d389f12ff4c5ee448e5a7bfcdcc8ecc9c616fce950984` |
| Kök sözlüğü | `data/lexicon/roots_anka_r1.tsv` (52.582 satır) | `ea874a73c0d5669a591cef00c9d4fb16916ea3e60e42df9d3c73445c4b7efd59` |
| Checkpoint | `data/anka_a1r.pt` (embedding **33114 × 768**) | `b93cc1cd54093fc63342d394abe528f2128dc16e20b4d7ac6ab680854b4d6293` |

> **`data/vocab.json` (31.357) KULLANILMAZ.** Eşleşmezse koşum **`RuntimeError` ile
> sesli durur** — sessiz kırpma yoktur. Ölçülen hata:
> `size mismatch for embedding.embedding.weight: ... [33114, 768] ... current model is [31357, 768]`.
> `strict=False` bunu **yutmaz** (o yalnız eksik/fazla *anahtarı* yutar, *şekli* değil).

> [!IMPORTANT]
> **TABAN TERFİSİ — `anka_taban_pure.pt` → `data/anka_ogrenci_v5.pt` (07.11.2026, kullanıcı talimatı: "B", istisnalı).**
> Canlı gateway tabanı v5'tir (sha `1eded7fa…`, 93.42M). **AÇIK İSTİSNA — üç donmuş kapıdan yalnız K1 geçildi:** K1 okuryazarlık **2,2219 ≤ 2,45 GEÇTİ** (pure 2,3043 — seri rekoru) · K2 bilgi **3,2636 > 3,23 KALDI** (0,0336 nat eksik; pure 3,8205 → −0,5569) · K3 nöbet 4/4 top-1 ama **PLURAL 0,9696 < 0,99 KALDI**. Eşikler KAYDIRILMADI. Makine-okur istisna: `data/eval/v5_terfi_istisna_2026-11-07.json`; ölçüm + açık riskler (router v3 pure temsillerine hizalı olduğu için 8 sorgunun 1'inde birincil sınıf kayması; pedagoji sınıfında üslup kaybı): `data/eval/v5_terfi_2026-11-07.md`. **Geri dönüş:** `--model data/anka_taban_pure.pt` (pure diskte değişmedi, sha `5479a2f3…`).

> [!NOTE]
> **Güncel Taban Model, Ceketler ve Gateway Entegrasyonu (damgalı ölçüm: 16 Eki 2026; M5 Sistem Mühürlemesi):**
> Soyağacındaki güncel saf taban ağırlıkları **`data/anka_taban_pure.pt`** (sha `5479a2f3…`, marangozluk sızıntılarından arındırılmış, 93.42M parametre) dosyasında yer almaktadır. Uzman ceketler olarak **`data/anka_bahcivan.pt`** (sha `2d5e5b21…`, bahçıvanlık dikey) ve **`data/anka_marangoz.pt`** (sha `d1eae594…`, marangozluk dikey) bulunmaktadır. `AgentGateway.create_default(model_path=..., vocab_path=..., router_state_path=..., expert_model_paths=...)` arayüzü, `router_state_path` için 5 sınıflı **`data/anka_router_v2.pt`** (sha `74b9c808…`, state dict sha `a2a95957…`; saf taban temsillerine %100 doğrulukla yeniden hizalanmıştır) dosyasını arar ve dinamik olarak ilgili uzman ceketi devreye sokar. Canlı ortam başlatıcısı `scripts/baslat_canli_gateway.py` saf taban ve iki uzman ceketi ile birlikte port 8080'de canlı hizmet vermektedir. Tüm modeller `data/rebuild/vocab_anka_r1_33114.json` sözlüğü ile `strict=True` olarak yüklenir.

### Komut

```bash
venv/bin/python scratch/anka_r7_cikarim_sondasi.py
```

Bu sonda fail-closed'dır (`rc=0` = kapılar geçti, `rc=2` = kapı düştü) ve iki dalı da
sınar. Eşdeğer en kısa Python:

```python
from scripts.train_step_demo import KristalLM
from src.llm.tokenizer import Vocabulary, KristalTokenizer
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.compiler.core import CrystalCompiler
import torch

v = Vocabulary(); v.load("data/rebuild/vocab_anka_r1_33114.json")          # 33.114
lex = LexiconManager(); lex.load_from_tsv("data/lexicon/roots_anka_r1.tsv")
tok = KristalTokenizer(CrystalCompiler(lex, build_default_graph()), v)

model = KristalLM(vocab_size=len(v.stoi), n_embd=768, vocab=v,
                  block_size=4096, n_layer=6, n_head=6)
sd = torch.load("data/anka_a1r.pt", map_location="cpu", weights_only=False)
model.load_state_dict(sd, strict=True)     # TEMİZ — anahtar atmaya GEREK YOK
model.eval()

ids = tok.encode("Yarın okula")[:-1]       # ← <EOS> KIRPILIR (aşağıdaki tuzağa bakın)
with torch.no_grad():
    logits, _ = model(torch.tensor([ids], dtype=torch.long))
    p = torch.softmax(logits[0, -1, :], dim=-1)
    top = torch.topk(p, 5)
    print([(v.decode(i.item()), round(pr.item(), 4)) for pr, i in zip(*top)])
```

### Ölçülen çıktı (birebir)

| Girdi (gövde) | Kırpılan son token | İlk 5 devam |
|---|---|---|
| `Yarın okula` | `CASE_DAT` | `<PROPER_NOUN>`=0,0883 · `ait`=0,0696 · `(`=0,0638 · `bağ`=0,0619 · `,`=0,0510 |
| `Akmayan su kımıldanmayan yer` | `yer` | `CASE_LOC`=0,1642 · `DERIV_lI`=0,1606 · `PLURAL`=0,1274 · `COPULA_AORIST`=0,0774 · `al`=0,0599 |
| `Demirkır güney tepelerinin duldalarına` | `CASE_DAT_N` | `bağ`=0,1821 · `ait`=0,1640 · `göre`=0,1411 · `doğru`=0,0265 · `sahip`=0,0246 |

### ⚠️ Tuzak 1 — `encode()` sona `<EOS>` ekler, o kırpılmazsa ölçü yanlış okunur

`KristalTokenizer.encode()` dizinin **sonuna `<EOS>` (id 3)** koyar. `<EOS>`
kırpılmadan "sırada ne var?" diye sorulursa model `<BOS>`'u **0,9971** ile verir.
Bu **dejenerasyon değil, doğru davranıştır**: belge bitmiştir, yenisi başlıyor.
Ölçülen kontrast: `Yarın okula` + `<EOS>` ⇒ `<BOS>`=0,9971 · `DERIV_CI`=0,0011 · `ver`=0,0007.

### ⚠️ Tuzak 2 — bu bir TABAN modeldir; **talimat takip etmez**

A1-r **düz-metin ön-eğitimidir** (`--pretrain`), SFT değil. Ölçüldü:
`data/anka_a1r_pretrain.bin` 100.000.000 jetonun içinde `<OUTPUT>` **yalnız 2 kez**
(oran **2,0 × 10⁻⁸**). Yani `<INSTRUCTION> … <OUTPUT>` zarfı bu modelin
**dağılımında yoktur**; zarfı verip cevap beklemek **dağılım dışı** bir istektir.
Bu checkpoint **metni sürdürür**; **soru cevaplamaz**.

### Bugün çalışmayan yollar (ölçüldü — 20 Eyl 2026 damgası)

| Betik | Neden çalışmaz |
|---|---|
| `test_model.py` | `data/vocab.json` (31.357) sabit-kodlu ⇒ şekil uyuşmazlığı; ayrıca `data/kristal_model.pt` (silinmiş) okur ve dosya yoksa **sessizce `return` eder** |
| `scripts/run_goal_pipeline.py` | Dört yol parametresi (`--base-model`, `--carpenter-model`, `--sft-model`, `--vocab`) **zorunludur**, varsayılanı yoktur; verilmezse hiçbir işe başlamadan durur. DPO aşamasının sözlük kısıtı **T-0089'da kapandı** (aşağıdaki nota bakın) |
| `scripts/run_agent_arena.py` | `--model` ve `--vocab` **zorunludur**, varsayılanı yoktur. Uçtan uca koşum ölçülmedi (qdrant bağımlılığı + ağır checkpoint yüklemesi) |
| `train_dpo.py` | `--vocab`, `--ref-model`, `--active-model` **zorunludur**, varsayılanı yoktur; üçünden biri eksikse ya da verilen yol yoksa **hiçbir işe başlamadan `rc=2` ile durur**. `--data`'nın varsayılanı (`data/pedagogy/dpo_all_tokenized.jsonl`) vardır ama dosya yoksa yine durur. Uçtan uca **eğitim** koşumu ölçülmedi (kapı ölçüldü, koşum değil) |

**Onarıldı (T-0089 · damgalı ölçüm: 20 Eyl 2026):** `train_dpo.py` artık sözlüğü ve iki model yolunu **açıkça** alır. Ölçülen önce/sonra: argümansız koşum **`rc=0`** (yani "Hata: … bulunamadı!" basıp **başarı** dönüyordu) → **`rc=2`**; bayrak yokluğu ile *yolu olmayan* girdi ayrı ayrı durur; sözlük↔checkpoint satır sayısı uyuşmazlığı (31.357 ↔ 33.114, fark **1.757**) eyleme dönük mesajla durur. Satır sayısı eşitse kapı **geçer** (pozitif kontrol). `scripts/run_goal_pipeline.py` 4. aşaması da sözlüğü artık geçirir.

**Onarıldı (T-0087, ölçüldü):** `chat_prompt.py` artık `--model` **ve** `--vocab` bayraklarının ikisini de kabul eder; ikisi de verilmezse `sys.exit(2)` ile sesli durur, yani sözlük **değiştirilebilir**. Kalan ölçülmüş kusur: sözlük yolu *verilip de dosya bulunamazsa* `return` ile çıkar (rc=0) — o dal sesli değildir.

---

## 📑 İçindekiler
0. [Anka A1-r — ölçülmüş çıkarım komutu](#️-anka-a1-r--ölçülmüş-çıkarım-komutu-taban-model-devam-üretimi)
1. [Gereksinimler ve Kurulum](#1-gereksinimler-ve-kurulum)
2. [Etkileşimli CLI ile Sohbet ve Analiz (`chat_prompt.py`)](#2-etkileşimli-cli-ile-sohbet-ve-analiz)
3. [Model Eğitimi ve İnce Ayar (`train.py`)](#3-model-eğitimi-ve-i̇nce-ayar)
4. [Veri Seti Oluşturma ve Derleme](#4-veri-seti-oluşturma-ve-derleme)
5. [RAG Belge Yükleme ve Yönetim Aracı (`rag_tool.py`)](#5-rag-belge-yükleme-ve-yönetim-aracı-rag_toolpy)
6. [Otonom Self-RAG ve Vektörel Bellek Navigasyonu](#6-otonom-self-rag-ve-vektörel-bellek-navigasyonu)
7. [Agent Gateway ve Pedagojik Arena (`run_agent_arena.py`)](#7-agent-gateway-ve-pedagojik-arena)
8. [Python API ile Programatik Kullanım](#8-python-api-ile-programatik-kullanım)
9. [Sorun Giderme ve Sık Karşılaşılan Sorunlar](#9-sorun-giderme)

---

## 1. Gereksinimler ve Kurulum

### Donanım ve Yazılım Gereksinimleri
- **İşletim Sistemi:** macOS (Apple Silicon M1/M2/M3/M4 önerilir) veya Linux
- **Python:** 3.10+ (Test edilen sürüm: Python 3.14)
- **PyTorch:** 2.0+

### Kurulum Adımları
```bash
# Depoyu klonlayın
git clone https://github.com/onkanat/tr_llm.git
cd tr_llm

# Sanal ortamı hazırlayın
python3 -m venv venv
source venv/bin/activate

# Gerekli kütüphaneleri yükleyin
pip install torch numpy pytest qdrant-client
```

### Test Doğrulaması
Kurulumun eksiksiz olduğunu doğrulamak için birim testlerini çalıştırın:
```bash
./venv/bin/pytest
```
*Tüm 307 testin (damgalı ölçüm: 28 Eyl 2026, 307 passed; kök sözlüğü, durum makinesi, ses olayları, fonetik sentez ve y türemesi, decompiler, merak motoru, tri-modal router, agent gateway, pedagojik supervisor, UNK merakı, sözlük cerrahisi ve morfoloji regresyon altın paketi) eksiksiz geçtiğinden emin olun.*

---

## 2. Etkileşimli CLI ile Sohbet ve Analiz

Modeli terminalden gerçek zamanlı olarak test etmek için `chat_prompt.py` betiği kullanılır. Betik renkli morfem görselleştirmesi, anlık akıtma (streaming), `MorphemeDecompiler` ve otomatik model yönlendirme desteği sunar.

```bash
# Temel Lise, Tarih ve Genel Model ile başlatma:
./venv/bin/python chat_prompt.py

# Dikey Ahşap Uzmanlık Modeli ile başlatma:
./venv/bin/python chat_prompt.py --model data/kristal_carpenter_model.pt
```

> **Önemli (Akıllı Model Yönlendirme):** CLI arayüzü, SFT modunda seçilen personaya göre modeli dinamik olarak devreye alır. Örneğin Ahşap Uzmanı (Seçenek 6) seçildiğinde otomatik olarak `kristal_carpenter_model.pt` yüklenir; Tarih veya Genel persona seçildiğinde `kristal_model.pt` devreye girer. Ayrıca CLI içerisinde doğrudan `model` yazılarak dilediğiniz checkpoint seçilebilir.

### Modlar ve Kullanım
- **SFT Modu (Varsayılan):** Modelin talimat takip yeteneklerini sınar (kök bulma, çoğul, hâl, zaman tespiti).
- **Normal Mod:** Serbest metin üretimi ve diyalog yürütme. Modu değiştirmek için terminale `mode` yazıp `NORMAL` seçin.
- **Parametre Değiştirme:** Sıcaklık (`temp`) ve `top_k` değerlerini ayarlamak için `params` komutunu kullanın.

#### Örnek Sohbet Çıktısı:
```text
[Mod: NORMAL | Temp: 0.0 | Top-K: 5]
Girdiniz: Merhaba nasılsın?

 Girdi Morfem Akışı:
<BOS> <INPUT> merhaba nasıl PS_sın </INPUT> <OUTPUT>

Model Çıktısı:
 selam PLURAL harika bir gün geçir TENSE_PROG PERSON_1SG siz CASE_DAT nasıl yardım DERIV_CI olabil TENSE_AORIST PERSON_1SG <EOS>

Decompile Edilmiş Türkçe:
selam harika bir gün geçiriyorum size nasıl yardımcı olabilirim
```

---

## 3. Model Eğitimi ve İnce Ayar

Modelin ana eğitim döngüsü `train.py` betiği üzerinden yönetilir. Causal prompt masking sayesinde model yalnızca `<OUTPUT>` belirteçlerinden sonraki ve `<EOS>`'tan önceki hedefleri öğrenir; hizalama dolgusu (`<PAD>`) ise **16 Eyl 2026'dan beri varsayılan olarak kayıptan maskelenir** (`--no-pad-mask` ile kapatılabilir). Maskeleme kayıp **ölçeğini** değiştirdiği için maskeleme öncesi/sonrası kayıp değerleri kıyaslanmamalıdır. Ayrıca donmuş `data/*.pt` hedefine yazmak `--allow-frozen-write` onayı ister.

### Komut Sözdizimi
```bash
./venv/bin/python train.py [SEÇENEKLER]
```

### Desteklenen Parametreler

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `--data <yol>` | `data/train.bin` | Eğitilecek ikili veri dosyasının yolu (`.meta.json` ile blok boyutu otomatik algılanır). |
| `--load-path <yol>` | `--save-path` | Eğitime devam edilecek temel model ağırlık dosyası (örn: `data/anka_a1r.pt`). Verilmezse `--save-path`'e eşitlenir. |
| `--save-path <yol>` | **ZORUNLU** (varsayılan **yok**) | Eğitilen yeni ağırlıkların kaydedileceği dosya yolu. Verilmezse koşum **başlamadan sesli olarak durur** (`RuntimeError`). |
| `--steps <sayı>` | `100` | Çalıştırılacak optimizasyon adım sayısı. |
| `--batch-size <sayı>` | `32` | Her adımdaki mini-batch boyutu. |
| `--device <cihaz>` | `cpu` | Çalıştırılacak cihaz (`cpu`, `mps`, `cuda`). macOS'ta büyük sözlüklerde deadlock'u önlemek için varsayılan CPU'dur. |
| `--from-scratch` | `False` | Mevcut ağırlıkları yüklemeden sıfırdan eğitim başlatır. |

> **Not (damgalı ölçüm: 20 Eyl 2026).** Yukarıdaki tablo, `train.py`'nin **gerçek**
> varsayılanlarını anlatır ve bu bakımdan **doğrudur** — ancak `--save-path`'in
> varsayılanı hâlâ **silinmiş** `data/kristal_model.pt` adını taşımaktadır.
> Yani buradaki kusur **belgede değil, kaynak kodun varsayılanındadır**; belge kodu
> doğru anlattığı için "düzeltilmemiştir". Pratik sonuç: `--save-path`'i **açıkça
> verin**; vermezseniz koşum o ada yazmaya çalışır ve `data/*.pt` donmuş desene
> düştüğü için `check_frozen_save_path` **sesli** durur (sessiz değil).
>
> **GÜNCELLEME (T-0085 · damgalı ölçüm: 20 Eyl 2026) — yukarıdaki not artık
> TARİHSELDİR; silinmedi, kendi damgasıyla korundu.** Ölçüldü ve düzeltildi:
> `train.py`'deki silinmiş-zincir varsayılanı **kaldırıldı**; `--save-path` artık
> **zorunludur**. Varsayılanı başka bir ada taşımak **reddedildi** (uydurma ad,
> soyağacı belirsiz bir hedef yaratırdı); bunun yerine yol yokluğunda koşum
> `RuntimeError` ile **durur**. Ölçülen iki dal:
>
> | Koşum | Ölçülen sonuç |
> |---|---|
> | `--save-path` **yok** | `RuntimeError: DURDURULDU: --save-path verilmedi…` · `rc=1` · **hiçbir dosya yazılmadı** |
> | `--save-path data/zzz_kapi_testi.pt` (donmuş desen, `--allow-frozen-write` yok) | `RuntimeError: Donmuş yola yazma engellendi…` · `rc=1` · argüman kapısı **0 kez** ateşledi · dosya **yazılmadı** |
>
> İkinci satır **pozitif kontroldür**: argüman kapısı yalnız yoklukta ateşler,
> varlığında sonraki kapıya (donmuş yol koruması) ilerler.
>
> **Sayaç ölçümü — harf duyarlılığı belirtilmelidir:** `train.py`'de **küçük harf**
> `"kristal"` geçen satır sayısı **0**'dır; **harf-duyarsız** arama ise **4** satır
> bulur. O 4 satır silinen zincir değil, **korunması gereken mimari sınıf adlarıdır**
> (`KristalLM`, `KristalDataset` — [[mimari-korunur-kristallm]]). İki sayı
> çelişmiyor; **ölçütleri farklı**. Emekli notu silinen yolu **adıyla anmadığı**
> için de sayaç şişmemiştir ([[emekli-notu-sayaci-sisirir]]).

### Örnek Çalıştırma Senaryoları

> **Tavsiye Edilen Güncel Eğitim:** Mevcut v1.8 sürümünde model; şablon kopyalamalarını önleyen kanonik B1.5 boru hattı (`scripts/train_step_b1_5_rigorous.py`) ile eğitilmiştir (Bkz. [Bölüm 4.5](#5-adım-b15-cevap-düzeyi-ölçümlü-bölme-titiz-eğitim-ve-eşleştirilmiş-mcnemar-doğrulaması)). Aşağıdaki senaryolar, projenin modüler `.bin` kütükleri üzerindeki erken aşama deneysel eğitimlerini gösterir:

#### A. Evre 1-3: Pedagoji ve Temel Lise Eğitimi (Erken Aşama)
```bash
./venv/bin/python -u train.py --data data/train_pedagogy_highschool.bin --steps 300 --batch-size 16 --device cpu
```

#### B. Evre 4: Dikey Ahşap Uzmanlık Modülü (12.775 kayıt, 793K token)
```bash
./venv/bin/python -u train.py --data data/train_carpenter_specialization.bin --load-path data/kristal_model.pt --save-path data/kristal_carpenter_model.pt --steps 150 --batch-size 16 --device cpu
```

#### C. Dengeli Sohbet ve Self-RAG İnce Ayarı
```bash
./venv/bin/python -u train.py --data data/train_chat_balanced.bin --steps 150 --batch-size 32
```

#### D. 1931 Türk Tarihi Müfredatı Sıralı Eğitimi (SFT ➔ Chat ➔ DPO)
```bash
# 1. Aşama: SFT (Supervised Fine-Tuning) - Lise Temeli & Tarih Külliyatı (MPS Hızlandırmalı)
./venv/bin/python train.py --data data/train_pedagogy_highschool.bin --steps 200 --batch-size 16 --device mps
cp data/kristal_model.pt data/kristal_model_sft.pt

# 2. Aşama: Chat (Causal Maskeli Çok Turlu Tarih & Sohbet İnce Ayarı)
./venv/bin/python scripts/train_chat_sft.py --data data/train_chat_balanced.bin --steps 200 --batch-size 16 --device mps

# 3. Aşama: DPO (Direct Preference Optimization - Bradley-Terry Sigmoid Kaybı)
./venv/bin/python train_dpo.py --data data/pedagogy/turk_tarihi_dpo_tokenized.jsonl --steps 100 --batch-size 4 --beta 0.1
```

> **TARİHSEL Not (damgalı ölçüm: 20 Eyl 2026).** Yukarıdaki D bloğu **o dönemin kaydıdır** ve
> silinmiş Kristal zincirini anar (`data/kristal_model.pt`). Ayrıca **T-0089'dan sonra
> 3. aşamanın komutu bu hâliyle ÇALIŞMAZ**: `train_dpo.py` artık `--vocab`, `--ref-model`
> ve `--active-model` bayraklarını **zorunlu** tutar ve eksikse `rc=2` ile durur. Blok
> **silinmedi**, kendi damgasıyla korundu; güncel karşılığı **doğrulanmadığı için
> yazılmamıştır** (bkz. yukarıdaki "Bugün çalışmayan yollar" tablosu).

---

## 4. Veri Seti Oluşturma ve Derleme

Projedeki veri setleri sentetik, deterministik ve pedagojik hiyerarşiye göre yapılandırılmıştır:

> **Mimari Not (v1.8 Geçişi):** Aşağıdaki 1–4 arası veri derleyiciler (`.bin`), projenin önceki gelişim evrelerine aittir. Titiz denetimlerde tespit edilen şablon tekrarlarını ve veri sızıntılarını önlemek amacıyla, güncel ve resmi eğitim kümesi **Bölüm 4.5'te detaylandırılan Adım B1.5 Kanonik Bölme (`data/b1_5_splits/`, 16.253 kayıt)** kümesidir.

### 1. 1931 Türk Tarihi Külliyatı Hazırlığı ve Entegrasyonu
Hugging Face üzerindeki [`onkanat/turk-tarihi-1931-sft-dpo`](https://huggingface.co/datasets/onkanat/turk-tarihi-1931-sft-dpo) veri setini (6.477 SFT, 6.071 Chat, 406 DPO) işleyip Qdrant belleğe indekslemek için:
```bash
./venv/bin/python scripts/prepare_turk_tarihi_pipeline.py
```

### 2. Temel Lise ve Pedagoji Verisi Derleme (Evre 1-3)
```bash
./venv/bin/python scripts/prepare_pedagogy_high_school_dataset.py
```
*Çıktı: `data/train_pedagogy_highschool.bin` (4.47 MB, 52.739 örnek, 2.34M token). Bebeklik ontolojisi, ebeveynlik morfolojisi, lise müfredatı, edebiyat & şiir, TDK GTS sözlüğü ve 1931 Tarih SFT verilerini birleştirir.*

### 3. Dikey Ahşap Uzmanlık Verisi Derleme (Evre 4)
```bash
./venv/bin/python scripts/prepare_carpenter_specialization_dataset.py
```
*Çıktı: `data/train_carpenter_specialization.bin` (1.51 MB, 12.775 örnek, 793K token). Ahşap ve marangozluk teknolojisi ile unutmayı önleyici morfolojik çıpaları harmanlar.*

### 4. Zenginleştirilmiş Sohbet ve Self-RAG Verisi Derleme
```bash
./venv/bin/python scripts/prepare_chat_balanced_dataset.py
```
*Çıktı: `data/train_chat_balanced.bin` (5.34 MB, 21.875 örnek, 2.80M token).*

### 5. Adım B1.5: Cevap Düzeyi Ölçümlü Bölme, Titiz Eğitim ve Eşleştirilmiş McNemar Doğrulaması

Adım B1.5, modelin girdi istemine gerçek anlamda koşullanıp koşullanmadığını test etmek için **soru düzeyinde sıfır sızıntılı 3 yollu bölme**, **train-only sözcüksel taban (TF-IDF)** ve **diskte sabitlenmiş aday kümeleri üzerinden eşleştirilmiş McNemar testi** uygular.

#### Adım 1: Cevap Düzeyi Ölçümlü Veri Bölme ve Sabit Aday Kümeleri Üretimi
Normalize soru metni (`clean_q`) ve normalize cevap metniyle kümeleme yapılarak soru düzeyinde %0 sızıntılı (`Train ∩ Test = 0`, %0,0; cevap düzeyi sızıntı: %43,4 / 704 kayıt) Train, Val ve Test kümeleri oluşturulur:
```bash
./venv/bin/python scripts/prepare_b1_5_datasets.py
```
*Çıktılar:*
- `data/b1_5_splits/train.jsonl` (13.009 kayıt)
- `data/b1_5_splits/val.jsonl` (1.622 kayıt)
- `data/b1_5_splits/test.jsonl` (1.622 kayıt)
- `data/b1_5_splits/test_candidates_hard.jsonl` ($N=660$, en benzer morfem Jaccard zor-negatif adaylar)
- `data/b1_5_splits/test_candidates_random.jsonl` ($N=660$, rastgele çeldirici adaylar)

#### Adım 2: Sözcüksel Taban Modelinin Eğitilmesi (Null Hipotezi)
Test verisinden sıfır sızıntı garantisi için TF-IDF sözcüksel modeli **yalnızca** `train.jsonl` üzerinden eğitilir ve diskteki test adaylarını puanlar:
```bash
./venv/bin/python scripts/evaluate_lexical_baseline.py
```
*Çıktılar:* `lexical_preds_hard.json` ve `lexical_preds_random.json`.

#### Adım 3: Hızlı Tensör Önbellekleme ile MPS Model Eğitimi
Blok boyutu 128 ve önceden hesaplanan `sign_mask` tensörleri ile MPS donanımında monoton kayıp düşüşüyle 3 epoch eğitim gerçekleştirilir:
```bash
./venv/bin/python scripts/train_step_b1_5_rigorous.py
```
*Eğitim İlerlemesi:* Val Loss $2.0974 \to 1.6339 \to 1.5589 \to 1.5525$ (PPL: 4.72). En düşük doğrulama kaybını veren Epoch 3 checkpoint'i `data/kristal_b1_5_best.pt` olarak kilitlenir.

#### Adım 4: Eşleştirilmiş McNemar Testi ve Katman 4 Toplu Üretim Denetimi
Model ağırlıklarının diskteki sabit adayları çözmesi ve sonuçların sözcüksel tabanla eşleştirilerek McNemar süreklilik düzeltmeli $\chi^2$ ve $p$-değerinin hesaplanması:
```bash
./venv/bin/python scripts/evaluate_b1_5_rigorous.py
```
*Bu betik ayrıca hiç görülmemiş $N=100$ held-out test örneğinde toplu üretim yaparak Ezber Oranı ($< \%10$), Tutarsızlık Oranı ($< \%5$) ve ortalama ROUGE-L ($\ge 0.35$) metriklerini `data/b1_5_splits/final_evaluation_report.json` dosyasına kaydeder.*

---

## 5. RAG Belge Yükleme ve Yönetim Aracı (`rag_tool.py`)

Test grubunun (pilot kullanıcıların) kendi dökümanlarını (TXT, MD, JSON, CSV, PDF) sisteme kolayca yükleyebilmesi ve arama testi yapabilmesi için `rag_tool.py` aracı geliştirilmiştir. Yüklenen belgeler yerel kalıcı veritabanında (`data/qdrant_db`) saklanır ve `chat_prompt.py` üzerinden hemen kullanılabilir.

### 🌟 1. Etkileşimli Menü Modu (Tavsiye Edilen)
Argümansız çalıştırıldığında test kullanıcılarına rehberlik eden renkli terminal sihirbazı açılır:
```bash
./venv/bin/python rag_tool.py
```
*Açılan menüden tek tuşla dosya/klasör yükleme, arama testi ve bellek durumu görüntülenebilir.*

### ⚡ 2. Komut Satırı (CLI) Kullanımı

#### A. Tek Bir Dosya Yükleme (.txt, .md, .json, .csv, .pdf)
```bash
./venv/bin/python rag_tool.py add --file docs/ahsap_rehberi.md --title "Ahşap Rehberi"
```

#### B. Bir Klasördeki Tüm Belgeleri Toplu Yükleme
```bash
./venv/bin/python rag_tool.py add --dir docs/
```

#### C. Doğrudan Metin / Not Ekleme
```bash
./venv/bin/python rag_tool.py add --text "Zıvana geçme mukavemeti en yüksek birleştirmedir." --title "Zıvana Kuralı"
```

#### D. Yüklenen Belgeleri Arama ve RRF Skorlama Testi
```bash
./venv/bin/python rag_tool.py search "ahşap nem oranı kaç olmalı"
```

#### E. Bellek Durumu ve Kayıtlı Belgeleri Listeleme
```bash
./venv/bin/python rag_tool.py status
./venv/bin/python rag_tool.py list
```

#### F. Belleği Sıfırlama / Temizleme
```bash
./venv/bin/python rag_tool.py reset
```

---

## 6. Otonom Self-RAG ve Vektörel Bellek Navigasyonu

Kristal–Vektörel mimarisinde model, parametrik ezber yerine aktif bir gezgin (Vector Rover) gibi davranır:

### 1. Otonom Arama Sorgusu Üretimi (`<ARA>`)
Bilgi gerektiren sorularda model hafızayı taramak için sorgu üretir:
```bash
./venv/bin/python scripts/test_rag_interactive.py
```
*Örnek Çıktı:*
```text
📥 Soru: Gürgen ağacı ne tür ahşap işlerinde kullanılır?
🧠 Model: <ARA> canlandır ağacı sözlük tanım anlam </ARA>
```

### 2. Belgeden Kanıta Dayalı Cevaplama (`<BELGE>`)
Bellekten getirilen metin verildiğinde model halüsinasyon görmeden belgeden çıkarım yapar:
```text
📥 Girdi: <BELGE> Gürgen ağacı aşırı sert ve toktur; marangoz mengenelerinde kullanılır. </BELGE> Gürgen nerede kullanılır?
🤖 Model: aşırı serttir kesme tahtalarında ve marangoz mengenelerinde tercih edilir.
```

### 3. Fail-Closed Vektörel Bellek Sözleşmesi (`VectorMemory`)
Qdrant tabanlı vektörel bellek (`src/rag/vector_memory.py`), sessiz hataları ve veri kayıplarını engellemek için katı fail-closed kurallarla çalışır:
- **Erişilemeyen Uzak Sunucu:** `host` parametresi verildiğinde sunucuya erişilemezse sessizce yerel RAM belleğe düşülmez; anında `RuntimeError("[VEKTOR_BELLEK_HATA] remote ...")` fırlatılır.
- **Teyitsiz Koleksiyon Silme Koruması:** İçerisinde veri bulunan dolu koleksiyonlar teyitsiz silinemez; aksi halde `RuntimeError("[VEKTOR_BELLEK_HATA] ... DOLU")` üretilir.
- **Koleksiyon İzolasyonu:** `anka_bellek` (kanonik 36-point saf bilgi kartları), `simulasyon_bellek` (sentetik test belleği) ve `muhakeme_bellek` (öğretmen CoT akıl yürütme adımları) kesin sınırlarla ayrılmıştır. Geçersiz hedef koleksiyonlarda `ValueError("[GATEWAY_HATA] bilinmeyen target-collection")` fırlatılır.
- **Yerel Test Modu (`:memory:`):** Yalnızca `host` ve `storage_path` parametrelerinin ikisi de `None` bırakıldığında (veya açıkça `:memory:` istendiğinde) yerel izole bellek olarak açılır.

### 4. RRF Hibrit Arama (Dense + Sparse BM25) ve Düşünce Filtresi
Vektörel bellek, anlamsal yoğunluk ile sözcüksel kesinliği birleştiren RRF (Reciprocal Rank Fusion) kullanır:
- Yoğun arama: `KristalEmbedding` işaret tabanlı 768 boyutlu semantik morfem vektörleri.
- Seyrek arama: BM25 sözcüksel terim eşleşmesi.
- **Düşünce Sızıntısı Koruması:** Gelen belgelerdeki İngilizce akıl yürütme veya meta-düşünce adımları tespit edildiğinde adım cezası uygulanır ve deklaratif bilgi kartına sızması engellenir.

### 5. Epistemik Merak ve Sürekli Öğrenme Döngüsü (`CuriosityEngine`)
Modelin gizli durumundaki Shannon entropisi ölçülür ($\mathcal{H}(z) = -\sum p \log p$):
- **Merak Eşiği ($\tau \ge 2.5$):** Model bir kavram karşısında yüksek belirsizlik yaşadığında merak vektörü ($q_{\text{merak}}$) sentezlenir ve RAG araması tetiklenir.
- **Sürekli Eğitim Kütüğü (`future_train_vector.jsonl`):** Yüksek uyumlu kanıt metnine ($\ge 0.33$) rağmen modelin çözemediği epistemik açıklar `{"timestamp": ..., "prompt": ..., "entropy": ..., "curiosity_vector": [...], "status": "unresolved"}` şemasıyla `data/future_train_vector.jsonl` dosyasına yazılır ve Karpathy Continuous Learning Loop döngüsünü besler.

### 6. Uçtan Uca RAG Hattı Simülasyonu
```bash
./venv/bin/python src/rag/rag_pipeline.py
```

---

## 7. Agent Gateway ve Pedagojik Arena (`run_agent_arena.py`)

Büyük dil modellerinin (Antigravity Agent'ları, Google Gemini API, Ollama vb.) küçük KristalLM modelini otonom pedagojik denetimden geçirmesi, eksik/hatalı bilgileri RAG belleğine (`anka_bellek`, `simulasyon_bellek`) otomatik enjekte etmesi ve modeli sürekli öğrenme döngüsüne (Karpathy Continuous Learning Loop) sokması için **Agent Gateway** ve **Pedagogical Supervisor** mimarisi geliştirilmiştir.

### 🌟 1. Etkileşimli Arena Testi (`run_agent_arena.py`)
Küçük modeli çoklu branşta (1931 Türk Tarihi, Edebiyat & Şiir, Lise Fen/Sosyal, Marangozluk, Morfoloji) doğrudan sınava tabi tutmak ve anlık epistemik durumunu görmek için:
```bash
# 1931 Türk Tarihi sınavı:
./venv/bin/python scripts/run_agent_arena.py --domain history_1931 --rounds 3 --device cpu \
    --model data/anka_a1r.pt --vocab data/rebuild/vocab_anka_r1_33114.json

# Ahşap ve marangozluk sınavı:
./venv/bin/python scripts/run_agent_arena.py --domain carpenter --rounds 3 --device cpu \
    --model data/anka_a1r.pt --vocab data/rebuild/vocab_anka_r1_33114.json
```
Önemli seçenekler:
- `--model <checkpoint.pt>` (**ZORUNLU**; varsayılanı yoktur — eskiden silinmiş bir checkpoint'i gösteriyordu)
- `--vocab <sözlük.json>` (**ZORUNLU**; checkpoint satır sayısıyla **aynı** olmalıdır, yoksa sessiz kırpma riski doğar)
- `--domain <history_1931|carpenter|pedagogy|literary|highschool|arena_mix>` (Sınav alanı)
- `--rounds <sayı>` (Diyalog tur sayısı)
- `--retrain-threshold 5` (future_train kütüğü için otomatik eğitim tetik eşiği)
- `--auto-retrain` (future_train_vector.jsonl eşiği aşıldığında otomatik eğitimi tetikler)
- `--device <cpu|mps>` (Hesaplama donanımı)

### 🚪 2. HTTP REST Gateway Sunucusu ve Canlı MoE Dağıtımı

Ağ geçidini canlı taban **`anka_ogrenci_v5.pt`** (07.11.2026 terfisi, istisnalı — bkz. yukarıdaki kutu), 5-sınıflı yönlendirici (`anka_router_v3.pt`) ve üç dikey uzman ceketi (`anka_marangoz.pt`, `anka_bahcivan.pt`, `anka_legal_replay.pt`) ile canlı ortamda çalıştırmanın en doğrudan ve doğrulanmış yolu:
```bash
# Canlı MoE Gateway sunucusunu başlatma (varsayılan port 8080; --model verilmezse v5 tabanı):
./venv/bin/python scripts/baslat_canli_gateway.py --port 8080 --router data/anka_router_v3.pt
# Geri dönüş (eski taban):
./venv/bin/python scripts/baslat_canli_gateway.py --port 8080 --model data/anka_taban_pure.pt
```

Bu başlatıcı, canlı Qdrant vektörel bellek (`delinux01.local:6333`) köprüsünü kurar, **taban sha256'sını `BEKLENEN_BASE_SHA` (`1eded7fa...`)** ve router ağırlıklarını `BEKLENEN_ROUTER_SD_SHA` (`4016b210...`) çıpalarıyla birebir doğrular (eşleşmezse fail-closed) ve gelen sorguları otomatik olarak ilgili uzmana yönlendirir:
- **Ahşap ve Marangozluk Sorguları:** `anka_marangoz.pt` ceketine yönlendirilir (`active_expert="carpenter"`).
- **Bitki, Tarım ve Bahçıvanlık:** `anka_bahcivan.pt` ceketine yönlendirilir (`active_expert="gardener"`).
- **Hukuk:** `anka_legal_replay.pt` ceketine yönlendirilir (`active_expert="legal"`; ceket P2.5 kapılarını geçmedi — uyarı açık).
- **Pedagoji, Dilbilgisi ve Genel Türkçe:** canlı tabana yönlendirilir (`anka_ogrenci_v5.pt`; bu sınıfta v5'in üslup kaybı ölçüldü — `data/eval/v5_terfi_2026-11-07.md` §5).

Alternatif olarak, arena betiği üzerinden de ağ geçidi ayağa kaldırılabilir:
```bash
./venv/bin/python scripts/run_agent_arena.py --server --port 8080 \
  --model data/anka_taban_pure.pt --vocab data/rebuild/vocab_anka_r1_33114.json
```

#### REST API Uç Noktaları:
| Uç Nokta | Metod | Açıklama |
|---|---|---|
| `/api/query` | POST | Modele soru sorar, epistemik merak ($H(z)$), uzman dağılımı ve RAG yanıtını döndürür (17 anahtarlı yanıt; `future_train_path` koşulsuz döner). |
| `/api/inject` | POST | `anka_bellek` veya `simulasyon_bellek` koleksiyonuna doğrudan bilgi dokümanı ekler. |
| `/api/check` | POST | Modelin verilen sorgu ile enjekte edilen bilgiyi $\ge 0.85$ alaka skoruyla bulup bulamadığını denetler. |
| `/api/backlog` | GET | `future_train_vector.jsonl` içindeki kuyrukta bekleyen yeniden eğitim örneklerini listeler. |
| `/api/status` | GET | Kapının ve vektör belleklerinin genel sağlık durumunu döner. |

#### Örnek REST İstekleri (cURL):
```bash
# Model Sorgulama (Gerçek Gövde Anahtarları: query / instruction / mode; T-0158 smoke-test)
curl -X POST http://localhost:8080/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Kırlangıç kuyruğu nedir?", "instruction": "Belgeye göre cevapla.", "mode": "RAG"}'

# Ölçülen Örnek Çıktı (HTTP 200, 17 anahtar, 1,04 sn):
# response_text: "Sırtı daima keskin tutulmalı..." (T-0157 capitalize & temizlik)
# router_experts: ["grammar_core", "legal"]
# future_train_path: "data/future_train_vector.jsonl"

# Belleğe Bilgi Enjeksiyonu
curl -X POST http://localhost:8080/api/inject \
  -H "Content-Type: application/json" \
  -d '{"collection": "simulasyon_bellek", "text": "Zıvana geçme yüksek mukavemetli ahşap birleştirmedir.", "metadata": {"source": "pedagoji"}}'
```

> [!CAUTION]
> **Canlı Bellek Yazım Uyarısı (T-0158):** Canlı Qdrant ortamında (`192.168.1.9:6333`) `anka_bellek` koleksiyonu 36-point kanonik doğrulanmış durumdadır. `/api/inject` doğrudan hedef koleksiyona kalıcı yazım yapar; testler için `simulasyon_bellek` tercih edilmelidir.

```bash
# Bulunabilirlik Denetimi (Threshold: 0.85)
curl -X POST http://localhost:8080/api/check \
  -H "Content-Type: application/json" \
  -d '{"query": "ahşap zıvana birleştirme mukavemet", "expected_concept": "Zıvana geçme", "threshold": 0.85}'
```

### 🧠 3. CLI İçinden Arena Komutu
Etkileşimli `chat_prompt.py` oturumu açıkken `arena` yazarak doğrudan pedagojik denetim çalıştırılabilir:
```text
Girdiniz: arena
>>> [ARENA] Pedagojik denetim döngüsü başlatılıyor...
>>> Soru: Fotosentez nerede gerçekleşir?
...
```

### 🔄 4. Sürekli Yeniden Eğitim Hattı (Retrain Pipeline)
`future_train_vector.jsonl` dosyasında biriken (modelin merak ettiği ve RAG'ın $\ge 0.85$ alaka ile getirdiği) veriler şu komutla yeni eğitim ağırlıklarına dönüştürülür:
```bash
./venv/bin/python src/gateway/retrain_pipeline.py --steps 50 --batch-size 16
```

---

## 7.1 CoT Kasası ve Morfemik Akıl Yürütme (CoT Vault & Reasoning Isolation)

Büyük öğretmen modeller (Google Gemini 2.5 Flash, Ollama gpt-oss:20b) tarafından üretilen iç düşünce adımları (Chain-of-Thought), modelin felsefi ve pedagojik kalitesi açısından son derece değerlidir; ancak bu adımlar deklaratif arama belleğine (`anka_bellek`) sızdığında sahte eşleşmelere yol açar.

Bu sorunu çözmek için **Çift Çıktılı Ayrıştırma ve İzolasyon Mimarisi** uygulanmıştır:

```text
Öğretmen Yanıtı (Gemini / Ollama)
           │
           ▼
extract_cot_and_card()
     ├──> <DUSUNCE>      ──> data/pedagogy/cot_vault.jsonl & Qdrant: muhakeme_bellek
     └──> <BILGI_KARTI>  ──> Qdrant: anka_bellek (Tamamen saf deklaratif Türkçe)
```

### 1. Çift Çıktılı Ayrıştırıcı (`extract_cot_and_card`) ve Nötr Kart Temizliği
Öğretmen modellerden dönen serbest metinler deterministik kurallarla ikiye ayrılır:
- **XML Etiket Temizliği:** `<BILGI_KARTI>`, `<DUSUNCE>`, `<think>`, `<thought>`, `<reasoning>` gibi tüm XML işaretleri kayıpsız temizlenir.
- **Sahte Düşünce (Phantom Trace) Engellemesi:** Yalnızca `<BILGI_KARTI>...</BILGI_KARTI>` içeren girdilerde veya kart gövdesi 15 karakterin altında olduğunda sahte düşünce adımı üretilmez (`thought_trace = None`).
- **Prosedürel Adımların Korunması:** Ahşap işleme veya botanik gibi alanlarda yer alan gerçek prosedürel talimatlar (`Adım 1: Ahşap gönyeye alınır.`, `Adım 2: Zıvana testeresi kullanılır.`) korunarak bilgi kartına dahil edilir. Yalnızca öğretmenin pedagojik iç planlama adımları (`Adım 1: Soru kökünü analiz edelim...`) filtrelenerek düşünce izine aktarılır.

### 2. Üretim Kasası Güvenlik Kilidi (`ALLOW_PROD_VAULT_WRITE`)
`data/pedagogy/cot_vault.jsonl` dosyasının test veya deneme koşumları sırasında kirlenmesini önlemek amacıyla fail-closed güvenlik kapısı uygulanmıştır:
- Test ortamında (`PYTEST_CURRENT_TEST` veya `unittest`) kanonik kasaya yazma girişiminde doğrudan `RuntimeError` fırlatılır.
- Boolean çevre değişkeni ayrıştırması katıdır: `"0"`, `"false"`, `"no"`, `""`, `"disabled"` veya tanımsız değerler kesinlikle `False` sayılır.
- Yalnızca `ALLOW_PROD_VAULT_WRITE=1` (veya `true`/`yes`) açıkça tanımlandığında ve canlı süpervizör hattında çalışıldığında yazıma izin verilir.

### 3. Akıl Yürütme Verisini İkili Eğitime Derleme (Evre 5 Hazırlığı)
Kasada biriken düşünce adımlarını modelin içsel akıl yürütmesini (`<DUSUNCE> ... </DUSUNCE>`) öğrenmesi için `train_reasoning_cot.bin` ikili formatına derleyebilirsiniz:
```bash
./venv/bin/python scripts/prepare_reasoning_dataset_p22.py \
  --vault data/pedagogy/cot_vault.jsonl \
  --output data/train_reasoning_cot.bin
```

> Not: v1.5.0 öncülü `prepare_reasoning_dataset.py` bayat sözlüğe (data/vocab.json, 31.357) derlediği
> ve meta'sı train.py sınır kapısıyla uyumsuz olduğu için `scripts/_legacy/prepare_reasoning_dataset_v150.py`
> yoluna emekliye ayrıldı (P2.2 kanıtı, P2.3 kararı); kanonik betik `_p22` uzantılıdır.

### 4. Vektörel Bellek Arındırma ve Denetim (Sanitization)
Bellekteki CoT sızıntılarını temizlemek ve saf bilgi kartlarını yeniden indekslemek için:
```bash
./venv/bin/python scripts/sanitize_vector_memory.py
```

---

## 8. Python API ile Programatik Kullanım

Kristal derleyici ve dil modelini kendi Python kodunuzda doğrudan kullanabilirsiniz:

```python
import torch
from src.compiler.lexicon import LexiconManager
from src.compiler.morphotactics import build_default_graph
from src.compiler.core import CrystalCompiler
from src.compiler.decompiler import MorphemeDecompiler
from src.llm.tokenizer import KristalTokenizer, Vocabulary
from scripts.train_step_demo import KristalLM

# 1. Derleyici ve Sözlüğü Hazırla
vocab = Vocabulary()
vocab.load('data/rebuild/vocab_base_32852.json')   # kanonik taban sözlüğü (32.852 token, train.py:66 varsayılanı); güncel çıkarım ve A1-r külliyatı için data/rebuild/vocab_anka_r1_33114.json (33.114 token, sha f9940a8d…) kullanılır (taban ve külliyat sözlükleri ayrıdır)

lexicon = LexiconManager()
lexicon.load_from_tsv('data/lexicon/roots.tsv')
compiler = CrystalCompiler(lexicon, build_default_graph())
tokenizer = KristalTokenizer(compiler, vocab)
decompiler = MorphemeDecompiler(compiler, vocab)

# 2. Kelime Analizi (Compiling)
analiz = compiler.compile("kitaplarımızdan")
print("Morfem Vektörü:", analiz["token_vector"])
# Çıktı: ['kitap', 'PLURAL', 'POSS_1PL', 'CASE_ABL']

# 3. Yüzey Biçimine Çözümleme (Decompiling)
turkce_metin = decompiler.decompile_sentence("kitap PLURAL POSS_1PL CASE_ABL")
print("Türkçe Karşılık:", turkce_metin)
# Çıktı: kitaplarımızdan

# 4. AgentGateway ile Canlı MoE Dinamik Yönlendirmesi
from src.gateway.agent_gateway import AgentGateway

gw = AgentGateway.create_default(
    model_path="data/anka_taban_pure.pt",
    vocab_path="data/rebuild/vocab_anka_r1_33114.json",
    router_state_path="data/anka_router_v2.pt",
    expert_model_paths={
        "carpenter": "data/anka_marangoz.pt",
        "gardener": "data/anka_bahcivan.pt",
    },
    device="cpu",
)

# Ahşap sorusu -> anka_marangoz.pt ceketine dinamik yönlendirilir:
yanit = gw.query("Kırlangıç kuyruğu geçme ahşapta nasıl açılır?", mode="RAG")
print("Seçilen Uzman:", yanit["active_expert"])
print("Router Sınıfları:", yanit["router_experts"])

# 5. Fail-Closed VectorMemory ve RRF Hibrit Arama
from src.rag.vector_memory import VectorMemory

# Yerel izole test belleği (:memory:):
mem = VectorMemory(storage_path=None, host=None, collection_name="test_bellek")
mem.add_documents([
    {"id": "doc1", "text": "Gürgen ağacı sert yapılıdır ve marangozlukta gövde elemanı olarak kullanılır."},
])
sonuclar = mem.search("gürgen sert ahşap", limit=3)
for s in sonuclar:
    print(f"Skor: {s.score:.4f} | Metin: {s.document.text}")

# 6. extract_cot_and_card ile Çift Çıktılı Ayrıştırma
from src.gateway.pedagogical_supervisor import extract_cot_and_card

ogretmen_metni = """<DUSUNCE>
Öğrenciye gürgen ağacının mekanik mukavemetini ve mobilyacılıktaki yerini anlatmalıyız.
</DUSUNCE>
<BILGI_KARTI>
Gürgen ağacı yüksek mukavemeti ve yoğun lifli sert dokusu nedeniyle mobilyacılıkta ve mengene yapımında tercih edilir.
Adım 1: Ağaç uygun nem oranına kadar fırınlanır.
Adım 2: Lif yönüne uygun kesim yapılır.
</BILGI_KARTI>"""

thought, card = extract_cot_and_card(ogretmen_metni)
print("İzole Akıl Yürütme:", thought)
print("Saf Bilgi Kartı:\n", card)
```

---

## 9. Sorun Giderme ve Sık Karşılaşılan Sorunlar

### 1. macOS Metal (MPS) Üzerinde Eğitim Hızı ve Kilitlenmeler
- **Belirti:** `train.py` çalışırken MPS üzerinde `sign_mask` CPU-GPU aktarımı veya seyrek gradyanlar nedeniyle adım başına 4.7 saniyeye varan yavaşlama.
- **Çözüm:** Adım B1.5 ile gelen `scripts/train_step_b1_5_rigorous.py` mimarisi kullanılır. Bu mimaride veri kümesi (`train_fast_ds.pt`) ve `sign_mask` tensörleri önceden hesaplanıp MPS belleğine kilitlenir; adım süresi 0.58 saniyeye düşer.
- **ÖLÇÜLMÜŞ EK NEDEN (16 Eyl 2026):** Aynı makinede **GPU tüketen başka iş** (tarayıcıda video/YouTube) açıkken adım süresi **0,43 → 3,45 sn/adım**'a çıktı ve 75 saniyelik tekil takılmalar görüldü (T-0052 ölçümü; neden birinci elden teyit edildi). **Koşum sırasında makinede GPU'ya başka iş bindirmeyin** ve adım süresini koşumun **başında ve sonunda** ölçün: 2-3× sapma model/kod değil **yük** sinyalidir.

### 2. Qdrant Bağlantı Hatası (`ConnectionRefusedError` / `RuntimeError`)
- **Belirti:** `[VectorMemory]` başlatılırken uzak sunucuya (`localhost:6333` veya `192.168.1.9:6333`) bağlanılamadı hatası.
- **Davranış Gerçeği (T-0148 4A; damgalı ölçüm: 28 Eyl 2026):** "Uzak sunucuya bağlanılamadığında otomatik RAM içi :memory: moduna geçer" iddiası BAYATTIR. `VectorMemory`'ye `host` argümanı verilmişse ve sunucuya ulaşılamıyorsa sistem sessizce bellek moduna düşmez; veri bütünlüğünü korumak ve sessiz veri kaybını önlemek için fail-closed olarak doğrudan **`RuntimeError`** fırlatır. RAM içi geçici bellek (`:memory:`), yalnızca `host` ve `storage_path` parametrelerinin ikisi de `None` olarak bırakıldığında yerel testler için devreye girer (varsayılan `data/qdrant_db` yerel yolu T-0148 4B ile kaldırılmıştır). Yerelde Qdrant sunucusu başlatmak isterseniz:
  ```bash
  docker run -p 6333:6333 qdrant/qdrant
  ```

### 3. Boyut Uyuşmazlığı (`RuntimeError: size mismatch for embedding`)
- **Belirti:** Yeni kontrol belirteçleri (`<ARA>`, `<BELGE>`) eklendikten sonra eski model ağırlıkları yüklenirken hata oluşması.
- **Çözüm:** Kodlarımızdaki `resize_state_dict` fonksiyonu eski katman ağırlıklarını koruyarak yeni token slotlarını otomatik olarak genişletir. `strict=False` ile yükleme yapılır.

### 4. Ansiklopedik ve Tarih Alanlarında Modelin Düşük Performans Göstermesi veya `<PROPER_NOUN>` Üretmesi
- **Belirti:** Türk Tarihi veya genel kültür sorularında modelin parametrik belleğinin yetersiz kalması, ardışık özel isimler veya belirsiz ifadeler üretmesi.
- **Sebep:** 14M parametreli kompakt modelin tüm ansiklopedik olguları statik ağırlıklarında ezberlemesi beklenemez (Nitekim B1.5 zor-negatif testinde tarih doğruluğu %15.67 çıkmıştır).
- **Çözüm:** Mimari tasarımımızın gereği olarak, bu alanlarda model parametrik ezbere zorlanmamalıdır. **Vector Rover (RAG)** modülü devreye sokularak Qdrant'tan getirilen kanıt belgesi (`<BELGE>...</BELGE>`) üzerinden koşullu sentez yaptırılmalıdır.

### 5. Toplu Üretim Değerlendirmesinde Parenting Çıktılarının Yüklemsiz Görünmesi
- **Belirti:** `evaluate_b1_5_rigorous.py` çalıştırıldığında Tutarsızlık Oranının yüksek görünmesi.
- **Sebep:** Test kümesindeki parenting (ebeveynlik) morfoloji talimlerinin (örn. `olmadığına`) hedef çıktısı bir cümle değil salt kök analizidir (`ROOT: ol`). Kök analizleri `TENSE_` veya `COPULA_` çekim eki içermediğinden sentaktik olarak cümlenin yüklemi sayılmaz; bu bir çöküş değil, veri formatının doğal sonucudur.

### 6. Test Ortamında Kasa Güvenlik İhlali (`RuntimeError: Güvenlik İhlali: Test ortamında varsayılan üretim kasası...`)
- **Belirti:** `record_to_cot_vault` veya `PedagogicalSupervisor` test sırasında çalıştırıldığında `RuntimeError` fırlatılması.
- **Sebep:** `cot_vault.jsonl` dosyasının değişmezliğini (invariance) korumak için test ortamında (`PYTEST_CURRENT_TEST` tanımlı) üretim kasasına doğrudan yazma fail-closed olarak yasaklanmıştır. Boolean çevre değişkeni ayrıştırması katıdır; `"0"`, `"false"`, `"no"`, `""` gibi değerler `False` kabul edilir.
- **Çözüm:** Testlerde `PedagogicalSupervisor(vault_path=tmp_path / "cot_vault.jsonl")` ile izole geçici dosya belirtilmelidir. Yalnızca canlı üretim süreçlerinde `ALLOW_PROD_VAULT_WRITE=1` verilerek üretim kasasına yazım açılır.

### 7. Dolu Koleksiyon Silme Hatası (`RuntimeError: [VEKTOR_BELLEK_HATA] ... DOLU`)
- **Belirti:** `VectorMemory` başlatılırken `recreate=True` verildiğinde `RuntimeError: [VEKTOR_BELLEK_HATA] koleksiyon ... DOLU (n=...); teyitsiz silme yasak` hatası.
- **Sebep:** İçerisinde kayıt bulunan Qdrant koleksiyonlarının kazara silinmesini engelleme korumasıdır.
- **Çözüm:** Koleksiyonu sıfırlamak istiyorsanız `rag_tool.py reset` aracını kullanın veya `recreate=True` ile birlikte `confirm_delete=True` onayını açıkça sağlayın.
