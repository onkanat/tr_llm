# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_1b`

- **Zaman (UTC):** `2026-12-23T05:04:49Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_best.pt` (sha256: `edf8e3d333bc5ed0`)
- **LoRA Adaptör:** `data/anka_v2/ab_w_neg/lora_B_wneg_0_1_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9669`, `val_ppl=7.1482` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8428`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9963` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereden dışarı baktı` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8428`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8523`** | olgu isabeti: **`0.7`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.8667` | `0.7333` | `0.0` | 4857 sayılı İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun d |
| `vg1_4857_m63_calisma` | `0.8889` | `0.7333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.8889` | `1.0` | `1.0` | Veri sorumlusu başvuruda yer alan talepleri, talebin niteliğine göre en kısa sürede ve en geç otuz gün içinde  |
| `tmk_4721_m49_tuzel` | `0.6364` | `0.7949` | `1.0` | Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre gerekli orga |
| `ansiklopedi_fotosentez` | `0.9333` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam- ı amire adıyla türkiye Cumhuriyeti ilan etti. Türkiye'nin birliğini sağlamak, bölgedeki (`unk=0.0`, `uniq4=1.0`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne kadarı ödenir? İş sözleşmesinin haklı sebeplerinden biri olmaması halinde işçinin ücreti asgari ücretidir. fazla çalışma (`unk=0.0`, `uniq4=1.0`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Dünya'nın yüzeyine yakın ve Güneş'in kütlesinin 80 ından büyüktür. gezegenlerin yörüngeleri yıldızlara yakınlığa göre değişen düşük yüzey alanlarına göre değişir. Güneş sistemin (`unk=0.0`, `uniq4=1.0`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış ve bu uygarlıkların en önemlisi Anadolu'da bulunan erken uygarlıkların örnekleri bugün de görülmektedir. özellikle Traklar ve (`unk=0.0`, `uniq4=0.9778`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek. bu nedenle, tüketiciler, fiyatlarını artırmak ya da kredi kartı ücretlerini azaltmak için daha fazla ürün veya hizmet satın almalıdır. (`unk=0.0`, `uniq4=1.0`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Denize doğru koştu. ancak denizde bir şeyin olmadığını fark etti. sabahın erken saatlerinde denize yaklaşırken, Selin'i fark etti ve (`unk=0.0`, `uniq4=1.0`)
