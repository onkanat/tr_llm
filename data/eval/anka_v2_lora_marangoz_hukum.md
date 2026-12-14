# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_lora_marangoz`

- **Zaman (UTC):** `2026-12-14T07:51:37Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v2_best.pt` (sha256: `ec3e7c55b21e4fb9`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_lora_marangoz_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9546`, `val_ppl=7.0608` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8424`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.8225` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereyi açtı.` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8424`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8269`** | olgu isabeti: **`0.8`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.9865` | `0.8` | `0.5` | 4857 sayılı İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun d |
| `vg1_4857_m63_calisma` | `0.7887` | `0.8333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.7778` | `0.7903` | `1.0` | 6698 sayılı kişisel verilerin korunması Kanunu madde 13 uyarınca: madde 13- veri sorumlusu başvuruda yer alan  |
| `tmk_4721_m49_tuzel` | `0.7241` | `0.7111` | `1.0` | 4721 sayılı Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre  |
| `ansiklopedi_fotosentez` | `0.9348` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam- ı amire adıyla kurulan devlete dönüştü. Darü Vekre, Darü'- Feyz, Darü'- Alema ve (`unk=0.0`, `uniq4=0.7792`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne kadarı ödenir? İş sözleşmesinin haklı nedenle feshi durumunda işçiye ödediği gelirlerin bir kısmı ödenir. fazla çalışma hakkının türleri ve süresi işçinin işe başlamasıyla birlikte sona erer. İş sözleşmesinin kurul (`unk=0.0`, `uniq4=0.9221`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Dünya'nın yüzeyine yakınlık açısından büyük farklılıklar gösterir. bu gezegenler, Dünya'nın manyetik alanı tarafından parçalanmış ve asteroit kuşağı boyunca yörüngelere yerleştirilmiştir. bu gezegenler, Dünya'nın çevresindeki gezegenlerden çok daha büyüktür. Güneş'in çevresinde olan diğer gezegenler (`unk=0.0`, `uniq4=0.9351`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmıştır. Apollon tapınağı, Apollon tapınağı Apollon tapınağı veya Apollon tapınağı, Meryem ana ile (`unk=0.0`, `uniq4=0.6104`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek. bu nedenle, tüketiciler, tüketici fiyatlarını artırmak için daha fazla ürün veya hizmet satın alabilecek veya tüketicilerin daha düşük fiyatlara satış yapmasını sağlayabilecektir. bu, (`unk=0.0`, `uniq4=0.7792`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Deniz kenarındaki bir plajda hayallerinin peşinden koşan bir kadını görmek heyecan vericiydi. Hayallerinden asla vazgeçmeyen Ada'nın güzelliği, sahile yakınlığı ve sakinliği (`unk=0.0`, `uniq4=0.9091`)
