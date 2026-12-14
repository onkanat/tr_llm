# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_1b_final`

- **Zaman (UTC):** `2026-12-14T05:27:09Z`
- **Checkpoint:** `data/anka_v2/anka_v2_1b_best.pt` (sha256: `b24e08fd6fba2098`)
- **LoRA Adaptör:** `yok`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.8835`, `val_ppl=6.5763` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`0.8824`, 5-prob ort=`0.9289`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9222` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['.', '7', '4', '9', '2', '7']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtığında, kapının ön` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.9289`**
- SFT zarfı ort. 4-gram örtüşme: **`0.4889`** | olgu isabeti: **`0.6`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `1.0` | `0.0` | `0.0` | Dayanarak yanıtla. servigiller yoluyla yanıtla. jeokimya yoluyla yanıtla. jeokimya yoluyla yanıtla. jeokimya y |
| `vg1_4857_m63_calisma` | `1.0` | `0.7556` | `1.0` | Dayanarak yanıtla. jeokimya iş Kanunu ( sayı: 4857) madde 63- genel bakımdan çalışma süresi haftada en çok kır |
| `kvkk_6698_m13_basvuru` | `1.0` | `0.7556` | `1.0` | Dayanarak yanıtla. muhal, yanıtların niteliğine göre en kısa sürede ve en geç otuz gün içinde ücretsiz olarak  |
| `tmk_4721_m49_tuzel` | `0.7111` | `0.0` | `0.0` | Alanya'da Alanya belediyesi tarafından düzenlenen Alanya Belediyesi |
| `ansiklopedi_fotosentez` | `0.9333` | `0.9333` | `1.0` | , yeşil bitkilerin ve bazı bakterilerin güneş ışığı enerjisini kullanarak karbondioksit ve sudan glikoz ile ok |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darülfünun'un kuruluşuyla, kuruluşu hakkında kanun kabul edilmiştir. bugüne kadar bir kanun hükmünde kararname yayımlanmıştır. (`unk=0.0`, `uniq4=1.0`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_GEN işyerinde iş sözleşmesini kısmen veya tamamen feshederek iş sözleşmesini sona erdirmemesi gereğir. İş sözleş (`unk=0.0`, `uniq4=0.9333`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Dünya'nın yörüngesindeki gezegenlerin yörüngelerinde dönmekte olan gezegenlere verilen ad. Güneş'in etrafında bir gezegen bulunmaktadır. Güneş sistemi gezegeni Güneş'in yörüngesi (`unk=0.0`, `uniq4=1.0`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış, bu uygarlıkların en önemlilerindendir. Anadolu uygarlıklarının en önemli özelliklerinden birisi de Artemisia veya (`unk=0.0`, `uniq4=1.0`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek. bu durumda tüketicilerin aldıkları fiyatları düşük tutması halinde fiyatların artacağı öngörülüyor. enflasyon oran (`unk=0.0`, `uniq4=1.0`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Denize doğru koşan bir adamın hikayesi... sabahın erken saatlerinde denize doğru koşan bir adamın hikayesi... (`unk=0.0`, `uniq4=0.6`)
