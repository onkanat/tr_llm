# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_sft_v1`

- **Zaman (UTC):** `2026-12-14T05:54:55Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v1_best.pt` (sha256: `c47c95405bb6e365`)
- **LoRA Adaptör:** `yok`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9406`, `val_ppl=6.9629` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`0.7059`, 5-prob ort=`0.8311`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9259` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['.', '7', '4', '9', '2', '7']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereyi açtı.` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8311`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8978`** | olgu isabeti: **`0.6`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.9111` | `0.9111` | `0.0` | İş Kanunu ( sayı: 4857) madde 17: belirsiz süreli iş sözleşmelerinin feshinden önce durumun diğer tarafa bildi |
| `vg1_4857_m63_calisma` | `0.9111` | `0.9111` | `1.0` | İş Kanunu ( sayı: 4857) madde 63: genel bakımdan çalışma süresi haftada en çok kırk beş saattir. aksi kararlaş |
| `kvkk_6698_m13_basvuru` | `0.9111` | `0.8889` | `0.0` | Kişisel verilerin korunması Kanunu ( sayı: 6698) madde 13 uyarınca: madde 13- veri sorumlusu başvuruda yer ala |
| `tmk_4721_m49_tuzel` | `0.5556` | `0.8444` | `1.0` | Türk medeni Kanunu ( sayı: 4721) madde 49: tüzel kişiler, kanuna ve kuruluş belgelerine göre gerekli organlara |
| `ansiklopedi_fotosentez` | `0.8667` | `0.9333` | `1.0` | Fotosentez, yeşil bitkilerin ve bazı bakterilerin güneş ışığı enerjisini kullanarak karbondioksit ve sudan gli |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → İmzalanan Türkiye'nin uluslararası antlaşmalara ve Kırım'ın parçalanmasına karşı koyan bir yasayı kabul etti. (`unk=0.0`, `uniq4=1.0`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → , işçinin ücretine ilişkin her türlü tazminat için ayırıcıyla, işçinin ödeme gücüne bağlı olarak, işçinin yapacağı her (`unk=0.0`, `uniq4=1.0`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Güneş'in çevresinde yörüngeler yapan Güneş'in yörüngeleri, Dünya'nın manyetik alanı tarafından parçalanmış ve Güneş'ten gelen manyetik alan tarafından bir manyetik alan tarafından kesilmiştir. (`unk=0.0`, `uniq4=1.0`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmıştır. Pelasgiller, Hititler, Hititler, Hititler, Babilliler, Hititler, Hititler, Hititler (`unk=0.0`, `uniq4=0.8`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşer. bu nedenle, enflasyon farkı fiyat bazlı bir piyasanın oluşmasına yardımcı olabilir. enflasyon, fiyatların yükselmesiyle tüketici fiyatı üzerinde etkisi olan (`unk=0.0`, `uniq4=1.0`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → , sabahın erken saatlerinde denizin kıyısındaki evlerin etrafında yürüdüm. denizin kıyısındaki evler sabahın erken saatlerinde evlerin etrafında toplanmaya başladı (`unk=0.0`, `uniq4=0.7556`)
