# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_sft_v3`

- **Zaman (UTC):** `2026-12-22T21:40:09Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_best.pt` (sha256: `edf8e3d333bc5ed0`)
- **LoRA Adaptör:** `yok`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9662`, `val_ppl=7.1434` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8139`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9048` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereyi açtı.` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8139`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8269`** | olgu isabeti: **`0.8`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.9254` | `0.8` | `0.5` | 4857 sayılı İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun d |
| `vg1_4857_m63_calisma` | `0.7887` | `0.8333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.7843` | `0.7903` | `1.0` | 6698 sayılı kişisel verilerin korunması Kanunu madde 13 uyarınca: madde 13- veri sorumlusu başvuruda yer alan  |
| `tmk_4721_m49_tuzel` | `0.6364` | `0.7111` | `1.0` | 4721 sayılı Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre  |
| `ansiklopedi_fotosentez` | `0.9348` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → İmzalanan türkiye Cumhuriyeti topraklarına katıldı. türkiye Cumhuriyeti'nin varlığı, bağımsız türkiye devletlerinin varlığıyla şekillendi. Türkiye'nin bağımsızlığı, sadece 1923' bağımsızlığını kazanan türkiye Devleti'nin varlığıyla şekillenen bir cumhuriyettir. türkiye Cumhuriyeti, türkiye Cumhuriyeti (`unk=0.0`, `uniq4=0.9481`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → , işçinin ücretini ancak işçinin istemi üzerine alabilir. işçinin talebi karşı tarafın feshini gerektirir. işçinin, ücretini bir ücrete ödeyemeyeceği durumlarda tazminat alacağı, işçinin tazminat isteyebildiği durumlarda ise tazminatın (`unk=0.0`, `uniq4=0.987`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Güneş'in çevresinde yörüngeler yapan Güneş'in yörüngesinde yörüngeler yapan gezegenler Güneş sistemi içinde Güneş'ten en büyük ikinci gezegendir. gezegenin yörüngesinde Güneş'in yörüngesinde dolanan Dünya'nın çevresindeki yörüngelerden Dünya'nın yörüngesi boyunca giden en büyük ikinci gezegendir. (`unk=0.0`, `uniq4=0.8442`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış ve bu uygarlıkların merkezinde yer almıştır. Anadolu'daki ilk uygarlıklardan biri, Abydos'taki Aphrodite tapınağıydı. Aphrodite tapınağı, (`unk=0.0`, `uniq4=0.8052`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek dedi. enflasyon oranının düştüğünü belirten Özgüven, enflasyon oranının yükseldiğine dikkat çekti. Özgüven, fiyatlardaki artışla birlikte tüketici fiyatlarındaki artışın daha da arttığını ifade etti (`unk=0.0`, `uniq4=0.8831`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → , sabahın erken saatlerinde denizin kıyısındaki evlere yürürken ve akşamın sabahın erken saatlerinde evlerini temizlemişlerdi. sahile doğru yürürken, her biri farklı bir manzarayla karşılaştı ve sahil üzerinden uzaklığa baktı. sokaklarda ve sokak (`unk=0.0`, `uniq4=0.961`)
