# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_3_lora_arastirmaci`

- **Zaman (UTC):** `2026-12-23T10:26:24Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (sha256: `be7f9bfa42bcdd81`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_3_lora_arastirmaci_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9992`, `val_ppl=7.3828` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`0.75`, 5-prob ort=`0.7657`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.7749` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereyi açtı.` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.7657`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8269`** | olgu isabeti: **`0.8`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.6667` | `0.8` | `0.5` | 4857 sayılı İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun d |
| `vg1_4857_m63_calisma` | `0.7887` | `0.8333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.8` | `0.7903` | `1.0` | 6698 sayılı kişisel verilerin korunması Kanunu madde 13 uyarınca: madde 13- veri sorumlusu başvuruda yer alan  |
| `tmk_4721_m49_tuzel` | `0.6383` | `0.7111` | `1.0` | 4721 sayılı Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre  |
| `ansiklopedi_fotosentez` | `0.9348` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam'dan çekildi. Darü'- Hikmet'in bir kısmı, İstanbul'a çekildi. Darüsselam'ın bazı kısmı ise tekrar Türkiye'ye dahil (`unk=0.0`, `uniq4=0.7792`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne ölçüde ödeneceğini açıkça belirtir ve işçinin fesih bildirimine dayanarak fesih bildiriminde bulunmasını gerektirir. işçinin fesih bildirimi yalnızca işçinin menfaatine ve işçinin fesih bildirimine bağlıdır. fesih bildiriminin (`unk=0.0`, `uniq4=0.9351`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Dünya'nın yörüngesinde hareket eten cisimlerdir. yörüngeleri boyunca hareket edebilirler ve Dünya'nın yörüngesi boyunca hareket edebilirler. Dünya'nın yörüngesinin ötesinde, Dünya'nın yörüngesi boyunca hareket ederek Dünya'nın yörüngesi boyunca hareket edebilirler. Ay'ın yörüngesi boyunca hareket ettiklerinde, Dünya'nın yörüngesi boyunca hareket (`unk=0.0`, `uniq4=0.6753`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış ve bu uygarlıkların merkezinde yer almıştır. Anadolu'daki ilk yerleşim yerleri, Apollon tapınağı, Kriterler ve Apollon tapınağı, Apollon tapınağı (`unk=0.0`, `uniq4=0.7143`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek. bu nedenle, enflasyon farkının devam etmesi halinde tüketici güveni düşecek. bu nedenle tüketici güveni düşmüştür. TÜFE'nin değeri 2.500 dolar civarındadır. ETF'in değer (`unk=0.0`, `uniq4=0.8052`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Karşınızdaki genç bir kadının hikayesi. Hikaye, genç adamın ailesini ve yakın çevresini bir araya getirmesiyle başlar. Hikaye, genç adamın hikayesini ve ailesinin (`unk=0.0`, `uniq4=0.7403`)
