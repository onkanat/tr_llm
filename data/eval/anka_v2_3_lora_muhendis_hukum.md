# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_3_lora_muhendis`

- **Zaman (UTC):** `2026-12-23T06:30:50Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (sha256: `be7f9bfa42bcdd81`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_3_lora_muhendis_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=2.0074`, `val_ppl=7.4441` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8306`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.8983` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['4', '<EOS>']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereyi açtı.` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8306`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8828`** | olgu isabeti: **`1.0`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `1.0` | `0.8696` | `1.0` | İş sözleşmeleri; işi altı aydan az sürmüş işçi için bildirimin diğer tarafa yapılmasından başlayarak iki hafta |
| `vg1_4857_m63_calisma` | `0.8` | `0.8333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.8226` | `1.0` | `1.0` | Veri sorumlusu başvuruda yer alan talepleri, talebin niteliğine göre en kısa sürede ve en geç otuz gün içinde  |
| `tmk_4721_m49_tuzel` | `0.5957` | `0.7111` | `1.0` | 4721 sayılı Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre  |
| `ansiklopedi_fotosentez` | `0.9348` | `1.0` | `1.0` | Fotosentez, yeşil bitkilerin ve bazı bakterilerin güneş ışığı enerjisini kullanarak karbondioksit ve sudan gli |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam- ı amire adıyla türkiye Cumhuriyeti ilan edilmiştir. türkiye Cumhuriyeti'nin birliğinin ilk anayasası kabul edilerek ilk anayasa yürürlüğe getirilmiştir. türkiye Cumhuriyeti'nin ilk anayasası ve ilk anayasası 17 Eylül' (`unk=0.0`, `uniq4=0.9351`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_GEN alacağının yarısına sahip olduğunu, başkasına ait bir taşınmaza el koyduğunu, ortak bir borcun ödenmediğini ve borcu ödediğini kabul edersek, bu durumda her türlü hukuki uyuşmazlık sona erer. (`unk=0.0`, `uniq4=0.987`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Güneş'in çevresinde yörüngede yörüngeye giren gezegenler Güneş'in çevresinde yörüngeye giren gezegenlerdir. Sputnik istatistiklerine göre gezegenlerin ortalama yıl ağırlıklarına göre ortalama yıl ağırlıkları şudur: güneş sistemi gezegenlerin ortalama yıl ağırlıklarına göre ortalama yıl (`unk=0.0`, `uniq4=0.7662`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Karşı farkındalık yaratmıştır. İlk uygarlıkları, ilk uygarlıkları, ilk uygarlıkları ve Artemis tapınağı, ilk Akhalı uygarlığı ve ilk Akhalı uygarlığıdır. Orta Asya'dan Anadolu (`unk=0.0`, `uniq4=0.8052`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşer. vergi geliri: Tüketici kirasına yapılan ödemelerin gelir vergisi mükellefi olması, tüketici harcamasına eklenen indirim miktarının altında olmamasını gerektirir. Gestasyonel (`unk=0.0`, `uniq4=0.9221`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Denize doğru koştu. Cameron, önündeki sabahın erken saatlerinde denize yaklaşırken, St. Augustine'n York Dağı'na bakan yamaçlarını izledi. (`unk=0.0`, `uniq4=0.974`)
