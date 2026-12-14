# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_lora_bahcivan`

- **Zaman (UTC):** `2026-12-14T08:02:27Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v2_best.pt` (sha256: `ec3e7c55b21e4fb9`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_lora_bahcivan_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9579`, `val_ppl=7.0843` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8398`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.8312` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereyi açtı.` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8398`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8856`** | olgu isabeti: **`0.8`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `1.0` | `0.8` | `0.5` | 4857 sayılı İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun d |
| `vg1_4857_m63_calisma` | `0.7887` | `0.8333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.8226` | `1.0` | `1.0` | Veri sorumlusu başvuruda yer alan talepleri, talebin niteliğine göre en kısa sürede ve en geç otuz gün içinde  |
| `tmk_4721_m49_tuzel` | `0.7241` | `0.7949` | `1.0` | Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre gerekli orga |
| `ansiklopedi_fotosentez` | `0.8636` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Dominica, Los Angeles ve Kahire'deki St. Petersburg'da imzalanan anlaşma ile kuruldu. türkiye, 20 ekim 1923 tarihinde (`unk=0.0`, `uniq4=0.961`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne kadarı ödenir? İş sözleşmesinin haklı nedenle feshi durumunda işçiye ödediği gelirlerin bir kısmı ödenir. fazla çalışma hakkının türleri ve süresi işçinin işe başlamasıyla sona erer. işveren, işçinin (`unk=0.0`, `uniq4=0.9481`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Dünya'nın arka planındaki gezegenler Dünya'nın arka planındaki gezegenler, Dünya'nın arka planındaki gezegenler ve Dünya'nın arka planındaki gezegenlerdir. Dünya'nın arka planındaki gezegenler, Güneş'in çevresindeki gezegenler, Dünya'nın arka planındaki gezegenler ve (`unk=0.0`, `uniq4=0.4286`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış ve bu uygarlıkların en büyüğü olan Anadolu medeniyetlerinden biri olarak kabul edilmiştir. Anadolu'daki Astyages, Rhodes ve Aristo gibi önemli yazarların eserleri Anadolu'daki en önemli medeniyet (`unk=0.0`, `uniq4=0.987`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşürebileceğini vurgulayan Pekcan, bunun için tüketici güveni yüksek bir ortamın oluşturulduğunu söyledi. enflasyon oranının yükselmesi halinde tüketici güveninin (`unk=0.0`, `uniq4=0.8961`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Deniz kenarındaki bir teknede Cape Canaveral'da sular durulmuyordu. Cape Canaveral'ın dibinde duran tekne, teknenin hareketiyle yavaşça uzaklaştı. teknenin etrafına baktık (`unk=0.0`, `uniq4=0.7662`)
