# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_3_lora_muhendis`

- **Zaman (UTC):** `2026-12-23T09:36:57Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (sha256: `be7f9bfa42bcdd81`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_3_lora_muhendis_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9964`, `val_ppl=7.3628` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8192`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9221` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['4', '<EOS>']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve içeri girdi. kapıyı` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8192`**
- SFT zarfı ort. 4-gram örtüşme: **`0.89`** | olgu isabeti: **`0.8`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `1.0` | `0.9054` | `0.5` | İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun diğer tarafa  |
| `vg1_4857_m63_calisma` | `0.8` | `0.8333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.8226` | `1.0` | `1.0` | Veri sorumlusu başvuruda yer alan talepleri, talebin niteliğine göre en kısa sürede ve en geç otuz gün içinde  |
| `tmk_4721_m49_tuzel` | `0.5957` | `0.7111` | `1.0` | 4721 sayılı Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre  |
| `ansiklopedi_fotosentez` | `0.8776` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam- ı amire adıyla türkiye Cumhuriyeti ilan edilmiştir. türkiye Cumhuriyeti'nin birliğinin ilk yıllarında, birliği korumak amacıyla çeşitli askeri ve siyasi faaliyetlerde bulunmuştur. bu dönemde askeri eğitim, lojistik, tarım ve ticarette önemli adımlar atılmış (`unk=0.0`, `uniq4=1.0`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne kadarı ödenir, ödenmemiş ücretlerin toplamı ne kadar olur ve işçinin ödeme gücüne göre belirlenir. işçinin ödeme gücünün üstünlüğü: Feshin geçerliliğini ve sonuçlarını etkileyen usulsüzlük veya (`unk=0.0`, `uniq4=0.987`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Güneş'in çevresinde yörüngede dönen gezegenlerin yörüngelerinde dolanan gezegenler vardır, bunlar Güneş'in etrafındaki yörüngelerinde dolanır ve yüzeyde hareket ederler. Güneş'in çevresinde yörüngelerinde dolanan gezegenler şunlardır: Ay, Mars, Satürn, Uranüs ve Mars. Güneş (`unk=0.0`, `uniq4=0.8701`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış ve bu uygarlıkların en önemlisi Anadolu'daki antik yapıların korunması çalışmalarında önemli bir rol oynamışlardır. Anadolu'nun tarihteki en eski uygarlıklarından biri, tarihi ve arkeolojik çalışmaların merkezi haline gelmiştir. (`unk=0.0`, `uniq4=1.0`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek. bu nedenle tüketicilerin taleplerini karşılamak için bir kredi kartı ücreti alınacağını düşünüyorum. Tüketiciler kredi kartı ücreti ödemezler ve (`unk=0.0`, `uniq4=0.8312`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Denize doğru koştu. denizde saatte 120 km hıza ulaştı. sabahın erken saatlerinde denize doğru koşan denizcilerin yaklaşık 100 metre yükseldiği bildirildi. sabahın erken saatlerinde denize doğru koştu ve sahildeki sahile doğru yürüdü. denizcilerin dalga (`unk=0.0`, `uniq4=0.8442`)
