# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_3_lora_legal`

- **Zaman (UTC):** `2026-12-23T00:46:16Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (sha256: `be7f9bfa42bcdd81`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_3_lora_legal_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9738`, `val_ppl=7.1977` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8187`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.8939` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve içeri girdi. kapıyı` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8187`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8354`** | olgu isabeti: **`0.8`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.9189` | `0.8421` | `0.5` | 4857 sayılı İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun d |
| `vg1_4857_m63_calisma` | `0.7887` | `0.8333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.7843` | `0.7903` | `1.0` | 6698 sayılı kişisel verilerin korunması Kanunu madde 13 uyarınca: madde 13- veri sorumlusu başvuruda yer alan  |
| `tmk_4721_m49_tuzel` | `0.6667` | `0.7111` | `1.0` | 4721 sayılı Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre  |
| `ansiklopedi_fotosentez` | `0.9348` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam- ı amire adıyla türkiye Cumhuriyeti ilan edilmiştir. türkiye Cumhuriyeti'nin birliğinin ilk yıllarında, birliği korumak amacıyla çeşitli askeri ve siyasi faaliyetlerde bulunmuştur. bu dönemde askeri eğitim, savaşa giden son toprak parçası haline gelmiştir (`unk=0.0`, `uniq4=1.0`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne kadarı ödenir? İş sözleşmesinin haklı nedenle feshi durumunda işçiye ödediği gelirlerin bir kısmı ödenir. fazla çalışma hakkının türü ve süresi işçinin işe başlamasıyla birlikte sona erer. İş sözleşmesinin kurul (`unk=0.0`, `uniq4=0.9221`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Güneş'in çevresinde yörüngeler yapan gezegenlerin yörüngelerinde yörüngeler yapan gezegenlere denir. Sputnik istatistiklerine göre gezegenlerin yörüngelerindeki gezegenlerin yörüngelerinde hareket eten gezegenlere ait olduğu düşünülmektedir. bu gezegenlerin yörünge (`unk=0.0`, `uniq4=0.8182`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış ve bu uygarlıkların merkezinde yer almıştır. Anadolu'daki ilk uygarlıklardan birinin kurulması Artemis tapınağı veya Artemis tapınağı, Anadolu'daki ilk uygarlıklardan biridir. (`unk=0.0`, `uniq4=0.7143`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek. bu nedenle, tüketiciler fiyatlarındaki düşüşün ardından fiyatlardaki artışın devam edeceğini belirtmişlerdir. bu nedenle, ekonomik krize yönelik politikaların istikrara katkısı (`unk=0.0`, `uniq4=0.974`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Denize doğru koştu. ancak denizde bir şeyin eksik olmadığını anladığı için hareketsiz kaldı. bir gün denize doğru gitmek için yola çıktı ve denize doğru ilerledi. yol boyunca denizin etrafında dolanarak denize doğru ilerledi ve hareketsiz kaldı. bu anda denize ulaştı ve bir şeylerin eksik olma (`unk=0.0`, `uniq4=0.9351`)
