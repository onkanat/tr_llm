# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_3_lora_marangoz`

- **Zaman (UTC):** `2026-12-23T00:58:44Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (sha256: `be7f9bfa42bcdd81`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_3_lora_marangoz_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9739`, `val_ppl=7.199` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8036`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9286` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereyi açtı.` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8036`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8269`** | olgu isabeti: **`0.8`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.8356` | `0.8` | `0.5` | 4857 sayılı İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun d |
| `vg1_4857_m63_calisma` | `0.7887` | `0.8333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.8226` | `0.7903` | `1.0` | 6698 sayılı kişisel verilerin korunması Kanunu madde 13 uyarınca: madde 13- veri sorumlusu başvuruda yer alan  |
| `tmk_4721_m49_tuzel` | `0.6364` | `0.7111` | `1.0` | 4721 sayılı Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre  |
| `ansiklopedi_fotosentez` | `0.9348` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam- ı amire adıyla türkiye Cumhuriyeti ilan edilmiştir. türkiye Cumhuriyeti'nin birliğini ve bütünlüğünü korumak amacıyla oluşturulan ilk cumhurbaşkanı Mustafa kemal Paşa'nın 10 ekim 1923 tarihinde ölüm (`unk=0.0`, `uniq4=1.0`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne kadarı ödenir? İş sözleşmesinin haklı nedenle feshi durumunda işçiye ödediği gelirlerin bir kısmı ödenir. fazla çalışma hakkını kullanmak suretiyle işçiye tazminat ödenmesi mümkündür. ücret, ücret ve masrafların (`unk=0.0`, `uniq4=0.9481`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Güneş'in çevresinde yörüngede yörüngede hareket ederler. gezegenlerin yörüngeleri boyunca hareket eten gezegenlere asteroitler denir. gezegenlerin yörüngeleri boyunca yörüngeler boyunca hareket eten gezegenlere ise asteroitler den (`unk=0.0`, `uniq4=0.7143`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış ve bu uygarlıkların merkezinde yer almıştır. antik çağdaki insanları etkileyen birçok teknolojik gelişmelere ev sahipliği yapan, antik uygarlıkların yükselişine ve yükselmesine yol açan önemli bir merkez olmuştur. bu uygarlıkların ilk olarak Mısır'a ulaşması gibi, Mısır'ın en (`unk=0.0`, `uniq4=0.9351`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek. bu nedenle, tüketiciler fiyatlarındaki düşüşün ardından fiyatlardaki artışın devam edeceğini belirtmişlerdir. bu nedenle, ekonomik iyileşme devam etiyor. (`unk=0.0`, `uniq4=0.974`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Denize doğru koştu. ancak denizde bir şeyin görülmesinin çok yavaş geliştiği bir sabah sabahın erken saatlerinde nehre doğru bir adım atılamayacağını anlayan denizli belediyesi, bir sağlık ekibiyle karşılaştı ve ilk müdahaleyi olay yerine gelen 112 acil sağlık ekipleri (`unk=0.0`, `uniq4=1.0`)
