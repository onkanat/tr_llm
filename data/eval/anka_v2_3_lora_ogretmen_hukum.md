# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_3_lora_ogretmen`

- **Zaman (UTC):** `2026-12-23T10:12:38Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (sha256: `be7f9bfa42bcdd81`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_3_lora_ogretmen_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.999`, `val_ppl=7.3819` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8082`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9156` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtığında, kapıyı aç` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8082`**
- SFT zarfı ort. 4-gram örtüşme: **`0.9401`** | olgu isabeti: **`0.8`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.726` | `0.9054` | `0.5` | İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun diğer tarafa  |
| `vg1_4857_m63_calisma` | `0.8571` | `1.0` | `1.0` | Madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saattir. aksi kararlaştırılmamışsa bu süre, iş |
| `kvkk_6698_m13_basvuru` | `0.8` | `1.0` | `1.0` | Veri sorumlusu başvuruda yer alan talepleri, talebin niteliğine göre en kısa sürede ve en geç otuz gün içinde  |
| `tmk_4721_m49_tuzel` | `0.7368` | `0.7949` | `1.0` | Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre gerekli orga |
| `ansiklopedi_fotosentez` | `0.9211` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → İmzalanan Lozan Antlaşması'yla bağımsızlığını kazanmıştır. antlaşma, Avrupa ve türkiye Cumhuriyeti'nin bağımsızlığını tanımaktadır. antlaşma, 29 temmuz 1923 tarihinde Türkiye'nin işgalini içeren (`unk=0.0`, `uniq4=0.9481`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne kadarı yasal olarak ödenmemiş veya eksik ödenmiş olursa, işçiye ödenecek ücretlerin ödenmemesi durumunda ödenen miktar, işçinin alacağı veya alacağı olarak belirlenir. ancak, iş sözleşmesinin geçerlilik tarihinden önce işçiye ödenen paraların ödenmemesi ve öden (`unk=0.0`, `uniq4=0.961`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Dünya'nın yüzeyine çarparak Güneş'in kütlesinin 80 ını oluştururlar. Güneş'in kütlesinin Güneş'in kütlesine oranı Güneş'in kütlesinin Güneş'in kütlesine oranı olarak adlandırılır. her bir gezegenin çevresi Güneş'in kütlesine eşittir. bu oranda Güneş'in kütlesinin (`unk=0.0`, `uniq4=0.7013`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Karşı farkındalık yaratmıştır. İlk olarak, Osmanlı İmparatorluğu döneminde, Anadolu'nun çeşitli bölgelerinde büyük ölçekli arkeolojik faaliyetler gerçekleştirilmiştir. Anadolu'nun tarihi coğrafyasının önemli bir parçası olan bu kültürel çalışmalar, özellikle Tarih- i (`unk=0.0`, `uniq4=1.0`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Artacağından endişe etiyor. Hükümetin uzun vadeli tüketici harcamalarına ilişkin tahminlerini karşılamaması halinde, enflasyon oranının yükselmesi halinde tüketiciler (`unk=0.0`, `uniq4=0.9221`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Deniz kenarındaki bir plajda aniden bir sessizlik başladı. bir ara etrafıma baktığımda sanki bir huzursuzluk dalgası hissettim. sokak lambasından bir ses duyarken, sokak lambasından bir ses duydum: bu gece gökyüzünün yeşilliğini dolduracak ve bizi daha da aydınlatacak bir ses gibiydi! dedi. (`unk=0.0`, `uniq4=0.961`)
