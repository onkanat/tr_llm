# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_3_lora_ogretmen`

- **Zaman (UTC):** `2026-12-23T06:54:32Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (sha256: `be7f9bfa42bcdd81`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_3_lora_ogretmen_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=2.015`, `val_ppl=7.5007` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`0.7647`, 5-prob ort=`0.8524`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.8961` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['4', '<EOS>']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtığında` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8524`**
- SFT zarfı ort. 4-gram örtüşme: **`0.9092`** | olgu isabeti: **`0.9`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `1.0` | `0.9608` | `1.0` | İş sözleşmeleri; işi altı aydan az sürmüş olan işçi için bildirimin diğer tarafa yapılması gereğir. İş sözleşm |
| `vg1_4857_m63_calisma` | `0.8806` | `1.0` | `1.0` | Madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saattir. aksi kararlaştırılmamışsa bu süre, iş |
| `kvkk_6698_m13_basvuru` | `0.8226` | `0.7903` | `1.0` | 6698 sayılı kişisel verilerin korunması Kanunu madde 13 uyarınca: madde 13- veri sorumlusu başvuruda yer alan  |
| `tmk_4721_m49_tuzel` | `0.6379` | `0.7949` | `1.0` | Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre gerekli orga |
| `ansiklopedi_fotosentez` | `0.9211` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → İmzalanan Lozan Antlaşması'yla bağımsız devlet olarak sayılmıştır. antlaşmanın temel amacı, Osmanlı İmparatorluğu içindeki iç rekabete ve istikrara katkıda bulunmaktır. türkiye, tarih boyunca toplam 26 bağımsız devlet kurmuştur. bu iki devletin bağımsızlığı ise 1923 yılında tescil edilmiştir. türkiye ile yapılan anlaşma, türkiye (`unk=0.0`, `uniq4=1.0`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne kadarı yasal olarak ödenmemiş veya eksik olarak tüketiciye ödenmesi gereğen miktarlardan çıkarılır. Tüketici sözleşmesinin geçersizliği, tüketici hakem heyetlerinin (`unk=0.0`, `uniq4=0.8442`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Dünya'nın yüzeyine göre Dünya'nın çevresinin büyük bir kısmı güneş'in çevresinde yer alır. Güneş'in çevresi yoğunluğu Dünya'nın yüzeyinde bulunan Dünya'nın yüzeyine eşittir ve Dünya'nın yüzeyine eşittir. Güneş'in çevresinin büyük bir kısmı Güneş'in çevresi gibidir ve Dünya'nın (`unk=0.0`, `uniq4=0.7273`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Karşı farkındalık yaratmıştır. İlk olarak, Osmanlı İmparatorluğu döneminde, Anadolu'nun bir bölümü Anadolu'nun bir parçasıydı. bu durum, antik medeniyetlerin tarihi coğrafyalarının ortaya çıkışında ve gelişiminde önemli bir rol oynamıştır. Bari'de (`unk=0.0`, `uniq4=0.987`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Artacağından endişe etiyor. Hükümetin uzun vadeli tüketici harcamalarına ilişkin doğuracağı tahminler uzun vadeli tüketici harcamalarını düşürür. (`unk=0.0`, `uniq4=0.8182`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Gördüğüm bu tuhaf bir rüyaydı. bir gün aniden, evden dışarı çıktım. eve adım attığımda içerideki arkadaşlarımla avluyu dolaştım. arkadaşlarımdan biri eve gittiğinde odaya yürüdüğünü fark etti ve aniden bir ses duydum. bir şeylerin değiştiğin (`unk=0.0`, `uniq4=1.0`)
