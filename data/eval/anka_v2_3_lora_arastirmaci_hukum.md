# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_3_lora_arastirmaci`

- **Zaman (UTC):** `2026-12-23T07:12:18Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (sha256: `be7f9bfa42bcdd81`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_3_lora_arastirmaci_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=2.0142`, `val_ppl=7.4946` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`0.75`, 5-prob ort=`0.8435`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9048` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '<EOS>']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8435`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8572`** | olgu isabeti: **`0.8`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.9403` | `0.8649` | `0.5` | İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun diğer tarafa  |
| `vg1_4857_m63_calisma` | `0.7887` | `0.8358` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca genel bakımdan çalışma süresi haftada en çok kırk beş saattir. aksi ka |
| `kvkk_6698_m13_basvuru` | `0.8167` | `0.7903` | `1.0` | 6698 sayılı kişisel verilerin korunması Kanunu madde 13 uyarınca: madde 13- veri sorumlusu başvuruda yer alan  |
| `tmk_4721_m49_tuzel` | `0.7368` | `0.7949` | `1.0` | Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre gerekli orga |
| `ansiklopedi_fotosentez` | `0.9348` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam'ın Cibali semtinde, Türkiye'nin bir şehri olmasına ve Türkiye'nin bir şehri olmasına rağmen, Türkiye'nin en (`unk=0.0`, `uniq4=0.6753`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne ölçüde etkileyebileceği hususunda bir uyarı yapılmayabilir. işçinin haklı gerekçesiyle iş sözleşmesinden doğan hakları işçinin seçeceği diğer haklar (`unk=0.0`, `uniq4=0.961`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Dünya'nın yörüngesinde hareket eten cisimlerin yörüngelerinin farklı yönlerde döndüğünü fark eder. Güneş'in yörüngesine bağlı yıldızların yörüngelerinin farklı yönlerde dönmesine bağlı olarak şu değişiklikler yapılabilir: 2. Güneş sistemindeki gezegenler Güneş'in yörüngesinde Güneş'in yörüngesinde döndük (`unk=0.0`, `uniq4=0.8312`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Karşı direneceği için savaşların nedenini tam olarak açıklamamıştır. Anadolu'nun çeşitli yerlerindeki savaşlar, bir şehri ele geçirme veya bir müttefiki yenerek kendini koruma şansını artırma potansiyeline sahiptir. ayrıca, en önemlisi (`unk=0.0`, `uniq4=1.0`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Ardar. bu nedenle, enflasyon hedeflemesine uyan perakende satışların da önüne geçmek için ABD merkez Bankası'nın adımlarını takip etmeliyiz. Tüketiciler, bu doğrultuda veri girişlerini kapatarak ve fiyatların (`unk=0.0`, `uniq4=1.0`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Karşınızdaki genç bir kadının hikayesi. Hikaye, genç bir adamla anlaşmışlığın sonuçlarıyla yüzleşmekle başlar. bir gün, David, bir (`unk=0.0`, `uniq4=0.961`)
