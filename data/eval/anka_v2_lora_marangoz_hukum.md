# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_lora_marangoz`

- **Zaman (UTC):** `2026-12-14T06:23:53Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v1_best.pt` (sha256: `c47c95405bb6e365`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_lora_marangoz_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9492`, `val_ppl=7.023` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`0.7059`, 5-prob ort=`0.7899`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9416` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['.', '7', '4', '9', '2', '7']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereyi açtı.` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.7899`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8365`** | olgu isabeti: **`0.9`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.9452` | `0.9459` | `0.5` | İş Kanunu ( sayı: 4857) madde 17: belirsiz süreli iş sözleşmelerinin feshinden önce durumun diğer tarafa bildi |
| `vg1_4857_m63_calisma` | `0.8088` | `0.8442` | `1.0` | İş Kanunu ( sayı: 4857) madde 63: genel bakımdan çalışma süresi haftada en çok kırk beş saattir. aksi kararlaş |
| `kvkk_6698_m13_basvuru` | `0.7049` | `0.8209` | `1.0` | Kişisel verilerin korunması Kanunu ( sayı: 6698) madde 13: veri sorumlusu başvuruda yer alan talepleri, talebi |
| `tmk_4721_m49_tuzel` | `0.5556` | `0.76` | `1.0` | Türk medeni Kanunu ( sayı: 4721) madde 49: tüzel kişiler, kanuna ve kuruluş belgelerine göre gerekli organlara |
| `ansiklopedi_fotosentez` | `0.9348` | `0.8113` | `1.0` | Belgeye göre fotosentez, yeşil bitkilerin ve bazı bakterilerin güneş ışığı enerjisini kullanarak karbondioksit |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam'dan ayrılarak bağımsızlığını ilan etti. Darü Askeriye Camii, Yeşilırmak'ta bulunan camiye dönüştürüldü ve 1924 yıl (`unk=0.0`, `uniq4=0.961`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödenecek ücretin hesabında yatan koşulsuz hakkının kullanılmasını isteyebilir. işçinin bu koşulları açıklayamayacağından, her türlü tazminat ve tazminatın ödenmesinde işçi üzerinde ayrı bir hüküm bulunmamaktadır. işçinin ücret (`unk=0.0`, `uniq4=1.0`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Yaklaşık olarak yaklaşık 8.5 milyon yıl önce oluşur. bu süreç, güneşin atmosfere tam olarak girmediği bir zamanda gerçekleşir. Sputnik'e göre, gezegenin yüzeyi Dünya'nın etrafında yaklaşık 250.000 yıl önce oluşmuştur. bu aşamada, gezegenin yüzeyinde (`unk=0.0`, `uniq4=0.987`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmıştır. Dekhov'un Parisi, Dekava'daki Nikopolis'teki Aristagoras'a benziyor gibi görünüyor. (`unk=0.0`, `uniq4=0.9221`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşer. bu nedenle, tüketiciler fiyatlarındaki düşüşlerinden dolayı hem fiyat hem de enflasyon arttırıcı önlemler almalıdır. Tüketiciler, fiyatlar üzerinde daha fazla kontrol (`unk=0.0`, `uniq4=0.8831`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → , sabahın erken saatlerinde eve dönüş yolunu takip ettim. eve dönüş yolunu takip etmenin bir yolu vardı. Saatte bir kalbime bir hatırlatıcı daha yaptım. bu kez bir (`unk=0.0`, `uniq4=0.8961`)
