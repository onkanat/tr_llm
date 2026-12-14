# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_lora_bahcivan`

- **Zaman (UTC):** `2026-12-14T06:34:17Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v1_best.pt` (sha256: `c47c95405bb6e365`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_lora_bahcivan_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9508`, `val_ppl=7.0346` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`0.7059`, 5-prob ort=`0.8135`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.8074` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['.', '7', '4', '9', '2', '7']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereden dışarı baktı` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8135`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8463`** | olgu isabeti: **`0.9`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.9324` | `1.0` | `0.5` | İş Kanunu ( sayı: 4857) madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun diğer tarafa bildi |
| `vg1_4857_m63_calisma` | `0.8194` | `0.8442` | `1.0` | İş Kanunu ( sayı: 4857) madde 63: genel bakımdan çalışma süresi haftada en çok kırk beş saattir. aksi kararlaş |
| `kvkk_6698_m13_basvuru` | `0.7705` | `0.831` | `1.0` | Kişisel verilerin korunması Kanunu ( sayı: 6698) madde 13 uyarınca: madde 13- veri sorumlusu başvuruda yer ala |
| `tmk_4721_m49_tuzel` | `0.6786` | `0.76` | `1.0` | Türk medeni Kanunu ( sayı: 4721) madde 49: tüzel kişiler, kanuna ve kuruluş belgelerine göre gerekli organlara |
| `ansiklopedi_fotosentez` | `0.8667` | `0.7963` | `1.0` | Belgeye göre fotosentez, yeşil bitkilerin ve bazı bakterilerin güneş ışığı enerjisini kullanarak karbondioksit |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → İmzalanan Lozan Antlaşması'yla kuruldu. kaynakça dış bağlantılar türkiye Cumhuriyeti anayasası 2011'da Türkiye'de kurulan oluşumlar türkiye Cumhuriyeti anayasası Türkiye'de anayasalar türkiye Cumhuriyeti anayasası Türkiye'de anayasalar (`unk=0.0`, `uniq4=0.6104`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödemek zorunda olduğu ücretin ne kadar olduğunun da bir kanıtıdır. işçinin ücretinin bir tarafa ödenmemesi durumunda, işçinin bir ücreti alacağı veya alacaklarını alıcıya ödediği için işçinin dikkati ve (`unk=0.0`, `uniq4=1.0`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Dünya'nın yüzeyine yakın ve Güneş'in kütlesinin 80 ından büyüktür. gezegenlerin yörüngeleri yıldızlardan oluşur ve Dünya'dan yaklaşık 2.77 milyar ışık yılı uzaklıktadır. Güneş'in atmosferi, Dünya'nın yüzeyinden yaklaşık 100 milyar ışık yılı uzaklıktadır ve bu da Dünya'nın (`unk=0.0`, `uniq4=0.9091`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmıştır. Apollon tapınağı, Apollon tapınağı Apollon tapınağı veya Apollon tapınağı, Meryem ana ile Apollon (`unk=0.0`, `uniq4=0.5195`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşer. bu nedenle, enflasyon farkı fiyat bazlı bir şekilde hesaplanır. Tüketici fiyat endeksi tüketici fiyat endeksi ile karşılaştırıldığında, enflasyon oranı en yüksek enflasyon oranıdır. enflasyon oranı ve toplam enflasyon oranı arasındaki farkların toplamı en yüksek enflasyon oran (`unk=0.0`, `uniq4=0.8571`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Deniz kenarındaki bir plajda hayallerinin peşinden koşan bir kadın hakkında şok edici bir hikaye anlattı. Hikaye şu anda Alison ve Stacchiori' (`unk=0.0`, `uniq4=0.9481`)
