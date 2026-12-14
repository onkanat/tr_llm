# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_lora_legal`

- **Zaman (UTC):** `2026-12-14T06:13:05Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v1_best.pt` (sha256: `c47c95405bb6e365`)
- **LoRA Adaptör:** `data/anka_v2/anka_v2_lora_legal_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9448`, `val_ppl=6.9924` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`0.7059`, 5-prob ort=`0.8012`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.8095` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['.', '7', '4', '9', '2', '7']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereyi açtı.` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8012`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8456`** | olgu isabeti: **`0.9`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.9452` | `0.9459` | `0.5` | İş Kanunu ( sayı: 4857) madde 17: belirsiz süreli iş sözleşmelerinin feshinden önce durumun diğer tarafa bildi |
| `vg1_4857_m63_calisma` | `0.8` | `0.8442` | `1.0` | İş Kanunu ( sayı: 4857) madde 63: genel bakımdan çalışma süresi haftada en çok kırk beş saattir. aksi kararlaş |
| `kvkk_6698_m13_basvuru` | `0.7705` | `0.8209` | `1.0` | Kişisel verilerin korunması Kanunu ( sayı: 6698) madde 13: veri sorumlusu başvuruda yer alan talepleri, talebi |
| `tmk_4721_m49_tuzel` | `0.5556` | `0.76` | `1.0` | Türk medeni Kanunu ( sayı: 4721) madde 49: tüzel kişiler, kanuna ve kuruluş belgelerine göre gerekli organlara |
| `ansiklopedi_fotosentez` | `0.9348` | `0.8571` | `1.0` | Fotosentez, yeşil bitkilerin ve bazı bakterilerin güneş ışığı enerjisini kullanarak karbondioksit ve sudan gli |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam'dan çekildi. Darü'- Hikmet'in bir parçası olan Rumeli Hisarı'ndaki Osmanlı ordusu, 13 Eylül' (`unk=0.0`, `uniq4=0.9481`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödemeli olduğu ücretin geri verilmesi için işverenden yazılı bir talepte bulunulmasını isteyebilir ya da işçiye ödenmiş olan ücretin geri ödenmesini isteyebilir. işçi, bu tür isteklerde bulunmaksızın iş sözleşmesini fesih bildiriminde bulunabilir ve işçi üzerinde herhangi bir hüküm (`unk=0.0`, `uniq4=0.987`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Dünya'nın arka planındaki gezegenler Dünya'nın arka planındaki gezegenler, Dünya'nın arka planındaki gezegenler ve Dünya'nın arka planındaki gezegenlerdir. Dünya'nın arka planındaki gezegenler, Güneş'in çevresindeki gezegenler, Dünya'nın arka planındaki gezegenler ve (`unk=0.0`, `uniq4=0.4286`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmıştır. Apollon tapınağı, Apollon tapınağı Apollon tapınağı veya Apollon tapınağı, Mezopotama'daki (`unk=0.0`, `uniq4=0.5844`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşer. bu nedenle, enflasyon farkı fiyat bazlı bir piyasanın oluşmasına yardımcı olabilir. enflasyon oranının yükselmesi halinde, bir kişinin fiyatı düşük olabilir ve bu da genel bir fiyat düşüşü veya düşüş riskine yol açabilir. enflasyon oranının yükselmesinde, bir kişinin alım güçü düştükçe fiyat düşme eğiliminde olduğu (`unk=0.0`, `uniq4=0.9351`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Deniz kenarındaki bir plajda hayallerinin peşinden koşan bir kadını görmek heyecan vericiydi. kadın plajda yürürken bir kalbinin derinliklerine baktı ve yüzünde bir gülümseme ve gülümsemeyle sahile baktı. bir şeylerin tadını (`unk=0.0`, `uniq4=0.974`)
