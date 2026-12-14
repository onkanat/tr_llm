# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_sft_v2`

- **Zaman (UTC):** `2026-12-14T07:27:37Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v2_best.pt` (sha256: `ec3e7c55b21e4fb9`)
- **LoRA Adaptör:** `yok`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9498`, `val_ppl=7.0273` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8566`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.8225` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereyi açtı.` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8566`**
- SFT zarfı ort. 4-gram örtüşme: **`0.8856`** | olgu isabeti: **`0.9`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `1.0` | `0.8` | `0.5` | 4857 sayılı İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun d |
| `vg1_4857_m63_calisma` | `0.7887` | `0.8333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.8226` | `1.0` | `1.0` | Veri sorumlusu başvuruda yer alan talepleri, talebin niteliğine göre en kısa sürede ve en geç otuz gün içinde  |
| `tmk_4721_m49_tuzel` | `0.7368` | `0.7949` | `1.0` | Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre gerekli orga |
| `ansiklopedi_fotosentez` | `0.9348` | `1.0` | `1.0` | Fotosentez, yeşil bitkilerin ve bazı bakterilerin güneş ışığı enerjisini kullanarak karbondioksit ve sudan gli |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → İmzalanan Türkçülük Antlaşması uyarınca Türkiye'nin Türkiye'yi birliği ve ortaklığı ilkesine bağlı kalarak bağımsızlığını ilan etti. bağımsızlık ilanı, 26 ekim 1923 tarihinde (`unk=0.0`, `uniq4=0.8571`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → , işçinin ücretini ve sözleşmenin koşulsuz olarak fesih hakkını kullanabilir. işçi, fesih bildirimiyle iş sözleşmesinin fesih tarihinden önce fesih bildiriminde belirtilen süre içinde işçinin ücretini ve sözleşmenin koşulsuz olarak fesih hakkını kullanabilir. ücretin ve işçi (`unk=0.0`, `uniq4=0.7013`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Güneş'in çevresinde yörüngeler yapan Güneş'in yörüngelerindeki gezegenler, Dünya'nın atmosferiyle etkileşime giren gezegenler ve Dünya'nın yüzeyine yakın yörüngelerde yer alan gezegenlerdir. Güneş, Dünya'nın çevresindeki yörüngelerde hareket eten gezegenlerdir. bu gezegenler, Dünya'nın yüzeyin (`unk=0.0`, `uniq4=0.8442`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış ve bu uygarlıkların en büyüğü olan Aydıntepe, bu medeniyete ev sahipliği yapan tarihi bir şehirdir. Aydıntepe, Aydıntepe adıyla anılan (`unk=0.0`, `uniq4=0.6883`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek, bu da bir ekonomik güç kaybı olacaktır. Hükümetler, enflasyona katkıda bulunan ekonomik etkileri daha düşük olacak ve tüketiciler için daha yüksek bir enflasyon oranı belirleyeceklerdir. (`unk=0.0`, `uniq4=0.987`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → , sabahın erken saatlerinde denizin kıyısındaki evlerin etrafında yürüdüm. denizin kıyısındaki evler sabahın erken saatlerinde evlerin etrafında toplanmaya başladı. sahile doğru yürürken, her birinin bana doğru geldiğini ve sahil üzerinden uzaklığa baktığımı fark ettim (`unk=0.0`, `uniq4=0.8571`)
