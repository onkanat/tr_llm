# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_1b`

- **Zaman (UTC):** `2026-12-23T04:58:43Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_best.pt` (sha256: `edf8e3d333bc5ed0`)
- **LoRA Adaptör:** `data/anka_v2/ab_w_neg/lora_A_wneg_0_0_best.pt`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9661`, `val_ppl=7.143` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8428`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9593` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve pencereden dışarı baktı` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8428`**
- SFT zarfı ort. 4-gram örtüşme: **`0.7778`** | olgu isabeti: **`0.5`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.8667` | `0.7333` | `0.0` | 4857 sayılı İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun d |
| `vg1_4857_m63_calisma` | `0.8889` | `0.7333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.8889` | `0.7111` | `0.0` | 6698 sayılı kişisel verilerin korunması Kanunu madde 13 uyarınca: madde 13- veri sorumlusu başvuruda yer alan  |
| `tmk_4721_m49_tuzel` | `0.6364` | `0.7111` | `1.0` | 4721 sayılı Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre  |
| `ansiklopedi_fotosentez` | `0.9333` | `1.0` | `0.5` | Bu tepkime bitki hücrelerindeki kloroplast organelinde gerçekleşir. |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → Darüsselam- ı amire adıyla türkiye Cumhuriyeti ilan etti. Türkiye'nin birliğini sağlamak, bölgedeki (`unk=0.0`, `uniq4=1.0`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → CASE_DAT ödediği gelirlerin ne kadarı ödenir? İş sözleşmesinin haklı nedenle feshi durumunda işçiye ödediği gelirlerin bir kısmı ödenir. fazla çalışma (`unk=0.0`, `uniq4=0.9111`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Güneş'in çevresinde yörüngeler yapan gezegenler vardır. gezegenlerin yörüngeleri boyunca hareket eten gezegenlere asteroitler denir (`unk=0.0`, `uniq4=0.9556`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış ve bu uygarlıkların merkezinde yer almıştır. Anadolu'daki ilk uygarlıklardan birinin MÖ 6000 yılında, bir Anadolu şehri kurmasının art (`unk=0.0`, `uniq4=1.0`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek. bu da tüketiciler arasında ardacak. Tüketici güveni düşen ürünlere ilişkin güven (`unk=0.0`, `uniq4=0.8889`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → Denize doğru koştu. ancak denizde bir şeyin olmadığını fark etti. sabahın erken saatlerinde denize yaklaşırken, Selin'i fark etti ve (`unk=0.0`, `uniq4=1.0`)
