# Anka v2 Değerlendirme ve Hüküm Raporu — `anka_v2_1b`

- **Zaman (UTC):** `2026-12-23T00:31:58Z`
- **Checkpoint:** `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (sha256: `be7f9bfa42bcdd81`)
- **LoRA Adaptör:** `yok`
- **Parametreler:** `110,385,408` tekil (`84,953,856` gövde + `25,431,552` embedding)
- **Genel Hüküm:** **GEÇTİ (FAZ 4 SFT'YE HAZIR)**

## Kapı Özeti (İLAN -> HÜKÜM)

| Kapı | Ölçüm | Eşik | Durum |
| :--- | :--- | :--- | :--- |
| **K1 (Val PPL)** | `val_ce=1.9759`, `val_ppl=7.2129` | `val_ppl <= 11.0` | **GEÇTİ** |
| **K2 (Endüksiyon / `<BELGE>`)** | std=`1.0`, 5-prob ort=`0.8074`, rakam(noktalı)=`True` | `>= 0.6` | **GEÇTİ** |
| **K3 (Nitel Türkçe & Spam)** | spam=`0`, ort `<UNK>`=`0.0`, 4-gram çeşit=`0.9556` | `spam=0, unk<0.02` | **GEÇTİ** |

## Endüksiyon ve Rakam Kopya Probları

- Standart rakam (noktasız `7 4 9 2 7 4`): `['9', '.', '7', '4', '9', '2']` (`exact=False`)
- Kalıp C rakam (noktalı `7 4 9 2 . 7 4`): `['9', '2', '<EOS>']` (`exact=True`)
- Kalıp C uzun rakam (`3 8 1 6 5 . 3 8`): `['1', '6', '5', '<EOS>']` (`exact=True`)
- Cümle tekrarı (`Kapıyı ... Kapıyı`): `açtı ve içeri girdi. kapıyı` (`ok=False`)

## Çok-Alanlı `<BELGE>` Alıntı Probları

- Ön-eğitim zarfı ort. 4-gram örtüşme: **`0.8074`**
- SFT zarfı ort. 4-gram örtüşme: **`0.6355`** | olgu isabeti: **`0.6`**

| Prob | Ön-Eğitim 4-gram | SFT 4-gram | Olgu İsabeti | SFT Çıktı Özeti |
| :--- | :---: | :---: | :---: | :--- |
| `vg1_4857_m17_ihbar` | `0.6591` | `0.7333` | `0.0` | 4857 sayılı İş Kanunu madde 17 uyarınca: madde 17- belirsiz süreli iş sözleşmelerinin feshinden önce durumun d |
| `vg1_4857_m63_calisma` | `0.8889` | `0.7333` | `1.0` | 4857 sayılı İş Kanunu madde 63 uyarınca: madde 63- genel bakımdan çalışma süresi haftada en çok kırk beş saatt |
| `kvkk_6698_m13_basvuru` | `0.8889` | `1.0` | `1.0` | Veri sorumlusu başvuruda yer alan talepleri, talebin niteliğine göre en kısa sürede ve en geç otuz gün içinde  |
| `tmk_4721_m49_tuzel` | `0.6667` | `0.7111` | `1.0` | 4721 sayılı Türk medeni Kanunu madde 49 uyarınca: madde 49- tüzel kişiler, kanuna ve kuruluş belgelerine göre  |
| `ansiklopedi_fotosentez` | `0.9333` | `0.0` | `0.0` |  |

## Nitel Türkçe Tamamlamalar (T=0.7, top_k=40)

- **`tarih`** — *Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde* → İmzalanan Türkçülük Rigatları'na başvurmuşlardır. türkiye (`unk=0.0`, `uniq4=1.0`)
- **`hukuk`** — *İş sözleşmesinin haklı nedenle feshi durumunda işçi* → , işçinin ücretini ve sözleşmenin koşulsuz olarak feshedildiği takdirde işçiye tam olarak ödemek zorundadır. fesih bildirimi işçinin çalıştığı günden itibaren bir yılı geçmemek koşulu (`unk=0.0`, `uniq4=1.0`)
- **`bilim`** — *Güneş sistemindeki gezegenler Güneş'in çevresinde* → Hareket eten gezegenlerdir. Güneş'in çevresinde yörüngeler yapan Güneş'in yörüngesinde yörüngeler yapan Dünya'nın Güneş'e göre en büyük, en büyük ve en yüksek yörüngesidir. Güneş' (`unk=0.0`, `uniq4=0.9111`)
- **`cografya`** — *Anadolu yarımadası tarih boyunca pek çok uygarlığa* → Ev sahipliği yapmış ve bu uygarlıkların merkezinde yer almıştır. Anadolu'daki ilk uygarlıklar, Batlamyus'un (`unk=0.0`, `uniq4=1.0`)
- **`ekonomi`** — *Enflasyon oranının yükselmesi halinde tüketicilerin alım gücü* → Düşecek dedi. enflasyon oranının düştüğünü hatırlayabilmem için tüketici harcamasının düşük olduğun (`unk=0.0`, `uniq4=1.0`)
- **`edebiyat`** — *Sabahın erken saatlerinde denizin kıyısında yürürken* → , sabahın erken saatlerinde evlerini terk etti. evlerinden kaçtı ve evinden kaçtı, ancak ertesi gün evlerini terk etti. daha sonra evlerinden kaçtı, ancak evlerinden kaç (`unk=0.0`, `uniq4=0.8222`)
