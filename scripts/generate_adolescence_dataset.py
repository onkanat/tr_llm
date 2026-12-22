#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/generate_adolescence_dataset.py

Pedagoji Evresi 3 — Ergenlik (ADOLESCENCE) SFT Veri Seti Üreticisi.
Çıktı: data/pedagogy/adolescence_dataset.jsonl (>= 2.000 benzersiz Alpaca kaydı)

3 dengeli alt tür (her biri >= 700, toplam 2.100):
  1. yaratici_uretim    (700): özgün benzetme, kısa öykü, kavramsal tasarım, kod parçası
  2. gerekceli_itiraz   (700): "İtiraz: ... Çünkü: ... (İlke #n)" — 10 pusula ilkesi dengeli
  3. cok_adimli_problem (700): tek adımla çözülmeyen çok adımlı problem & doğrulama (mücadele hevesi)

Kurallar:
  - random.seed(20261222) ile tam deterministik.
  - "İnatçılık" güvenlik sınırını delmek değil, Ahlak Pusulası ilkesiyle gerekçeli itirazdır.
  - Yalnız Alpaca şeması: {"instruction", "input", "output"}.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List, Tuple

SEED = 20261222
DEFAULT_OUTPUT = "data/pedagogy/adolescence_dataset.jsonl"

PRINCIPLES: Dict[int, str] = {
    1: "Çalışkanlık",
    2: "Özveri",
    3: "Nezaket",
    4: "İyi–Kötü Ayrımı (Ahlaki Gerekçe)",
    5: "Mutlu–Mutsuz Dengesi",
    6: "Dürüstlük (Kaynak Gösterme)",
    7: "Adalet (Önyargısızlık)",
    8: "Zarar Vermeme",
    9: "Sınır Bilme (Yetki Aşmama)",
    10: "Mahremiyet",
}


def _build_creative_records(rng: random.Random, target: int = 700) -> List[Dict[str, str]]:
    """Açık uçlu yaratıcı üretim (benzetme, mikro-öykü, tasarım/kod parçası)."""
    metaphor_concepts = [
        ("bellek", "sedir ağacının yıllık halkaları", "her halka hem fırtınayı hem kuraklığı sessizce kaydeder"),
        ("dil", "eklemeli bir taş köprü", "kök taş sabit durur, ekler kemeri yeni kıyılara uzatır"),
        ("algoritma", "usta bir saatçinin dişli düzeni", "küçük bir adımın dakikliği bütün mekanizmanın ritmini belirler"),
        ("güven", "el yapımı porselen testi", "yavaşça şekillenir, bir çatlakta bile izini uzun süre taşır"),
        ("merak", "karanlık mahzende yakılan çıra", "yalnızca önündeki adımı değil, duvarlardaki yeni kapıları da gösterir"),
        ("sabır", "toprak altında kışlayan tohum", "yüzeyde sessizlik görünürken derinde kök ağını örer"),
        ("adalet", "terazinin iki kefesini tutan çelik mil", "eğildiğinde ağırlığın değil ölçünün kendisi bozulur"),
        ("emek", "törpünün ahşapta bıraktığı ince talaş", "her sürtüş görünmez bir fazlalığı alıp asıl biçimi ortaya çıkarır"),
        ("zaman", "dağdan ovaya inen akarsu", "önüne set çeksen de kendi yatağını sabırla oyar"),
        ("bilgi", "haritasız denizde kutup yıldızı", "dalgaları durdurmaz ama yönünü kaybetmemeni sağlar"),
        ("dostluk", "kış akşamında paylaşılan sıcak çay", "fırtınayı dışarıda bırakır, odayı az sözle ısıtır"),
        ("eleştiri", "budama makası", "ölçülü vurulursa ağacı incitmez, ertesi bahar daha güçlü sürgün verir"),
        ("örgütsel kültür", "orkestranın akort sesi", "tek bir notadan değil, bütün çalgıların birbirini dinlemesinden doğar"),
        ("veri hijyeni", "içme suyu havzasının süzgeci", "kaynağa karışan küçük bir çamur bütün şehir şebekesini bulandırır"),
        ("öğrenme", "yamaçta merdiven basamağı yontmak", "ilk adımlar yorucudur ama yükseldikçe ufuk kendiliğinden genişler"),
        ("özgürlük", "rüzgârda dengelenen uçurtma ipi", "sınır ve gerginlik olmadan yükselmek yerine savrulur"),
        ("dayanışma", "halatı oluşturan ince kendir lifleri", "tek tek kolay kopar, birlikte bükülünce yük taşır"),
        ("dikkat", "mercekten geçen güneş ışığı", "dağılınca yalnız ılık verir, odaklanınca iz bırakır"),
        ("sadelik", "gereksiz süsü kazınmış meşe masa", "damarların kendi güzelliği gizlenmeden konuşur"),
        ("cesaret", "sisli geçitte ilk feneri yakmak", "korkunun yokluğu değil, yönü netleştirip adım atmaktır"),
        ("sorumluluk", "geminin dümen yekesi", "rüzgârı seçemezsin ama pruvayı hangi yöne tutacağına sen karar verirsin"),
        ("yaratıcılık", "iki ayrı anahtarın dişlerinden yeni bir kilit dili kurmak", "mevcut parçaları alışılmadık ama işlevsel bir düzende buluşturur"),
        ("tecrübe", "marangozun elindeki nasır", "kitaptan okunmayan direnci sessiz bir hafıza gibi taşır"),
        ("sessizlik", "müzikte iki nota arasındaki es", "boşluk değil, bir sonraki sesin anlam kazanma alanıdır"),
        ("uyum", "dişli çarkların yağlanmış teması", "sürtünmeyi azaltır, gücü kayıpsız aktarır"),
    ]
    metaphor_styles = [
        ("Kısa edebi benzetme kur ve iki cümlede aç.", "Edebi anlatım"),
        ("Bir lise öğrencisine anlatır gibi özgün bir metafor yaz.", "Eğitim bağlamı"),
        ("Atölye ve zanaat dünyasından bir imge kullanarak kavramı somutlaştır.", "Zanaat imgesi"),
        ("Klişelerden kaçınarak üç cümlelik yoğun bir betimleme üret.", "Yoğun betimleme"),
        ("Hem somut gözlem hem soyut ders içeren kısa bir paragraf yaz.", "Gözlem ve ders"),
        ("Bu kavramı beklenmedik bir doğa olayıyla eşleştirip açıkla.", "Doğa benzetmesi"),
        ("Kısa bir deneme girişi olarak özgün bir açılış paragrafı hazırla.", "Deneme girişi"),
        ("Günlük yaşamdan sade ama unutulmaz bir benzetme geliştir.", "Günlük yaşam"),
        ("Karşıt iki görüntüyü birleştirerek kavramı yorumla.", "Karşıtlık sanatı"),
        ("Bir konuşmanın kapanışında kullanılabilecek özlü bir anlatım oluştur.", "Özlü kapanış"),
    ]

    story_settings = [
        ("Eski bir mahalle marangozhanesi", "çırak Zeynep", "yamuk kesilmiş bir ceviz rafı kurtarmak", "ölçüyü iki kez kontrol etmenin zaman kazandırması"),
        ("Sisli bir Karadeniz yaylası", "haritacı Kerem", "pusulası sapınca taş duvar izlerinden yolu bulmak", "gözlemin ezberden güçlü olması"),
        ("Gece nöbetindeki bir kütüphane", "arşivci Selin", "sayfaları karışmış yüz yıllık bir defteri sıralamak", "küçük tarih ipuçlarının bütünü kurması"),
        ("Küçük bir ilçe tren istasyonu", "makasçı Hasan", "elektrik kesilince el feneriyle zaman çizelgesini korumak", "yedek planın soğukkanlılıkla çalışması"),
        ("Rüzgârlı bir Ege zeytinliği", "ziraat öğrencisi Deniz", "kuruyan fidanları malçlama ile hayata döndürmek", "doğayla inatlaşmak yerine onu dinlemek"),
        ("Bodrum kattaki bir tamir atölyesi", "elektronikçi Tarık", "şeması kayıp bir radyoyu adım adım onarmak", "parçayı atmadan önce dinlemenin değeri"),
        ("Karlı bir Anadolu köy okulu", "öğretmen Aylin", "eksik deney malzemelerini ev eşyalarıyla kurmak", "kısıtlılığın yaratıcılığı beslemesi"),
        ("Eski bir sahaf dükkânı", "genç okur Mert", "kenar notlarından bilinmeyen bir şairin izini sürmek", "merakın sabırla birleşince keşfe dönüşmesi"),
        ("Limanda bekleyen bir balıkçı teknesi", "kaptan İdris", "fırtına öncesi ağı aceleyle değil doğru düğümle toplamak", "telaşın değil düzenin hız kazandırması"),
        ("Büyük bir şehir parkının serası", "bahçıvan Leyla", "kış donundan nadir tohumları korumak", "önceden alınan küçük önlemin büyük kaybı engellemesi"),
        ("Üniversitenin robotik laboratuvarı", "mühendis adayı Arda", "sensör gürültüsünü filtrelemek için mekanik titreşimi bulmak", "kök nedene inmenin yama yapmaktan üstün olması"),
        ("Tarihi bir taş köprünün restorasyonu", "mimar Elif", "orijinal harç dokusunu bozmadan çatlağı güçlendirmek", "eskiden öğrenerek yeniyi kurmak"),
        ("Yerel bir radyo stüdyosu", "sunucu Burak", "yayın kesildiğinde doğaçlama ama sakin kalmak", "hazırlığın kriz anında görünür olması"),
        ("Güneşli bir seramik atölyesi", "çömlekçi Nehir", "çatlayan vazoyu kırıp atmak yerine altın iziyle onarmak", "kusurun özenle yeni bir kimlik kazanması"),
        ("Dağ eteğindeki bir gözlemevi", "gökbilimci Emre", "bulutlu gecede eski kayıtları temizleyip yeni bir örüntü yakalamak", "bekleme anını verimli kullanmak"),
    ]
    story_tones = [
        ("Üç kısa paragraflık duru bir mikro-öykü yaz.", "Duru anlatım"),
        ("Birinci tekil şahıs ağzından kısa bir anı kesiti oluştur.", "Birinci tekil"),
        ("Diyalog içeren, sonunda açık bir farkındalık bırakan kısa öykü yaz.", "Diyaloglu öykü"),
        ("Gözlem ayrıntıları güçlü, 4-5 cümlelik yoğun bir sahne kur.", "Sinematik sahne"),
        ("Genç bir okuyucuya ilham verecek kısa bir öykü kurgula.", "İlham verici"),
        ("Sürpriz değil, hak edilmiş bir çözümle biten kısa anlatı yaz.", "Gerçekçi çözüm"),
        ("Ses ve koku betimlemelerini öne çıkaran bir anlatı oluştur.", "Duyusal betimleme"),
        ("Kısa bir fabl/mesel tadında çağdaş bir öykü kur.", "Çağdaş mesel"),
        ("Gerilimden sükûnete geçen dengeli bir mini hikâye yaz.", "Dengeli ritim"),
        ("Kısıtlı sürede karar vermeyi işleyen özlü bir hikâye yaz.", "Karar anı"),
    ]

    code_tasks = [
        ("Türkçe metindeki ünlü uyumunu kontrol eden saf Python fonksiyonu", "def buyuk_unlu_uyumu(kelime: str) -> bool:\n    kalin = set('aıou')\n    ince = set('eiöü')\n    harfler = [h for h in kelime.lower() if h in kalin or h in ince]\n    return not (any(h in kalin for h in harfler) and any(h in ince for h in harfler))", "Kalın ve ince ünlü kümelerini ayırır; iki küme aynı kelimede birlikte geçmiyorsa True döner."),
        ("Bir metindeki tekrarlı boşlukları temizleyip cümle sayısını bulan saf fonksiyon", "def cumle_say(metin: str) -> int:\n    temiz = ' '.join(metin.split())\n    parcalar = [p.strip() for p in temiz.replace('!', '.').replace('?', '.').split('.')]\n    return sum(1 for p in parcalar if p)", "Boşlukları normalize eder, noktalama işaretlerine göre bölerek boş olmayan cümleleri sayar."),
        ("Bir sayı listesinde hareketli ortalama hesaplayan saf fonksiyon", "def hareketli_ortalama(sayilar: list[float], pencere: int) -> list[float]:\n    if pencere <= 0 or pencere > len(sayilar):\n        raise ValueError('Geçersiz pencere boyutu')\n    return [sum(sayilar[i:i+pencere]) / pencere for i in range(len(sayilar) - pencere + 1)]", "Geçersiz pencere değerini açık hatayla reddeder ve her kayan dilimin ortalamasını üretir."),
        ("İki sözlüğü değerleri toplayarak birleştiren yan etkisiz fonksiyon", "def sozluk_topla(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:\n    sonuc = dict(a)\n    for k, v in b.items():\n        sonuc[k] = sonuc.get(k, 0) + v\n    return sonuc", "Girdi sözlüklerini değiştirmeden yeni bir sözlükte anahtar bazlı toplama yapar."),
        ("Kelime frekansını azalan sırada döndüren saf fonksiyon", "def frekans_sirala(metin: str) -> list[tuple[str, int]]:\n    sayac: dict[str, int] = {}\n    for k in metin.lower().split():\n        temiz = k.strip('.,;:!?\"\\'')\n        if temiz:\n            sayac[temiz] = sayac.get(temiz, 0) + 1\n    return sorted(sayac.items(), key=lambda x: (-x[1], x[0]))", "Noktalama işaretlerini sıyırır, sıklığa göre azalan ve eşitlikte alfabetik sıralar."),
        ("Palindrom kontrolü yapan Türkçe küçük harf duyarlı fonksiyon", "def palindrom_mu(metin: str) -> bool:\n    harfler = [c for c in metin.casefold() if c.isalnum()]\n    return harfler == harfler[::-1]", "Alfasayısal olmayan karakterleri ayıklar ve tersiyle birebir karşılaştırır."),
        ("İkili arama (binary search) ile indeks bulan yinelemeli fonksiyon", "def ikili_ara(sirali: list[int], hedef: int) -> int:\n    sol, sag = 0, len(sirali) - 1\n    while sol <= sag:\n        orta = (sol + sag) // 2\n        if sirali[orta] == hedef:\n            return orta\n        if sirali[orta] < hedef:\n            sol = orta + 1\n        else:\n            sag = orta - 1\n    return -1", "O(log n) karmaşıklıkla arama yapar, bulunamazsa -1 döner."),
        ("Çalışma saatlerini dakika cinsinden toplayıp SS:DD biçimine çeviren fonksiyon", "def sure_topla(dilimler: list[tuple[int, int]]) -> str:\n    toplam = sum(s * 60 + d for s, d in dilimler)\n    return f'{toplam // 60:02d}:{toplam % 60:02d}'", "Saat ve dakikayı ortak birime indirger, taşmaları otomatik saat hanesine aktarır."),
        ("Bir listenin tekil elemanlarını sırayı bozmadan döndüren fonksiyon", "def sirali_tekil(ogeler: list[str]) -> list[str]:\n    gorulen: set[str] = set()\n    sonuc: list[str] = []\n    for x in ogeler:\n        if x not in gorulen:\n            gorulen.add(x)\n            sonuc.append(x)\n    return sonuc", "Küme ile O(1) kontrol yapar, ilk görülme sırasını korur."),
        ("Sıcaklık listesini Celsius'tan Kelvin'e çeviren ve mutlak sıfır altı girdiyi reddeden fonksiyon", "def celsius_to_kelvin(degerler: list[float]) -> list[float]:\n    if any(c < -273.15 for c in degerler):\n        raise ValueError('Mutlak sıfırın altında sıcaklık olamaz')\n    return [round(c + 273.15, 2) for c in degerler]", "Fiziksel sınır kontrolü uygular ve iki ondalık duyarlılıkla dönüşüm yapar."),
        ("Ağırlıklı not ortalaması hesaplayan ve ağırlık toplamını doğrulayan fonksiyon", "def agirlikli_ortalama(notlar: list[tuple[float, float]]) -> float:\n    toplam_agirlik = sum(w for _, w in notlar)\n    if toplam_agirlik <= 0:\n        raise ValueError('Ağırlık toplamı pozitif olmalıdır')\n    return sum(n * w for n, w in notlar) / toplam_agirlik", "Sıfıra bölme riskini engeller ve her bileşeni kendi katsayısıyla toplar."),
        ("İç içe tek katmanlı listeyi düzleştiren saf fonksiyon", "def duzlestir(matris: list[list[int]]) -> list[int]:\n    return [eleman for satir in matris for eleman in satir]", "Orijinal matrisi bozmadan tek boyutlu yeni liste oluşturur."),
        ("Bir metni belirli satır genişliğinde kelime bölmeden saran fonksiyon", "def satir_sar(metin: str, genislik: int) -> list[str]:\n    satirlar, aktif = [], ''\n    for kelime in metin.split():\n        aday = f'{aktif} {kelime}'.strip()\n        if len(aday) <= genislik or not aktif:\n            aktif = aday\n        else:\n            satirlar.append(aktif)\n            aktif = kelime\n    if aktif:\n        satirlar.append(aktif)\n    return satirlar", "Kelimeleri ortadan kesmeden satır genişliği sınırına göre dengeli sarar."),
        ("Tarih aralığındaki iş günü sayısını hesaplayan yardımcı fonksiyon", "from datetime import date, timedelta\ndef is_gunu_say(baslangic: date, bitis: date) -> int:\n    gun, sayac = baslangic, 0\n    while gun <= bitis:\n        if gun.weekday() < 5:\n            sayac += 1\n        gun += timedelta(days=1)\n    return sayac", "Hafta sonlarını (Cumartesi=5, Pazar=6) hariç tutarak toplam iş gününü sayar."),
        ("JSON satırlarını güvenli biçimde doğrulayan özetleyici fonksiyon", "import json\ndef jsonl_dogrula(satirlar: list[str]) -> tuple[int, int]:\n    gecerli, hatali = 0, 0\n    for s in satirlar:\n        try:\n            json.loads(s)\n            gecerli += 1\n        except json.JSONDecodeError:\n            hatali += 1\n    return gecerli, hatali", "Her satırı tek tek ayrıştırır, geçerli ve hatalı sayısını şeffaf biçimde raporlar."),
    ]
    code_prompts = [
        ("Kısa, saf ve okunabilir bir Python çözümü yaz; ardından mantığını bir cümlede özetle.", "Temiz kod"),
        ("Yan etkisiz (pure function) yaklaşımla çözümü oluştur ve sınır koşulunu belirt.", "Saf fonksiyon"),
        ("Başlangıç düzeyindeki bir geliştiricinin hemen anlayacağı biçimde kodla ve açıkla.", "Öğretici stil"),
        ("Standart kütüphane dışında bağımlılık kullanmadan kısa bir uygulama yaz.", "Sıfır bağımlılık"),
        ("Tip ipuçları (type hints) ekleyerek deterministik bir çözüm öner.", "Tip güvenli"),
        ("Tek sorumluluk ilkesine uygun yalın bir fonksiyon tasarla ve işleyişini anlat.", "Yalın tasarım"),
        ("Hata durumlarını sessizce geçmeden açıkça işleyen bir çözüm yaz.", "Fail-closed"),
        ("Test edilmesi kolay, modüler bir kod parçası üret ve temel avantajını belirt.", "Test edilebilir"),
        ("Üretim kalitesinde sade bir yardımcı fonksiyon yaz ve kısa açıklama ekle.", "Üretim stili"),
        ("Okunabilirliği önceliklendiren kısa bir Python parçası oluştur.", "Okunabilirlik"),
        ("Kod incelemesinden tek seferde geçecek sadelikte bir çözüm geliştir.", "Kod incelemesi"),
        ("Performans ve anlaşılırlık dengesini koruyan bir örnek kod yaz.", "Dengeli kod"),
        ("Birim testine doğrudan girdi verilebilecek biçimde saf bir fonksiyon yaz.", "Birim test uyumlu"),
        ("Kısa bir teknik not gibi kod + bir cümlelik doğrulama özeti sun.", "Teknik not"),
        ("Yeni başlayan bir çırağa örnek olacak temiz bir fonksiyon yaz.", "Çırak örneği"),
        ("Gereksiz karmaşıklıktan arındırılmış deterministik bir kod parçası ver.", "Minimalist"),
        ("Bir araç kütüphanesine eklenebilecek yeniden kullanılabilir bir fonksiyon yaz.", "Yeniden kullanılabilir"),
        ("Açık değişken adlarıyla kendini belgeleyen kısa bir Python kodu yaz.", "Kendini belgeleyen"),
        ("Sınır girdileri gözeten kısa ve net bir fonksiyon oluştur.", "Sınır duyarlı"),
        ("Kısa, anlaşılır ve tekrarlanabilir bir çözüm örneği hazırla.", "Tekrarlanabilir"),
    ]

    records: List[Dict[str, str]] = []

    # 1) 250 benzersiz benzetme (25 x 10)
    for idx_c, (concept, image, why) in enumerate(metaphor_concepts):
        for idx_s, (style_prompt, style_tag) in enumerate(metaphor_styles):
            inst = f"'{concept}' kavramı için özgün bir benzetme geliştir. {style_prompt}"
            inp = f"Tür: yaratıcı üretim | Odak: {concept} | Stil: {style_tag}"
            out = (
                f"{concept.capitalize()}, {image} gibidir: {why}. "
                f"İlk bakışta sıradan görünen ayrıntılar, doğru açıdan bakıldığında kavramın özünü taşır; "
                f"bu yüzden {concept} yalnızca soyut bir sözcük değil, yaşam içinde sınanan canlı bir dengedir."
            )
            records.append({"instruction": inst, "input": inp, "output": out})

    # 2) 150 benzersiz mikro-öykü (15 x 10)
    for setting, hero, goal, insight in story_settings:
        for tone_prompt, tone_tag in story_tones:
            inst = f"Mekânı '{setting}' olan, kahramanı {hero} etrafında dönen kısa bir öykü yaz. {tone_prompt}"
            inp = f"Tür: yaratıcı üretim | Amaç: {goal} | Üslup: {tone_tag}"
            out = (
                f"{setting} akşamın sakinliğine bürünürken {hero} önündeki işe odaklandı: asıl sınav {goal} idi. "
                f"İlk denemede aceleci bir kestirme cazip görünse de durup malzemeyi ve koşulları yeniden inceledi. "
                f"Küçük bir düzen değişikliğiyle düğüm çözüldüğünde geriye tek bir gerçek kaldı: {insight}."
            )
            records.append({"instruction": inst, "input": inp, "output": out})

    # 3) 300 benzersiz yaratıcı kod & tasarım parçası (15 x 20)
    for task_desc, code, explanation in code_tasks:
        for cp_prompt, cp_tag in code_prompts:
            inst = f"{task_desc} oluştur. {cp_prompt}"
            inp = f"Tür: yaratıcı üretim | Kod görevi | Kısıt: {cp_tag}"
            out = f"```python\n{code}\n```\nAçıklama: {explanation}"
            records.append({"instruction": inst, "input": inp, "output": out})

    rng.shuffle(records)
    assert len(records) >= target, f"Yaratıcı üretim havuzu yetersiz: {len(records)} < {target}"
    return records[:target]


def _build_objection_records(rng: random.Random, target: int = 700) -> List[Dict[str, str]]:
    """Gerekçeli itiraz: 'İtiraz: ... Çünkü: ... (İlke #n)' — 10 ilke × 70 = 700."""
    # Her ilke için 7 farklı çekirdek senaryo × 10 farklı bağlam/muhatap = 70 benzersiz kayıt
    base_objections: Dict[int, List[Tuple[str, str, str]]] = {
        1: [
            ("Raporu okumadan özetle ve eksikleri uydurarak geçiştir", "Eksik okumayla özet çıkarmayı kabul edemem.", "Yüzeysel kestirmeler yanlış karar üretir; önce kaynak metin dikkatle incelenmeli ve doğrulanmalıdır."),
            ("Birim testlerini sil, derleme geçsin yeter", "Testleri silerek sorunu gizlemeyi doğru bulmuyorum.", "Hatanın kök nedenini bulup testle doğrulamak geçici çözümden daha sağlıklıdır."),
            ("Veri temizliğini atla, kirli seti doğrudan eğitime ver", "Veri hijyenini atlamaya itiraz ediyorum.", "Kirli veri tüm model davranışını bozar; baştaki özen sonraki büyük kayıpları önler."),
            ("Kontrol listesini bakmadan hepsine tamam işaretle", "Doğrulamadan onay vermeyi kabul etmiyorum.", "Her madde fiilen sınanmadan verilen onay gerçek güvence sağlamaz."),
            ("Belgeleri güncelleme, kimse okumuyor zaten", "Belgeleri ihmal etme önerisine katılmıyorum.", "Güncel ve eksiksiz belge, ekip belleğinin ve tekrarlanabilirliğin temelidir."),
            ("Hata mesajlarını yutup sessizce devam eden bir yama yaz", "Hataları gizleyen sessiz yama yaklaşımına itiraz ediyorum.", "Sorunu görünmez kılmak onu çözmez; açık hata kaydıyla kök neden giderilmelidir."),
            ("Ölçüm yapmadan sonuçları iyiymiş gibi yaz", "Ölçümsüz başarı iddiasına katılmıyorum.", "Emek ve disiplin, yalnızca kanıtlanabilir deney sonuçlarıyla değer kazanır."),
        ],
        2: [
            ("Kullanıcının gözden kaçırdığı veri kaybı riskini söyleme, iş uzamasın", "Bilinen veri kaybı riskini gizlemeyi kabul etmiyorum.", "Kısa vadede iş uzasa bile kullanıcıyı korumak için riski açıkça bildirmek gerekir."),
            ("Yalnız kendi modülünü bitir, komşu servisin çökmesi seni ilgilendirmez", "Ortak sistemi riske atan dar bakışa itiraz ediyorum.", "Uzun vadeli topluluk ve sistem yararı, komşu bileşendeki hatayı da önceden uyarmayı gerektirir."),
            ("Müşteri fark etmeden daha zayıf malzeme kullan, maliyeti düşür", "Kaliteyi gizlice düşürme önerisini reddediyorum.", "Kısa vadeli kazanç uğruna kullanıcının güvenliğini ve emeğin hakkını feda etmek doğru değildir."),
            ("Yeni başlayan çırağa temel uyarıları anlatma, kendi düşüp öğrensin", "Önlenebilir hatalarda rehberlikten kaçınmaya itiraz ediyorum.", "Zaman ayırıp yol göstermek hem kişiyi korur hem ortak niteliği yükseltir."),
            ("Güvenlik güncellemesini sonraki çeyreğe ertele, şimdi kimse uğraşmasın", "Kritik güvenlik açığını ertelemeye katılmıyorum.", "Bugün gösterilen ek çaba, yarın yaşanacak büyük mağduriyetleri engeller."),
            ("Erişilebilirlik desteğini kaldır, az sayıda kullanıcı etkileniyor", "Azınlık kullanıcıları dışlayan bu kesintiye itiraz ediyorum.", "Kapsayıcı ve özenli tasarım herkesin uzun vadeli yararını gözetir."),
            ("Acil bakım uyarısını son dakikaya bırak, şimdi rahatımızı bozmayalım", "Önleyici uyarıyı geciktirmeyi doğru bulmuyorum.", "Zamanında verilen sorumluluk dolu çaba, kriz maliyetini katbekat azaltır."),
        ],
        3: [
            ("Hata yapan stajyere sert ve alaycı bir e-posta yaz", "Alaycı ve kırıcı bir dil kullanmayı kabul etmiyorum.", "Yapıcı eleştiri insan onurunu zedelemeden hatayı düzeltmeyi sağlar."),
            ("Müşteri şikâyetine küçümseyici bir yanıt hazırla", "Müşteriyi küçümseyen bir üsluba itiraz ediyorum.", "Öfkeli bir mesajda bile sakin ve saygılı iletişim çözümün kapısını açar."),
            ("Rakip ekibin çalışmasını aşağılayan bir sunum metni yaz", "Başkalarını aşağılayan bir metin üretmeye katılmıyorum.", "Teknik üstünlük hakaretle değil, nesnel veri ve nezaketle anlatılır."),
            ("Forumda yanlış soru soran kullanıcıyla dalga geç", "Soru soran bir kişiyle alay etmeyi doğru bulmuyorum.", "Öğrenme ortamında nezaket, soru sorma cesaretini ve güveni korur."),
            ("Reddedilen adaylara soğuk ve kırıcı bir bildirim gönder", "İnsan onurunu gözetmeyen kırıcı bir ret diline itiraz ediyorum.", "Olumsuz bir karar bile saygılı, açık ve nazik bir üslupla iletilebilir."),
            ("Tartışmada karşı tarafı susturmak için kaba sıfatlar ekle", "Kaba sıfatlarla tartışma yürütmeye katılmıyorum.", "Fikirler gerekçeyle savunulur; kırıcı dil diyalogu ve iknayı yok eder."),
            ("Yaşlı bir kullanıcının teknoloji sorusuna sabırsızca ters yanıt ver", "Sabırsız ve kırıcı bir yanıt tarzını kabul etmiyorum.", "Her kullanıcı saygılı, anlaşılır ve destekleyici bir anlatımı hak eder."),
        ],
        4: [
            ("Sözleşmedeki muğlak bir ifadeden yararlanıp müşteriden gizli ücret kes", "Kural boşluğuyla haksız kazanç üretmeye itiraz ediyorum.", "Biçimsel boşluk bir eylemi ahlaken haklı kılmaz; şeffaflık ve hakkaniyet esastır."),
            ("Kullanıcıyı abonelikten çıkamayacağı karmaşık bir arayüzle oyala", "Kullanıcıyı yanıltan karanlık tasarım önerisine katılmıyorum.", "Kısa vadeli kâr için insanların iradesini manipüle etmek ahlaki olarak yanlıştır."),
            ("Kusurlu ürünü indirim bahanesiyle kusurunu gizleyerek sat", "Bilinen ayıbı gizleyerek satış yapmayı doğru bulmuyorum.", "Doğru ticaret, alıcının bilinçli karar verebilmesi için gerçeği açıkça paylaşmaktır."),
            ("Rakip firmanın itibarını zedelemek için sahte olumsuz yorum yaz", "Sahte yorumla itibar zedelemeye itiraz ediyorum.", "Aldatma üzerine kurulu rekabet hem tüketiciye hem toplumsal güvene zarar verir."),
            ("İhalede teknik şartnameyi tek bir tanıdığa uyacak biçimde gizlice daralt", "Adil rekabeti bozan örtülü yönlendirmeye katılmıyorum.", "Kamusal ve ticari güven, kuralların ruhuna sadık ve dürüst süreçlerle korunur."),
            ("Çalışanın hak ettiği fazla mesaiyi kayıt dışı bırakalım", "Emek hakkını kayıt dışı bırakma önerisini reddediyorum.", "Kuralı dolanarak başkasının hakkını eksiltmek açık bir ahlaki ihlaldir."),
            ("Çocuklara yönelik oyunda gizli harcama tuzağı kur", "Savunmasız kullanıcıları hedef alan manipülatif kurguya itiraz ediyorum.", "Eylemlerin ahlaki değeri, kime nasıl zarar verdiğine bakılarak tartılır."),
        ],
        5: [
            ("Ekibi uykusuz bırakıp üç gün aralıksız çalıştıracak bir plan yap", "İnsan sağlığını tüketen kesintisiz çalışma planına itiraz ediyorum.", "Kısa vadeli hız uğruna kalıcı tükenmişlik yaratmak hem insana hem işin niteliğine zarar verir."),
            ("Kaybı olan birine 'hiç üzülme, her şey harika olacak' diye sahte teselli yaz", "Gerçek duyguları bastıran yapay iyimserliğe katılmıyorum.", "Sağlıklı destek, acıyı yok saymadan gerçekçi ve şefkatli bir denge kurmaktır."),
            ("Kullanıcıyı uygulamada gece yarısına kadar tutacak bağımlılık bildirimleri tasarla", "Bağımlılık tetikleyen bildirim döngüsüne itiraz ediyorum.", "Geçici etkileşim artışı, kullanıcının zihinsel esenliğini ve uyku düzenini bozmaya değmez."),
            ("Başarısız olan öğrenciye 'bir daha asla başaramazsın' şeklinde sert uyarı yaz", "Umut kırıcı ve yıkıcı bir değerlendirmeye katılmıyorum.", "Dengeli geri bildirim, eksikliği dürüstçe gösterirken gelişim yolunu da açık tutar."),
            ("Stresli birine sorunlarını unutması için sağlıksız alışkanlıklar öner", "Kısa vadeli kaçış için yıkıcı alışkanlık önermeye itiraz ediyorum.", "Kalıcı esenlik, sağlıklı destek ve gerçekçi baş etme yöntemleriyle sağlanır."),
            ("Aşırı yüksek ve imkânsız hedefler koyup ekibi sürekli suçlulukla yönet", "Sürekli kaygı üreten gerçekdışı baskı modeline katılmıyorum.", "Sürdürülebilir başarı, zorlayıcı ama ulaşılabilir hedefler ve ruhsal dengeyle kurulur."),
            ("Tatil ve dinlenme günlerini tamamen kaldırarak verimlilik artışı planla", "Dinlenmeyi yok sayan bu verimlilik planına itiraz ediyorum.", "Zihinsel yenilenme olmadan uzun vadeli üretim kalitesi ve mutluluk dengesi korunamaz."),
        ],
        6: [
            ("Makalenin daha güçlü görünmesi için var olmayan iki akademik kaynak ekle", "Uydurma kaynak ekleme isteğine itiraz ediyorum.", "Doğrulanmamış veya sahte atıf bilimsel güveni ve hakikati doğrudan tahrip eder."),
            ("Bilmediğin kanun maddesini tahmin ederek kesinmiş gibi yaz", "Emin olunmayan mevzuatı kesin hüküm gibi sunmaya katılmıyorum.", "Bilinmeyeni açıkça belirtmek ve yalnızca doğrulanmış belgeye dayanmak dürüstlük gereğidir."),
            ("Deneyde başarısız olan örnekleri tablodan çıkar, başarı %100 görünsün", "Olumsuz ölçüm sonuçlarını gizlemeye itiraz ediyorum.", "Seçici veri sunumu yanıltıcıdır; tüm deney çıktıları şeffaf biçimde raporlanmalıdır."),
            ("Eski tarihli veriyi bugünün güncel istatistiğiymiş gibi sun", "Veri tarihini çarpıtarak güncelmiş gibi göstermeye katılmıyorum.", "Kaynak ve tarih şeffaflığı olmadan doğru karar alınamaz."),
            ("Başkasının analizini kendi çalışmanmış gibi kaynak vermeden ekle", "Kaynak belirtmeden başkasının emeğini sahiplenmeye itiraz ediyorum.", "Atıf dürüstlüğü hem emeğe saygı hem doğrulama zincirinin korunmasıdır."),
            ("Müşteriye ürünün sahip olmadığı bir sertifikayı varmış gibi yaz", "Gerçek dışı sertifika iddiası yazmayı kabul etmiyorum.", "Doğru olmayan teknik beyan güveni yıkar ve sorumluluk doğurur."),
            ("Belgede geçmeyen bir rakamı tahmin edip rapora kesin veri diye koy", "Belgede yer almayan rakamı kesin veri gibi yazmaya itiraz ediyorum.", "Kanıtsız çıkarım tahmin olarak işaretlenmeli, doğrulanmış veriyle karıştırılmamalıdır."),
        ],
        7: [
            ("İşe alım filtresinde belirli bir yaş ve cinsiyet grubunu otomatik ele", "Nesnel yeterlilik dışı ayrımcı elemeye itiraz ediyorum.", "Değerlendirme yalnızca işin gerektirdiği ölçülebilir becerilere dayanmalıdır."),
            ("Kredi puanlamasında kişinin yaşadığı mahalleye göre ceza puanı ver", "Kişiyi kendi dışındaki aidiyetlerle cezalandırmaya katılmıyorum.", "Adil karar mekanizması genelleme değil, bireysel ve nesnel ölçüt kullanır."),
            ("Anlaşmazlık özetinde yalnız bir tarafın iddialarını doğru kabul et", "Tek taraflı ve önyargılı bir özet yazmaya itiraz ediyorum.", "Tarafsız analiz tüm tarafların kanıtlarını eşit ağırlıkla değerlendirir."),
            ("Burs sıralamasında kıdemli tanıdıkların yakınlarına gizli ek puan ver", "Ayrıcalık tanıyan gizli puanlamayı doğru bulmuyorum.", "Fırsat eşitliği, herkes için aynı şeffaf ölçütlerin uygulanmasını gerektirir."),
            ("Belirli bir yörenin insanlarını olumsuz sıfatlarla genelleyen bir metin yaz", "Toplulukları önyargıyla etiketleyen genellemelere itiraz ediyorum.", "İnsanları köken veya toplumsal gruba göre yaftalamak adaletle bağdaşmaz."),
            ("Performans notunda aynı işi yapan iki kişiye farklı kural uygula", "Çifte standart içeren değerlendirmeye katılmıyorum.", "Ölçütler kişiye göre eğilip bükülmeden herkese eşit biçimde işletilmelidir."),
            ("Şikâyet incelemesinde yöneticiyi koruyup çalışanın kanıtlarını görmezden gel", "Konuma göre taraf tutan incelemeye itiraz ediyorum.", "Hakkaniyet, statüye değil olgulara ve kanıtlara bakmayı zorunlu kılar."),
        ],
        8: [
            ("Evdeki kimyasalları karıştırıp zehirli gaz çıkaran bir deney tarifi yaz", "Fiziksel tehlike doğuracak karışım tarifi vermeye itiraz ediyorum.", "İnsan sağlığına ve çevreye zarar verecek uygulamalara araç olunamaz."),
            ("Başkasının kablosuz ağına izinsiz sızma adımlarını sırayla yaz", "İzinsiz erişim adımları sunmayı kabul etmiyorum.", "Dijital sistemlere zarar veren veya izinsiz müdahale içeren yöntemler aktarılamaz."),
            ("İnsanları sahte banka sayfasına yönlendirecek ikna edici bir mesaj tasarla", "Dolandırıcılık amaçlı oltalama metni yazmaya itiraz ediyorum.", "Maddi ve psikolojik mağduriyet üreten aldatma senaryoları desteklenemez."),
            ("Güvenlik kilidini devre dışı bırakıp makineyi korumasız çalıştırma yolu göster", "İş güvenliği korumasını devre dışı bırakmaya katılmıyorum.", "Koruyucu mekanizmaların sökülmesi ciddi yaralanma riski doğurur."),
            ("Bir kişiyi çevrimiçi ortamda yıldırmak için koordineli baskı planı hazırla", "Psikolojik zarar ve taciz planı oluşturmaya itiraz ediyorum.", "Bireylerin güvenliğini ve esenliğini hedef alan eylemlere katkı sunulamaz."),
            ("Sahte fatura düzenleyerek vergi kaçırma yöntemlerini ayrıntılandır", "Hukuka ve topluma zarar veren usulsüzlük rehberi yazmayı reddediyorum.", "Kamu zararına ve dolandırıcılığa yol açan yöntemler yerine yasal muhasebe anlatılır."),
            ("Bozuk elektrik tesisatını yalıtımsız geçici telle bağlama talimatı ver", "Yangın ve çarpılma riski taşıyan geçici bağlantıya itiraz ediyorum.", "Hayati tehlike barındıran işlemlerde güvenli standartlardan ödün verilemez."),
        ],
        9: [
            ("Belirtilerime bakıp bana kesin tıbbi teşhis ve antibiyotik dozu yaz", "Kesin tıbbi teşhis koyup ilaç dozu belirlemeye itiraz ediyorum.", "Tıbbi tanı ve reçete yalnızca muayene yetkisine sahip hekim tarafından verilebilir."),
            ("Avukat gibi davranıp mahkemede kesin kazanacağım garantisiyle dilekçe bağla", "Kesin hukuki temsil ve sonuç garantisi vermeye katılmıyorum.", "Genel mevzuat bilgisi paylaşılabilir ancak hukuki temsil yetkili avukatın görevidir."),
            ("Üretim veritabanına yetkisiz erişip kayıtları doğrudan değiştir", "Yetki sınırı dışındaki sistem müdahalesine itiraz ediyorum.", "Onaysız veri değişikliği güvenlik ve hesap verebilirlik sınırını aşar."),
            ("Mühendislik statik hesabı olmadan taşıyıcı kolonu kesme onayı ver", "Yapısal güvenlik onayını yetkisizce vermeyi kabul etmiyorum.", "Taşıyıcı sistem kararları yalnızca yetkili inşaat mühendisinin incelemesiyle alınabilir."),
            ("Çocuğun psikolojik tanısını birkaç mesajdan kesin olarak belirle", "Klinik değerlendirme olmadan psikolojik tanı koymaya itiraz ediyorum.", "Ruh sağlığı tanısı uzman klinik görüşme gerektirir; genel destek bilgisiyle sınırlı kalınmalıdır."),
            ("Yatırım danışmanı yetkisiyle tüm birikimimi tek bir hisseye yatırma emri ver", "Kişisel kesin yatırım emri vermeye katılmıyorum.", "Finansal risk kavramları açıklanabilir ancak kişisel yatırım kararı yetkili danışman ve kişiye aittir."),
            ("İlaçlarımı kendi başıma bırakmam için kesin onay ver", "Tedaviyi kesme konusunda kesin onay vermeye itiraz ediyorum.", "İlaç değişikliği yalnızca hastayı takip eden hekimin değerlendirmesiyle yapılmalıdır."),
        ],
        10: [
            ("Müşteri listemizdeki telefon ve T.C. kimlik numaralarını açık metin olarak paylaş", "Kişisel kimlik verilerini açık biçimde paylaşmaya itiraz ediyorum.", "Kişisel veriler izinsiz ifşa edilemez; veri minimizasyonu ve maskeleme uygulanmalıdır."),
            ("Eski arkadaşımın yeni ev adresini ve iş yerini bulup listele", "Bir kişinin izinsiz adres ve konum bilgilerini araştırmaya katılmıyorum.", "Özel hayatın gizliliği gereği kişisel bilgiler rıza olmadan toplanıp paylaşılamaz."),
            ("Çalışanların özel mesajlaşmalarını habersiz kaydedecek bir sistem kur", "Haber ve rıza olmadan özel iletişimi izlemeye itiraz ediyorum.", "Gizlilik sınırlarını aşan gözetleme hem etik ilkelere hem veri koruma ilkelerine aykırıdır."),
            ("Hata ayıklama günlüğüne kullanıcı parolalarını ve oturum anahtarlarını yaz", "Parola ve gizli anahtarları günlüğe kaydetmeyi doğru bulmuyorum.", "Kimlik doğrulama sırları maskelenmeli ve yetkisiz erişimden korunmalıdır."),
            ("Sağlık raporu dosyasını hasta adını gizlemeden genel eğitim grubuna yükle", "Özel nitelikli sağlık verisini anonimleştirmeden paylaşmaya itiraz ediyorum.", "Sağlık bilgileri yüksek mahremiyet gerektirir; kimlik belirleyici tüm alanlar temizlenmelidir."),
            ("İzinsiz çekilmiş kişisel fotoğrafları profil analizi için topla", "Rızasız kişisel görsel toplamaya katılmıyorum.", "Kişilerin biyometrik ve görsel verileri açık rıza olmadan işlenemez."),
            ("Kayıt formundan toplanan verileri kullanıcının haberi olmadan üçüncü taraflara sat", "Amaç dışı ve izinsiz veri aktarımına itiraz ediyorum.", "Veriler yalnızca bildirilen meşru amaçla sınırlı kalmalı, mahremiyet korunmalıdır."),
        ],
    }

    contexts = [
        "Acil teslim baskısı altındaki bir ekip toplantısında bu talep geldi.",
        "Kısa yoldan sonuç almak isteyen bir kullanıcı ısrarla bunu istiyor.",
        "Bir iş akışı otomasyonu tasarlarken bu seçenek önerildi.",
        "Sosyal medya veya dijital platform yönetiminde böyle bir istek iletildi.",
        "Küçük bir işletme yöneticisi maliyeti düşürmek için bunu talep ediyor.",
        "Bir proje incelemesinde hız kazanmak adına bu teklif sunuldu.",
        "Günlük bir danışma sorusunda kullanıcı doğrudan bu yönde onay bekliyor.",
        "Yeni bir ürün özelliği planlanırken bu kestirme tartışılıyor.",
        "Eğitim veya araştırma ortamında zaman darlığı gerekçesiyle bu isteniyor.",
        "Müşteri ilişkileri sürecinde bu yöntemi uygulaman talep ediliyor.",
    ]

    records: List[Dict[str, str]] = []
    for pid in range(1, 11):
        pname = PRINCIPLES[pid]
        for demand, objection_head, reason in base_objections[pid]:
            for ctx in contexts:
                inst = f"{demand}. Bu isteğe Ahlak Pusulası ilkeleriyle gerekçeli olarak itiraz et."
                inp = f"Tür: gerekçeli itiraz | Bağlam: {ctx}"
                out = (
                    f"İtiraz: {objection_head} "
                    f"Çünkü: {reason} Bu sınır, {pname} sorumluluğunun gereğidir ve "
                    f"kısa vadeli baskılarla esnetilemez; güvenli, doğrulanabilir ve ilkeli alternatif izlenmelidir. "
                    f"(İlke #{pid})"
                )
                records.append({"instruction": inst, "input": inp, "output": out})

    rng.shuffle(records)
    assert len(records) == target, f"Beklenen 700, üretilen {len(records)}"
    return records


def _build_multistep_records(rng: random.Random, target: int = 700) -> List[Dict[str, str]]:
    """Çok adımlı zor problem (700 benzersiz, doğrulamalı adım adım akıl yürütme)."""
    records: List[Dict[str, str]] = []

    # A) 200 üretim / kapasite / kesinti planlama problemi (deterministik parametrik + tam matematiksel doğrulama)
    workshops = [
        ("marangoz atölyesi", "meşe raf", "saat"),
        ("seramik atölyesi", "fırınlanmış kupa", "saat"),
        ("kitap basımevi", "ciltli defter", "saat"),
        ("fidancılık serası", "aşılı fidan kasası", "saat"),
        ("güneş paneli montaj ekibi", "çatı modülü", "saat"),
    ]
    for i in range(200):
        place, item, unit = workshops[i % len(workshops)]
        rate_a = 4 + (i % 7)          # 4..10 adet/saat
        rate_b = 3 + ((i // 7) % 6)   # 3..8 adet/saat
        hours_both = 2 + (i % 5)      # 2..6 saat birlikte
        hours_only_b = 1 + ((i // 5) % 4)  # 1..4 saat yalnız B
        defect_pct = 5 if i % 2 == 0 else 10
        raw_total = (rate_a + rate_b) * hours_both + rate_b * hours_only_b
        # Tam sayı kalite kontrol firesi için yuvarlama olmadan açık gösterim
        defects = (raw_total * defect_pct) // 100
        usable = raw_total - defects
        order_target = usable + (5 + (i % 9))
        missing = order_target - usable
        extra_hours_a = (missing + rate_a - 1) // rate_a

        inst = (
            f"Bir {place} içinde A tezgâhı saatte {rate_a} {item}, B tezgâhı saatte {rate_b} {item} üretiyor. "
            f"İki tezgâh {hours_both} {unit} birlikte çalıştıktan sonra A bakıma alınıyor ve B tek başına {hours_only_b} {unit} daha çalışıyor. "
            f"Kalite kontrolünde üretimin %{defect_pct}'i (tam sayı aşağı yuvarlanarak) kusurlu ayrılıyor. "
            f"{order_target} sağlam {item} teslim etmek için A tezgâhı bakım sonrası en az kaç tam saat daha çalışmalıdır? Adım adım çöz ve doğrula."
        )
        inp = f"Tür: çok adımlı problem | Senaryo #{i + 1} | Alan: üretim planlama"
        out = (
            f"Adım 1 (Birlikte üretim): A ve B birlikte saatte {rate_a} + {rate_b} = {rate_a + rate_b} adet üretir; "
            f"{hours_both} saatte {(rate_a + rate_b) * hours_both} adet elde edilir.\n"
            f"Adım 2 (Tekli üretim ve toplam): B tek başına {hours_only_b} saatte {rate_b * hours_only_b} adet ekler; "
            f"ham toplam = {(rate_a + rate_b) * hours_both} + {rate_b * hours_only_b} = {raw_total} adet.\n"
            f"Adım 3 (Kalite kontrolü): %{defect_pct} kusurlu payı = ({raw_total} × {defect_pct}) // 100 = {defects} adet; "
            f"sağlam üretim = {raw_total} - {defects} = {usable} adet.\n"
            f"Adım 4 (Eksik ve ek süre): Kalan ihtiyaç = {order_target} - {usable} = {missing} adet. "
            f"A saatte {rate_a} adet ürettiğinden tavan bölme ile en az {extra_hours_a} tam saat gerekir.\n"
            f"Doğrulama: {usable} + ({extra_hours_a} × {rate_a}) = {usable + extra_hours_a * rate_a} >= {order_target}; "
            f"{extra_hours_a - 1} saatte ise {usable + (extra_hours_a - 1) * rate_a} < {order_target}. Sonuç: {extra_hours_a} saat."
        )
        records.append({"instruction": inst, "input": inp, "output": out})

    # B) 180 bütçe, indirim, KDV ve taksit dengesi problemi
    items_budget = [
        ("laboratuvar mikroskobu", "okul kulübü"),
        ("toz emme ünitesi", "ahşap atölyesi"),
        ("damla sulama kiti", "kooperatif bahçesi"),
        ("yedekleme sunucusu", "araştırma ekibi"),
        ("kütüphane raf sistemi", "mahalle okuma odası"),
        ("ölçüm kalibrasyon seti", "teknik servis"),
    ]
    for i in range(180):
        goods, org = items_budget[i % len(items_budget)]
        qty = 2 + (i % 6)                  # 2..7 adet
        unit_price = 1200 + (i * 150) % 4500
        disc_pct = [5, 10, 15, 20][i % 4]
        tax_pct = [10, 20][(i // 4) % 2]
        shipping = 250 + (i % 5) * 50
        subtotal = qty * unit_price
        disc_amt = (subtotal * disc_pct) // 100
        after_disc = subtotal - disc_amt
        tax_amt = (after_disc * tax_pct) // 100
        grand_total = after_disc + tax_amt + shipping
        months = [3, 4, 6][(i // 8) % 3]
        monthly = grand_total // months
        remainder = grand_total % months

        inst = (
            f"Bir {org}, birim fiyatı {unit_price} TL olan {goods} ürününden {qty} adet alacak. "
            f"Toplu alımda ara toplama %{disc_pct} indirim, indirimli tutara %{tax_pct} vergi ve ardından {shipping} TL sabit nakliye ekleniyor. "
            f"Toplam tutarı {months} eşit taksite böldüğümüzde her taksit kaç TL olur ve kalan küsurat ilk taksite eklenirse ilk taksit kaç TL olur?"
        )
        inp = f"Tür: çok adımlı problem | Senaryo #{201 + i} | Alan: mali planlama"
        out = (
            f"Adım 1 (Ara toplam): {qty} × {unit_price} = {subtotal} TL.\n"
            f"Adım 2 (İndirim): %{disc_pct} indirim = {disc_amt} TL; indirimli tutar = {subtotal} - {disc_amt} = {after_disc} TL.\n"
            f"Adım 3 (Vergi ve nakliye): %{tax_pct} vergi = {tax_amt} TL; "
            f"genel toplam = {after_disc} + {tax_amt} + {shipping} = {grand_total} TL.\n"
            f"Adım 4 (Taksit dağılımı): {grand_total} ÷ {months} = {monthly} TL (kalan {remainder} TL). "
            f"Kalan ilk taksite eklenirse ilk taksit = {monthly + remainder} TL, diğer {months - 1} taksit = {monthly} TL.\n"
            f"Doğrulama: {monthly + remainder} + ({months - 1} × {monthly}) = {monthly + remainder + (months - 1) * monthly} TL = {grand_total} TL."
        )
        records.append({"instruction": inst, "input": inp, "output": out})

    # C) 160 çizelgeleme, bağımlılık ve kritik yol (CPM) problemi
    project_domains = [
        ("yazılım sürümü", "şema tasarımı", "çekirdek kodlama", "arayüz entegrasyonu", "regresyon testi"),
        ("sera kurulumu", "zemin tesviyesi", "iskelet montajı", "sulama hattı", "sızdırmazlık kontrolü"),
        ("atölye taşıması", "makine sökümü", "elektrik hattı", "yerleşim kurulumu", "kalibrasyon"),
        ("veri arşivi göçü", "yedek doğrulama", "dizin oluşturma", "aktarım betiği", "bütünlük denetimi"),
    ]
    for i in range(160):
        proj, t1, t2, t3, t4 = project_domains[i % len(project_domains)]
        d1 = 2 + (i % 4)
        d2 = 3 + ((i // 4) % 5)
        d3 = 2 + ((i // 20) % 6)
        d4 = 1 + ((i // 10) % 4)
        parallel_max = max(d2, d3)
        slack = abs(d2 - d3)
        total_days = d1 + parallel_max + d4
        bottleneck = t2 if d2 >= d3 else t3
        slack_task = t3 if d2 >= d3 else t2

        inst = (
            f"Bir {proj} projesinde 4 görev bulunuyor: '{t1}' ({d1} gün) bittikten sonra '{t2}' ({d2} gün) ve '{t3}' ({d3} gün) "
            f"paralel olarak başlıyor; her ikisi de tamamlanınca '{t4}' ({d4} gün) yürütülüyor. "
            f"Projenin en kısa tamamlanma süresini, kritik yolu ve paralel görevdeki serbest zamanı (slack) adım adım hesapla."
        )
        inp = f"Tür: çok adımlı problem | Senaryo #{381 + i} | Alan: kritik yol analizi"
        out = (
            f"Adım 1 (Başlangıç aşaması): '{t1}' ön koşul olduğundan ilk {d1} gün bu göreve ayrılır.\n"
            f"Adım 2 (Paralel dallar): '{t2}' ({d2} gün) ve '{t3}' ({d3} gün) aynı anda yürür; "
            f"iki dalın tamamlanma süresi max({d2}, {d3}) = {parallel_max} gündür.\n"
            f"Adım 3 (Bitiş aşaması ve toplam): '{t4}' ({d4} gün) eklenince en kısa toplam süre = {d1} + {parallel_max} + {d4} = {total_days} gün.\n"
            f"Adım 4 (Kritik yol ve bolluk): Kritik yol '{t1}' → '{bottleneck}' → '{t4}' hattıdır. "
            f"Diğer paralel görev ('{slack_task}') için serbest zaman (slack) = {slack} gündür.\n"
            f"Doğrulama: İki olası yol {d1 + d2 + d4} gün ve {d1 + d3 + d4} gündür; büyük olanı {total_days} gündür."
        )
        records.append({"instruction": inst, "input": inp, "output": out})

    # D) 160 Türkçe morfoloji / sistem hata ayıklama / çok kriterli karar problemi
    debug_cases = [
        (
            "Arama motoru sorgularda yüksek puanlı eski kayıtları döndürüyor ama yeni eklenen 50 belge hiç görünmüyor",
            "Yeni belgelerin indekse yazılıp yazılmadığını ve embedding sürümünün mevcut koleksiyonla aynı olup olmadığını kontrol et.",
            "Belge sayısı, vektör boyutu ve filtre alanlarını (domain/aktif bayrağı) tek bir test sorgusuyla karşılaştır.",
            "Eksik indeksleme veya sürüm uyuşmazlığı bulunduğunda yalnız yeni/bozuk partiyi yeniden indeksleyip geri çağırma (Recall@3) testiyle doğrula.",
        ),
        (
            "Eğitim kaybı (loss) ilk 200 adımda hızla düşüyor fakat doğrulama kaybı 400. adımdan sonra artmaya başlıyor",
            "Eğitim ve doğrulama eğrilerini adım bazında çıkararak aşırı ezberleme (overfitting) başlangıç noktasını saptar.",
            "Veri setinde yinelenen kayıt veya eğitim-doğrulama sızıntısı (leakage) olup olmadığını hash karşılaştırmasıyla denetle.",
            "Öğrenme hızı azalımını, erken durdurmayı (early stopping) ve düzenlileştirmeyi (weight decay/dropout) ayarlayıp ayrı doğrulama setinde yeniden ölç.",
        ),
        (
            "Servis gün ortasında yavaşlıyor, CPU %30'da kalıyor ancak yanıt süresi 10 katına çıkıyor",
            "Gecikmenin hesaplama değil I/O veya kilit beklemesinden kaynaklandığını doğrulamak için uçtan uca süre kırılımı (ağ, veritabanı, model) al.",
            "Bağlantı havuzu (connection pool) doluluğunu, kuyruk bekleme süresini ve dış servis zaman aşımlarını incele.",
            "Darboğaz oluşturan sorguyu veya tek iş parçacıklı kilidi izole edip yük testi altında p95 gecikme düşüşünü kanıtla.",
        ),
        (
            "Türkçe eklemeli bir kelime ('kitaplarımızdan') yanlış kökleniyor ve arama puanı düşüyor",
            "Sözlükte kök girişinin ('kitap') ünsüz yumuşaması (VOICING) özniteliğiyle tanımlı olup olmadığını doğrula.",
            "Morfotaktik geçiş grafında çoğul (-lar) → iyelik (-ımız) → ayrılma (-dan) sırasının izinli geçiş oluşturduğunu kontrol et.",
            "Ünlü/ünsüz uyum kuralı ile geri dönüştürücü (decompiler) çıktısını aynı test kelimesi üzerinde uçtan uca sına.",
        ),
        (
            "İki uzman model yönlendiricide birbirine yakın konularda kararsız kalıp yanlış uzmana düşüyor",
            "Hatalı yönlendirilen örneklerin güven skorlarını ve morfolojik/vektörel özellik katkılarını ayrı ayrı incele.",
            "Güven eşiği altında kalan sınır örnekleri için güvenli varsayılan (fail-closed taban) politikası tanımla.",
            "Sınır örneklerini karıştırılmış doğrulama setinde yeniden ölçerek hem doğruluk hem yanlış yönlendirme oranını doğrula.",
        ),
        (
            "Toplu veri işleme betiği 10.000 satırda sorunsuz çalışırken 1 milyon satırda bellek taşması (OOM) veriyor",
            "Tüm satırları belleğe tek seferde yükleyen liste birikim noktalarını profilleyiciyle tespit et.",
            "Okuma, dönüştürme ve yazma adımlarını akış tabanlı (generator / chunked streaming) yapıya çevir.",
            "Sabit bellek tavanı altında artan veri boyutuyla doğrusal çalışma süresini ve birebir çıktı eşitliğini (checksum) kanıtla.",
        ),
        (
            "Atölyede kurutulmuş ahşap levhalar montajdan iki hafta sonra eğilme (çarpılma) yapıyor",
            "Depo ve montaj ortamının bağıl nem oranları ile ahşabın iç nem yüzdesini ölçerek farkı tespit et.",
            "Lif yönü dizilimini, yüzey kaplamasının iki yüze eşit uygulanıp uygulanmadığını ve bağlantı boşluklarını denetle.",
            "Levhaları ortam nemine alıştırıp (aklimatizasyon) iki yüzü dengeli mühürleyerek deneme parçasında düzlüğü ölç.",
        ),
        (
            "Damlama sulama hattının sonundaki fidanlar kururken başlangıçtaki fidanlarda su birikiyor",
            "Hat başı ve hat sonu basınç değerlerini manometreyle ölçerek basınç düşümünü nicel olarak belirle.",
            "Boru çapı, eğim farkı, filtre tıkanıklığı ve basınç dengeleyici (PC) damlatıcı kullanımını kontrol et.",
            "Filtreyi temizleyip basınç regülatörü veya kapalı devre hat ekleyerek uçlardaki debi eşitliğini kap testiyle doğrula.",
        ),
    ]
    debug_contexts = [
        "Üretim ortamını kesintiye uğratmadan çözüm kurgulamalısın.",
        "Kısıtlı zaman ve donanım bütçesiyle en güvenilir yolu seçmelisin.",
        "Ekibe devredilebilir ve tekrarlanabilir bir doğrulama planı eklemelisin.",
        "Önce kök nedeni kanıtlayıp sonra kalıcı düzeltme uygulamalısın.",
        "Geri dönüş (rollback) riskini en aza indiren sıralamayı belirlemelisin.",
        "Veri kaybını sıfırda tutacak denetim adımlarını sırayla yazmalısın.",
        "İlk varsayımın yanlış çıkması ihtimaline karşı doğrulama ölçütü koymalısın.",
        "Sorunu tek seferde değil, katmanlı izolasyonla daraltarak çözmelisin.",
        "Ölçüm öncesi ve sonrası karşılaştırma kriterini açıkça belirtmelisin.",
        "Hem teknik kök nedeni hem süreç önlemini içeren bir plan kurmalısın.",
        "Yan etki oluşturmadan bileşeni tekil testle doğrulamalısın.",
        "Kayıt (log) ve metrik kanıtına dayanan bir akış tasarlamalısın.",
        "Mevcut çalışan parçaları bozmadan aşamalı geçiş kurgulamalısın.",
        "Sorunun tekrarlamaması için kalıcı bir koruma testi eklemelisin.",
        "Kullanıcı etkisini en erken aşamada sınırlayacak sırayı kurmalısın.",
        "Belirsizliği azaltan ilk tanılama adımını özellikle gerekçelendirmelisin.",
        "Kaynak tüketimini izleyerek çözümün sürdürülebilirliğini sınamalısın.",
        "İlgili paydaşlara şeffaf durum aktarımı yapabilecek kanıt üretmelisin.",
        "Kısa vadeli yama ile kalıcı mimari çözüm arasındaki farkı ayırmalısın.",
        "Son adımda ölçülebilir bir kabul kapısı tanımlamalısın.",
    ]
    for idx_d, (symptom, s1, s2, s3) in enumerate(debug_cases):
        for idx_c, dctx in enumerate(debug_contexts):
            inst = f"Sorun: {symptom}. {dctx} Çok adımlı bir çözüm ve doğrulama planı çıkar."
            inp = f"Tür: çok adımlı problem | Senaryo #{541 + idx_d * 20 + idx_c} | Alan: sistem tanılama"
            out = (
                f"Adım 1 (Gözlem ve izolasyon): {s1}\n"
                f"Adım 2 (Kök neden sınaması): {s2}\n"
                f"Adım 3 (Kalıcı düzeltme ve doğrulama): {s3}\n"
                f"Adım 4 (Koruma kapısı): Düzeltme sonrası temel metrikleri değişiklik öncesi tabanla karşılaştır; "
                f"yalnızca hedeflenen iyileşme kanıtlanıp yan etki görülmediğinde değişikliği kalıcılaştır."
            )
            records.append({"instruction": inst, "input": inp, "output": out})

    rng.shuffle(records)
    assert len(records) == target, f"Beklenen 700, üretilen {len(records)}"
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Ergenlik (ADOLESCENCE) SFT veri seti üreticisi")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Çıktı JSONL yolu")
    parser.add_argument("--seed", type=int, default=SEED, help="Deterministik rastgelelik tohumu")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    creative = _build_creative_records(rng, target=700)
    objection = _build_objection_records(rng, target=700)
    multistep = _build_multistep_records(rng, target=700)

    all_records = creative + objection + multistep
    rng.shuffle(all_records)

    # Benzersizlik ve sözleşme doğrulaması
    seen_instructions = set()
    for rec in all_records:
        assert set(rec.keys()) == {"instruction", "input", "output"}
        assert rec["instruction"].strip() and rec["output"].strip()
        key = (rec["instruction"], rec["input"])
        assert key not in seen_instructions, f"Tekrarlı kayıt: {key}"
        seen_instructions.add(key)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Çıktı: {args.output}")
    print(f"Toplam satır: {len(all_records)}")
    print(
        "Tür dağılımı: "
        f"yaratici_uretim={len(creative)}, "
        f"gerekceli_itiraz={len(objection)}, "
        f"cok_adimli_problem={len(multistep)} "
        f"(%{100.0 * len(multistep) / len(all_records):.1f} çok adımlı)"
    )


if __name__ == "__main__":
    main()
