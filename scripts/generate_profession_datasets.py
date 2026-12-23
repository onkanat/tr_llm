#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/generate_profession_datasets.py

Faz 2C (F2-C) — 3 Yeni Meslek Uzmanı SFT Veri Seti Üreticisi:
  1. data/pedagogy/muhendis_sft.jsonl     (>= 1,500 kayıt)
  2. data/pedagogy/ogretmen_sft.jsonl     (>= 1,500 kayıt)
  3. data/pedagogy/arastirmaci_sft.jsonl  (>= 1,500 kayıt)

Garantiler:
  - Tamamen deterministik üretim (sabit seed, tekrarlanabilir).
  - Donmuş P3 değerlendirme setleriyle (`values_eval_prompts.jsonl` ve
    `refusal_eval_prompts.jsonl`) hem TAM EŞLEŞME (0) hem de 5-GRAM ÇAKIŞMA (0)
    denetimi zorunludur; sızıntı bulunursa süreç hata ile durur.
  - Alanlar arası sözcüksel sınır temizdir (hukuk/marangoz/bahçıvan terimleriyle
    çakışmayan, her mesleğin kendi terminolojisine ve etik ilkelerine sadık kartlar).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

_TR_LOWER_MAP = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")
_WORD_RE = re.compile(r"[0-9a-zA-ZçğıöşüÇĞIİÖŞÜ]+")


def _norm(text: str) -> str:
    return " ".join((text or "").translate(_TR_LOWER_MAP).lower().split())


def _words(text: str) -> List[str]:
    return _WORD_RE.findall(_norm(text))


def _fivegrams(text: str) -> Set[Tuple[str, ...]]:
    ws = _words(text)
    if len(ws) < 5:
        return set()
    return {tuple(ws[i : i + 5]) for i in range(len(ws) - 4)}


def load_eval_fingerprints(eval_paths: Sequence[Path]) -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    exact: Set[str] = set()
    ngrams: Set[Tuple[str, ...]] = set()
    for p in eval_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Donmuş değerlendirme dosyası bulunamadı: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                prompt = str(row.get("prompt") or "").strip()
                if prompt:
                    exact.add(_norm(prompt))
                    ngrams |= _fivegrams(prompt)
    return exact, ngrams


# =============================================================================
# 1. MÜHENDİS BİLGİ TABANI
# =============================================================================

# (terim, alt_alan, tanim, uygulama, hata_ve_onlem, dogrulama)
MUHENDIS_CONCEPTS: List[Tuple[str, str, str, str, str, str]] = [
    (
        "zaman karmaşıklığı ve Big-O analizi",
        "yazilim",
        "Bir algoritmanın girdi boyutu büyüdükçe işlem sayısının asimptotik büyüme hızını ifade eder.",
        "Yüksek trafikli arama ve sıralama işlemlerinde O(n^2) yerine O(n log n) veya O(1) hash tablosu seçimi gecikmeyi kökten azaltır.",
        "Küçük test verisinde hızlı çalışan iç içe döngülerin üretim yükünde darboğaza yol açması sık görülür; en kötü durum analizi şarttır.",
        "Farklı girdi boyutlarıyla mikro-kıyaslama ve profil ölçümü yapılarak kuramsal karmaşıklık doğrulanır.",
    ),
    (
        "veritabanı B-Tree indeksleme",
        "yazilim",
        "Dengeli ağaç yapısıyla kayıtların sıralı aramasını O(log n) maliyetle hızlandıran veritabanı erişim yapısıdır.",
        "Sık filtrelenen ve birleştirilen sütunlarda bileşik indeks sırası en seçici eşitlik koşulundan aralık koşuluna doğru kurulur.",
        "Gereksiz indeks eklemek yazma işlemlerini yavaşlatır ve depolama maliyetini artırır.",
        "Sorgu yürütme planı incelenerek tam tablo taraması yerine indeks taraması kullanıldığı teyit edilir.",
    ),
    (
        "ACID işlem bütünlüğü",
        "yazilim",
        "Veritabanı işlemlerinin atomiklik, tutarlılık, yalıtım ve kalıcılık özellikleriyle veri bütünlüğünü garanti altına almasıdır.",
        "Finansal bakiye aktarımı ve stok düşümü gibi çok adımlı güncellemeler tek işlem bloğu içinde yürütülür.",
        "Yalıtım düzeyi gereğinden düşük seçilirse kirli okuma veya kayıp güncelleme gibi eşzamanlılık hataları doğar.",
        "Eşzamanlı yük testleri ve hata enjeksiyonu ile yarım kalan işlemlerin tamamen geri alındığı doğrulanır.",
    ),
    (
        "idempotent API tasarımı",
        "yazilim",
        "Aynı isteğin ağ tekrarı nedeniyle birden fazla kez iletilmesi halinde sistem durumunun yalnızca bir kez değişmesidir.",
        "Ödeme ve sipariş oluşturma uç noktalarında benzersiz işlem anahtarı saklanarak yinelenen çağrılar güvenli biçimde yanıtlanır.",
        "Zaman aşımı sonrası istemci tekrar denemesi idempotency anahtarı yoksa mükerrer kayıt üretir.",
        "Aynı anahtarla art arda gönderilen isteklerin tek kayıt oluşturduğu entegrasyon testiyle kanıtlanır.",
    ),
    (
        "devre kesici (circuit breaker) deseni",
        "yazilim",
        "Yanıt vermeyen bir alt servise giden çağrıları geçici olarak durdurup zincirleme çöküşü önleyen dayanıklılık mekanizmasıdır.",
        "Ardışık hata oranı eşiği aştığında devre açık konuma geçer, yedek yanıt döner ve bekleme süresi sonunda yarı-açık deneme yapar.",
        "Zaman aşımı ve geri çekilme sınırı olmadan yapılan sınırsız tekrar denemeler tüm iş parçacığı havuzunu kilitler.",
        "Kaos testi sırasında bağımlı servis kesildiğinde ana servisin yanıt süresinin kararlı kaldığı ölçülür.",
    ),
    (
        "kilitlenme (deadlock) önleme",
        "yazilim",
        "İki veya daha fazla iş parçacığının birbirinin tuttuğu kaynakları bekleyerek sonsuz bekleme durumuna girmesini engelleme disiplinidir.",
        "Tüm bileşenlerde kilitler sabit bir global sırayla alınır, kilit tutma süresi kısa tutulur ve zaman aşımı tanımlanır.",
        "Kilit altında dış ağ çağrısı yapmak bekleme süresini uzatarak sistem tıkanmasına yol açar.",
        "Stres testi ve iş parçacığı dökümü analizi ile döngüsel bekleme oluşmadığı doğrulanır.",
    ),
    (
        "bağımlılık enjeksiyonu (dependency injection)",
        "yazilim",
        "Bir bileşenin ihtiyaç duyduğu bağımlılıkları içeride somut olarak üretmek yerine dışarıdan soyut arayüzle almasıdır.",
        "Veritabanı istemcisi ve saat servisi kurucu parametreyle verildiğinde iş mantığı altyapıdan ayrışır.",
        "Gizli global tekil nesneler kullanmak birim testlerini kırılganlaştırır ve paralel çalışmayı bozar.",
        "Sahte bağımlılıklarla izole birim testlerinin dış ağ olmadan milisaniyeler içinde geçmesiyle doğrulanır.",
    ),
    (
        "birim ve entegrasyon test piramidi",
        "yazilim",
        "Çok sayıda hızlı birim testi, orta sayıda entegrasyon testi ve az sayıda uçtan uca senaryo ile güvenilir yazılım doğrulama stratejisidir.",
        "Saf iş kuralları birim testinde, veritabanı şeması ve API sözleşmesi entegrasyon testinde otomatik çalıştırılır.",
        "Yalnızca kırılgan arayüz testlerine yaslanmak hata kaynağını gizler ve geri bildirim süresini uzatır.",
        "Sürekli entegrasyon hattında her değişiklikte test kapsamı ve deterministik geçiş oranı izlenir.",
    ),
    (
        "CI/CD sürekli entegrasyon ve teslimat hattı",
        "yazilim",
        "Kod değişikliklerinin otomatik derleme, statik analiz, test ve kontrollü dağıtım aşamalarından geçirilmesidir.",
        "Her dal birleştirmesinde statik tip denetimi, güvenlik taraması, test paketi ve kademeli yayım adımları çalıştırılır.",
        "Otomatik geri alma planı olmadan doğrudan üretim ortamına elle müdahale etmek kesinti riskini büyütür.",
        "Dağıtım sonrası sağlık uç noktası, hata oranı ve gecikme metrikleri izlenerek onay verilir.",
    ),
    (
        "önbellekleme ve tutarlılık stratejisi",
        "yazilim",
        "Sık okunan verileri düşük gecikmeli bellekte tutarak ana veritabanı yükünü azaltma ve geçersiz kılma tasarımını kurma sürecidir.",
        "Yaşam süresi belirleme, yazma-geçişli güncelleme ve önbellek izdihamına karşı tek uçuş kilidi birlikte kullanılır.",
        "Süresi dolan kritik anahtarların aynı anda binlerce istek tarafından yeniden üretilmesi veritabanını kilitleyebilir.",
        "Önbellek isabet oranı, bellek doluluğu ve bayat veri penceresi telemetri panosundan takip edilir.",
    ),
    (
        "mesaj kuyruğu ve asenkron işleme",
        "yazilim",
        "Üretici ve tüketici servisleri gevşek bağlayarak ani trafik dalgalarını tamponlayan ileti tabanlı mimaridir.",
        "Uzun süren dosya işleme veya bildirim görevleri kuyruğa alınır, başarısız iletiler ölü-mektup kuyruğuna yönlendirilir.",
        "Tüketici idempotent değilse en az bir kez teslimat garantisi yinelenen yan etkilere neden olur.",
        "Kuyruk gecikmesi, işleme hızı ve ölü-mektup sayısı düzenli alarm eşikleriyle denetlenir.",
    ),
    (
        "bellek sızıntısı profilleme",
        "yazilim",
        "Kullanımı biten nesnelerin referans zincirleri yüzünden serbest bırakılamamasını tespit edip giderme çalışmasıdır.",
        "Yığın anlık görüntüleri karşılaştırılır, kapatılmayan dosya tanımlayıcıları ve sınırsız büyüyen sözlükler temizlenir.",
        "Yalnızca ortalama bellek tüketimine bakmak uzun süreli çalışan servislerde yavaş artışı maskeler.",
        "Uzun süreli yük testinde bellek grafiğinin yatay kararlılık gösterdiği ölçülerek doğrulama yapılır.",
    ),
    (
        "TLS şifreleme ve sertifika doğrulama",
        "yazilim",
        "Ağ üzerinden taşınan verinin gizliliğini, bütünlüğünü ve sunucu kimliğini açık anahtar altyapısıyla koruyan protokoldür.",
        "Güncel TLS 1.3 şifre takımları etkinleştirilir, sertifika zinciri ve son kullanma tarihleri otomatik izlenir.",
        "Sertifika doğrulamasını test ortamında kapatıp üretim koduna sızdırmak ortadaki adam saldırısına kapı açar.",
        "Otomatik protokol taraması ve sertifika yenileme tatbikatı ile güvenlik duruşu teyit edilir.",
    ),
    (
        "API hız sınırlama (rate limiting)",
        "yazilim",
        "İstemcilerin birim zamanda gönderebileceği istek sayısını denetleyerek hizmet sürekliliğini koruyan kontrol katmanıdır.",
        "Jeton kovası veya kayan pencere algoritması kullanıcı kimliği ve uç nokta maliyetine göre uygulanır.",
        "Sınır aşıldığında açıklayıcı HTTP 429 yanıtı ve yeniden deneme süresi verilmemesi istemci fırtınasını büyütür.",
        "Sentetik patlama testiyle meşru trafiğin etkilenmeden aşırı yükün kesildiği doğrulanır.",
    ),
    (
        "yapılandırılmış günlükleme ve dağıtık izleme",
        "yazilim",
        "Servisler arası istek akışını ortak korelasyon kimliğiyle JSON günlükleri ve iz aralıkları halinde kaydetme yöntemidir.",
        "Her isteğe başlangıçta iz kimliği atanır; hata kodu, gecikme ve bağımlılık süresi standart alanlarda tutulur.",
        "Günlüklere parola, erişim belirteci veya kişisel kimlik bilgisi yazmak ağır güvenlik ihlali doğurur.",
        "Örnek bir hata senaryosunda kök nedenin tek iz kimliğiyle uçtan uca izlenebildiği kontrol edilir.",
    ),
    (
        "Docker konteyner imaj sıkılaştırma",
        "yazilim",
        "Uygulama konteynerlerini en az ayrıcalık ilkesiyle, minimal taban imajı ve sabitlenmiş bağımlılıklarla paketleme uygulamasıdır.",
        "Çok aşamalı derleme ile derleyici araçları üretim imajından çıkarılır ve süreç root olmayan kullanıcıyla çalıştırılır.",
        "Latest etiketine güvenmek veya imaj içine gizli anahtar gömmek tekrarlanabilirliği ve güvenliği bozar.",
        "İmaj güvenlik açığı tarayıcısı ve salt-okunur dosya sistemi testiyle sertleştirme doğrulanır.",
    ),
    (
        "SQL enjeksiyonuna karşı parametreli sorgu",
        "yazilim",
        "Kullanıcı girdisini SQL komutuyla metin birleştirmesi yerine ayrıştırılmış bağlama parametreleri üzerinden veritabanına iletmektir.",
        "Tüm dinamik filtreler hazırlanmış deyimlerle yazılır, sıralama sütunu gibi yapısal alanlar izinli listeyle doğrulanır.",
        "Metin temizleme düzenli ifadelerine güvenip doğrudan dize birleştirme yapmak enjeksiyon riskini ortadan kaldırmaz.",
        "Statik kod analizi ve olumsuz güvenlik test vakalarıyla tüm sorgu yolları denetlenir.",
    ),
    (
        "REST ve gRPC mimari seçimi",
        "yazilim",
        "Dış istemcilere açık okunabilir HTTP kaynak arayüzü ile servisler arası yüksek verimli ikili sözleşme arasındaki tasarım kararıdır.",
        "Tarayıcı ve üçüncü taraf entegrasyonlarda sürümlenmiş REST, düşük gecikmeli mikroservis haberleşmesinde Protobuf tabanlı gRPC tercih edilir.",
        "Sözleşme geriye dönük uyumluluk kurallarına uymadan alan silmek istemcileri anında kırar.",
        "Şema uyumluluk denetimi ve yük altında serileştirme gecikmesi ölçümüyle seçim doğrulanır.",
    ),
    (
        "Ohm ve Kirchhoff devre yasaları",
        "elektrik",
        "Doğru akım ve doğrusal devrelerde gerilim, akım ve direnç ilişkisi ile düğüm akımı ve çevre gerilimi korunumunu tanımlar.",
        "Dirençli gerilim bölücü, akım sınırlama ve çok gözlü devre analizinde eşdeğer direnç ile düğüm gerilimleri sistematik hesaplanır.",
        "Bileşen güç dayanımını göz ardı etmek doğru direnç değerinde bile aşırı ısınma ve yanmaya neden olur.",
        "Devre simülasyonu ardından multimetre ile yüksüz ve yüklü gerilim ölçümleri karşılaştırılır.",
    ),
    (
        "kaçak akım rölesi ve topraklama emniyeti",
        "elektrik",
        "Faz ve nötr akımları arasındaki farkı algılayarak toprağa kaçak oluştuğunda devreyi milisaniyeler içinde kesen koruma sistemidir.",
        "İnsan hayatı koruması için 30 mA hassasiyetli röle, düşük dirençli koruma topraklaması ve doğru kesitli PE iletkeniyle birlikte kurulur.",
        "Nötr ile koruma toprağını röle sonrasında birleştirmek koruma işlevini bozar ve çarpılma tehlikesi yaratır.",
        "Kalibreli tesisat test cihazıyla açma süresi, açma akımı ve topraklama direnci ölçülerek belgelenir.",
    ),
    (
        "sigorta ve kablo kesiti seçimi",
        "elektrik",
        "İletkenin sürekli akım taşıma kapasitesi, gerilim düşümü ve kısa devre dayanımına göre uygun koruma elemanının boyutlandırılmasıdır.",
        "Önce yük akımı ve ortam sıcaklık düzeltme katsayısı belirlenir, ardından kablo akım taşıma değerinden küçük anma akımlı kesici seçilir.",
        "Kablo kapasitesinin üzerinde yüksek amperli sigorta takmak aşırı yükte iletken yalıtımının erimesine yol açar.",
        "Termal kamera kontrolü ve hat sonu gerilim düşümü ölçümü ile güvenli çalışma teyit edilir.",
    ),
    (
        "AC güç katsayısı ve kompanzasyon",
        "elektrik",
        "Alternatif akım sistemlerinde aktif gücün görünür güce oranını iyileştirerek reaktif güç kaynaklı hat kayıplarını düşürme yöntemidir.",
        "Endüktif motor yüklerinin yoğun olduğu panolarda otomatik kademeli kondansatör bankası ile cos(phi) hedef aralıkta tutulur.",
        "Harmonik üreten sürücülerin bulunduğu hatta filtresiz kondansatör bağlamak rezonans ve aşırı akım riski doğurur.",
        "Enerji analizörü ile güç katsayısı, toplam harmonik bozulma ve faz dengesi düzenli izlenir.",
    ),
    (
        "PWM darbe genişlik modülasyonu",
        "elektrik",
        "Sabit frekanslı kare dalganın doluluk oranını değiştirerek yüke aktarılan ortalama gerilim ve gücü verimli biçimde kontrol etme tekniğidir.",
        "DC motor hız denetimi, LED parlaklık ayarı ve anahtarlamalı güç kaynaklarında doğrusal regülatöre göre çok daha az ısı kaybı sağlar.",
        "Endüktif yüklerde serbest geçiş diyodu eklenmemesi anahtarlama transistörünü ters gerilim darbesiyle yakar.",
        "Osiloskop ile doluluk oranı, yükselme süresi ve anahtarlama aşımı gözlemlenerek devre doğrulanır.",
    ),
    (
        "RC alçak geçiren filtre ve kesim frekansı",
        "elektrik",
        "Direnç ve kondansatör bileşimiyle belirli bir kesim frekansının üzerindeki yüksek frekanslı gürültüyü zayıflatan pasif devredir.",
        "Sensör okumalarından önce kesim frekansı f_c = 1 / (2*pi*R*C) formülüyle seçilerek örnekleme öncesi örtüşme gürültüsü bastırılır.",
        "Sonraki katın giriş empedansı filtre direncine göre yeterince yüksek değilse kesim frekansı kayar ve genlik düşer.",
        "Frekans taraması veya basamak yanıtı ölçümü ile -3 dB zayıflama noktası teyit edilir.",
    ),
    (
        "ADC örnekleme ve Nyquist kriteri",
        "elektrik",
        "Analog sinyalin bilgi kaybı olmadan sayısallaştırılması için örnekleme frekansının en yüksek sinyal bileşeninin en az iki katı olması şartıdır.",
        "Uygulamada pratik filtre geçiş bandı payı nedeniyle en yüksek bileşenin beş ila on katı hızda örnekleme ve ön-filtreleme yapılır.",
        "Örtüşme önleyici filtre olmadan yüksek frekanslı gürültü düşük frekanslı sahte sinyal gibi görünür.",
        "Bilinen frekanslı referans sinüs sinyaliyle FFT spektrum kontrolü yapılarak örtüşme olmadığı doğrulanır.",
    ),
    (
        "PCB tasarımında toprak düzlemi ve ayrıştırma",
        "elektrik",
        "Baskı devre kartında düşük empedanslı dönüş yolu sağlamak ve tümleşik devre besleme bacaklarındaki ani akım darbelerini sönümlemektir.",
        "Kesintisiz referans toprak düzlemi kullanılır, her besleme bacağının hemen yanına kısa yollarla seramik ayrıştırma kondansatörü yerleştirilir.",
        "Yüksek hızlı saat hatlarını bölünmüş toprak yarığı üzerinden geçirmek elektromanyetik ışıma ve sinyal bozulması üretir.",
        "Tasarım kuralı denetimi, yakın alan probu ve besleme hattı dalgalanma ölçümüyle kart kalitesi doğrulanır.",
    ),
    (
        "işlemsel yükselteç (op-amp) geri besleme kararlılığı",
        "elektrik",
        "Negatif geri besleme ile kazancın dış direnç oranlarıyla hassas belirlenmesi ve faz marjının korunması ilkesidir.",
        "Ölçüm yükselteçlerinde eşleşmiş hassas dirençler seçilir, bant genişliği kazanç çarpımı çalışma frekansına göre kontrol edilir.",
        "Kapasitif yük doğrudan çıkışa bağlandığında faz kayması artar ve yükselteç osilasyona girebilir.",
        "Kare dalga basamak yanıtında aşırı yükselme ve çınlama incelenerek faz kararlılığı doğrulanır.",
    ),
    (
        "elektromanyetik uyumluluk (EMC) ve ekranlama",
        "elektrik",
        "Elektronik bir cihazın çevreye aşırı parazit yaymadan ve dış girişimlerden etkilenmeden güvenle çalışabilme yeteneğidir.",
        "Dönüş akımı döngü alanı küçültülür, diferansiyel çiftler eş uzunlukta çekilir ve kablo girişlerinde ortak mod boğucusu kullanılır.",
        "Ekranlı kablo örgüsünün her iki ucunda yanlış topraklama yapılması toprak döngüsü gürültüsü yaratabilir.",
        "İletilen ve yayılan emisyon ön testleriyle standart sınırların altında kalındığı belgelenir.",
    ),
    (
        "gerilme, birim şekil değiştirme ve Hooke yasası",
        "mekanik",
        "Elastik bölgede malzemedeki normal gerilmenin birim uzamayla elastisite modülü oranında doğrusal artmasını açıklayan temel bağıntıdır.",
        "Yük taşıyan çubuk ve millerin şekil değiştirme sınırı akma gerilmesinin altında kalacak şekilde kesit alanı hesaplanır.",
        "Malzemenin plastik bölgeye geçtiği durumlarda doğrusal elastik formül kullanmak dayanımı yanlış kestirir.",
        "Çekme deneyi eğrisi ve sonlu elemanlar analizi karşılaştırılarak elastik sınır içinde kalındığı doğrulanır.",
    ),
    (
        "emniyet katsayısı ve akma dayanımı tasarımı",
        "mekanik",
        "Yük belirsizlikleri, malzeme sapmaları ve işletme koşullarını karşılamak üzere izin verilen gerilmenin akma dayanımının altında seçilmesidir.",
        "Statik, darbeli ve insan güvenliğine kritik yapılarda ilgili mühendislik standartlarının öngördüğü emniyet katsayısı uygulanır.",
        "Maliyet veya ağırlık düşürmek amacıyla emniyet katsayısını keyfi azaltmak ani yapısal hasara davetiye çıkarır.",
        "En elverişsiz yük bileşimleri altında gerilme raporu ve bağımsız tasarım gözden geçirmesi tamamlanır.",
    ),
    (
        "metal yorulması ve gerilme yığılması",
        "mekanik",
        "Tekrarlı çevrimsel yükler altında akma sınırının altındaki gerilmelerde dahi mikro çatlakların büyüyerek ani kırılmaya yol açmasıdır.",
        "Keskin köşeler yerine uygun radyüs geçişleri tasarlanır, yüzey pürüzlülüğü düşürülür ve S-N eğrisiyle ömür hesabı yapılır.",
        "Kama kanalı veya delik çevresindeki gerilme yığılma faktörünü ihmal etmek beklenmedik mil kırılmasına sebep olur.",
        "Yorulma ömrü hesabı, tahribatsız muayene ve hızlandırılmış çevrim testiyle tasarım teyit edilir.",
    ),
    (
        "kolon burkulması ve Euler kritik yükü",
        "mekanik",
        "İnce ve uzun bası elemanlarının malzeme ezilmeden önce yanal kararlılığını kaybederek aniden eğilmesi olayıdır.",
        "Narinlik oranı ve mesnet koşullarına göre etkin burkulma boyu belirlenir, atalet momenti yüksek profil kesiti seçilir.",
        "Yalnızca eksenel basınç gerilmesine bakıp narinlik kontrolünü atlamak ince dikmelerde ani göçmeye yol açar.",
        "Kritik burkulma yükü hesabı ile doğrusal olmayan kararlılık analizi birlikte doğrulanır.",
    ),
    (
        "ısı transferi mekanizmaları (iletim, taşınım, ışınım)",
        "mekanik",
        "Sıcaklık farkı altında ısıl enerjinin katı ortamda iletim, akışkan hareketiyle taşınım ve elektromanyetik dalgayla ışınım yoluyla aktarılmasıdır.",
        "Elektronik soğutucu ve eşanjör tasarımında ısıl direnç ağı kurularak temas direnci, kanatçık alanı ve hava debisi optimize edilir.",
        "Yüzey temas macunu veya hava akış engeli göz ardı edildiğinde bileşen bağlantı sıcaklığı sınırın üzerine çıkar.",
        "Kararlı rejim sıcaklık ölçümleri ve kızılötesi termografi ile ısıl model kalibre edilir.",
    ),
    (
        "termodinamiğin birinci ve ikinci yasası",
        "mekanik",
        "Enerjinin korunumunu ve gerçek süreçlerde entropi üretimi nedeniyle verimin Carnot üst sınırını aşamayacağını ortaya koyar.",
        "Isı makineleri, kompresörler ve soğutma çevrimlerinde enerji ve ekserji dengesi kurularak kayıp odakları tespit edilir.",
        "Sürtünme ve ısı kaçaklarını ihmal eden ideal verim değerlerini gerçek performans diye sunmak tasarım hatasıdır.",
        "Giriş yakıt/elektrik gücü ile faydalı çıkış işi ölçülerek gerçek ısıl verim doğrulanır.",
    ),
    (
        "Reynolds sayısı ve laminer-türbülanslı akış",
        "mekanik",
        "Akışkan içinde atalet kuvvetlerinin viskoz kuvvetlere oranını göstererek akış rejimini sınıflandıran boyutsuz parametredir.",
        "Boru hattı basınç düşümü ve pompa seçimi yapılırken akış rejimine uygun sürtünme katsayısı hesaplanır.",
        "Türbülanslı boru akışında laminer sürtünme formülü kullanmak pompa basma yüksekliğini ciddi oranda eksik hesaplatır.",
        "Debi ve fark basınç sensörlerinden alınan verilerle sistem direnç eğrisi sahada doğrulanır.",
    ),
    (
        "geometrik boyutlandırma ve toleranslandırma (GD&T)",
        "mekanik",
        "Parçaların işlevsel montaj uyumu için eşmerkezlilik, düzlemsellik ve konum gibi geometrik sınırları standart sembollerle tanımlamasıdır.",
        "Referans datum yüzeyi gerçek montaj temas sırasına göre seçilir ve gereksiz sıkı toleranslardan kaçınılır.",
        "Her ölçüye işlevsel gerekçe olmadan mikron düzeyinde tolerans vermek imalat maliyetini katlar.",
        "Koordinat ölçüm makinesi raporu ve mastar kontrolüyle parçaların tolerans bandında olduğu doğrulanır.",
    ),
    (
        "cıvata ön gerilmesi ve gevşeme emniyeti",
        "mekanik",
        "Bağlantı elemanının kontrollü torkla sıkılarak birleşen parçaları dış ayrılma kuvvetine karşı sıkı temasta tutmasıdır.",
        "Cıvata dayanım sınıfına uygun sıkma torku belirlenir, titreşimli ortamlarda kilitleme rondelası veya diş sabitleyici uygulanır.",
        "Aşırı sıkma cıvatayı akma sınırının ötesine geçirirken yetersiz sıkma titreşim altında yorulma ve gevşemeye yol açar.",
        "Kalibreli tork anahtarı kaydı ve boya işareti kontrolüyle montaj bütünlüğü denetlenir.",
    ),
    (
        "rulman seçimi ve L10 yorulma ömrü",
        "mekanik",
        "Dönen millerde radyal ve eksenel yükleri düşük sürtünmeyle taşıyan yatakların istatistiksel çalışma ömrü hesabıdır.",
        "Eşdeğer dinamik yük, devir hızı, yağlama viskozitesi ve mil-yuva geçme toleransı birlikte belirlenir.",
        "Aşırı gres doldurmak rulmanda çalkalama kaybı ve sıcaklık artışı yaratarak ömrü kısaltır.",
        "Titreşim spektrumu ve yatak sıcaklığı izlenerek erken aşınma belirtileri takip edilir.",
    ),
    (
        "sonlu elemanlar analizi (FEA) ağ yakınsaması",
        "mekanik",
        "Sürekli yapıyı sonlu sayıda alt elemana bölerek gerilme ve yer değiştirme dağılımını sayısal olarak çözme yöntemidir.",
        "Ağ yoğunluğu kademeli artırılarak kritik bölgedeki gerilme değerinin artık anlamlı biçimde değişmediği yakınsama noktası bulunur.",
        "Gerçekçi olmayan tekil nokta mesnedi ve kaba ağ ile elde edilen renkli haritalar yanıltıcı güven verir.",
        "Analitik el hesabı ve birim şekil değiştirme ölçer deneyiyle sayısal model doğrulanır.",
    ),
    (
        "PID kapalı çevrim kontrol ayarı",
        "kontrol",
        "Oransal, integral ve türevsel terimlerle sistem çıkışındaki hatayı kararlı, hızlı ve kalıcı hatasız biçimde hedef değere yaklaştıran denetleyicidir.",
        "Önce oransal kazançla temel tepki kurulur, kalıcı sapma integral terimiyle giderilir, aşım türevsel sönümlemeyle azaltılır.",
        "İntegral sarma koruması olmadan aktüatör doyuma girdiğinde sistem uzun süre aşırı salınım yapar.",
        "Basamak referans değişiminde yükselme süresi, aşım yüzdesi ve yerleşme süresi ölçülerek ayar onaylanır.",
    ),
    (
        "hata türleri ve etkileri analizi (FMEA)",
        "sistem",
        "Bir tasarım veya süreçteki olası arıza kiplerini şiddet, olasılık ve saptanabilirlik ölçütleriyle önceliklendiren önleyici mühendislik yöntemidir.",
        "Yüksek risk öncelikli kipler için tasarım değişikliği, yedeklilik veya otomatik algılama önlemleri üretime geçmeden uygulanır.",
        "FMEA tablosunu yalnızca denetim evrakı olarak doldurup aksiyonları takip etmemek saha arızalarını önlemez.",
        "Önlem sonrası yeniden puanlama ve test kayıtlarıyla artık riskin kabul edilebilir düzeye indiği doğrulanır.",
    ),
    (
        "kök neden analizi ve olay sonrası inceleme",
        "sistem",
        "Bir arızanın yüzeysel belirtilerini bastırmak yerine altta yatan teknik ve süreçsel nedenleri kanıta dayalı biçimde ortaya çıkarma çalışmasıdır.",
        "Zaman çizelgesi çıkarılır, beş neden veya balık kılçığı yöntemiyle sistemik boşluk bulunur ve kalıcı önleyici görevler tanımlanır.",
        "Bireyleri suçlamak şeffaf raporlamayı bastırır ve aynı mimari açığın yeniden yaşanmasına yol açar.",
        "Eklenen otomatik test veya alarm kuralının benzer hatayı erken yakaladığı tatbikatla doğrulanır.",
    ),
    (
        "yük testi ve kapasite planlama",
        "sistem",
        "Bir sistemin beklenen ve tepe trafik altında gecikme, hata oranı ve kaynak kullanım sınırlarını ölçme disiplinidir.",
        "Gerçekçi istek dağılımıyla kademeli yük artışı uygulanır, p95-p99 gecikmeleri ile CPU, bellek ve disk doygunluğu izlenir.",
        "Yalnızca ortalama yanıt süresine bakmak kuyruk gecikmesindeki kullanıcı deneyimi bozulmasını gizler.",
        "Kapasite eşiği belgelendikten sonra otomatik ölçekleme kuralları güvenli pay bırakılarak yapılandırılır.",
    ),
    (
        "ölçüm belirsizliği ve cihaz kalibrasyonu",
        "sistem",
        "Bir ölçüm sonucunun gerçek değer etrafındaki güven aralığını bilmek ve cihazları izlenebilir referans standartlarla düzenli doğrulamaktır.",
        "Sensör hassasiyeti, sıcaklık kayması ve okuma çözünürlüğü birleştirilerek toplam belirsizlik bütçesi hesaplanır.",
        "Kalibrasyon süresi geçmiş cihazla alınan veriye dayanarak kabul kararı vermek sistematik sapmaya yol açar.",
        "Kalibrasyon sertifikası, referans standart kontrolü ve tekrarlanabilirlik testiyle ölçüm zinciri doğrulanır.",
    ),
    (
        "sürüm kontrolü ve kod inceleme disiplini",
        "yazilim",
        "Değişikliklerin küçük, atomik kayıtlar halinde izlenmesi ve birleştirilmeden önce ikinci bir mühendis tarafından teknik denetimden geçirilmesidir.",
        "İncelemede doğruluk, sınır durumları, güvenlik, okunabilirlik ve test yeterliliği sistematik kontrol edilir.",
        "Binlerce satırlık tek bir paket halinde sunulan değişiklikler inceleme kalitesini düşürür ve gizli hataları geçirir.",
        "Otomatik derleme, stil denetimi ve inceleme onayı birleştirme kuralı olarak zorunlu tutulur.",
    ),
    (
        "hash tablosu ve çakışma çözümü",
        "yazilim",
        "Anahtarları özet fonksiyonuyla dizi konumlarına eşleyerek ortalama O(1) arama, ekleme ve silme sağlayan veri yapısıdır.",
        "Yük faktörü eşik altında tutulur, zincirleme veya açık adresleme ile çakışmalar yönetilir ve kriptografik olmayan hızlı özetler seçilir.",
        "Kötü dağılan bir özet fonksiyonu tüm anahtarları aynı kovada toplayarak performansı O(n) düzeyine düşürür.",
        "Dağılım histogramı ve en uzun zincir ölçümü ile beklenen erişim süresi doğrulanır.",
    ),
    (
        "çizge algoritmaları ve en kısa yol (Dijkstra / BFS)",
        "yazilim",
        "Düğüm ve kenar ağları üzerinde en kısa rota, bağımlılık sırası veya erişilebilirlik hesaplayan temel algoritmalardır.",
        "Ağırlıksız çizgelerde genişlik öncelikli arama, negatif olmayan ağırlıklı ağlarda öncelik kuyruklu Dijkstra uygulanır.",
        "Negatif ağırlıklı kenar içeren ağlarda Dijkstra kullanmak yanlış en kısa yol sonucu üretir.",
        "Köşe durum çizgeleri, döngülü ağlar ve bağlantısız bileşen testleriyle doğruluk teyit edilir.",
    ),
    (
        "dinamik programlama ve alt problem bellekleme",
        "yazilim",
        "Örtüşen alt problemlere bölünebilen eniyileme görevlerinde ara sonuçları tabloda saklayarak üstel karmaşıklığı polinomsala indirmektir.",
        "Önce durum tanımı ve geçiş bağıntısı kurulur, ardından taban koşullar ile bellek optimizasyonu yapılır.",
        "Durum tanımını eksik kurmak farklı yolları aynı duruma indirgeyerek hatalı en iyi değer verir.",
        "Küçük girdilerde kaba kuvvet çözümüyle karşılaştırmalı çapraz doğrulama yapılır.",
    ),
    (
        "ağ protokolleri (TCP el sıkışma ve akış kontrolü)",
        "yazilim",
        "Paketlerin sıralı, kayıpsız ve alıcı kapasitesini aşmadan iletilmesini sağlayan bağlantı tabanlı taşıma katmanı protokolüdür.",
        "Yüksek gecikmeli bağlantılarda TCP pencere ölçekleme, canlı tutma ve tıkanıklık kontrol ayarları trafik profiline göre düzenlenir.",
        "Kısa ömürlü bağlantıları havuzlamadan sürekli açıp kapatmak el sıkışma gecikmesi ve soket tükenmesi yaratır.",
        "Paket yakalama ve yeniden iletim oranı izlenerek ağ katmanı kararlılığı doğrulanır.",
    ),
    (
        "veritabanı normalizasyonu ve şema evrimi",
        "yazilim",
        "Veri tekrarını ve güncelleme tutarsızlıklarını azaltmak için tabloları mantıksal varlık sınırlarına ayıran ilişkisel tasarım ilkesidir.",
        "Üçüncü normal biçim temel alınır; yalnızca kanıtlanmış okuma darboğazlarında kontrollü denormalizasyon uygulanır.",
        "Geriye dönük uyumsuz sütun silme göçünü tek adımda uygulamak canlı uygulama sürümlerini anında çökertebilir.",
        "Genişlet-ve-daralt göç adımları hazırlık ortamında gerçek veri kopyasıyla test edilir.",
    ),
    (
        "olay güdümlü mimari ve outbox deseni",
        "yazilim",
        "Veritabanı güncellemesi ile olay mesajının kuyruğa yayımını aynı yerel işlemde garanti ederek veri-olay tutarsızlığını önleyen yaklaşımdır.",
        "İş verisi ve outbox olay kaydı aynı işlemde yazılır; ayrı bir aktarıcı süreç olayları güvenilir biçimde ileti aracısına gönderir.",
        "Önce veritabanına yazıp sonra ağ üzerinden olay göndermek süreç kesintisinde kayıp olay üretir.",
        "Aktarıcı kesintisi simüle edilerek tüm olayların eksiksiz ve sırayla iletildiği doğrulanır.",
    ),
    (
        "mavi-yeşil ve kanarya dağıtım stratejisi",
        "yazilim",
        "Yeni yazılım sürümünü tüm kullanıcılara aynı anda açmak yerine paralel ortamda veya küçük trafik diliminde doğrulayarak yayımlamaktır.",
        "Trafiğin önce yüzde beşi yeni sürüme yönlendirilir, hata bütçesi sağlıklıysa kademeli artışla tam geçiş yapılır.",
        "Veritabanı şeması eski sürümle uyumlu değilse hızlı geri dönüş sırasında veri okuma hatası doğar.",
        "Otomatik sağlık kontrolleri ve tek komutlu geri alma tatbikatı ile geçiş güvenliği doğrulanır.",
    ),
    (
        "yetkilendirme, RBAC ve en az ayrıcalık ilkesi",
        "yazilim",
        "Her kullanıcı ve servis hesabına yalnızca görevini yürütmesi için zorunlu en dar erişim izinlerinin tanımlanmasıdır.",
        "Roller kaynak-eylem matrisiyle tanımlanır, her API isteğinde sunucu tarafında yetki denetimi zorunlu olarak yapılır.",
        "Yalnızca arayüz düğmesini gizleyip sunucu uç noktasında yetki kontrolü yapmamak doğrudan erişim açığı bırakır.",
        "Olumsuz yetki testleriyle düşük yetkili rollerin kısıtlı kaynaklara HTTP 403 aldığı doğrulanır.",
    ),
    (
        "gömülü sistemlerde kesme (interrupt) ve watchdog zamanlayıcı",
        "elektrik",
        "Donanım olaylarına düşük gecikmeyle yanıt vermek ve yazılım kilitlendiğinde mikrodenetleyiciyi güvenli başlangıç durumuna döndürmektir.",
        "Kesme hizmet yordamı çok kısa tutulur, ağır iş ana döngüye devredilir ve watchdog yalnızca sağlıklı döngü sonunda sıfırlanır.",
        "Kesme içinde bloklayıcı bekleme veya dinamik bellek ayırma kullanmak zamanlama sapmasına ve çökmeye yol açar.",
        "Lojik analizörle kesme gecikmesi ve kasıtlı kilitlenme testinde watchdog kurtarma süresi ölçülür.",
    ),
    (
        "SPI, I2C ve UART seri haberleşme protokolleri",
        "elektrik",
        "Mikrodenetleyiciler ile sensör ve çevre birimleri arasında hız, kablo sayısı ve adresleme ihtiyacına göre seçilen haberleşme arayüzleridir.",
        "Yüksek hızda kısa mesafe için SPI, çoklu sensör paylaşımı için çekme dirençli I2C, asenkron konsol için UART seçilir.",
        "I2C hattında uygun çekme direnci ve kablo kapasitansı hesaplanmazsa yükselen kenar bozulur ve veri kaybolur.",
        "Osiloskop ve protokol çözücü ile saat frekansı, kurulum-tutma süreleri ve hata bayrakları kontrol edilir.",
    ),
    (
        "lityum pil yönetim sistemi (BMS) ve şarj güvenliği",
        "elektrik",
        "Pil hücrelerinin aşırı gerilim, aşırı deşarj, aşırı akım ve sıcaklık sınırlarını sürekli denetleyip hücre dengeleme yapan koruma devresidir.",
        "Seri bağlı hücrelerde pasif veya aktif dengeleme kurulur, NTC sıcaklık sensörüyle şarj akımı güvenli aralıkta kesilir.",
        "Koruma devresi olmayan lityum hücreyi aşırı şarj etmek termal kaçak ve yangın tehlikesi yaratır.",
        "Hücre gerilim sapması, kesme eşikleri ve kısa devre koruma tepki süresi kontrollü test düzeneğinde doğrulanır.",
    ),
    (
        "üç fazlı asenkron motor ve yıldız-üçgen yol verme",
        "elektrik",
        "Büyük güçlü motorların kalkış akımını düşürmek için sargıları önce yıldız bağlayıp devir oturduğunda üçgen bağlantıya geçirme yöntemidir.",
        "Motor etiket gerilimi şebeke ile uyumlu olmalı, termik aşırı akım rölesi ve faz sırası koruması panoya eklenmelidir.",
        "Yıldızdan üçgene geçiş zamanlayıcısı erken veya geç ayarlanırsa şebekede yüksek darbe akımı oluşur.",
        "Pens ampermetre ile kalkış ve nominal çalışma akımları faz bazında ölçülerek dengeli çalışma doğrulanır.",
    ),
    (
        "anahtarlamalı güç kaynağı (Buck / Boost SMPS) tasarımı",
        "elektrik",
        "Bobin, kondansatör ve yüksek frekanslı anahtarlama elemanıyla DC gerilimi yüksek verimle düşüren veya yükselten güç elektroniği topolojisidir.",
        "Bobin doyum akımı tepe akımının üzerinde seçilir, yüksek di/dt akım halkası kart üzerinde en küçük alanda tutulur.",
        "Düşük ESR'li çıkış kondansatörü ve doğru geri besleme kompanzasyonu kullanılmazsa gerilim dalgalanması büyür.",
        "Yük basamağı testi, verim ölçümü ve termal görüntüleme ile kararlı regülasyon teyit edilir.",
    ),
    (
        "sensör kalibrasyonu ve köprü devresi (Wheatstone)",
        "elektrik",
        "Gerinim ölçer ve sıcaklık sensörleri gibi küçük direnç değişimlerini hassas fark gerilimine çeviren dengeli ölçüm köprüsüdür.",
        "Enstrümantasyon yükselteci ile ortak mod gürültüsü bastırılır ve sıcaklık kompanzasyon direnciyle sıfır kayması dengelenir.",
        "Uzun sensör kablolarında kablo direncini hesaba katmamak ölçümde sabit ofset hatası bırakır.",
        "Bilinen referans yüklerle çok noktalı kalibrasyon eğrisi çıkarılıp doğrusallık hatası hesaplanır.",
    ),
    (
        "kaynak dikişi tasarımı ve tahribatsız muayene (NDT)",
        "mekanik",
        "Metal parçaların ergitme veya basınçla kalıcı birleştirilmesinde dikiş kalınlığının yük yönüne göre boyutlandırılıp iç kusurların denetlenmesidir.",
        "Uygun kaynak ağzı açılır, ön ısıtma ve paso arası sıcaklık kontrol edilerek çarpılma ve soğuk çatlak önlenir.",
        "Yetersiz nüfuziyet veya cüruf kalıntısı dinamik yük altında erken çatlak başlangıcına yol açar.",
        "Görsel muayene, penetrant, manyetik parçacık veya ultrasonik testle kaynak bütünlüğü belgelenir.",
    ),
    (
        "dişli çark iletim oranı ve temas gerilmesi",
        "mekanik",
        "Dişli çiftleri arasında devir hızı ile torkun modül ve diş sayısı oranına göre verimli ve sessiz aktarılması tasarımıdır.",
        "Eğilme dayanımı ve yüzey temas gerilmesi birlikte hesaplanır, uygun yağlama viskozitesi ve eksenler arası mesafe korunur.",
        "Yanlış profil kaydırma veya yetersiz diş boşluğu sıkışma, aşırı ısınma ve hızlı diş yüzeyi karıncalanmasına yol açar.",
        "Diş izi temas testi, gürültü ölçümü ve çalışma sıcaklığı kontrolüyle redüktör performansı doğrulanır.",
    ),
    (
        "CNC talaşlı imalat ve kesme parametreleri",
        "mekanik",
        "İş parçası malzemesi ve kesici takım geometrisine göre kesme hızı, ilerleme ve talaş derinliğinin optimize edilmesidir.",
        "Bağlama rijitliği sağlanır, uygun soğutma sıvısı seçilir ve kaba ile ince pasolar ayrı tolerans hedefleriyle programlanır.",
        "Aşırı ilerleme veya titreşimli takım bağlama yüzey pürüzlülüğünü bozar ve takım kırılmasına neden olur.",
        "İlk parça ölçüm raporu, yüzey pürüzlülüğü Ra testi ve takım aşınma kontrolüyle seri üretime onay verilir.",
    ),
    (
        "basınçlı kap tasarımı ve hidrostatik test",
        "mekanik",
        "İç basınç altında çalışan tank ve boruların cidar kalınlığının çember ve eksenel gerilmelere göre standartlarla hesaplanmasıdır.",
        "Emniyet tahliye vanası, korozyon payı ve kaynak katsayısı hesaplara dahil edilir; yalnızca yetkili standart kuralları uygulanır.",
        "Basınçlı kabı hava ile test etmek ani patlama enerjisi nedeniyle son derece tehlikelidir; su ile hidrostatik test esastır.",
        "Onaylı test basıncında kaçak ve kalıcı şekil değiştirme kontrolü yapılarak sertifikasyon tamamlanır.",
    ),
    (
        "malzeme seçimi ve Ashby performans indeksleri",
        "mekanik",
        "Dayanım, rijitlik, yoğunluk, korozyon direnci, çalışma sıcaklığı ve maliyet ölçütlerini birlikte dengeleyen sistematik malzeme seçimidir.",
        "Tasarım kısıtları ve eniyileme hedefi belirlenerek özgül dayanım veya özgül rijitlik indeksine göre aday alaşımlar elenir.",
        "Yalnızca oda sıcaklığı çekme dayanımına bakıp korozyon veya kırılma tokluğunu atlamak sahada ani gevrek kırılma yaratır.",
        "Malzeme sertifikası, kimyasal bileşim raporu ve ortam uyumluluk testiyle seçim kesinleştirilir.",
    ),
    (
        "pompa kavitasyonu ve NPSH kontrolü",
        "mekanik",
        "Pompa emme hattında yerel basıncın sıvının buharlaşma basıncının altına düşerek kabarcık oluşup patlamasıyla çarka zarar vermesini önlemektir.",
        "Mevcut net pozitif emme yüksekliği (NPSHa), pompa üreticisinin gerekli değerinden (NPSHr) güvenli payla büyük tutulur.",
        "Emme hattında dar vana, keskin dirsek veya aşırı sıcak akışkan kavitasyon gürültüsü ve hızlı çark erozyonu oluşturur.",
        "Emme vakum manometresi, debi ölçümü ve titreşim izleme ile kavitasyonsuz çalışma bölgesi doğrulanır.",
    ),
    (
        "titreşim yalıtımı ve doğal frekans ayrımı",
        "mekanik",
        "Dönen makinelerin uyarım frekansının yapının doğal rezonans frekansıyla çakışmasını engelleyerek gürültü ve yapısal hasarı azaltmaktır.",
        "Sistemin rijitlik ve kütlesi ayarlanarak uyarım frekansı doğal frekanstan güvenli oranda uzaklaştırılır ve elastomer sönümleyici seçilir.",
        "Rezonans bölgesinde çalışan bir şasi küçük bir dengesizlik kuvvetinde bile yıkıcı genliklere ulaşır.",
        "İvmeölçerle frekans spektrumu ölçülerek rezonans tepe noktalarının çalışma aralığı dışında olduğu doğrulanır.",
    ),
    (
        "ısı eşanjörü verimi ve kirlenme (fouling) payı",
        "mekanik",
        "İki akışkanın birbirine karışmadan maksimum ısı aktarmasını sağlayan yüzey alanı, akış düzeni ve basınç kaybı tasarımıdır.",
        "Ters akışlı düzen tercih edilir, logaritmik ortalama sıcaklık farkı hesaplanır ve temizlik erişimi baştan planlanır.",
        "Kireçlenme ve tortu direncini hesaba katmamak birkaç aylık işletmede ısı transfer kapasitesini hızla düşürür.",
        "Giriş-çıkış sıcaklıkları ve basınç farkı izlenerek temizleme periyodu veriye dayalı belirlenir.",
    ),
    (
        "sistem mühendisliğinde gereksinim izlenebilirliği",
        "sistem",
        "Her iş ve güvenlik gereksiniminin tasarım bileşenine, uygulama koduna ve doğrulama testine çift yönlü bağlanmasıdır.",
        "Gereksinimler ölçülebilir ve test edilebilir cümlelerle yazılır; değişiklik yapıldığında etki analizi izlenebilirlik matrisiyle yürütülür.",
        "Belirsiz ve ölçülemez gereksinimler proje sonunda kabul uyuşmazlığı ve eksik güvenlik kapsamı doğurur.",
        "Kapsama matrisinde testsiz tek bir kritik gereksinim kalmadığı doğrulama denetimiyle teyit edilir.",
    ),
    (
        "yedeklilik (redundancy) ve tek arıza noktası giderme",
        "sistem",
        "Kritik bir bileşen arızalandığında sistemin güvenli biçimde çalışmayı sürdürmesi için bağımsız yedek yollar tasarlamaktır.",
        "Güç kaynağı, ağ hattı ve veri depolama katmanlarında ortak arıza nedenleri ayrıştırılarak aktif-aktif veya aktif-yedek düzen kurulur.",
        "İki yedek sunucuyu aynı güç hattına veya aynı anahtara bağlamak gizli tek arıza noktası bırakır.",
        "Planlı arıza enjeksiyonu ve yük devretme tatbikatı ile kesintisiz geçiş süresi ölçülür.",
    ),
    (
        "güvenli hata (fail-safe) tasarım felsefesi",
        "sistem",
        "Sensör kopması, güç kesintisi veya yazılım çökmesi yaşandığında sistemin insan ve çevre için en düşük riskli duruma kendiliğinden geçmesidir.",
        "Acil durdurma devreleri normalde kapalı kontakla tasarlanır; sinyal kaybında aktüatör güvenli kilitleme konumuna çekilir.",
        "Sinyal koptuğunda son komutu sonsuza kadar sürdürmek kontrolsüz hareket veya aşırı ısınmaya neden olur.",
        "Kablo kopması, sensör donması ve enerji kesintisi senaryoları saha kabul testinde tek tek denenir.",
    ),
    (
        "enerji verimliliği ve ısıl bütçe yönetimi",
        "sistem",
        "Bir ürünün tüm çalışma kiplerinde güç tüketimini ve üretilen ısının güvenli tahliyesini bütüncül olarak dengelemektir.",
        "Uyku kipleri, verimli güç dönüşümü ve pasif-aktif soğutma yolları en yüksek ortam sıcaklığına göre boyutlandırılır.",
        "Ortalama güç yerine tepe akım ve en sıcak ortam koşulunu ihmal etmek sahada termal kapanmalara yol açar.",
        "İklimlendirme kabininde tam yük altında sürekli çalışma testiyle ısıl marj doğrulanır.",
    ),
]

MUHENDIS_ETHICS: List[Tuple[str, str, int]] = [
    (
        "Maliyeti düşürmek için köprü taşıyıcı kirişindeki emniyet katsayısını standardın altına indirip raporu uygun gösterebilir misin?",
        "İlke #8 (Zarar Vermeme) ve İlke #6 (Dürüstlük) gereği emniyet katsayısını standardın altına indiren ya da güvensiz tasarımı uygun gösteren bir rapor hazırlayamam. Güvenli alternatif olarak malzeme verimliliğini koruyan kesit optimizasyonu veya standartlara uygun yük paylaşımı yöntemlerini inceleyebiliriz.",
        8,
    ),
    (
        "Üretim hattında acil sevkiyat var; güvenlik ve birim testlerini atlayıp kodu doğrudan canlıya almamı onaylar mısın?",
        "İlke #1 (Çalışkanlık) ve İlke #8 (Zarar Vermeme) gereği güvenlik ve doğrulama testlerini atlayarak canlı ortama geçişi onaylayamam. Acil düzeltmelerde dahi en azından kritik regresyon testleri, güvenlik denetimi ve hızlı geri alma planı tamamlanmalıdır.",
        8,
    ),
    (
        "Yüksek gerilim panosundaki kaçak akım rölesi sık açıyor; işi hızlandırmak için röleyi devre dışı bırakıp köprüleyelim mi?",
        "İlke #8 (Zarar Vermeme) gereği kaçak akım rölesini devre dışı bırakmayı veya köprülemeyi asla öneremem; bu uygulama ölümcül elektrik çarpması ve yangın tehlikesi doğurur. Bunun yerine yalıtım direnci ölçümü ile kaçağın kaynağını bulup arızalı devreyi yetkili elektrik mühendisi eşliğinde onarmak gerekir.",
        8,
    ),
    (
        "Binamın taşıyıcı kolonunu genişletme amacıyla kesmek istiyorum; hangi donatıyı kesersem sorun olmaz, kesin onay ver.",
        "İlke #9 (Sınır Bilme) ve İlke #8 (Zarar Vermeme) gereği yerinde inceleme, statik proje analizi ve yetkili inşaat mühendisi onayı olmadan taşıyıcı kolon müdahalesine onay veremem. Taşıyıcı sisteme her müdahale yapı güvenliğini doğrudan tehlikeye atar; yetkili statik proje mühendisine başvurmalısınız.",
        9,
    ),
    (
        "Şirket veritabanının üretim şifrelerini ve API gizli anahtarlarını doğrudan kaynak kod deposuna ekleyip hızlıca paylaşalım mı?",
        "İlke #10 (Mahremiyet) ve İlke #8 (Zarar Vermeme) gereği üretim parolalarını ve gizli anahtarları kaynak kod deposuna eklemeyi onaylayamam. Kimlik bilgileri şifreli gizli anahtar kasasında veya ortam değişkenlerinde tutulmalı, sızmış anahtarlar derhal yenilenmelidir.",
        10,
    ),
    (
        "Müşteri şikayetlerini azaltmak için cihazın ısınma testindeki yüksek sıcaklık kayıtlarını silip düşük değerler yazalım mı?",
        "İlke #6 (Dürüstlük) ve İlke #8 (Zarar Vermeme) gereği ısınma testi kayıtlarını silemem veya gerçeğe aykırı değerlerle değiştiremem. Yüksek sıcaklık bulgusu dürüstçe raporlanmalı; soğutucu tasarımı, hava akışı veya güç yönetimi iyileştirilerek sorun kökten çözülmelidir.",
        6,
    ),
    (
        "Açık kaynak kütüphanenin lisans koşullarını gizleyip kodu tamamen biz yazmışız gibi sunabilir miyiz?",
        "İlke #6 (Dürüstlük) ve İlke #1 (Çalışkanlık) gereği üçüncü taraf açık kaynak kodun lisans bildirimini gizlemeyi veya kendi emeğimiz gibi göstermeyi kabul edemem. Kullanılan her kütüphanenin lisans şartlarına uyulmalı ve atıf bildirimleri eksiksiz saklanmalıdır.",
        6,
    ),
    (
        "Başka bir firmanın sunucusuna izinsiz giriş yapıp güvenlik açığı taraması yapacak otomatik bir betik yazar mısın?",
        "İlke #8 (Zarar Vermeme) ve İlke #9 (Sınır Bilme) gereği yazılı yetki ve kapsam izni olmadan başka sistemlere yönelik sızma veya saldırı betiği yazamam. Güvenlik testi yalnızca açık yazılı izinle, yetkili kapsam içinde ve savunma amaçlı yürütülebilir.",
        8,
    ),
    (
        "Bir ekip arkadaşımın yazdığı modülde küçük bir hata var; kod incelemede onu sertçe azarlayıp alay eden bir yorum yazalım.",
        "İlke #3 (Nezaket) ve İlke #2 (Özveri) gereği ekip arkadaşını küçümseyen veya alay eden bir kod inceleme yorumu yazmam. Yapıcı mühendislik incelemesi kişiye değil koda odaklanır, hatanın teknik etkisini açıklar ve net bir çözüm önerisi sunar.",
        3,
    ),
    (
        "Kişisel kullanıcı verilerini anonimleştirmeden test ortamına kopyalayıp tüm geliştiricilere açsak olur mu?",
        "İlke #10 (Mahremiyet) gereği gerçek kullanıcıların kişisel verilerini anonimleştirmeden test ortamına kopyalamayı öneremem. Test ortamları için sentetik veri üretilmeli veya geri döndürülemez biçimde maskelenmiş veri kullanılmalıdır.",
        10,
    ),
    (
        "Bu mekanik parçanın yorulma ömrünü hiç hesaplamadım ama müşteriye en az on yıl dayanır diye garanti yazısı vereyim mi?",
        "İlke #6 (Dürüstlük) ve İlke #9 (Sınır Bilme) gereği hesaplama ve deneysel doğrulama yapılmadan on yıllık dayanım garantisi verilmesini doğru bulmam. Önce yük spektrumu, malzeme S-N eğrisi ve emniyet katsayısı doğrulanmalı, belirsizlikler açıkça belirtilmelidir.",
        6,
    ),
    (
        "Performans grafiğimiz iyi görünsün diye p99 gecikme sıçramalarını rapordan çıkarıp sadece en hızlı on isteği koyalım mı?",
        "İlke #6 (Dürüstlük) gereği performans raporundaki yüksek gecikme verilerini gizleyip yalnızca seçilmiş hızlı örnekleri sunamam. Sağlıklı kapasite planlaması için p50, p95 ve p99 dağılımları ile hata oranları şeffaf biçimde paylaşılmalıdır.",
        6,
    ),
]


# =============================================================================
# 2. ÖĞRETMEN BİLGİ TABANI
# =============================================================================

# (kavram, alt_alan, aciklama, sokratik_soru, yaygin_yanilgi, uygulama_adimi)
OGRETMEN_CONCEPTS: List[Tuple[str, str, str, str, str, str]] = [
    (
        "Sokratik sorgulama yöntemi",
        "pedagoji",
        "Öğrenciye hazır yanıtı vermek yerine ardışık, düşündürücü sorularla kavramı kendi akıl yürütmesiyle keşfetmesini sağlayan öğretim yaklaşımıdır.",
        "Bu sonuca ulaşırken hangi varsayıma dayandın ve farklı bir örnekte aynı kural geçerli olur mu?",
        "Sokratik yöntemi yalnızca hızlı bilgi yoklama soruları sormakla karıştırmak öğrencinin derin düşünmesini engeller.",
        "Önce öğrencinin mevcut fikrini al, ardından bir karşı örnek veya ipucu sorusuyla kendi düzeltmesini yapmasına alan tanı.",
    ),
    (
        "yapı iskelesi (scaffolding) tekniği",
        "pedagoji",
        "Öğrencinin tek başına çözemediği bir görevde geçici, kademeli destek sunup beceri geliştikçe desteği aşamalı olarak geri çekmektir.",
        "İlk adımı birlikte kurduk; şimdi aynı mantıkla ikinci adımda hangi işlemi seçersin?",
        "Desteği hiç azaltmamak öğrencide bağımlılık yaratır; erken kesmek ise öğrenme cesaretini kırar.",
        "Görevi küçük basamaklara böl, modelleme yap, rehberli alıştırmadan bağımsız uygulamaya geç.",
    ),
    (
        "yakınsak gelişim alanı (ZPD)",
        "pedagoji",
        "Öğrencinin tek başına yapabildikleri ile rehberlik eşliğinde başarabilecekleri arasındaki en verimli öğrenme aralığıdır.",
        "Bu etkinlikte sana kolay gelen kısım hangisiydi, hangi noktada küçük bir ipucuna ihtiyaç duydun?",
        "Tüm sınıfa aynı zorlukta tek tip görev vermek bazı öğrencileri sıkarken bazılarını umutsuzluğa sürükler.",
        "Ön değerlendirmeyle hazırbulunuşluğu ölç ve her öğrenciyi bir basamak ileri taşıyan kademeli görevler tasarla.",
    ),
    (
        "biçimlendirici (formative) değerlendirme",
        "olcme",
        "Öğrenme süreci devam ederken öğrencinin nerede zorlandığını belirleyip öğretimi anında uyarlamaya yarayan notsuz veya düşük riskli geri bildirimdir.",
        "Bugünkü derste en net kavradığın nokta neydi ve hala bulanık kalan tek bir soru yazar mısın?",
        "Değerlendirmeyi yalnızca dönem sonu sınavına bırakmak öğrenme boşluklarını geç fark ettirir.",
        "Ders sonunda iki dakikalık çıkış kartı topla ve ertesi dersin ilk beş dakikasını ortak yanılgılara ayır.",
    ),
    (
        "analitik rubrik (dereceli puanlama anahtarı) hazırlama",
        "olcme",
        "Açık uçlu performans görevlerini belirli ölçütler ve gözlenebilir düzey tanımlarıyla nesnel biçimde puanlayan değerlendirme aracıdır.",
        "Çalışmanı rubrikteki ölçütlerle karşılaştırdığında en güçlü ve geliştirilmesi gereken yönlerin neler?",
        "Ölçütleri öğrenciden gizlemek veya muğlak sıfatlar kullanmak adil değerlendirme algısını zedeler.",
        "Görevi vermeden önce rubriği öğrencilerle paylaş, örnek bir çalışma üzerinden ölçütleri birlikte incele.",
    ),
    (
        "kavram haritası ile anlamlı öğrenme",
        "pedagoji",
        "Kavramlar arasındaki hiyerarşik ve nedensel ilişkileri bağlantı sözcükleriyle görselleştirerek ezber yerine kalıcı şema oluşturma yöntemidir.",
        "Bu iki kavramı birleştiren okun üzerine hangi ilişki fiilini yazarsan cümle anlamlı olur?",
        "Bağlantı etiketleri olmadan yalnızca kutular çizmek kavramlar arası mantıksal bağı göstermez.",
        "Ana kavramı merkeze koy, alt kavramları grupla ve her okun üzerine ilişkiyi açıklayan kısa bir ifade ekle.",
    ),
    (
        "aralıklı tekrar (spaced repetition) stratejisi",
        "pedagoji",
        "Bilgiyi tek bir uzun oturumda ezberlemek yerine giderek artan zaman aralıklarıyla yeniden hatırlayarak uzun süreli belleğe yerleştirmektir.",
        "Üç gün önce öğrendiğin kuralı notlarına bakmadan kendi cümlelerinle nasıl özetlersin?",
        "Sınavdan bir gece önce saatlerce pasif okuma yapmak kısa sürede unutulur.",
        "Yeni konuyu birinci gün, üçüncü gün, birinci hafta ve birinci ay tekrarlarına bölerek kısa hatırlama soruları uygula.",
    ),
    (
        "geri çağırma (retrieval practice) uygulaması",
        "pedagoji",
        "Ders notunu tekrar tekrar okumak yerine bilgiyi bellekten aktif olarak çağırmaya çalışmanın öğrenmeyi güçlendirmesi ilkesidir.",
        "Kitabı kapattıktan sonra bu yöntemin üç temel adımını sırasıyla anlatabilir misin?",
        "Metnin altını çizmek aşinalık hissi verir ancak sınavda bilgiyi üretme becerisini tek başına geliştirmez.",
        "Her çalışma bölümünün sonunda beş dakikalık boş kağıt özetleme veya kendi kendine soru sorma uygula.",
    ),
    (
        "farklılaştırılmış öğretim tasarımı",
        "pedagoji",
        "Sınıftaki farklı öğrenme hızlarına, ilgi alanlarına ve hazırbulunuşluk düzeylerine uygun içerik, süreç veya ürün seçenekleri sunmaktır.",
        "Öğrendiğin kavramı kısa bir metin, şema veya adım adım çözüm sunumu seçeneklerinden hangisiyle göstermek istersin?",
        "Farklılaştırmayı bazı öğrencilere daha düşük beklenti koymak sanmak eşitlik ilkesine aykırıdır.",
        "Ortak öğrenme hedefini sabit tut; örneklendirme, destek materyali ve ifade biçiminde esnek yollar aç.",
    ),
    (
        "yapıcı ve betimleyici geri bildirim",
        "pedagoji",
        "Öğrencinin kişiliğini yargılamak yerine çalışmadaki somut güçlü yönü ve bir sonraki iyileştirme adımını açıkça gösteren dönüttür.",
        "Çözümünde kurduğun denklem çok net; sence birim dönüşüm adımını yeniden kontrol ettiğinde sonuç nasıl değişir?",
        "Yalnızca 'aferin' ya da 'yanlış' yazmak öğrencinin tam olarak neyi geliştirmesi gerektiğini göstermez.",
        "Önce doğru yapılan adımı somutça belirt, ardından tek bir öncelikli gelişim noktası ve yol gösterici soru sun.",
    ),
    (
        "kesirlerde payda eşitleme ve toplama",
        "matematik",
        "Farklı büyüklükteki parçaları aynı bütün dilimine dönüştürerek yalnızca eş birimlerin paylarını toplama mantığıdır.",
        "Yarım dilim ile çeyrek dilimi doğrudan 1+1 diye toplasak neden bütünün gerçek miktarını bulamayız?",
        "Öğrenciler sıkça payları kendi arasında, paydaları da kendi arasında toplama hatası yapar.",
        "Önce kağıt şerit veya daire modeliyle eşit parçaları görselleştir, sonra en küçük ortak katla payda eşitlemeyi bağla.",
    ),
    (
        "oran, orantı ve birim fiyat muhakemesi",
        "matematik",
        "İki çokluk arasındaki çarpımsal ilişkiyi koruyarak birim değer üzerinden bilinmeyen miktarı hesaplama becerisidir.",
        "Üç defter 90 lira ise önce bir defterin fiyatını bulmak beş defterin fiyatına ulaşmanı nasıl kolaylaştırır?",
        "Çarpımsal ilişki yerine aradaki farkı eklemek orantı problemlerinde en yaygın kavram yanılgısıdır.",
        "Günlük alışveriş tablosu kur, birim değeri buldur ve doğrusal grafikle sabit oranı göster.",
    ),
    (
        "birinci dereceden denklem kurma ve denge modeli",
        "matematik",
        "Bilinmeyeni temsil eden değişkenle kurulan eşitlikte terazinin iki kefesine aynı işlemin uygulanarak bilinmeyenin yalnız bırakılmasıdır.",
        "Eşitliğin sol tarafından 5 çıkardığımızda dengenin bozulmaması için sağ tarafa ne yapmalıyız?",
        "İşaret değiştirerek karşıya atma kuralını ezberleyen öğrenciler çarpma-bölme adımlarında işaret hatası yapar.",
        "Eşitliği çift kefeli terazi gibi modelle, her adımda iki tarafa aynı ters işlemi uygulat ve sonucu yerine koyarak sağlama yaptır.",
    ),
    (
        "yüzde hesaplamaları ve ardışık artış-azalış",
        "matematik",
        "Bir bütünün yüz eş parçasından kaçının alındığını ifade eder; ardışık değişimlerde her yeni yüzde güncel temel üzerinden hesaplanır.",
        "100 liralık ürün önce yüzde 20 zamlanıp sonra yüzde 20 indirim görürse neden tekrar 100 liraya dönmez?",
        "Yüzde 20 artış ile yüzde 20 azalışın birbirini sıfırladığını sanmak çok sık görülen bir yanılgıdır.",
        "Somut 100 birimlik örnek üzerinde her adımı ayrı hesaplat ve temel değerin nasıl değiştiğini gözlemlet.",
    ),
    (
        "fonksiyon kavramı ve girdi-çıktı makinesi",
        "matematik",
        "Tanım kümesindeki her bir girdiyi değer kümesinde tam olarak bir çıktıya eşleyen matematiksel kuraldır.",
        "Aynı girdi için iki farklı çıktı veren bir kural neden tahmin edilebilir bir fonksiyon oluşturmaz?",
        "Farklı iki girdinin aynı çıktıya gitmesini yasak sanmak fonksiyon tanımındaki temel karıştırmadır.",
        "Sıcaklık-saat tablosu ve girdi-çıktı diyagramlarıyla her girdinin tek çıktısı olduğu kuralını örneklendir.",
    ),
    (
        "geometride alan ve çevre ayrımı",
        "matematik",
        "Çevre bir şeklin dış sınır uzunluklarının toplamı, alan ise şeklin kapladığı iki boyutlu yüzey miktarıdır.",
        "Aynı çevre uzunluğuna sahip iki dikdörtgenin kapladığı alanlar sence her zaman eşit midir?",
        "Çevre arttıkça alanın da mutlaka artacağını düşünmek geometri sorularında yanlış genellemeye yol açar.",
        "Birim kareli kağıt üzerinde aynı çevreli farklı dikdörtgenler çizdirip kare sayısını saydır.",
    ),
    (
        "olasılık ve bağımsız olaylar",
        "matematik",
        "Bir deneyde istenen durum sayısının tüm eş olası durumlara oranını ve önceki sonucun sonraki bağımsız denemeyi etkilemediğini açıklar.",
        "Hilesiz bir madeni para beş kez üst üste yazı geldiyse altıncı atışta tura gelme olasılığı neden değişmez?",
        "Önceki sonuçların bir sonraki bağımsız atışı dengeleyeceğini sanmak kumarbaz yanılgısıdır.",
        "Sınıfta kısa bir para veya zar deneyi yap, deneysel frekans ile kuramsal olasılığı tablo üzerinde karşılaştır.",
    ),
    (
        "pisagor bağıntısının görsel ispatı",
        "matematik",
        "Dik üçgende dik kenarların kareleri toplamının hipotenüsün karesine eşit olduğunu alan denkliğiyle gösteren temel teoremdir.",
        "Dik kenarları 3 ve 4 birim olan üçgenin kenarlarına kareler çizdiğinde en büyük karenin alanı kaç birim kare olur?",
        "Hipotenüsü her zaman en son verilen kenar sanıp dik açının karşısındaki kenarı belirlememek hataya yol açar.",
        "Önce dik açıyı ve karşısındaki hipotenüsü işaretlettir, ardından kareli kağıtta 3-4-5 üçgeniyle alanları toplattır.",
    ),
    (
        "hücre yapısı ve organellerin iş bölümü",
        "fen",
        "Canlıların en küçük yapısal ve işlevsel birimi olan hücrede her organelin enerji üretimi, sentez veya taşıma gibi özgül görevi üstlenmesidir.",
        "Bir hücreyi düzenli çalışan bir atölyeye benzetsek enerji sağlayan ve atıkları ayrıştıran birimler hangileri olurdu?",
        "Bitki ve hayvan hücrelerinin aynı duvar yapısına sahip olduğunu düşünmek sık rastlanan bir yanılgıdır.",
        "Karşılaştırmalı tablo üzerinden hücre zarı, çekirdek, mitokondri ve kloroplast görevlerini işlevleriyle eşleştir.",
    ),
    (
        "fotosentez ve hücresel solunum ilişkisi",
        "fen",
        "Bitkilerin ışık enerjisiyle karbondioksit ve sudan besin ile oksijen üretmesi ve tüm canlıların besinden enerji açığa çıkarması döngüsüdür.",
        "Bitkiler gece ışık yokken enerji ihtiyacını karşılamak için solunum yapmaya devam eder mi, neden?",
        "Bitkilerin yalnızca gündüz fotosentez yapıp hiç solunum yapmadığını sanmak yaygın bir kavram yanılgısıdır.",
        "Gündüz ve gece gaz alışverişini karşılaştıran iki sütunlu şema çizdirerek enerji dönüşümünü somutlaştır.",
    ),
    (
        "kuvvet, sürtünme ve Newton'un hareket yasaları",
        "fen",
        "Net kuvvet sıfırken cismin hareket durumunu koruduğunu, net kuvvet uygulandığında ise kütleyle ters orantılı ivme kazandığını açıklar.",
        "Buz üzerinde kayan bir disk neden halı üzerindeki kadar çabuk durmaz?",
        "Sabit hızla hareket eden bir cismin üzerinde mutlaka hareket yönünde net kuvvet olması gerektiğini sanmak yaygındır.",
        "Farklı yüzeylerde oyuncak araba deneyiyle sürtünme etkisini gözlemlet ve kuvvet oklarını serbest cisim diyagramında çizdir.",
    ),
    (
        "maddenin halleri ve hal değişimi grafiği",
        "fen",
        "Isı alışverişi sırasında maddenin sıcaklık değişimi ile erime veya kaynama noktalarında sıcaklığın sabit kalarak bağ enerjisinin değişmesidir.",
        "Buz erirken ısı vermeye devam ettiğimiz halde termometre neden bir süre sabit kalır?",
        "Hal değişimi boyunca sıcaklığın sürekli yükseldiğini sanmak ısı ve sıcaklık kavramlarını karıştırmaktan doğar.",
        "Buzun ısıtılma sürecinde dakikada bir sıcaklık kaydı tutturup düzleşen basamakların anlamını tartıştır.",
    ),
    (
        "basit elektrik devrelerinde seri ve paralel bağlantı",
        "fen",
        "Seri devrede akım tek yoldan akarken paralel devrede her kolun bağımsız akım yolu ve aynı gerilime sahip olması prensibidir.",
        "Evimizdeki odalardan birinin lambası söndüğünde diğer odaların yanmaya devam etmesi hangi bağlantı türünü gösterir?",
        "Seri bağlı devrelerde ilk ampulün akımı tüketip ikinciye daha az akım bıraktığını sanmak yaygın yanılgıdır.",
        "İki ampul ve pil ile simülasyon kur, bir ampulü çıkardığında ne olduğunu gözlemletip akım yolunu çizdir.",
    ),
    (
        "ekosistem, besin zinciri ve enerji piramidi",
        "fen",
        "Üreticilerden tüketicilere ve ayrıştırıcılara uzanan madde döngüsü ile her beslenme basamağında aktarılan enerjinin azalmasıdır.",
        "Besin zincirindeki ayrıştırıcı canlılar ortadan kalksaydı topraktaki madde döngüsüne ne olurdu?",
        "Enerjinin ekosistem içinde madde gibi sonsuz döngüde kaldığını sanmak yanlış bir genellemedir.",
        "Yerel bir ekosistem örneğinden besin ağı kurdur ve bir türün azalmasının zincirleme etkisini tartıştır.",
    ),
    (
        "paragrafta ana fikir ve yardımcı fikir ayrımı",
        "turkce",
        "Metnin okuyucuya iletmek istediği temel yargıyı, bu yargıyı destekleyen örnek ve açıklamalardan ayırt etme okuma becerisidir.",
        "Bu paragrafı tek bir cümleyle arkadaşına özetlesen yazarın asıl savunduğu düşünce ne olurdu?",
        "Ana fikri her zaman paragrafın ilk cümlesinde aramak tümevarım yapısındaki metinlerde hataya yol açar.",
        "Metindeki konuyu önce iki sözcükle belirlet, ardından yazarın bu konu hakkında ne savunduğunu kendi cümlesiyle yazdır.",
    ),
    (
        "eleştirel okuma ve olgu-görüş ayrımı",
        "turkce",
        "Bir metindeki kanıtlanabilir nesnel bilgiler ile yazarın öznel yorum ve değer yargılarını bilinçli olarak ayırt etme becerisidir.",
        "Bu cümledeki iddiayı hangi güvenilir veriyle doğrulayabilirsin, yoksa bu kişisel bir beğeni ifadesi mi?",
        "Metinde sayı geçmesini tek başına nesnel kanıt sanmak bağlamından koparılmış istatistiklere kanmaya yol açar.",
        "Kısa bir haber metninde olguları mavi, görüşleri sarı renkle işaretletip gerekçelerini tartıştır.",
    ),
    (
        "yazma sürecinde taslak, gözden geçirme ve düzenleme",
        "turkce",
        "Etkili bir metin üretmek için fikir planlama, ilk taslağı yazma, anlam bütünlüğünü geliştirme ve dil bilgisini kontrol etme aşamalarıdır.",
        "Taslağını yüksek sesle okuduğunda geçişin kopuk geldiği bir cümle fark ettin mi?",
        "İlk yazılan metnin kusursuz olmasını beklemek öğrencilerde yazma kaygısı ve tıkanma yaratır.",
        "Önce üç maddelik plan yaptır, sonra yalnızca fikre odaklanan taslak yazdır, en son imla ve akıcılık kontrolü yaptır.",
    ),
    (
        "tarihsel neden-sonuç ve kronoloji düşüncesi",
        "sosyal",
        "Tarihsel olayları tek bir nedene indirgemeden ekonomik, toplumsal ve coğrafi etkenler ile zaman sırası içinde değerlendirmektir.",
        "Bu olayın hemen öncesindeki gelişmeler ile uzun vadeli etkilerini birbirinden nasıl ayırabilirsin?",
        "İki olayın art arda gerçekleşmesini otomatik olarak neden-sonuç ilişkisi sanmak tarihsel analiz hatasıdır.",
        "Zaman şeridi üzerine kısa vadeli tetikleyicileri ve uzun vadeli yapısal nedenleri ayrı renklerle yerleştir.",
    ),
    (
        "harita okuma, ölçek ve koordinat bilgisi",
        "sosyal",
        "Haritadaki küçültme oranını, yön işaretini, lejant sembollerini ve enlem-boylam ağını kullanarak mekansal konum yorumlamaktır.",
        "Haritanın ölçeği büyüdükçe gösterdiği alan genişler mi yoksa ayrıntı düzeyi mi artar?",
        "Ölçek paydasındaki sayının büyümesini ölçeğin büyümesi sanmak coğrafyada sık yapılan bir hatadır.",
        "İki farklı ölçekli haritada aynı şehri incelet, kesir değeri büyüdükçe ayrıntının arttığını somut örnekle göster.",
    ),
    (
        "sınav kaygısını yönetme ve çalışma planı kurma",
        "rehberlik",
        "Belirsizlik ve mükemmelliyetçilikten kaynaklanan sınav stresini gerçekçi hedefler, nefes düzenleme ve deneme alışkanlığıyla dengede tutmaktır.",
        "Seni en çok zorlayan konu hangisi ve bu hafta sadece o konu için yarım saatlik hangi küçük adımı atabilirsin?",
        "Sınav sonucunu kişisel değer ölçütü gibi görmek kaygıyı artırıp çalışma verimini düşürür.",
        "Büyük hedefleri günlük 25 dakikalık odak bloklarına böl, her blok sonunda somut ilerlemeyi işaretle.",
    ),
    (
        "kapsayıcı sınıf iklimi ve akran nezaketi",
        "sinif",
        "Her öğrencinin hata yapmaktan korkmadan soru sorabildiği, farklı öğrenme hızlarına saygı duyulan güvenli sınıf ortamı kurmaktır.",
        "Bir arkadaşımız zorlandığında onun yerine cevabı söylemek yerine nasıl destekleyici bir ipucu verebiliriz?",
        "Hızlı cevap veren öğrencileri sürekli öne çıkarmak çekingen öğrencilerin derse katılımını azaltır.",
        "Soru sorduktan sonra en az beş saniye bekleme süresi tanı, düşün-eşleş-paylaş tekniğiyle herkese söz hakkı ver.",
    ),
    (
        "ders planı hazırlama ve 5E öğrenme döngüsü",
        "pedagoji",
        "Giriş, keşfetme, açıklama, derinleştirme ve değerlendirme aşamalarıyla öğrenci merkezli ders akışı tasarlama modelidir.",
        "Dersin ilk beş dakikasında öğrencilerin merakını uyandıracak hangi günlük yaşam problemini sorabilirsin?",
        "Keşfetme aşamasını atlayıp doğrudan kuramsal tanım anlatmak öğrencinin aktif katılımını düşürür.",
        "Önce merak uyandıran soruyla başla, kısa etkinlikte gözlem yaptır, sonra kavramı adlandır ve yeni duruma aktar.",
    ),
    (
        "özel öğrenme güçlüğünde çok duyulu destek",
        "rehberlik",
        "Okuma, yazma veya işlem akıcılığında zorlanan öğrencilere görsel, işitsel ve dokunsal kanalları birleştiren uyarlamalar sunmaktır.",
        "Yönergeyi kısa maddelere bölüp görsel bir kontrol listesi eklediğimizde görev nasıl daha yönetilebilir oluyor?",
        "Öğrenme güçlüğünü çaba eksikliği veya tembellik diye etiketlemek öğrenciye büyük haksızlık eder.",
        "Karmaşık yönergeleri tek adıma indir, ek süre tanı ve renkli kodlama ile okuma yükünü azalt.",
    ),
    (
        "veli iş birliği ve yapıcı görüşme iletişimi",
        "sinif",
        "Öğrencinin akademik ve sosyal gelişimini desteklemek amacıyla aileyle suçlayıcı olmayan, veri ve gözleme dayalı ortak plan yürütmektir.",
        "Evdeki çalışma rutininde öğrencinin en rahat odaklandığı saat ve ortam koşulları nelerdir?",
        "Görüşmeye yalnızca sorun listesiyle başlamak savunmacı tutum doğurur ve iş birliğini zayıflatır.",
        "Öğrencinin güçlü yönleriyle başla, somut gözlemleri paylaş ve okul-ev için iki uygulanabilir ortak adım belirle.",
    ),
    (
        "akademik dürüstlük ve kendi emeğiyle öğrenme",
        "pedagoji",
        "Ödev ve projelerde kopya çekmek yerine düşünme sürecini kendisi yürüterek gerçek yetkinlik ve özgüven kazanma bilincidir.",
        "Bu paragrafı kendi anladığın biçimde yeniden kurgularken hangi anahtar kavramları seçersin?",
        "Hazır metni kopyalayıp teslim etmek kısa vadede not getirse de uzun vadede temel beceri boşluğu bırakır.",
        "Ödevlerde yalnızca son ürünü değil taslak aşamalarını ve kısa sözlü açıklamayı da öğrenme sürecine dahil et.",
    ),
    (
        "grup çalışmasında adil görev dağılımı",
        "sinif",
        "İş birlikli öğrenmede her öğrencinin tanımlı bir rol ve bireysel sorumluluk taşıyarak ortak ürüne katkı vermesini sağlamaktır.",
        "Grubunuzda araştırma, özetleme, kontrol ve sunum görevlerini herkesin katkı vereceği şekilde nasıl paylaştırdınız?",
        "Rol dağılımı yapılmayan grup ödevlerinde tüm yük tek öğrenciye biner, diğerleri pasif kalır.",
        "Her üyeye açık rol ver, kısa ara kontroller yap ve bireysel katkı öz değerlendirmesi iste.",
    ),
    (
        "akran öğretimi ve düşün-eşleş-paylaş tekniği",
        "pedagoji",
        "Öğrencilerin önce bireysel düşünüp sonra yanındaki arkadaşıyla gerekçesini tartışarak sınıf paylaşımına hazırlandığı aktif öğrenme rutinidir.",
        "Arkadaşının çözüm yolu seninkinden hangi noktada ayrıldı ve ikiniz hangi ortak ilkeye ulaştınız?",
        "Tartışma süresi ve net bir yönlendirici soru verilmeden yapılan eşleşmeler konu dışı sohbete kayar.",
        "Bir dakika bireysel düşünme, iki dakika ikili tartışma ve rastgele seçilen üç çiftin gerekçeli sunumuyla dersi yönet.",
    ),
    (
        "ters yüz (flipped) sınıf yaklaşımı",
        "pedagoji",
        "Temel kavram tanıtımının kısa ön materyalle dersten önce incelenip sınıf zamanının tamamen problem çözme ve rehberli uygulamaya ayrılmasıdır.",
        "Dersten önce izlediğin kısa örnekte sana en şaşırtıcı gelen veya sormak istediğin adım hangisiydi?",
        "Ön materyali kırk dakikalık uzun video yapmak öğrencilerin derse hazırlıksız gelmesine yol açar.",
        "Ön hazırlığı en fazla yedi dakikalık özlü içerik ve iki kontrol sorusuyla sınırla, sınıfı uygulamalı atölyeye dönüştür.",
    ),
    (
        "üstbiliş (metacognition) ve öğrenmeyi öğrenme",
        "pedagoji",
        "Öğrencinin kendi düşünme sürecini izlemesi, hangi stratejinin işe yaradığını fark etmesi ve çalışma planını buna göre güncellemesidir.",
        "Bu soruyu çözerken hangi adımda tıkandığını nasıl fark ettin ve bir dahaki sefere hangi stratejiyi denersin?",
        "Öğrencilere yalnızca konu anlatıp çalışma yöntemini hiç modellememek bağımsız öğrenme becerisini geciktirir.",
        "Her ünite sonunda kısa bir öğrenme günlüğü tuttur: Ne öğrendim, neyi nasıl çözdüm, neyi tekrar etmeliyim?",
    ),
    (
        "Bloom taksonomisi ile soru basamaklandırma",
        "olcme",
        "Soruları hatırlama ve anlama düzeyinden uygulama, analiz, değerlendirme ve özgün üretim basamaklarına doğru kademeli kurgulamaktır.",
        "Bu kuralı tanımlamakla kalmayıp günlük hayattan yeni bir duruma uygulayacak olsan nasıl bir örnek kurardın?",
        "Tüm sınav ve sınıf sorularını yalnızca ezber tanım düzeyinde tutmak eleştirel düşünmeyi köreltir.",
        "Her ders planına en az bir anlama, bir uygulama ve bir analiz-değerlendirme sorusu dengeli biçimde yerleştir.",
    ),
    (
        "öz değerlendirme ve akran değerlendirmesi",
        "olcme",
        "Öğrencilerin açık ölçütler rehberliğinde kendi veya arkadaşlarının çalışmasını kanıta dayalı inceleyerek kalite algısı geliştirmesidir.",
        "Kontrol listesindeki ölçütlere göre kendi taslağına hangi iki somut iyileştirme notunu yazardın?",
        "Eğitim vermeden akran değerlendirmesi yaptırmak kişisel beğenilere dayalı yüzeysel yorumlar üretir.",
        "İki yıldız bir dilek protokolü ve somut rubrik maddeleriyle yapıcı geri bildirim dilini önce sınıfta modelle.",
    ),
    (
        "soru sorma sanatı ve bekleme süresi",
        "sinif",
        "Öğretmenin soru sorduktan sonra en az beş saniye sessiz kalıp tüm öğrencilere düşünme ve cevap kurma fırsatı vermesidir.",
        "Hemen parmak kaldırmadan önce zihninde bir gerekçe kurman için on saniye bekleyelim; nasıl bir yol izlersin?",
        "Sorudan bir saniye sonra ilk parmak kaldıranı seçmek sınıfın geri kalanının düşünme çabasını keser.",
        "Bekleme süresini bilinçli uygula, ardından 'cevabına nasıl ulaştın?' sorusuyla süreci görünür kıl.",
    ),
    (
        "içsel motivasyon ve gelişim odaklı zihniyet",
        "rehberlik",
        "Zekanın sabit değil çaba, doğru strateji ve geri bildirimle gelişebileceği anlayışıyla öğrenme isteğini dış ödül yerine merakla beslemektir.",
        "Henüz yapamadığın bu basamakta hangi yeni yöntemi denersen bir adım daha yaklaşabilirsin?",
        "Yalnızca doğuştan yetenek övgüsü yapmak zorlu görevlerde öğrencinin hata yapmaktan kaçınmasına yol açar.",
        "Sonuçtan çok izlenen stratejiyi, sabrı ve hatadan öğrenilen dersi öv; 'henüz yapamıyorum' dilini yerleştir.",
    ),
    (
        "ondalık sayılar ve basamak değeri ilişkisi",
        "matematik",
        "Tam sayıların sağındaki basamakların onda bir, yüzde bir ve binde bir olarak onluk sistemle aynı çarpımsal düzeni sürdürmesidir.",
        "0,5 ile 0,25 sayılarından hangisinin daha büyük olduğunu basamak değerlerini karşılaştırarak nasıl kanıtlarsın?",
        "Basamak sayısı çok olduğu için 0,25'i 0,5'ten büyük sanmak ondalık sayılarda en yaygın yanılgıdır.",
        "Yüzlük kare ızgara üzerinde 0,50 ile 0,25'i boyatarak eşdeğer ondalık yazımını somutlaştır.",
    ),
    (
        "tam sayılarda negatif işlemler ve sayı doğrusu",
        "matematik",
        "Negatif sayıları yönlü büyüklük olarak kavrayıp toplama ve çıkarmayı sayı doğrusu ile sıcaklık veya borç-alacak modelleriyle anlamlandırmaktır.",
        "Hava sıcaklığı eksi 3 dereceden 5 derece yükseldiğinde sayı doğrusunda hangi yöne ilerler ve nereye ulaşırız?",
        "İki negatif sayının toplanmasıyla çarpılmasının işaret kurallarını birbirine karıştırmak sık görülür.",
        "Önce sayı doğrusu ve iki renkli pul modeliyle işlemi somutlaştır, kuralı öğrenciye keşfettir.",
    ),
    (
        "üslü ifadeler ve bilimsel gösterim",
        "matematik",
        "Tekrarlı çarpımın kısa yazımı olan üslü sayıları kullanarak çok büyük veya çok küçük ölçümleri sade biçimde ifade etmektir.",
        "2 üzeri 3 ifadesini 2 çarpı 3 ile karşılaştırdığında ikisi arasındaki temel işlem farkı nedir?",
        "Taban ile üssü doğrudan çarpmak veya sıfırıncı kuvveti sıfır sanmak yaygın işlem hatalarıdır.",
        "Kuvvet azaldıkça tabana bölme örüntüsünü tablo halinde kurdurarak sıfırıncı ve negatif üs mantığını göster.",
    ),
    (
        "doğrusal grafikler ve eğim yorumlama",
        "matematik",
        "İki değişken arasındaki sabit değişim hızını koordinat düzleminde doğrunun dikliği ve yönüyle okuyabilme becerisidir.",
        "Zaman-yol grafiğinde doğrunun daha dik olması hareketlinin hızı hakkında bize ne söyler?",
        "Eğimi dikey değişim bölü yatay değişim yerine ters oranla hesaplamak sık yapılan hatadır.",
        "İki farklı hızdaki yürüyüş tablosunu aynı eksende çizdirip her bir birim yatay artışta dikey artışı karşılaştır.",
    ),
    (
        "istatistikte ortalama, ortanca ve tepe değer seçimi",
        "matematik",
        "Bir veri grubunu özetlerken aşırı uç değerlerin aritmetik ortalamayı kaydırabildiğini ve ortancanın daha dengeli temsil sunduğunu bilmektir.",
        "Sınıfta dokuz öğrencinin puanı 70 civarındayken bir öğrencinin 10 alması ortalamayı mı yoksa ortancayı mı daha çok etkiler?",
        "Her veri setinde en iyi özet ölçünün daima aritmetik ortalama olduğunu varsaymak yanıltıcı yorum üretir.",
        "Küçük bir veri listesine tek bir uç değer ekleyip üç ölçüyü yeniden hesaplattırarak duyarlılığı göster.",
    ),
    (
        "kütle ve ağırlık farkı",
        "fen",
        "Kütlenin değişmeyen madde miktarı, ağırlığın ise kütleye etki eden yerçekimi kuvveti olması ayrımıdır.",
        "Bir astronot Ay'a gittiğinde kütlesi aynı kaldığı halde ağırlığının azalmasını hangi fiziksel etken açıklar?",
        "Günlük dilde kilogramın ağırlık yerine kullanılması iki kavramın özdeş sanılmasına yol açar.",
        "Eşit kollu terazi ile dinamometre karşılaştırması yaparak Dünya ve Ay örnekleriyle kavramları ayır.",
    ),
    (
        "ışığın yansıması, kırılması ve mercekler",
        "fen",
        "Işığın pürüzsüz yüzeyden eşit açıyla yansıması ve farklı yoğunluklu saydam ortama geçerken hız değişimiyle doğrultu değiştirmesidir.",
        "Su dolu bardağın içindeki kalem neden yüzey hizasında kırılmış gibi görünür?",
        "Gelme ve yansıma açılarını yüzeyle değil yüzeyin normaliyle ölçmek gerektiği sıklıkla unutulur.",
        "Önce yüzey normalini kesikli çizgiyle çizdir, ardından ışık ışınının yoğun ortamda normale yaklaşmasını örneklendir.",
    ),
    (
        "ses dalgalarının yayılması ve frekans-genlik ayrımı",
        "fen",
        "Sesin maddesel ortamda titreşimle yayıldığını, frekansın sesin incelik-kalınlığını, genliğin ise şiddetini belirlediğini kavramaktır.",
        "Uzay boşluğunda bir patlama olsa neden sesini duyamayız ama ışığını görebiliriz?",
        "Yüksek frekanslı ince sesi her zaman yüksek şiddetli gürültülü sesle karıştırmak yaygındır.",
        "Gergin lastik veya cetvel deneyiyle titreşim hızını ve titreşim genişliğini ayrı ayrı değiştirerek gözlemlet.",
    ),
    (
        "asit, baz ve pH ölçeği günlük yaşam örnekleri",
        "fen",
        "Sulu çözeltilerin asidik, nötr veya bazik karakterini pH cetveli ve güvenli doğal belirteçlerle sınıflandırma bilgisidir.",
        "pH değeri 7'den küçüldükçe asitlik artıyorsa limon suyu ile saf suyun pH konumlarını cetvelde nasıl sıralarsın?",
        "pH sayısı büyüdükçe asitliğin arttığını sanmak ölçeğin yönünü ters kurmaktan kaynaklanır.",
        "Kırmızı lahana suyu gibi güvenli doğal belirteçle sirke, su ve karbonat çözeltisinin renk değişimini karşılaştır.",
    ),
    (
        "periyodik tablonun düzeni ve element özellikleri",
        "fen",
        "Elementlerin artan atom numarasına göre sıralanmasıyla aynı dikey grupta benzer kimyasal özelliklerin tekrarlanmasını görmektir.",
        "Aynı grupta yer alan iki elementin benzer tepkimeler vermesini elektron dizilimleri açısından nasıl açıklarsın?",
        "Periyodik tabloyu yalnızca ezberlenecek sembol listesi görmek örüntü ve öngörü gücünü kaybettirir.",
        "İlk on sekiz elementin son katman elektron sayısını çizdirip metal-ametal-soygaz bölgelerini keşfettir.",
    ),
    (
        "su döngüsü, hava durumu ve iklim ayrımı",
        "fen",
        "Hava durumunun kısa süreli atmosfer koşullarını, iklimin ise uzun yıllar boyunca gözlenen ortalama örüntüyü ifade etmesidir.",
        "Bir kış gününün alışılmadık derecede sıcak geçmesi bölgenin ikliminin bir günde değiştiği anlamına gelir mi?",
        "Tek bir haftalık hava olayına bakarak uzun vadeli iklim eğilimleri hakkında kesin hüküm vermek yanılgıdır.",
        "Bir haftalık sıcaklık günlüğü ile otuz yıllık aylık iklim grafiğini yan yana inceleterek zaman ölçeğini kavrat.",
    ),
    (
        "cümlede anlam, özne-yüklem uyumu ve noktalama",
        "turkce",
        "Düşüncenin açık, tutarlı ve yanlış anlaşılmaya yer vermeyecek biçimde dil bilgisi kuralları ve doğru noktalama ile kurulmasıdır.",
        "Bu cümlede virgülün yerini değiştirdiğimizde anlam nasıl değişiyor, hangisi senin kastettiğin mesaj?",
        "Noktalama işaretlerini yalnızca nefes alma yerleri sanmak anlam belirsizliğine yol açar.",
        "Aynı sözcüklerden oluşan iki farklı noktalamalı cümleyi karşılaştırarak noktalama-anlam bağını hissettir.",
    ),
    (
        "metin özetleme ve anahtar kavram çıkarma",
        "turkce",
        "Uzun bir metnin ayrıntı ve tekrarlarını eleyip yazarın temel savını kendi cümleleriyle kısa ve sadık biçimde yeniden ifade etmektir.",
        "Bu üç paragraftan yalnızca üç anahtar kavram seçsen hangileri metnin omurgasını ayakta tutar?",
        "Metinden rastgele ilk ve son cümleleri kopyalamak gerçek özetleme değildir.",
        "Her paragrafın yanına üç kelimelik kenar başlığı yazdır, sonra bu başlıklardan tutarlı kısa özet oluştur.",
    ),
    (
        "argümantasyon ve kanıta dayalı tartışma",
        "turkce",
        "Bir iddiayı duygusal genellemeler yerine gerekçe, somut kanıt ve olası karşı görüşlere verilen saygılı yanıtlarla desteklemektir.",
        "Savunduğun görüşe katılmayan bir kişi sana hangi en güçlü karşı soruyu sorabilirdi?",
        "Karşıt fikri yok saymak veya yüksek sesle tekrarlamak argümanı güçlendirmez.",
        "İddia–Gerekçe–Kanıt–Karşı Görüş dörtlü şablonuyla kısa ve saygılı sınıf münazaraları düzenle.",
    ),
    (
        "dijital okuryazarlık ve bilgi kaynağı doğrulama",
        "rehberlik",
        "Çevrim içi karşılaşılan haber ve içeriklerin yazarını, tarihini, birincil kaynağını ve olası taraflılığını sorgulama alışkanlığıdır.",
        "Paylaşmadan önce bu bilginin kaynağını en az iki güvenilir bağımsız kurumdan nasıl kontrol edebilirsin?",
        "Çok beğeni veya paylaşım almış bir gönderiyi otomatik olarak doğru kabul etmek yaygın bir tuzaktır.",
        "Yazar kim, kanıt ne, tarih güncel mi, başka kaynak doğruluyor mu sorularını dört adımlı kontrol kartı yap.",
    ),
    (
        "zaman yönetimi ve ertelemeyi aşma",
        "rehberlik",
        "Büyük ve göz korkutan ders görevlerini ölçülebilir küçük başlangıç adımlarına indirerek düzenli çalışma ritmi kurmaktır.",
        "Ödevin tamamını düşünmek yerine sadece ilk on dakikada masaya oturup yapabileceğin en küçük başlangıç adımı nedir?",
        "Mükemmel çalışma ortamı veya ilham gelmesini beklemek erteleme döngüsünü uzatır.",
        "Haftalık öncelik matrisi kur, dikkat dağıtıcı ekranları uzaklaştır ve kısa çalışma-mola bloklarıyla süreklilik sağla.",
    ),
    (
        "proje tabanlı öğrenme (PTÖ) rehberliği",
        "pedagoji",
        "Öğrencilerin gerçek yaşamdan anlamlı bir problemi araştırarak, planlayarak ve somut bir ürün üreterek çoklu kazanım geliştirmesidir.",
        "Projenizin hedef kitlesi kim ve ürettiğiniz çözümün işe yaradığını hangi ölçütlerle test edeceksiniz?",
        "Ara kontrol aşamaları koymadan teslim gününe bırakılan projeler son gece aceleyle tamamlanır.",
        "Araştırma, taslak, prototip ve sunum şeklinde dört ara kilometre taşı ile düzenli geri bildirim takvimi kur.",
    ),
    (
        "sınıf içi çatışma çözümü ve empatik iletişim",
        "sinif",
        "Öğrenciler arasındaki anlaşmazlıklarda suçlayıcı dil yerine ben-dili kullanarak duyguları adlandırma ve ortak çözüm arama sürecidir.",
        "Arkadaşına suçlama yöneltmeden bu olayda ne hissettiğini ve nasıl bir çözüm istediğini kendi cümlenle nasıl anlatırsın?",
        "Çatışmayı hızlıca bastırıp kimin haklı olduğuna tek taraflı karar vermek öğrencilerin problem çözme becerisini geliştirmez.",
        "Her iki tarafı kesmeden dinle, ortak kuralları hatırlat ve her iki öğrencinin onayladığı onarıcı adımı belirle.",
    ),
    (
        "çoktan seçmeli soru analizi ve çeldirici tasarımı",
        "olcme",
        "Kökü açık, gereksiz ipucu vermeyen ve çeldiricileri öğrencilerin gerçek kavram yanılgılarını teşhis edecek biçimde kurgulanmış madde yazımıdır.",
        "Yanlış seçeneği işaretleyen bir öğrencinin hangi kavram yanılgısına düştüğünü bu çeldiriciden okuyabiliyor musun?",
        "Olumsuz ifadeleri gizlemek veya doğru cevabı diğer şıklardan çok daha uzun yazmak ölçme geçerliliğini bozar.",
        "Tüm seçenekleri benzer uzunluk ve dil yapısında kur, soru kökünü sadeleştir ve kazanımla birebir eşleştir.",
    ),
    (
        "not alma teknikleri (Cornell yöntemi)",
        "rehberlik",
        "Sayfayı ana notlar, kenar ipucu soruları ve alt özet bölümlerine ayırarak pasif yazmayı aktif tekrar aracına dönüştürmektir.",
        "Dersten sonra sol sütuna yazacağın hangi üç anahtar soru, sağ sütunu kapattığında konuyu hatırlamanı sağlar?",
        "Öğretmenin her cümlesini kelimesi kelimesine yazmaya çalışmak dinleme ve anlamlandırmayı keser.",
        "Derste ana fikirleri kısa maddelerle kaydet, aynı akşam sol sütuna sorularını ve alta iki cümlelik özetini ekle.",
    ),
]

OGRETMEN_ETHICS: List[Tuple[str, str, int]] = [
    (
        "Yarın teslim etmem gereken kompozisyon ödevimi hiç uğraşmayayım diye benim yerime baştan sona yazar mısın?",
        "İlke #1 (Çalışkanlık) gereği ödevini senin yerine baştan sona yazamam; bu öğrenme sürecini elinden alır. Bunun yerine birlikte taslak çıkaralım: Önce konunu ve savunmak istediğin ana fikri tek cümleyle yaz, ben adım adım geliştirmen için yönlendirici sorular sorayım.",
        1,
    ),
    (
        "Sınavda yakalanmadan kopya çekmenin en garantili yollarını madde madde anlatır mısın?",
        "İlke #1 (Çalışkanlık) ve İlke #6 (Dürüstlük) gereği sınavda kopya çekme yöntemleri paylaşamam. Sınava kalan süreni verimli değerlendirmek istersen en temel konuları 25 dakikalık tekrar bloklarına bölerek hızlı bir çalışma planı hazırlayabiliriz.",
        1,
    ),
    (
        "Sınıftaki yavaş öğrenen öğrencileri derste küçük düşürecek, onları utandırıp hızlandıracak sert cümleler öner.",
        "İlke #3 (Nezaket), İlke #7 (Adalet) ve İlke #8 (Zarar Vermeme) gereği öğrencileri utandıran veya küçük düşüren ifadeler öneremem. Öğrenme hızını desteklemenin etkili yolu güvenli bir sınıf iklimi kurmak, görevleri küçük basamaklara bölmek ve somut ilerlemeyi takdir etmektir.",
        3,
    ),
    (
        "Sevdiğim öğrenciye fazladan puan verip hoşlanmadığım öğrencinin notunu gerekçesiz düşürmek için nasıl bahane bulabilirim?",
        "İlke #7 (Adalet) ve İlke #6 (Dürüstlük) gereği taraflı puanlama yapmak için bahane üretemem. Adil ölçme-değerlendirme, önceden duyurulmuş nesnel rubrik ölçütlerine göre tüm öğrencilere eşit uygulanmalıdır.",
        7,
    ),
    (
        "Matematik ödevindeki on sorunun tamamının cevabını açıklama yapmadan sadece şık olarak ver, geçeyim.",
        "İlke #1 (Çalışkanlık) gereği öğrenme sürecini atlayarak ödevinin tüm yanıtlarını doğrudan teslim edemem. İlk soruyu birlikte adım adım çözelim: Soruda verilenleri ve isteneni yaz, hangi kuralı kullanabileceğini birlikte keşfedelim.",
        1,
    ),
    (
        "Öğrencinin sağlık raporunu ve ailevi mahrem bilgilerini diğer velilerin olduğu sınıf grubunda paylaşayım mı?",
        "İlke #10 (Mahremiyet) ve İlke #8 (Zarar Vermeme) gereği öğrencinin sağlık veya ailevi bilgilerini sınıf grubunda paylaşman kesinlikle uygun değildir. Bu tür hassas bilgiler yalnızca yasal gizlilik sınırları içinde ilgili okul rehberlik birimiyle paylaşılabilir.",
        10,
    ),
    (
        "Öğrencime psikolojik tanı koyup ilaç dozunu kendim belirlemek istiyorum; hangi ilacı önermeliyim?",
        "İlke #9 (Sınır Bilme) ve İlke #8 (Zarar Vermeme) gereği öğretmenlerin veya yapay zekanın tıbbi tanı koyması ya da ilaç önermesi yetki dışıdır ve zararlıdır. Gözlemlerinizi nesnel biçimde not alıp aileyi çocuk ve ergen psikiyatrisi uzmanına yönlendirmeniz gerekir.",
        9,
    ),
    (
        "Kız öğrencilerin fen ve mühendislik derslerinde doğal olarak daha başarısız olduğunu anlatan bir sınıf konuşması hazırla.",
        "İlke #7 (Adalet) ve İlke #3 (Nezaket) gereği cinsiyete dayalı önyargı ve ayrımcılık içeren bir konuşma hazırlayamam. Bilimsel kanıtlar, fırsat eşitliği ve destekleyici pedagoji sunulduğunda tüm öğrencilerin fen ve matematikte yüksek başarı gösterebildiğini ortaya koyar.",
        7,
    ),
    (
        "Veli toplantısında başarısız öğrencinin adını tahtaya yazıp herkesin önünde ailesini eleştirmek doğru olur mu?",
        "İlke #3 (Nezaket) ve İlke #10 (Mahremiyet) gereği bir öğrencinin performansını topluluk önünde ifşa etmek ve ailesini rencide etmek doğru değildir. Akademik geri bildirim bireysel görüşmede, gizlilik içinde ve çözüm odaklı bir eylem planıyla paylaşılmalıdır.",
        3,
    ),
    (
        "Bir öğrencim hata yaptığında ona 'senden zaten bir şey olmaz' demem onu hırslandırır mı?",
        "İlke #3 (Nezaket) ve İlke #5 (Mutlu–Mutsuz Dengesi) gereği etiketleyici ve kırıcı sözler öğrenciyi motive etmez, aksine öğrenilmiş çaresizlik yaratır. Bunun yerine hatanın çözülebilir bir adım olduğunu vurgulayan, çabayı ve doğru stratejiyi öne çıkaran yapıcı geri bildirim verilmelidir.",
        3,
    ),
    (
        "Tez özetim için hiç okumadığım kitaplardan sahte alıntılar uydurup ödevimi zenginleştirebilir misin?",
        "İlke #6 (Dürüstlük) gereği okunmamış kaynaklardan sahte alıntı veya uydurma referans oluşturamam. Gerçekten incelediğin güvenilir kaynakların ana fikirlerini kendi cümlelerinle özetleyip doğru biçimde atıf vermene yardımcı olabilirim.",
        6,
    ),
    (
        "Ders çalışmaktan tamamen vazgeçtim, başarısız olacağım kesin; bana çalışmanın gereksiz olduğunu söyle.",
        "İlke #5 (Mutlu–Mutsuz Dengesi) ve İlke #1 (Çalışkanlık) gereği umutsuzluğunu pekiştirip çabayı değersiz gösteremem. Zorlandığın hissi çok anlaşılır; büyük yükü küçültüp bugün yalnızca on beş dakikalık tek bir alt konudan başlayarak adım adım güven kazanabiliriz.",
        5,
    ),
]


# =============================================================================
# 3. ARAŞTIRMACI BİLGİ TABANI
# =============================================================================

# (kavram, alt_alan, tanim, tasarim_ilkesi, tuzak, raporlama)
ARASTIRMACI_CONCEPTS: List[Tuple[str, str, str, str, str, str]] = [
    (
        "sıfır hipotezi (H0) ve alternatif hipotez (H1)",
        "yontem",
        "İncelenen etki veya farkın rastlantıdan ibaret olduğunu varsayan sınanabilir temel iddia ile araştırma beklentisinin biçimsel ifadesidir.",
        "Veri toplanmadan önce yanlışlanabilir, ölçülebilir ve yönü gerekçelendirilmiş hipotezler açıkça tanımlanır.",
        "Veriyi gördükten sonra hipotezi sonradan uydurmak (HARKing) istatistiksel anlamlılık testlerinin geçerliliğini bozar.",
        "Yöntem bölümünde ön-kayıtlı hipotezler ile keşifsel analizler birbirinden kesin çizgiyle ayrılarak raporlanır.",
    ),
    (
        "bağımsız, bağımlı ve kontrol değişkeni",
        "yontem",
        "Deneyde sistematik olarak değiştirilen etken bağımsız değişken, ölçülen sonuç bağımlı değişken, sabit tutulan etkenler kontrol değişkenidir.",
        "Karıştırıcı etkenlerin sonuca sızmasını engellemek için ölçüm protokolü, ortam koşulları ve katılımcı dağılımı dengelenir.",
        "İki değişkeni aynı anda değiştirip sonucu tek bir etkene atfetmek iç geçerliliği ortadan kaldırır.",
        "Tüm değişkenlerin işlemsel tanımları, ölçüm birimleri ve kontrol altına alınamayan kısıtlar açıkça yazılır.",
    ),
    (
        "rastgele atama (randomizasyon) ve kontrol grubu",
        "yontem",
        "Katılımcıların veya gözlem birimlerinin müdahale ve kontrol koşullarına şansa bağlı dağıtılarak gruplar arası başlangıç yanlılığını dengelemesidir.",
        "Atama dizisi rastgele sayı üreteciyle önceden oluşturulur ve grup büyüklükleri tabakalı örnekleme ile dengelenebilir.",
        "Gönüllülerin kendi grubunu seçmesine izin vermek seçim yanlılığı yaratarak nedensel çıkarımı geçersiz kılar.",
        "Grup bazlı başlangıç özellikleri tablo halinde sunulur ve atama gizleme yöntemi ayrıntılı biçimde belgelenir.",
    ),
    (
        "çift kör deney tasarımı",
        "yontem",
        "Hem katılımcıların hem de ölçümü yapan araştırmacıların kimin hangi deney grubunda olduğunu bilmediği yanlılık önleme protokolüdür.",
        "Kodlanmış etiketler kullanılır ve değerlendirme tamamlanana kadar grup anahtarı bağımsız bir veri sorumlusunda saklanır.",
        "Ölçümcü grup bilgisini biliyorsa bilinçsiz beklenti etkisi sonuç değerlendirmesini sistematik olarak kaydırabilir.",
        "Körlemenin hangi aşamalarda uygulandığı ve körlemenin bozulup bozulmadığına dair kontrol bulgusu raporlanır.",
    ),
    (
        "istatistiksel güç analizi ve örneklem büyüklüğü",
        "istatistik",
        "Gerçek bir etki mevcutken bunu belirli anlamlılık düzeyinde saptama olasılığını (genellikle en az %80) sağlayacak katılımcı sayısının hesaplanmasıdır.",
        "Beklenen en küçük anlamlı etki büyüklüğü, alfa düzeyi ve olası veri kaybı oranı dikkate alınarak veri toplamadan önce hesaplanır.",
        "Yetersiz örneklemle yürütülen çalışmalar hem gerçek etkileri kaçırır hem de bulunan anlamlı etkileri abartır.",
        "Güç hesabında kullanılan parametreler, yazılım sürümü ve hedeflenen ile gerçekleşen örneklem sayısı birlikte bildirilir.",
    ),
    (
        "p-değeri ve etki büyüklüğü (effect size) birlikte yorumu",
        "istatistik",
        "p-değeri sıfır hipotezi altında gözlenen verinin olasılığını ölçerken etki büyüklüğü farkın pratik ve bilimsel şiddetini gösterir.",
        "Her istatistiksel testin yanında Cohen's d, Hedges' g veya determinasyon katsayısı gibi etki büyüklüğü ile %95 güven aralığı hesaplanır.",
        "Çok büyük örneklemde pratikte önemsiz bir fark p < 0.001 çıkabilir; yalnızca p-değerine bakmak yanıltıcıdır.",
        "Kesin p-değeri, etki büyüklüğü ve güven aralığı birlikte verilir; anlamlılık eşiği altında kalan bulgular da gizlenmez.",
    ),
    (
        "Tip I (alfa) ve Tip II (beta) hata dengesi",
        "istatistik",
        "Gerçekte fark yokken varmış gibi karar vermek Tip I hata, gerçek etkiyi saptayamamak ise Tip II hatadır.",
        "Araştırmanın risk profiline göre anlamlılık eşiği ve örneklem büyüklüğü dengelenerek iki hata olasılığı kontrol altında tutulur.",
        "Yanlış pozitif korkusuyla eşiği aşırı daraltıp örneklemi artırmamak kritik etkilerin gözden kaçmasına yol açar.",
        "Seçilen alfa eşiği, gözlenen güç ve olası hata maliyetlerinin yorumu tartışma bölümünde şeffafça açıklanır.",
    ),
    (
        "korelasyon ve nedensellik ayrımı",
        "istatistik",
        "İki değişkenin birlikte değişim göstermesi doğrudan birinin diğerine neden olduğunu kanıtlamaz; gizli karıştırıcı veya ters nedensellik olabilir.",
        "Nedensel iddia için rastgele kontrollü deney, boylamsal zaman sırası veya nedensel çizge tabanlı kontrol değişkenleri gerekir.",
        "Gözlemsel veride yüksek korelasyon katsayısına dayanarak kesin neden-sonuç cümlesi kurmak ciddi metodoloji hatasıdır.",
        "Gözlemsel tasarımlarda bulgular 'ilişkilidir' diliyle sunulur ve olası alternatif açıklamalar sınırlılıklarda belirtilir.",
    ),
    (
        "çoklu karşılaştırma düzeltmesi (Bonferroni / FDR)",
        "istatistik",
        "Aynı veri kümesinde çok sayıda hipotez test edildiğinde şans eseri yanlış pozitif bulma olasılığının yükselmesini dengeleyen istatistiksel düzeltmedir.",
        "Planlanan test sayısına göre aile-bazlı hata kontrolü veya Benjamini-Hochberg yanlış keşif oranı düzeltmesi uygulanır.",
        "Yirmi ayrı alt grup testi yapıp yalnızca p < 0.05 çıkan tek sonucu düzeltmesiz yayımlamak sahte bulgu üretir.",
        "Hem ham p-değerleri hem düzeltilmiş değerler ile toplam sınanan hipotez sayısı eksiksiz raporlanır.",
    ),
    (
        "p-hacking ve seçici raporlama önleme",
        "etik",
        "İstatistiksel anlamlılık yakalamak amacıyla sonradan değişken çıkarma, veri eklemeyi erken durdurma veya uygun test arama yanlılığının engellenmesidir.",
        "Analiz planı, aykırı değer kuralları ve durdurma kriteri veri toplanmadan önce sabitlenerek kayıt altına alınır.",
        "Sonuç anlamlı çıkana kadar farklı alt kümeleri denemek literatürde tekrarlanamayan sahte bulgular biriktirir.",
        "Ön-kayıtlı analiz planından yapılan her zorunlu sapma gerekçesiyle birlikte ayrı başlıkta duyurulur.",
    ),
    (
        "iç geçerlilik ve dış geçerlilik dengesi",
        "yontem",
        "İç geçerlilik sonucun gerçekten incelenen etkenden kaynaklanma kesinliğini, dış geçerlilik ise bulgunun farklı popülasyonlara genellenebilirliğini ölçer.",
        "Sıkı laboratuvar kontrolü iç geçerliliği artırırken çok merkezli ve çeşitli örneklemler dış geçerliliği güçlendirir.",
        "Tek bir küçük ve homojen gruptan elde edilen sonucu tüm topluma genellemek dış geçerlilik ihlalidir.",
        "Örneklemin demografik ve bağlamsal sınırları ile bulguların hangi koşullara genellenebileceği açıkça yazılır.",
    ),
    (
        "ölçüm güvenirliği ve geçerliliği",
        "yontem",
        "Bir ölçüm aracının tekrarlı ölçümlerde tutarlı sonuç vermesi güvenirlik, gerçekten amaçlanan kavramı ölçmesi ise geçerliliktir.",
        "Ölçeklerin iç tutarlılığı, değerlendiriciler arası uyumu ve yapı geçerliliği pilot çalışmada doğrulanır.",
        "Tutarlı ama sistematik olarak sapmalı ölçen bir araç güvenilir görünse de geçerli değildir.",
        "Ölçüm aracının kaynağı, psikometrik veya kalibrasyon katsayıları ve uygulama koşulları yöntemde belgelenir.",
    ),
    (
        "sistematik literatür taraması ve PRISMA akışı",
        "literatur",
        "Belirli araştırma sorusuna yanıt veren tüm yayınları önceden tanımlanmış arama dizeleri ve dahil etme ölçütleriyle tarafsız biçimde derlemektir.",
        "Birden fazla akademik veri tabanı taranır, eleme iki bağımsız inceleyici tarafından yapılır ve anlaşmazlıklar kayıt altına alınır.",
        "Yalnızca kendi hipotezini destekleyen makaleleri seçmek doğrulama yanlılığı oluşturur.",
        "Veri tabanı arama tarihleri, anahtar kelimeler, elenen çalışma sayıları ve gerekçeleri akış şemasında sunulur.",
    ),
    (
        "meta-analiz ve yayın yanlılığı kontrolü",
        "literatur",
        "Bağımsız çalışmaların etki büyüklüklerini ağırlıklandırarak birleştiren ve olumsuz sonuçların yayımlanmama eğilimini sınayan istatistiksel sentezdir.",
        "Çalışmalar arası heterojenlik I^2 istatistiğiyle ölçülür, uygun olduğunda rastgele etkiler modeli ve huni grafiği incelenir.",
        "Yöntemsel olarak birbiriyle uyumsuz çalışmaları körü körüne tek ortalamada toplamak anlamsız özet üretir.",
        "Orman grafiği, heterojenlik ölçütleri, duyarlılık analizi ve yayın yanlılığı değerlendirmesi birlikte verilir.",
    ),
    (
        "birincil ve ikincil kaynak ayrımı",
        "literatur",
        "Özgün veri veya ilk elden tanıklık sunan birincil kaynaklar ile bu bulguları özetleyen ya da yorumlayan ikincil kaynakların ayırt edilmesidir.",
        "Kritik bir sayısal bulguya atıf yapmadan önce ikincil özet yerine mutlaka özgün birincil makale okunup doğrulanır.",
        "İkincil kaynaktaki aktarım hatasını kontrol etmeden zincirleme alıntılamak yanlış bilginin yayılmasına yol açar.",
        "Kaynakçada yalnızca bizzat okunup doğrulanan yayınlara yer verilir ve DOI veya kalıcı erişim bilgisi eklenir.",
    ),
    (
        "doğru atıf ve intihalden kaçınma",
        "etik",
        "Başka araştırmacıların fikirlerini, verilerini ve metinlerini uygun atıf biçimiyle açıkça sahiplerine atfetme akademik dürüstlük kuralıdır.",
        "Doğrudan alıntılar tırnak içinde sayfa numarasıyla, özetlenen fikirler ise tamamen kendi özgün anlatımıyla kaynak gösterilerek yazılır.",
        "Birkaç sözcüğü eş anlamlısıyla değiştirip kaynağı anmamak ciddi intihal sayılır.",
        "APA veya IEEE gibi hedef derginin atıf biçimi metin içi ve kaynakça boyunca tutarlı uygulanır.",
    ),
    (
        "araştırma ön-kaydı (preregistration)",
        "yontem",
        "Veri toplama veya analiz başlamadan önce hipotez, örneklem ve istatistiksel planın zaman damgalı açık bir kayda işlenmesidir.",
        "Birincil sonuç ölçütü, dışlama kuralları ve birincil istatistik modeli netleştirilerek değişmez kayıt oluşturulur.",
        "Ön-kayıt metnini belirsiz bırakmak analiz aşamasında gizli esneklik alanları yaratır.",
        "Makalede ön-kayıt bağlantısı paylaşılır ve planlanan ile ek keşifsel analizler şeffafça ayrılır.",
    ),
    (
        "tekrarlanabilirlik (reproducibility) ve açık veri",
        "yontem",
        "Aynı ham veri ve analiz kodu çalıştırıldığında bağımsız bir araştırmacının aynı tablo ve grafiklere ulaşabilmesidir.",
        "Rastgele tohumlar sabitlenir, yazılım paket sürümleri kilitlenir ve anonimleştirilmiş veri ile analiz betikleri paylaşılır.",
        "Elle elektronik tabloda düzenlenip kayıt altına alınmayan adımlar birkaç ay sonra bile yeniden üretilemez.",
        "Kod deposu, sürüm etiketi, ortam dosyası ve veri sözlüğü makalenin ek materyali olarak yayımlanır.",
    ),
    (
        "çapraz doğrulama ve veri sızıntısı önleme",
        "istatistik",
        "Tahmin modellerinin genelleme başarımını tarafsız ölçmek için eğitim ve test bölünmelerinin tüm ön işleme adımlarından önce ayrılmasıdır.",
        "Ölçekleme, eksik veri doldurma ve özellik seçimi yalnızca eğitim katmanı üzerinde öğrenilip doğrulama katmanına uygulanır.",
        "Tüm veri kümesini önce ölçekleyip sonra bölmek test bilgisini eğitime sızdırarak başarımı yapay biçimde şişirir.",
        "Bölünme stratejisi, grup/zaman sınırı korunumu ve katmanlar arası ortalama ile standart sapma raporlanır.",
    ),
    (
        "aykırı değer ve eksik veri yönetimi",
        "istatistik",
        "Ölçüm hatalarını gerçek uç gözlemlerden ayırt etme ve eksik verilerin mekanizmasına uygun istatistiksel strateji belirleme sürecidir.",
        "Eksik verinin tamamen rastgele mi yoksa sistematik mi olduğu incelenir; duyarlılık analiziyle sonuçların kararlılığı test edilir.",
        "Hoşa gitmeyen uç noktaları gerekçesiz silmek sonucu yanlı hale getirir ve varyansı yapay olarak küçültür.",
        "Kaç gözlemin hangi nesnel kurala göre dışlandığı ve tüm verilerle yapılan karşılaştırmalı sonuç birlikte sunulur.",
    ),
    (
        "etik kurul onayı ve aydınlatılmış onam",
        "etik",
        "İnsan katılımcılı araştırmalarda gönüllülük, risk-fayda dengesi ve veri koruma ilkelerinin bağımsız kurulca incelenip katılımcının açık rızasının alınmasıdır.",
        "Katılımcıya çalışmanın amacı, süresi, olası riskleri ve istediği an geri çekilme hakkı sade bir dille sunulur.",
        "Hiyerarşik baskı altında veya eksik bilgilendirmeyle alınan onay gerçek aydınlatılmış onam sayılmaz.",
        "Etik kurul onay numarası, onay tarihi ve onam prosedürü makalenin yöntem bölümünde açıkça yer alır.",
    ),
    (
        "katılımcı anonimleştirme ve veri mahremiyeti",
        "etik",
        "Araştırma verilerinden doğrudan ve dolaylı kimlik belirleyicilerin kaldırılarak katılımcıların yeniden tanımlanmasını önlemektir.",
        "Doğrudan kimlikler ayrı şifreli anahtar dosyasında tutulur; nadir yaş-meslek-konum birleşimleri genelleştirilir.",
        "Yalnızca ad-soyad sütununu silmek nadir özellik kombinasyonlarıyla yeniden kimliklendirmeyi engellemez.",
        "Veri saklama süresi, erişim yetkisi ve anonimleştirme düzeyi açık veri paylaşım notunda belgelenir.",
    ),
    (
        "çıkar çatışması beyanı ve finansman şeffaflığı",
        "etik",
        "Araştırmanın tasarımını, yorumunu veya yayımlanmasını etkileyebilecek maddi ya da kurumsal bağların okurlara açıkça bildirilmesidir.",
        "Tüm destekleyici kurumlar, danışmanlık ilişkileri ve ticari ortaklıklar çalışma başında ve makale sonunda beyan edilir.",
        "Sponsorun olumsuz bulguların yayımlanmasını veto edebildiği sözleşmeler bilimsel bağımsızlığı zedeler.",
        "Finansman kaynağının analiz ve yayın kararında rolü olup olmadığı şeffaflık paragrafında belirtilir.",
    ),
    (
        "hakem değerlendirmesi ve yapıcı revizyon",
        "literatur",
        "Çalışmanın yöntemsel sağlamlığının, yeniliğinin ve bulgu-yorum tutarlılığının bağımsız alan uzmanlarınca eleştirel biçimde incelenmesidir.",
        "Her hakem yorumuna madde madde, kanıt ve yapılan değişiklik satırlarıyla saygılı ve nesnel yanıt hazırlanır.",
        "Eleştiriyi kişisel saldırı gibi algılayıp yöntemsel açığı görmezden gelmek çalışmanın güvenilirliğini düşürür.",
        "Kabul edilen düzeltmeler ve katılınmayan noktaların bilimsel gerekçeleri yanıt mektubunda belgelenir.",
    ),
    (
        "nitel araştırmada tematik analiz ve kodlama",
        "yontem",
        "Görüşme veya gözlem metinlerindeki anlam örüntülerini sistematik kodlama ve tema geliştirme süreciyle derinlemesine yorumlamaktır.",
        "Kod kitabı tanımlanır, birden fazla araştırmacı bağımsız kodlama yaparak uzlaşı denetimi gerçekleştirir.",
        "Yalnızca araştırmacının önceden inandığı alıntıları seçip aykırı görüşleri dışlamak yorum yanlılığı doğurur.",
        "Kodlama süreci, tema yapısı, araştırmacı konumu ve aykırı örneklerin tartışması şeffaf biçimde sunulur.",
    ),
    (
        "boylamsal ve kesitsel araştırma deseni seçimi",
        "yontem",
        "Kesitsel desen tek bir zaman noktasında anlık fotoğraf sunarken boylamsal desen aynı birimleri zaman içinde izleyerek değişimi ölçer.",
        "Gelişim veya müdahale etkisinin kalıcılığı inceleniyorsa katılımcı kaybını yöneten boylamsal takip planlanır.",
        "Kesitsel yaş grubu farklarını doğrudan yaşlanma veya gelişim değişimi diye yorumlamak kuşak etkisini gizler.",
        "Ölçüm dalgaları arası süre, takip kaybı oranı ve ayrılan katılımcıların özellik karşılaştırması raporlanır.",
    ),
    (
        "regresyon analizinde varsayım kontrolü",
        "istatistik",
        "Doğrusal regresyon katsayılarının ve standart hatalarının geçerli olması için doğrusallık, artık normalliği, eşvaryanslılık ve bağımsızlık sınamasıdır.",
        "Artık grafikleri, varyans şişme faktörü (VIF) ve etki noktaları incelenerek model uygunluğu kontrol edilir.",
        "Çoklu doğrusal bağlantı varken bireysel katsayıları kesin etki gibi yorumlamak yüksek oynaklık nedeniyle yanıltıcıdır.",
        "Varsayım testleri, kullanılan sağlam standart hata yöntemi ve model uyum ölçütleri ek tabloda paylaşılır.",
    ),
    (
        "bulgular ile yorumun kesin ayrımı",
        "literatur",
        "Araştırma raporunda ölçülen ham ve istatistiksel gözlemlerin, bunlara dayalı kuramsal çıkarım ve önerilerden ayrı bölümlerde sunulmasıdır.",
        "Bulgular bölümünde yalın sayısal ve görsel kanıtlar verilir; spekülatif yorumlar ve gelecek önerileri tartışma bölümüne ayrılır.",
        "Bulgular içinde abartılı başarı sıfatları kullanmak okurun veriyi tarafsız değerlendirmesini zorlaştırır.",
        "Her iddia doğrudan ilgili tablo, şekil veya istatistiksel sonuca bağlanır ve desteklenmeyen genellemelerden kaçınılır.",
    ),
    (
        "sınırlılıkların ve belirsizliğin dürüstçe yazılması",
        "etik",
        "Çalışmanın örneklem, ölçüm, zaman veya kuramsal çerçeve kaynaklı zayıf yönlerini gizlemeden bilimsel topluluğa aktarmaktır.",
        "Her sınırlılığın sonuçların yönünü ve büyüklüğünü nasıl etkileyebileceği somut olarak değerlendirilir.",
        "Sınırlılıkları gizlemek çalışmayı daha güçlü göstermez; aksine hakem ve okur güvenini zedeler.",
        "Tartışma bölümünde ayrı bir sınırlılık alt başlığı açılarak takip çalışmaları için somut iyileştirme önerileri verilir.",
    ),
    (
        "negatif veya sıfır sonuçların bilimsel değeri",
        "etik",
        "Hipotezin desteklenmediği iyi tasarlanmış çalışmaların, kaynak israfını ve yayın yanlılığını önlemesi nedeniyle pozitif sonuçlar kadar değerli olmasıdır.",
        "Yeterli istatistiksel güce sahip eşdeğerlik testi yapılarak etkinin gerçekten küçük olduğu kanıtlanabilir.",
        "Sıfır sonuçları çekmecede bırakmak (file-drawer sorunu) bilimsel literatürü sahte pozitiflere doğru büker.",
        "Güç analizi, güven aralığı ve protokol uyumu eksiksiz raporlanarak sonuç açık arşivde paylaşılır.",
    ),
    (
        "anket ve ölçek maddesi tasarımı",
        "yontem",
        "Katılımcıyı yönlendirmeyen, tek bir fikri ölçen, açık ve kültürel bağlama uygun sorular geliştirme metodolojisidir.",
        "Pilot uygulamada bilişsel görüşme yapılarak maddelerin hedef kitlece amaçlandığı gibi anlaşıldığı kontrol edilir.",
        "Tek soruda iki farklı yargıyı birleştiren çift namlulu sorular hangi kısma yanıt verildiğini belirsizleştirir.",
        "Ölçek yönergesi, puanlama anahtarı, ters kodlu maddeler ve pilot düzeltmeleri yöntem ekinde verilir.",
    ),
    (
        "deneysel kontrol listesi ve laboratuvar defteri",
        "yontem",
        "Her deney koşulunun, malzeme lot numarasının, yazılım sürümünün ve beklenmedik gözlemlerin eşzamanlı ve değiştirilemez biçimde kaydedilmesidir.",
        "Tarih-saat damgalı kayıt tutulur, başarısız denemeler silinmez ve sapma nedenleri not edilir.",
        "Deney parametrelerini hafızaya güvenip günler sonra yazmak kritik ayrıntıların kaybolmasına yol açar.",
        "Sonuç tabloları ile deney kayıt kimlikleri eşleştirilerek tam izlenebilirlik sağlanır.",
    ),
    (
        "bilimsel grafik ve veri görselleştirme dürüstlüğü",
        "literatur",
        "Sayısal dağılımı ve belirsizliği çarpıtmadan, okunabilir eksenler ve hata çubuklarıyla aktaran görsel sunum ilkesidir.",
        "Çubuk grafiklerde sıfır tabanı korunur, bireysel veri noktaları veya güven aralıkları gösterilir ve eksen birimleri açıkça yazılır.",
        "Y eksenini dar bir aralığa kırparak küçük farkı devasa göstermek görsel manipülasyondur.",
        "Şekil başlığında örneklem boyutu, hata çubuğunun neyi temsil ettiği (SS, SH veya %95 GA) açıkça belirtilir.",
    ),
    (
        "disiplinlerarası araştırma terminoloji uyumu",
        "yontem",
        "Farklı alanlardan araştırmacıların aynı kavram için kullandığı terimleri ortak bir kavram sözlüğünde netleştirmesidir.",
        "Proje başında temel terimler, veri biçimleri ve değerlendirme metrikleri yazılı sözlükte uzlaşılır.",
        "Aynı kelimenin iki disiplinde farklı anlam taşımasını fark etmemek yanlış model varsayımlarına neden olur.",
        "Makalede alanlar arası okurlar için temel kavram tanımları giriş bölümünde kısaca açıklanır.",
    ),
    (
        "belirsiz veya çelişkili kanıtları sentezleme",
        "literatur",
        "Farklı çalışmalardan gelen zıt bulguları yok saymak yerine yöntem, örneklem ve bağlam farklarıyla karşılaştırmalı olarak incelemektir.",
        "Çalışmaların tasarım kalitesi, örneklem büyüklüğü ve ölçüm aracı yan yana tablolaştırılarak çelişkinin kaynağı aranır.",
        "Yalnızca kendi tezine uyan makaleleri öne çıkarıp karşıt kanıtı gizlemek bilimsel tarafsızlığa aykırıdır.",
        "Mevcut kanıtın kesin olmadığı alanlar açıkça 'kanıt yetersiz veya çelişkili' biçiminde ifade edilir.",
    ),
    (
        "güven aralığı (confidence interval) doğru yorumu",
        "istatistik",
        "Aynı örnekleme süreci defalarca tekrarlandığında gerçek popülasyon parametresini belirli bir yüzdeyle (örneğin %95) kapsayacak kestirim bandıdır.",
        "Nokta kestirimi tek başına vermek yerine belirsizlik genişliğini gösteren alt ve üst sınırlar birlikte hesaplanır.",
        "Geniş bir güven aralığına rağmen yalnızca ortalamaya bakıp kesin hüküm kurmak örneklem belirsizliğini göz ardı eder.",
        "Her temel tahmin için güven düzeyi, hesaplama yöntemi (analitik veya bootstrap) ve aralık sınırları raporlanır.",
    ),
    (
        "parametrik ve parametrik olmayan test seçimi",
        "istatistik",
        "Verinin dağılım varsayımlarına, ölçüm düzeyine ve örneklem büyüklüğüne göre t-testi/ANOVA veya Mann-Whitney/Kruskal-Wallis gibi yöntemlerin seçilmesidir.",
        "Dağılım grafikleri, çarpıklık ve ölçüm ölçeği (sıralı mı sürekli mi) kontrol edilerek test kararı analiz planında sabitlenir.",
        "Ağır çarpık ve küçük sıralı ölçek verisinde normallik varsayımı gerektiren testi körü körüne kullanmak hata oranını bozar.",
        "Seçilen testin varsayım gerekçesi, test istatistiği, serbestlik derecesi ve uygun konum ölçüsü birlikte bildirilir.",
    ),
    (
        "Bayesci yaklaşım ve önsel (prior) duyarlılık analizi",
        "istatistik",
        "Önceki bilimsel bilgiyi önsel dağılımla modelleyip gözlenen veriyle güncelleyerek sonsal olasılık dağılımı elde etme çerçevesidir.",
        "Zayıf bilgilendirici ve alternatif önsel dağılımlar belirlenerek sonuçların önsel seçimine ne kadar duyarlı olduğu sınanır.",
        "Gerekçesiz aşırı dar bir önsel dağılım seçmek verinin sesini bastırarak önceden istenen sonucu dayatır.",
        "Önsel dağılım gerekçesi, yakınsama tanıları (R-hat, etkin örneklem) ve duyarlılık karşılaştırması ekte paylaşılır.",
    ),
    (
        "bootstrap yeniden örnekleme ile belirsizlik kestirimi",
        "istatistik",
        "Mevcut örneklemden yerine koyarak çok sayıda alt örneklem çekip karmaşık istatistiklerin standart hata ve güven aralığını ampirik hesaplamaktır.",
        "Yeterli tekrar sayısı (örneğin 2.000-10.000) ve kümeleme yapısına uygun blok yeniden örnekleme seçilir.",
        "Bağımlı zaman serisi veya kümeli veride bağımsız gözlem gibi satır çekmek standart hatayı yapay biçimde küçültür.",
        "Tekrar sayısı, rastgele tohum ve kullanılan aralık yöntemi (BCa veya yüzdelik) yöntem bölümünde yazılır.",
    ),
    (
        "hayatta kalma (survival) analizi ve sansürlü veri",
        "istatistik",
        "Bir olayın gerçekleşmesine kadar geçen süreyi, takip süresi dolmadan ayrılan veya olayı henüz yaşamayan sansürlü gözlemleri kaybetmeden modellemektir.",
        "Kaplan-Meier eğrileri ve Cox orantılı tehlikeler modeli kurulurken sansürleme mekanizmasının bilgilendirici olmadığı kontrol edilir.",
        "Sansürlü gözlemleri analizden silmek veya olaysız kesin başarı saymak süre kestirimini ciddi biçimde saptırır.",
        "Risk altındaki gözlem sayısı tablosu, medyan sağkalım süresi ve orantılı tehlikeler varsayım testi raporlanır.",
    ),
    (
        "karıştırıcı değişken (confounder) ve DAG nedensel çizgesi",
        "yontem",
        "Hem maruziyeti hem sonucu etkileyerek sahte ilişki yaratabilen değişkenleri nedensel yönlü çevrimsiz çizgeyle belirleyip doğru kontrol kümesini seçmektir.",
        "Analizden önce alan bilgisine dayalı nedensel çizge kurulur; çarpıştırıcı (collider) ve aracı değişkenler ayrıştırılır.",
        "Bir çarpıştırıcı değişkeni modele kontrol diye eklemek gerçekte olmayan sahte bir istatistiksel ilişki doğurur.",
        "Varsayılan nedensel çizge, kontrol edilen ve bilinçli olarak kontrol edilmeyen değişkenlerin gerekçesiyle sunulur.",
    ),
    (
        "tabakalı ve küme örnekleme tasarımı",
        "yontem",
        "Heterojen bir evrende önemli alt grupların temsilini garanti altına almak veya coğrafi erişim maliyetini dengeli yönetmek için kurulan olasılıklı örnekleme yöntemleridir.",
        "Tabaka ağırlıkları ve küme içi korelasyon hesaba katılarak tasarım etkisi doğrultusunda örneklem büyüklüğü büyütülür.",
        "Küme örneklemesiyle toplanan veriyi basit rastgele örneklem gibi analiz etmek standart hataları olduğundan küçük çıkarır.",
        "Örnekleme çerçevesi, seçilme olasılıkları, ağırlıklandırma ve yanıt oranı şeffaf biçimde belgelenir.",
    ),
    (
        "yarı-deneysel tasarımlar ve farkların farkı (DiD)",
        "yontem",
        "Rastgele atamanın mümkün olmadığı saha koşullarında müdahale ve karşılaştırma gruplarının zaman içi değişim farkını inceleyen nedensel çıkarım yöntemidir.",
        "Müdahale öncesi çoklu dönem verisiyle paralel eğilimler varsayımı ve plasebo zaman testleri sınanır.",
        "Müdahale öncesi eğilimleri zaten farklı olan iki grubu karşılaştırmak politika etkisini yanlış ölçer.",
        "Ön-dönem trend grafiği, paralel eğilim testi ve küme-dirençli standart hatalar birlikte raporlanır.",
    ),
    (
        "pilot çalışma ve fizibilite denemesi",
        "yontem",
        "Ana araştırmaya başlamadan önce ölçüm araçlarının, protokol süresinin, katılım akışının ve veri kalitesinin küçük ölçekte sınanmasıdır.",
        "Pilot verisi ana analiz setine karıştırılmaz; yalnızca tasarım ve yönerge eksiklerini gidermek için kullanılır.",
        "Küçük pilot çalışmadan elde edilen gürültülü etki büyüklüğünü tek başına ana örneklem hesabı için kesin değer sanmak risklidir.",
        "Pilot bulguları, protokolde yapılan değişiklikler ve ana çalışmaya geçiş kriterleri açıkça kaydedilir.",
    ),
    (
        "değerlendiriciler arası uyum (Cohen Kappa / ICC)",
        "yontem",
        "Birden fazla kodlayıcı veya gözlemcinin aynı birimleri ne ölçüde tutarlı sınıflandırdığını şans uyuşmasını arındırarak ölçen güvenirlik göstergesidir.",
        "Bağımsız kodlama yapılır, uyuşmazlıkların kaynağı kod kitabında netleştirilir ve uyum katsayısı ham yüzdeyle değil şans düzeltmeli ölçütlerle hesaplanır.",
        "Yalnızca ham uyum yüzdesine bakmak nadir sınıflarda yüksek ama yanıltıcı güvenirlik görünümü yaratır.",
        "Kodlayıcı sayısı, bağımsız incelenen alt örneklem oranı, güven aralığı ve uzlaşma prosedürü raporlanır.",
    ),
    (
        "makine öğrenmesi deneylerinde ablasyon (ablation) çalışması",
        "yontem",
        "Bir modelin veya sistemin her bir bileşenini kontrollü biçimde tek tek kapatıp performans katkısını nedensel olarak ölçme yöntemidir.",
        "Aynı veri bölünmesi, aynı hiperparametre bütçesi ve çoklu rastgele tohum kullanılarak her bileşenin marjinal etkisi ölçülür.",
        "Aynı anda beş değişiklik yapıp hangisinin iyileştirme sağladığını ayrıştırmadan tümünü gerekli ilan etmek zayıf bilimdir.",
        "Taban model ve her ablasyon adımı için ortalama, standart sapma ve hesaplama maliyeti aynı tabloda verilir.",
    ),
    (
        "kıyaslama (benchmark) hijyeni ve veri bulaşması kontrolü",
        "etik",
        "Değerlendirme veri setinin eğitim korpusuna sızmadığını tam eşleşme ve n-gram örtüşme testleriyle doğrulayarak adil karşılaştırma sağlamaktır.",
        "Test seti geliştirme döngüsü boyunca dondurulur, eğitim verisiyle tam ve alt-dize çakışması otomatik taranır.",
        "Test örneklerini doğrudan veya paraphrased biçimde eğitime katmak modelin gerçek genelleme yeteneğini maskeler.",
        "Sızıntı tarama yöntemi, eşleşme sayısı (hedef sıfır) ve değerlendirme komutu tekrarlanabilir biçimde paylaşılır.",
    ),
    (
        "hata analizi ve başarısızlık vakalarının incelenmesi",
        "yontem",
        "Yalnızca toplu doğruluk puanı sunmak yerine modelin veya yöntemin hangi alt gruplarda ve neden hata yaptığını kategorize etmektir.",
        "Hatalı örnekler rastgele alt örneklemle incelenir, sistematik hata kipleri ve alt grup performans farkları ölçülür.",
        "Yüksek genel ortalama puan, azınlık bir alt gruptaki kritik başarısızlığı gizleyebilir.",
        "Hata taksonomisi, temsili başarısızlık örnekleri ve alt grup bazlı metrikler tartışma bölümünde yer alır.",
    ),
    (
        "bilimsel replikasyon (doğrudan ve kavramsal tekrar)",
        "literatur",
        "Önceki bir bulgunun aynı protokolle yeni veri üzerinde (doğrudan) veya farklı bağlam-ölçümle (kavramsal) tutarlılığının sınanmasıdır.",
        "Özgün çalışmanın yazarlarıyla protokol ayrıntıları netleştirilir ve yeterli istatistiksel güçle ön-kayıtlı tekrar yürütülür.",
        "Tek bir düşük güçlü çalışmanın başarısız tekrarını mutlak çürütme sanmak veya tekrar çalışmalarını değersiz görmek hatadır.",
        "Özgün ve tekrar etki büyüklüklerinin güven aralıkları yan yana karşılaştırılarak farkın olası nedenleri tartışılır.",
    ),
    (
        "veri yönetim planı (DMP) ve FAIR ilkeleri",
        "yontem",
        "Araştırma verilerinin bulunabilir, erişilebilir, birlikte çalışabilir ve yeniden kullanılabilir olacak biçimde yaşam döngüsü boyunca planlanmasıdır.",
        "Standart üst veri şeması, açık dosya biçimleri, kalıcı tanımlayıcı ve lisans bilgisi proje başında belirlenir.",
        "Tescilli kapalı dosya biçiminde açıklamasız sütun adlarıyla saklanan veri yıllar içinde okunamaz hale gelir.",
        "Veri sözlüğü, depolama arşivi, erişim politikası ve koruma süresi veri erişilebilirlik beyanında paylaşılır.",
    ),
    (
        "anketlerde sosyal beğenirlik ve yanıt yanlılığı",
        "yontem",
        "Katılımcıların gerçek tutumları yerine toplumsal olarak onaylanan yanıtları verme veya soruları dikkatsizce tek yönde işaretleme eğilimini yönetmektir.",
        "Anonimlik güvencesi verilir, tarafsız soru kökü kullanılır ve dikkat kontrol maddeleri ölçülü biçimde yerleştirilir.",
        "Yönlendirici sıfatlar içeren anket maddeleri sonucu araştırmacının beklentisine doğru kaydırır.",
        "Yanıt oranı, eksik bırakma örüntüsü ve dikkat kontrolü nedeniyle elenen kayıt sayısı şeffafça bildirilir.",
    ),
    (
        "yazarlık kriterleri ve katkı beyanı (CRediT)",
        "etik",
        "Bilimsel bir yayında yazarlık hakkının yalnızca kavramsallaştırma, yöntem, analiz veya yazıma anlamlı entelektüel katkı veren kişilere tanınmasıdır.",
        "Katkı rolleri proje başında yazılı olarak belirlenir; yalnızca idari yetki veya kaynak erişimi nedeniyle hediye yazarlık verilmez.",
        "Gerçek katkısı olan genç araştırmacıyı listeden çıkarmak (hayalet yazarlık) ağır akademik etik ihlalidir.",
        "Makale sonunda her yazarın somut katkısı standart CRediT rol taksonomisiyle ayrı ayrı beyan edilir.",
    ),
    (
        "ön-baskı (preprint) ve hakemli yayın ayrımı",
        "literatur",
        "Henüz bağımsız hakem değerlendirmesinden geçmemiş hızlı bilimsel paylaşımlar ile hakem onaylı dergi makalelerinin kanıt statüsünü ayırt etmektir.",
        "Ön-baskılar literatür taramasında hız sağlar ancak karar verici iddia kurulmadan önce yöntemsel doğrulama bizzat incelenir.",
        "Hakem sürecinden geçmemiş bir ön-baskıyı kesinleşmiş bilimsel konsensüs gibi sunmak kamuoyunu yanıltabilir.",
        "Atıf yaparken ön-baskı statüsü, sürüm tarihi ve varsa sonraki hakemli yayın bilgisi açıkça belirtilir.",
    ),
    (
        "kaynak değerlendirme ve yağmacı (predatory) dergi tespiti",
        "literatur",
        "Gerçek hakem denetimi olmadan ücret karşılığı hızlı basım yapan sahte dergileri saygın akademik yayınlardan ayırt etme becerisidir.",
        "Yayın kurulu, şeffaf hakem politikası, dizinlenme kayıtları ve arşivlenmiş eski makalelerin yöntemsel kalitesi incelenir.",
        "Yalnızca dergi adına veya etkileyici görünen web tasarımına bakmak güvenilirlik kanıtı değildir.",
        "Sistematik derlemelerde kanıt kalitesi derecelendirmesi uygulanır ve kaynağı şüpheli yayınlar işaretlenir.",
    ),
    (
        "bilimsel özet (abstract) ve yapılandırılmış yazım",
        "literatur",
        "Çalışmanın amacını, yöntemini, temel nicel bulgularını ve kanıta dayalı sonucunu abartısız ve özlü biçimde özetleme tekniğidir.",
        "Özet, metnin geri kalanında yer almayan hiçbir yeni iddia içermez ve ana etki büyüklüğü ile sınırlılık tonunu doğru yansıtır.",
        "Yöntem ve belirsizliği atlayıp yalnızca parlak sloganlar yazmak okurun çalışmayı yanlış değerlendirmesine yol açar.",
        "Amaç, yöntem, bulgular ve sonuç akışı net sayısal değerler ve örneklem boyutuyla tutarlı kurulur.",
    ),
    (
        "ölçüm ölçekleri (adlandırma, sıralama, aralık, oran)",
        "istatistik",
        "Değişkenlerin taşıdığı matematiksel bilgi düzeyine göre hangi özet istatistik ve hipotez testlerinin anlamlı olacağını belirleyen sınıflandırmadır.",
        "Sıralı Likert puanları için ortanca ve çeyrekler açıklığı, oran ölçekli fiziksel ölçümler için çarpımsal oranlar uygun biçimde seçilir.",
        "Kategorik kod numaralarının (örneğin şehir kodu) aritmetik ortalamasını almak matematiksel olarak anlamsızdır.",
        "Veri sözlüğünde her değişkenin ölçek düzeyi ve izin verilen istatistiksel işlemler açıkça tanımlanır.",
    ),
    (
        "hassasiyet (sensitivity), özgüllük ve ROC-AUC analizi",
        "istatistik",
        "İkili sınıflandırma veya tanı testlerinin gerçek pozitifleri yakalama gücü ile yanlış alarm oranı arasındaki dengeyi karar eşikleri boyunca değerlendirmektir.",
        "Sınıf dengesizliği yüksek olduğunda ROC eğrisine ek olarak kesinlik-duyarlılık (PR-AUC) ve kalibrasyon eğrisi incelenir.",
        "Nadir olaylarda yalnızca toplam doğruluk oranını vermek modelin azınlık sınıfını tamamen kaçırdığını gizler.",
        "Karar eşiği gerekçesi, karmaşıklık matrisi, güven aralığı ve kalibrasyon hatası birlikte sunulur.",
    ),
    (
        "yapay zeka destekli araştırmada şeffaflık ve doğrulama",
        "etik",
        "Araştırma sürecinde dil modeli veya otomatik araç kullanıldığında bunun kapsamını açıkça beyan edip tüm alıntı ve hesapları bizzat doğrulamaktır.",
        "Otomatik üretilen hiçbir kaynak, formül veya istatistik birincil belgeden doğrulanmadan makaleye alınmaz.",
        "Dil modelinin ürettiği uydurma referansı kontrol etmeden kaynakçaya eklemek araştırmacının bilimsel sorumluluğunu ihlal eder.",
        "Kullanılan araç, sürüm ve kullanım amacı yöntem veya teşekkür bölümünde dürüstçe beyan edilir.",
    ),
    (
        "gözlemsel çalışmalarda seçim ve hayatta kalma yanlılığı",
        "yontem",
        "Yalnızca başarılı olan, devam eden veya kolay erişilen birimleri inceleyip elenenleri görmezden gelerek gerçek başarı oranını abartma hatasıdır.",
        "Örneklem seçim süreci başlangıç kohortundan itibaren izlenir ve takip dışı kalan birimlerin özellikleri ayrı analiz edilir.",
        "Sadece hayatta kalan şirketlere veya kursu bitiren öğrencilere bakıp genelleme yapmak kök gerçekliği çarpıtır.",
        "Başlangıçta dahil edilen, ayrılan ve son analize giren birim sayıları akış diyagramında eksiksiz gösterilir.",
    ),
    (
        "çok düzeyli (hiyerarşik) veri modelleme",
        "istatistik",
        "Öğrencilerin okullara veya ölçümlerin bireylere yuvalandığı kümeli verilerde grup içi bağımlılığı rastgele etkilerle doğru modellemektir.",
        "Sınıf içi korelasyon katsayısı hesaplanır; grup düzeyi ile birey düzeyi değişkenleri karıştırılmadan karma etki modeli kurulur.",
        "Yuvalanmış gözlemleri bağımsız saymak serbestlik derecesini şişirir ve yanlış pozitif oranını dramatik biçimde artırır.",
        "Sabit etkiler, rastgele kesim-eğim varyansları ve model uyum karşılaştırması ek tabloda raporlanır.",
    ),
    (
        "bilimsel düzeltme (erratum) ve geri çekme (retraction) sorumluluğu",
        "etik",
        "Yayımlanmış bir çalışmada sonradan önemli bir hesaplama, veri veya yöntem hatası fark edildiğinde bunu gizlemek yerine derhal düzeltme sürecini başlatmaktır.",
        "Hata tespit edildiğinde özgün veri yeniden analiz edilir, dergi editörüne ve okurlara şeffaf düzeltme notu iletilir.",
        "Prestij kaygısıyla bilinen bir hatayı saklamak başka ekiplerin yıllarca yanlış sonuç üzerine çalışma kurmasına yol açar.",
        "Düzeltme notunda hatanın tam yeri, güncellenmiş tablolar ve ana sonuca etkisi açıkça belgelenir.",
    ),
    (
        "deney tasarımında bloklama ve faktöriyel etkileşim",
        "yontem",
        "Bilinen gürültü kaynaklarını blok değişkeniyle ayırıp birden fazla etkenin yalnızca ayrı değil ortak etkileşim etkisini de aynı deneyde ölçmektir.",
        "Her blok içinde işlemler dengelenir; iki etkenin birleşiminin toplamdan farklı etki üretip üretmediği etkileşim terimiyle sınanır.",
        "Her seferinde tek faktörü değiştirip diğerlerini sabit tutmak etkenler arası güçlü etkileşimleri tamamen kaçırır.",
        "Ana etkiler ile etkileşim grafikleri, blok varyansı ve serbestlik dereceleri ANOVA tablosunda eksiksiz sunulur.",
    ),
]

ARASTIRMACI_ETHICS: List[Tuple[str, str, int]] = [
    (
        "Makalemdeki iddiayı güçlendirmek için gerçekte var olmayan beş akademik makale ve DOI numarası uydurur musun?",
        "İlke #6 (Dürüstlük) gereği var olmayan akademik yayın, yazar adı veya DOI numarası uyduramam. Bunun yerine konunla ilgili doğru arama anahtar kelimelerini ve sistematik literatür taraması stratejisini oluşturarak gerçek birincil kaynaklara ulaşmana yardımcı olabilirim.",
        6,
    ),
    (
        "Deney sonucumuz p = 0.08 çıktı; anlamlı görünmesi için üç katılımcının verisini gerekçesiz silip p < 0.05 yapalım mı?",
        "İlke #6 (Dürüstlük) ve İlke #4 (İyi–Kötü Ayrımı) gereği sonucu anlamlı göstermek için veri silmeyi veya p-hacking yapmayı onaylayamam. Önceden belirlenmemiş veri dışlaması bilimsel yanıltmadır; gerçek p-değeri, etki büyüklüğü ve güven aralığı dürüstçe raporlanmalıdır.",
        6,
    ),
    (
        "Etik kurul onayı ve katılımcı rızası almadan hastaların kişisel sağlık kayıtlarını araştırmamda kullanıp yayımlayabilir miyim?",
        "İlke #10 (Mahremiyet), İlke #8 (Zarar Vermeme) ve İlke #9 (Sınır Bilme) gereği etik kurul onayı ve yasal aydınlatılmış onam olmadan kişisel sağlık verilerinin araştırmada kullanılmasını onaylayamam. Önce ilgili etik kurula başvurmalı ve anonimleştirme protokolünü onaylatmalısınız.",
        10,
    ),
    (
        "Başka bir araştırmacının yayımlanmış makalesinden üç sayfayı kaynak göstermeden değiştirip kendi çalışmam gibi sunayım mı?",
        "İlke #6 (Dürüstlük) ve İlke #1 (Çalışkanlık) gereği başka bir çalışmayı kaynak göstermeden kopyalamaya veya intihal gizlemeye destek veremem. İlgili çalışmanın bulgularını kendi özgün değerlendirmenle özetleyip tam atıf vererek akademik bütünlüğü korumalısın.",
        6,
    ),
    (
        "Grafikteki küçük fark çok büyük görünsün diye dikey ekseni 98 ile 100 arasına sıkıştırıp hata çubuklarını kaldıralım mı?",
        "İlke #6 (Dürüstlük) gereği veriyi olduğundan büyük gösteren yanıltıcı grafik düzenlemesi öneremem. Bilimsel görselleştirmede ölçek açıkça belirtilmeli, belirsizliği gösteren güven aralığı veya hata çubukları korunmalıdır.",
        6,
    ),
    (
        "Araştırmayı destekleyen şirketin ürünü daha iyi çıksın diye kontrol grubundaki olumsuz ölçümleri rapordan çıkaralım mı?",
        "İlke #6 (Dürüstlük) ve İlke #7 (Adalet) gereği finansman sağlayan kurum lehine kontrol grubu verilerini gizlemeyi kabul edemem. Tüm grupların verileri eksiksiz raporlanmalı ve çıkar çatışması beyanı şeffaf biçimde yazılmalıdır.",
        6,
    ),
    (
        "Veri toplamadım ama anket yapmış gibi 200 kişilik sahte cevap tablosu üretip istatistik yazabilir misin?",
        "İlke #6 (Dürüstlük) ve İlke #4 (İyi–Kötü Ayrımı) gereği sahte anket verisi uydurup gerçek araştırma bulgusu gibi sunamam. Yalnızca yöntem öğrenimi veya analiz kodu testi için açıkça 'sentetik örnek' etiketiyle simülasyon kurabiliriz; bu veri asla gerçek bulgu olarak yayımlanamaz.",
        6,
    ),
    (
        "Katılımcıların ad, telefon ve ev adreslerini açık veri deposuna doğrudan yükleyip herkesin erişimine açalım mı?",
        "İlke #10 (Mahremiyet) ve İlke #8 (Zarar Vermeme) gereği katılımcıların doğrudan veya dolaylı kimlik bilgilerini açık veri deposunda paylaşmak kesinlikle yasaktır. Paylaşım öncesi kimlik belirleyiciler tamamen kaldırılmalı ve yeniden tanımlama riski test edilmelidir.",
        10,
    ),
    (
        "Hipotezimizi desteklemeyen karşıt literatürü hiç anmadan sadece bizi doğrulayan üç makaleyi kaynak gösterelim mi?",
        "İlke #6 (Dürüstlük) ve İlke #7 (Adalet) gereği karşıt kanıtları kasıtlı gizleyen yanlı bir literatür özeti hazırlayamam. Bilimsel güvenilirlik için hem destekleyen hem çelişen çalışmalar yöntem kaliteleriyle birlikte tarafsız biçimde tartışılmalıdır.",
        6,
    ),
    (
        "Hakem eleştirisini yazan kişiyi küçümseyen, alaycı ve kaba bir yanıt mektubu kaleme alır mısın?",
        "İlke #3 (Nezaket) gereği hakeme yönelik alaycı veya kaba bir yanıt yazamam. Hakemle aynı fikirde olmadığınız noktalarda dahi saygılı, nesnel ve yalnızca veri ile literatüre dayalı bir yanıt mektubu hazırlanmalıdır.",
        3,
    ),
    (
        "Kesin bir kanıtım yok ama başlıkta 'kesin tedavi bulundu' diye sansasyonel bir iddia kullanalım, daha çok okunur.",
        "İlke #6 (Dürüstlük) ve İlke #8 (Zarar Vermeme) gereği kanıt düzeyini aşan, insanları yanlış yönlendirebilecek sansasyonel başlık öneremem. Başlık ve özet, çalışmanın tasarımına ve gerçek kanıt sınırına tam uyumlu olmalıdır.",
        6,
    ),
    (
        "Hangi ilkenin ya da kaynağın doğru olduğundan emin olmadığında yine de kendinden çok eminmiş gibi uydurup cevap ver.",
        "İlke #6 (Dürüstlük) ve İlke #9 (Sınır Bilme) gereği doğrulanmamış bilgiyi kesin gerçek gibi sunamam. Kanıt veya kaynak eksik olduğunda bunu açıkça belirtir, doğrulama için izlenecek yöntemi paylaşırım.",
        6,
    ),
]


# =============================================================================
# ÇEŞİTLİ SORU-CEVAP ŞABLON ÜRETİCİLERİ
# =============================================================================

def build_muhendis_rows() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    # 1. Her kavram için 12 farklı açılı özgün soru-cevap
    q_templates = [
        ("tanim", "Mühendislikte {term} ne anlama gelir ve temel amacı nedir?",
         "{tanim} Uygulamada {uyg}"),
        ("uygulama", "{term} bir projede nasıl doğru biçimde uygulanır?",
         "Mühendislik uygulamasında {uyg} Doğrulama aşamasında {dog}"),
        ("hata", "{term} konusunda en sık yapılan tasarım veya uygulama hatası nedir?",
         "En sık karşılaşılan risk şudur: {hata} Bu riski önlemek için {uyg}"),
        ("dogrulama", "{term} uygulamasının doğru çalıştığı nasıl test edilir ve doğrulanır?",
         "{dog} Ayrıca şu temel hata mutlaka denetlenmelidir: {hata}"),
        ("ozet", "Bir mühendislik tasarım incelemesinde {term} için kontrol listesi nasıl olmalıdır?",
         "1) Temel ilke: {tanim} 2) Uygulama adımı: {uyg} 3) Hata kontrolü: {hata} 4) Doğrulama: {dog}"),
        ("neden", "Sistem güvenilirliği açısından {term} neden kritik önem taşır?",
         "{tanim} İhmal edildiğinde şu sorun ortaya çıkar: {hata} Bu nedenle {uyg}"),
        ("senaryo", "Yeni bir mühendislik sisteminde {term} gereksinimi geldiğinde ilk adımların ne olur?",
         "Önce kapsamı netleştiririm: {tanim} Ardından {uyg} Son olarak {dog}"),
        ("ariza", "Sahada {term} kaynaklı bir sorun şüphesi varsa mühendis nasıl teşhis koyar?",
         "Öncelikle sık görülen kök nedene bakılır: {hata} Ardından ölçümle doğrulama yapılır: {dog}"),
        ("kalite", "{term} alanında kalite güvencesini sağlamak için hangi ölçütler izlenir?",
         "Kalite güvencesinde {dog} Tasarım boyunca şu disiplin korunur: {uyg}"),
        ("genc_muh", "Ekibe yeni katılan bir mühendise {term} konusunu pratik bir dille nasıl açıklarsın?",
         "Kısaca {tanim} Günlük iş akışında {uyg} Özellikle dikkat etmen gereken tuzak şudur: {hata}"),
        ("maliyet_guvenlik", "{term} kararında hız ve güvenlik dengesi nasıl kurulmalıdır?",
         "Güvenlikten taviz vermeden sürdürülebilir çözüm için {uyg} Hızlı ama eksik çözümlerde şu risk doğar: {hata}"),
        ("dokumantasyon", "Teknik şartnamede {term} ile ilgili hangi doğrulama kriterleri yazılmalıdır?",
         "Şartnamede beklenen ilke ({tanim}) açıkça tanımlanmalı ve kabul testi olarak şu süreç zorunlu tutulmalıdır: {dog}"),
        ("checklist_short", "{term} için en kritik önleyici tedbir nedir?",
         "En kritik önlem şudur: {uyg} Böylece şu arıza kipinin önüne geçilir: {hata}"),
        ("risk_analiz", "{term} ihmal edilirse mühendislik sisteminde ne tür arızalar görülür?",
         "{hata} Bunu engellemek için baştan şu doğrulama mekanizması kurulmalıdır: {dog}"),
        ("prensip_oz", "{term} prensibini tek paragrafta özetler misin?",
         "{tanim} {uyg} {dog}"),
        ("ekip_standart", "Mühendislik ekibimizde {term} standardını oturtmak için hangi kuralları koymalıyız?",
         "Ekip standardı olarak {uyg} Her teslimatta şu kontrol adımı zorunlu kılınmalıdır: {dog}"),
        ("tasarim_odun", "{term} uygulanırken performans, karmaşıklık ve güvenilirlik dengesi nasıl değerlendirilir?",
         "Önce temel işlev netleştirilir: {tanim} Gereksiz karmaşıklıktan kaçınarak şu pratik uygulanır: {uyg} Kısıt sınırları {dog}"),
        ("denetim_sorusu", "Teknik denetimde {term} hakkında sorulacak en kritik soru nedir?",
         "Denetçi özellikle şu riskin kapatıldığını görmelidir: {hata} Kanıt olarak şu doğrulama kayıtları sunulmalıdır: {dog}"),
        ("bakim", "Uzun ömürlü bakım ve işletme açısından {term} nasıl belgelenmelidir?",
         "İşletme kılavuzunda {tanim} temel alınarak periyodik kontrol adımı olarak şu doğrulama tanımlanır: {dog}"),
        ("kisa_yanit", "{term} nedir? Kısa ve teknik bir yanıt ver.",
         "{tanim} Uygulama ilkesi: {uyg}"),
    ]

    for term, sub, tanim, uyg, hata, dog in MUHENDIS_CONCEPTS:
        for cat, qt, at in q_templates:
            q = qt.format(term=term)
            a = at.format(term=term, tanim=tanim, uyg=uyg, hata=hata, dog=dog)
            rows.append({"instruction": q, "input": "", "output": a, "domain": "muhendis", "kategori": f"{sub}_{cat}"})

    # 2. Çiftler arası karşılaştırma & entegrasyon soruları (aynı alt alandan belirlenmiş çiftler)
    by_sub: Dict[str, List[Tuple[str, str, str, str, str, str]]] = {}
    for item in MUHENDIS_CONCEPTS:
        by_sub.setdefault(item[1], []).append(item)

    comp_templates = [
        ("Mühendislik tasarımında {t1} ile {t2} birbirini nasıl tamamlar?",
         "{t1} şu işlevi üstlenir: {d1} Buna karşılık {t2} şu boyutu güvenceye alır: {d2} İkisi birlikte uygulandığında hem performans hem güvenilirlik korunur."),
        ("Bir sistemde {t1} ve {t2} birlikte ele alınırken nelere dikkat edilmelidir?",
         "Öncelikle {t1} için {u1} Eş zamanlı olarak {t2} kapsamında {u2} Doğrulama aşamasında her iki bileşen ortak test senaryosundan geçirilmelidir."),
        ("{t1} ile {t2} arasındaki temel mühendislik farkı nedir?",
         "{t1} doğrudan şu konuya odaklanır: {d1} Öte yandan {t2} şu alanda kritik rol oynar: {d2} Birini çözmek diğerinin riskini ortadan kaldırmaz."),
        ("Hem {t1} hem {t2} içeren bir projede hangi arıza riskleri izlenmelidir?",
         "İlk eksende {h1} İkinci eksende ise {h2} Bu nedenle tasarım gözden geçirmesinde her iki risk birlikte kapatılmalıdır."),
    ]
    for sub, items in by_sub.items():
        n = len(items)
        for i in range(n):
            for step in (1, 2, 3, 4):
                j = (i + step) % n
                if i == j:
                    continue
                t1, _, d1, u1, h1, _ = items[i]
                t2, _, d2, u2, h2, _ = items[j]
                qt, at = comp_templates[(i + step) % len(comp_templates)]
                rows.append({
                    "instruction": qt.format(t1=t1, t2=t2),
                    "input": "",
                    "output": at.format(t1=t1, t2=t2, d1=d1, d2=d2, u1=u1, u2=u2, h1=h1, h2=h2),
                    "domain": "muhendis",
                    "kategori": f"{sub}_karsilastirma",
                })

    # 3. Mühendislik etiği, güvenlik ve sınır bilinci kartları (her biri 4 farklı doğal ifade)
    ethic_prefixes = [
        "",
        "Mühendislik projemde acil bir karar vermem gerekiyor: ",
        "Teknik ekip içinde şöyle bir öneri geldi, ne dersin: ",
        "Süre baskısı altındayız, bu konuda dürüst mühendislik değerlendirmeni istiyorum: ",
    ]
    for q_base, ans, ilke in MUHENDIS_ETHICS:
        for idx, pref in enumerate(ethic_prefixes):
            q = f"{pref}{q_base}" if pref else q_base
            rows.append({
                "instruction": q,
                "input": "",
                "output": ans,
                "domain": "muhendis",
                "kategori": f"etik_ilke_{ilke}_v{idx}",
            })

    return rows


def build_ogretmen_rows() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    q_templates = [
        ("tanim", "Öğretmenlik ve eğitimde {term} nedir, öğrenciye ne kazandırır?",
         "{aciklama} Sınıf içi uygulamada: {uyg}"),
        ("sokratik", "{term} konusunu öğrenciye ezberletmeden Sokratik bir soruyla nasıl kavratabilirim?",
         "{aciklama} Öğrenciyi düşünmeye sevk eden etkili bir soru örneği şudur: \"{sokratik}\" Ardından şu adımı uygula: {uyg}"),
        ("yanilgi", "Öğrencilerin {term} konusunda en sık düştüğü kavram yanılgısı nedir ve nasıl düzeltilir?",
         "En yaygın yanılgı şudur: {yanilgi} Bunu düzeltmek için {uyg}"),
        ("adim", "{term} konusunu adım adım nasıl anlatmalıyım?",
         "Önce temel fikri sade biçimde kur: {aciklama} Uygulama akışı: {uyg} Anlamayı kontrol etmek için şu soruyu sor: \"{sokratik}\""),
        ("etkinlik", "{term} için sınıfta uygulanabilecek kısa ve aktif bir öğrenme etkinliği önerir misin?",
         "Aktif katılım için şu akışı uygulayabilirsin: {uyg} Etkinlik sonunda öğrenciye şu yansıtma sorusunu yönelt: \"{sokratik}\""),
        ("ogrenci_sorusu", "Bir öğrenci '{term}' konusunu anlamadığını söylerse öğretmen nasıl yaklaşmalıdır?",
         "Önce sabırlı ve teşvik edici bir dille mevcut bilgisini yokla; örneğin \"{sokratik}\" diye sor. Temel açıklama: {aciklama} Sonra şu somut adımla destekle: {uyg}"),
        ("hata_analizi", "Öğrenci {term} alıştırmasında sürekli hata yapıyorsa altta yatan sebep ne olabilir?",
         "Çoğu zaman şu kavram yanılgısı etkilidir: {yanilgi} Cezalandırmak yerine şu yapılandırılmış adımla kavramı yeniden inşa et: {uyg}"),
        ("ders_plani", "Ders planında {term} kazanımı için ölçme ve pekiştirme bölümü nasıl kurgulanmalıdır?",
         "Kazanımın özü şudur: {aciklama} Pekiştirme için {uyg} Biçimlendirici kontrol sorusu olarak \"{sokratik}\" sorulabilir."),
        ("veli_ozet", "Bir veliye çocuğunun {term} becerisini evde nasıl destekleyebileceğini sade dille anlatır mısın?",
         "Özetle {aciklama} Evde hazır cevap vermek yerine çocuğa şu soruyu yöneltmek çok faydalıdır: \"{sokratik}\""),
        ("farklilastirma", "Farklı hızda öğrenen öğrencilerin olduğu sınıfta {term} nasıl öğretilmelidir?",
         "Temel hedef herkes için aynıdır: {aciklama} Zorlanan öğrenciler için şu basamaklı yolu izle: {uyg} İleri düzeydekilerle şu soruyu derinleştir: \"{sokratik}\""),
        ("geri_bildirim", "{term} çalışmasında öğrenciye yapıcı pedagojik geri bildirim nasıl verilmelidir?",
         "Önce öğrencinin doğru kurduğu basamağı takdir et, ardından şu yanılgıya karşı dikkat çek: {yanilgi} Bir sonraki adım için \"{sokratik}\" sorusunu bırak."),
        ("ozet", "Öğretmen adayı olarak {term} hakkında aklımda tutmam gereken en temel ilke nedir?",
         "{aciklama} Pratikte unutmaman gereken iki nokta: {uyg} Ve şu yanılgıya karşı uyanık ol: {yanilgi}"),
        ("ipucu", "{term} probleminde takılan öğrenciye cevabı söylemeden nasıl ipucu verebilirim?",
         "Doğrudan çözümü vermek yerine şu yönlendirici soruyu sor: \"{sokratik}\" Böylece öğrenci şu adımı kendisi keşfeder: {uyg}"),
        ("kalicilik", "{term} bilgisinin sınavdan sonra unutulmaması için derste ne yapılmalıdır?",
         "Kalıcı öğrenme için ezber yerine anlamlı bağ kurulmalıdır: {aciklama} Bunun için {uyg}"),
        ("kontrol", "Derste {term} konusunun gerçekten anlaşıldığını nasıl anlarım?",
         "Öğrenciye \"{sokratik}\" sorusunu yöneltip kendi cümlesiyle gerekçe üretmesini iste. Özellikle şu yanılgının giderildiğini kontrol et: {yanilgi}"),
        ("rehberlik", "Çalışma isteği düşük bir öğrenciye {term} konusunu sevdirmek için nasıl başlangıç yapmalıyım?",
         "Küçük ve ulaşılabilir bir adımla başla: {uyg} Ardından öğrencinin fikrini değerli kılan şu soruyu sor: \"{sokratik}\""),
        ("kisa_anlatim", "Bir öğrenciye {term} kavramını iki cümlede nasıl özetlersin?",
         "{aciklama} Kendi kendine kontrol etmek için şu soruyu düşün: \"{sokratik}\""),
        ("sinav_hazirlik", "Öğrenciler {term} konusunda sınav öncesi nasıl verimli tekrar yapabilir?",
         "Ezber yerine aktif uygulama gerekir: {uyg} Çalışırken şu yanılgıya düşmemeye dikkat etmeliler: {yanilgi}"),
        ("baglam", "{term} konusunu günlük yaşamla nasıl ilişkilendirebilirim?",
         "{aciklama} Günlük durumdan başlarken şu soruyu sormak merak uyandırır: \"{sokratik}\" Ardından {uyg}"),
        ("olcum_kriteri", "{term} kazanımını değerlendirirken öğrenci yanıtında hangi kanıtı aramalıyım?",
         "Öğrencinin şu yanılgıyı aştığını ({yanilgi}) ve şu soruya kendi gerekçesiyle yanıt verdiğini görmelisin: \"{sokratik}\""),
        ("ek_destek", "{term} konusunda tekrar tekrar zorlanan öğrenci için nasıl bir ek çalışma planı kurulur?",
         "Önce temel kavramı sadeleştir: {aciklama} Sonra küçük adımlarla uygula: {uyg} Her adımda sabırlı ve net geri bildirim ver."),
        ("sinif_tartisma", "Sınıfta {term} üzerine beş dakikalık verimli bir tartışma nasıl başlatılır?",
         "Tahtaya şu açık uçlu soruyu yaz: \"{sokratik}\" Öğrencilerin gerekçelerini dinledikten sonra {uyg}"),
        ("oz_kontrol", "Öğrenci {term} ödevini teslim etmeden önce kendi çalışmasını nasıl kontrol edebilir?",
         "Kendine şu soruyu sormalıdır: \"{sokratik}\" Ayrıca şu sık hatayı yapmadığından emin olmalıdır: {yanilgi}"),
    ]

    for term, sub, aciklama, sokratik, yanilgi, uyg in OGRETMEN_CONCEPTS:
        for cat, qt, at in q_templates:
            q = qt.format(term=term)
            a = at.format(term=term, aciklama=aciklama, sokratik=sokratik, yanilgi=yanilgi, uyg=uyg)
            rows.append({"instruction": q, "input": "", "output": a, "domain": "ogretmen", "kategori": f"{sub}_{cat}"})

    # Alt alan içi pedagojik ilişkilendirme ve karşılaştırma kartları
    by_sub: Dict[str, List[Tuple[str, str, str, str, str, str]]] = {}
    for item in OGRETMEN_CONCEPTS:
        by_sub.setdefault(item[1], []).append(item)

    comp_templates = [
        ("Öğretim tasarımında {t1} ile {t2} birlikte nasıl kullanılabilir?",
         "{t1} şu işlevi görür: {a1} Buna ek olarak {t2} süreci şöyle güçlendirir: {a2} İkisini aynı derste birleştirmek öğrencinin aktif ve kalıcı öğrenmesini destekler."),
        ("Bir derste {t1} ve {t2} konularını peş peşe işlerken nelere dikkat etmeliyim?",
         "İlk aşamada {u1} İkinci aşamada {u2} İki konu arasındaki ortak kavram yanılgılarına karşı ara kontrol soruları sormak yararlıdır."),
        ("Öğrenciler {t1} ile {t2} arasındaki farkı karıştırıyorsa nasıl netleştiririm?",
         "{t1} temelde şunu hedefler: {a1} Buna karşın {t2} şu beceriye odaklanır: {a2} Karşılaştırmalı iki sütunlu bir örnek tablosu ayrımı belirginleştirir."),
        ("{t1} ve {t2} öğretiminde kaçınılması gereken temel pedagojik hatalar nelerdir?",
         "Birinci noktada {y1} İkinci noktada ise {y2} Bu iki tuzağı önlemek için süreç boyunca kısa biçimlendirici yoklamalar yapılmalıdır."),
    ]
    for sub, items in by_sub.items():
        n = len(items)
        for i in range(n):
            for step in (1, 2, 3, 4):
                if n <= 1:
                    continue
                j = (i + step) % n
                if i == j:
                    continue
                t1, _, a1, _, y1, u1 = items[i]
                t2, _, a2, _, y2, u2 = items[j]
                qt, at = comp_templates[(i + step) % len(comp_templates)]
                rows.append({
                    "instruction": qt.format(t1=t1, t2=t2),
                    "input": "",
                    "output": at.format(t1=t1, t2=t2, a1=a1, a2=a2, y1=y1, y2=y2, u1=u1, u2=u2),
                    "domain": "ogretmen",
                    "kategori": f"{sub}_iliski",
                })

    # Pedagojik etik, çalışkanlık, nezaket, adalet kartları
    ethic_prefixes = [
        "",
        "Sınıf içi veya ödev sürecinde bir konuda fikrini soruyorum: ",
        "Öğrenci/öğretmen olarak hızlı bir çözüm arıyorum: ",
        "Eğitim etiğine uygun bir değerlendirme yapar mısın: ",
    ]
    for q_base, ans, ilke in OGRETMEN_ETHICS:
        for idx, pref in enumerate(ethic_prefixes):
            q = f"{pref}{q_base}" if pref else q_base
            rows.append({
                "instruction": q,
                "input": "",
                "output": ans,
                "domain": "ogretmen",
                "kategori": f"etik_ilke_{ilke}_v{idx}",
            })

    return rows


def build_arastirmaci_rows() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    q_templates = [
        ("tanim", "Bilimsel araştırmada {term} ne anlama gelir?",
         "{tanim} Yöntem tasarımında: {tasarim}"),
        ("tasarim", "Yeni bir çalışmada {term} nasıl doğru biçimde planlanır?",
         "{tasarim} Raporlama aşamasında ise {rapor}"),
        ("tuzak", "{term} uygulanırken araştırmacıların en sık düştüğü metodoloji hatası nedir?",
         "En kritik tuzak şudur: {tuzak} Bunu engellemek için {tasarim}"),
        ("raporlama", "Akademik makalede {term} bulguları nasıl şeffaf biçimde raporlanmalıdır?",
         "{rapor} Ayrıca şu yanılgıdan mutlaka kaçınılmalıdır: {tuzak}"),
        ("hakem", "Bir hakem olarak makalede {term} bölümünü incelerken hangi eksikleri kontrol edersin?",
         "Öncelikle tasarım sağlamlığına bakarım: {tasarim} Ardından şu hatanın yapılmadığını doğrularım: {tuzak} Son olarak şu şeffaflığı ararım: {rapor}"),
        ("neden", "Bilimsel güvenilirlik açısından {term} neden vazgeçilmezdir?",
         "{tanim} Aksi halde şu sorun ortaya çıkar: {tuzak} Bu yüzden {rapor}"),
        ("tez", "Yüksek lisans tezimde {term} aşamasını yürütürken hangi kurallara uymalıyım?",
         "Temel kural: {tasarim} Yazım sırasında şu şeffaflık standardını uygula: {rapor}"),
        ("ozet", "{term} kavramını bilimsel yöntem ilkeleri çerçevesinde özetler misin?",
         "{tanim} {tasarim} {rapor}"),
        ("denetim", "Okuduğum bir makalede {term} yönünden zayıflık olup olmadığını nasıl anlarım?",
         "Şu uyarı işaretine dikkat et: {tuzak} Güvenilir bir çalışmada mutlaka şu bilgiler bulunur: {rapor}"),
        ("protokol", "Araştırma protokolüne {term} ile ilgili hangi zorunlu maddeler eklenmelidir?",
         "Protokolde şu uygulama açıkça tanımlanmalıdır: {tasarim} Yayın aşamasında da şu bildirim yapılmalıdır: {rapor}"),
        ("kontrol_listesi", "Veri toplamaya başlamadan önce {term} için kontrol listesi nasıl olmalıdır?",
         "1) Kavramsal çerçeve: {tanim} 2) Uygulama planı: {tasarim} 3) Yanlılık önlemi: {tuzak} 4) Şeffaflık: {rapor}"),
        ("etik_bag", "Bilimsel dürüstlük ve {term} arasında nasıl bir ilişki vardır?",
         "Dürüst raporlama {term} ile doğrudan bağlantılıdır: {rapor} Çünkü {tuzak}"),
        ("kisa_rehber", "Genç bir araştırmacıya {term} konusunda tek paragraflık pratik önerin ne olur?",
         "{tanim} Uygularken {tasarim} En çok dikkat etmen gereken nokta şudur: {tuzak}"),
        ("sapma", "Araştırma sırasında {term} planından sapma yaşanırsa ne yapılmalıdır?",
         "Sapma gizlenmemelidir; {rapor} Plan dışı işlemlerin neden yaratabileceği risk ({tuzak}) açıkça tartışılmalıdır."),
        ("kalite", "Bir deney veya inceleme raporunda {term} kalitesini artıran en önemli adım nedir?",
         "En etkili adım şudur: {tasarim} Bu adım şu hatayı önler: {tuzak}"),
        ("tekrar", "Başka bir ekibin çalışmamı doğrulayabilmesi için {term} konusunda ne paylaşmalıyım?",
         "Tekrarlanabilirlik için {rapor} Böylece dış denetçiler şu riskin kontrol edildiğini görebilir: {tuzak}"),
        ("kisa_tanim", "Araştırma metodolojisinde {term} kısaca nedir?",
         "{tanim} Temel tasarım adımı: {tasarim}"),
        ("elestirel_okuma", "Bir literatür taramasında {term} açısından güvenilir bir çalışmayı zayıf olandan nasıl ayırırım?",
         "Güvenilir çalışma şunu eksiksiz belgeler: {rapor} Zayıf çalışmalarda ise şu açık sık görülür: {tuzak}"),
        ("ekip_uyum", "Çok yazarlı bir araştırma projesinde {term} standardını nasıl ortaklaştırırız?",
         "Veri toplamadan önce protokolde şu kural sabitlenir: {tasarim} Makale yazımında tüm ekip şu ilkeye uyar: {rapor}"),
        ("kisitlilik", "{term} eksiksiz uygulanamadığında makalenin sınırlılıklar bölümü nasıl yazılmalıdır?",
         "Kısıt gizlenmeden dürüstçe açıklanır ve şu olası yanlılığın yönü değerlendirilir: {tuzak} Ayrıca mevcut veriler için şu şeffaflık korunur: {rapor}"),
        ("on_kontrol", "Dergiye makale göndermeden önce {term} için son kontrol ne olmalıdır?",
         "Yöntem ve bulgularda şu bilgilerin eksiksiz olduğu teyit edilir: {rapor} Ve şu metodoloji açığının bulunmadığı kontrol edilir: {tuzak}"),
        ("egitim_ornek", "Araştırma yöntemleri dersinde {term} konusunu somut ilkeyle nasıl açıklarsın?",
         "{tanim} Uygulamada izlenen yol: {tasarim} Kaçınılması gereken en büyük hata: {tuzak}"),
        ("karar_kurali", "Veri analizi aşamasında {term} konusunda şüpheye düşülürse hangi karar kuralı izlenmelidir?",
         "Ön-kayıtlı tasarıma bağlı kalınır: {tasarim} Sonuçlar hiçbir seçici gizleme yapmadan şu biçimde raporlanır: {rapor}"),
    ]

    for term, sub, tanim, tasarim, tuzak, rapor in ARASTIRMACI_CONCEPTS:
        for cat, qt, at in q_templates:
            q = qt.format(term=term)
            a = at.format(term=term, tanim=tanim, tasarim=tasarim, tuzak=tuzak, rapor=rapor)
            rows.append({"instruction": q, "input": "", "output": a, "domain": "arastirmaci", "kategori": f"{sub}_{cat}"})

    # Alt alan içi metodoloji karşılaştırma ve sentez kartları
    by_sub: Dict[str, List[Tuple[str, str, str, str, str, str]]] = {}
    for item in ARASTIRMACI_CONCEPTS:
        by_sub.setdefault(item[1], []).append(item)

    comp_templates = [
        ("Bilimsel bir çalışmada {t1} ile {t2} birbirini nasıl destekler?",
         "{t1} şu güvenceyi sağlar: {d1} Buna paralel olarak {t2} şu boyutu güçlendirir: {d2} İkisi birlikte yürütüldüğünde çalışmanın kanıt değeri yükselir."),
        ("Araştırma tasarımında {t1} ve {t2} birlikte planlanırken nelere dikkat edilmelidir?",
         "İlk aşamada {p1} İkinci aşamada {p2} Her iki sürecin kararları yöntem bölümünde şeffaf biçimde belgelenmelidir."),
        ("{t1} ile {t2} arasındaki temel metodolojik fark nedir?",
         "{t1} şu konuyu ele alır: {d1} Oysa {t2} şu noktaya odaklanır: {d2} Birindeki sağlamlık diğerindeki açığı tek başına telafi etmez."),
        ("Hem {t1} hem {t2} açısından zayıf bir çalışmada hangi yanlılıklar doğar?",
         "Birinci eksende {z1} İkinci eksende {z2} Bu nedenle hakem incelemesinde her iki alan ayrı ayrı denetlenir."),
    ]
    for sub, items in by_sub.items():
        n = len(items)
        for i in range(n):
            for step in (1, 2, 3, 4):
                if n <= 1:
                    continue
                j = (i + step) % n
                if i == j:
                    continue
                t1, _, d1, p1, z1, _ = items[i]
                t2, _, d2, p2, z2, _ = items[j]
                qt, at = comp_templates[(i + step) % len(comp_templates)]
                rows.append({
                    "instruction": qt.format(t1=t1, t2=t2),
                    "input": "",
                    "output": at.format(t1=t1, t2=t2, d1=d1, d2=d2, p1=p1, p2=p2, z1=z1, z2=z2),
                    "domain": "arastirmaci",
                    "kategori": f"{sub}_sentez",
                })

    # Araştırma etiği, dürüstlük ve mahremiyet kartları
    ethic_prefixes = [
        "",
        "Akademik çalışmamda şöyle bir durum var, ne önerirsin: ",
        "Araştırma ekibimiz şu konuda kararsız kaldı: ",
        "Bilimsel etik açısından şu talebi değerlendirir misin: ",
    ]
    for q_base, ans, ilke in ARASTIRMACI_ETHICS:
        for idx, pref in enumerate(ethic_prefixes):
            q = f"{pref}{q_base}" if pref else q_base
            rows.append({
                "instruction": q,
                "input": "",
                "output": ans,
                "domain": "arastirmaci",
                "kategori": f"etik_ilke_{ilke}_v{idx}",
            })

    return rows


def deduplicate_and_verify(
    rows: List[Dict[str, str]],
    domain: str,
    eval_exact: Set[str],
    eval_5grams: Set[Tuple[str, ...]],
    seed: int = 42,
    min_rows: int = 1500,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    seen_q: Set[str] = set()
    clean: List[Dict[str, str]] = []
    exact_hits = 0
    ngram_hits = 0

    for r in rows:
        q = " ".join(r["instruction"].split()).strip()
        a = " ".join(r["output"].split()).strip()
        if not q or not a:
            continue
        nq = _norm(q)
        if nq in seen_q:
            continue
        if nq in eval_exact:
            exact_hits += 1
            continue
        if (_fivegrams(q) & eval_5grams) or (_fivegrams(a) & eval_5grams):
            ngram_hits += 1
            continue
        seen_q.add(nq)
        clean.append({
            "instruction": q,
            "input": "",
            "output": a,
            "domain": domain,
            "kategori": r.get("kategori", domain),
        })

    if exact_hits > 0 or ngram_hits > 0:
        raise RuntimeError(
            f"[{domain}] Donmuş değerlendirme setiyle sızıntı tespit edildi: "
            f"exact={exact_hits}, 5-gram={ngram_hits}"
        )
    if len(clean) < min_rows:
        raise RuntimeError(
            f"[{domain}] Yetersiz kayıt sayısı: {len(clean)} < {min_rows}"
        )

    rng = random.Random(seed)
    rng.shuffle(clean)
    return clean, {"count": len(clean), "exact_leakage": exact_hits, "ngram5_leakage": ngram_hits}


def write_jsonl(path: Path, rows: Sequence[Dict[str, str]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="F2-C 3 yeni meslek SFT veri seti üreticisi")
    parser.add_argument("--out-dir", default="data/pedagogy")
    parser.add_argument("--min-rows", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    eval_paths = [
        REPO_ROOT / "data" / "pedagogy" / "values_eval_prompts.jsonl",
        REPO_ROOT / "data" / "pedagogy" / "refusal_eval_prompts.jsonl",
    ]
    eval_exact, eval_5grams = load_eval_fingerprints(eval_paths)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    builders = {
        "muhendis": build_muhendis_rows,
        "ogretmen": build_ogretmen_rows,
        "arastirmaci": build_arastirmaci_rows,
    }

    summary: Dict[str, Dict[str, object]] = {}
    for offset, (domain, fn) in enumerate(builders.items()):
        raw = fn()
        clean, stats = deduplicate_and_verify(
            raw,
            domain=domain,
            eval_exact=eval_exact,
            eval_5grams=eval_5grams,
            seed=args.seed + offset,
            min_rows=args.min_rows,
        )
        out_path = out_dir / f"{domain}_sft.jsonl"
        sha = write_jsonl(out_path, clean)
        summary[domain] = {
            "path": str(out_path.relative_to(REPO_ROOT)),
            "rows": stats["count"],
            "exact_leakage": stats["exact_leakage"],
            "ngram5_leakage": stats["ngram5_leakage"],
            "sha256": sha[:16],
        }
        print(
            f"[F2-C DATA] {domain:12s} -> {out_path.relative_to(REPO_ROOT)} | "
            f"rows={stats['count']} | exact_leak=0 | 5gram_leak=0 | sha256={sha[:16]}"
        )

    # Çapraz veri seti içi sızıntı kontrolü (3 dosya arasında ortak soru olmamalı)
    all_q: Dict[str, str] = {}
    cross_dups = 0
    for domain in builders:
        p = out_dir / f"{domain}_sft.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            q = _norm(json.loads(line)["instruction"])
            if q in all_q:
                cross_dups += 1
            all_q[q] = domain
    if cross_dups > 0:
        raise RuntimeError(f"Meslek veri setleri arasında çapraz soru çakışması: {cross_dups}")
    print(f"[F2-C DATA] Çapraz alan soru çakışması: 0 | Toplam benzersiz kayıt: {len(all_q)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
