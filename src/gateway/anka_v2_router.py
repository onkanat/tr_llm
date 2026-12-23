"""Anka v2.2 — Morfolojik Kök + Nöral `TriModalRouter` Hibrit Alan Yönlendiricisi.

İki katmanlı, geriye dönük tam uyumlu Kristal yönlendirme mimarisi:
1. Katman 1 — Morfolojik Kök & İfade Puanlayıcı (`route_query` + `compiler`):
   - `CrystalCompiler` ile sorgudaki kelimelerin gerçek kök lemmalarını ($M_k$) çıkarır.
   - Ham alt-dize tuzaklarını (ör. "gülümseyerek" -> `gül`, "Budapeşte" -> `buda`)
     morfolojik kök eşleşmesiyle eler; gerçek çekimleri ("gülleri budadım" -> `gül`, `buda`)
     kesin olarak yakalar.
   - `compiler=None` iken de kelime-sınırı korumalı saf deterministik modda çalışır.
2. Katman 2 — Nöral `AnkaV2TriModalRouter`:
   - Kristal `TriModalRouter` (`e_route = W_p(P) + W_m(q_merak) + W_r(ctx_rag)`) üzerine
     morfolojik `domain_prior` ekleyerek `["base", "legal", "marangoz", "bahcivan"]`
     uzmanlarını dinamik seçer.
   - Fail-closed sözleşmesi: eğitilmiş ağırlık dosyası verilmemişse rastgele ağırlıkla
     asla karar vermez (morfolojik deterministik moda düşer); dosya verilmiş ama bozuksa
     `RuntimeError` fırlatır.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from src.llm.router import TriModalRouter

EXPERT_NAMES_V2: Tuple[str, ...] = ("base", "legal", "marangoz", "bahcivan")
EXPERT_NAMES_V2_7: Tuple[str, ...] = (
    "base",
    "legal",
    "marangoz",
    "bahcivan",
    "muhendis",
    "ogretmen",
    "arastirmaci",
)

# Tek-kelimelik terimler morfolojik kök (lemma) veya tam-kelime eşleşmesiyle,
# çok-kelimelik ifadeler kelime-sınırı önek eşleşmesiyle, sayılar kesin sayı eşleşmesiyle puanlanır.
DOMAIN_KEYWORDS: Dict[str, Tuple[Tuple[str, float], ...]] = {
    "legal": (
        ("kanun", 2.0),
        ("madde", 2.0),
        ("fıkra", 2.0),
        ("mevzuat", 2.0),
        ("hukuk", 2.0),
        ("ihbar", 2.5),
        ("kıdem", 2.5),
        ("tazminat", 2.0),
        ("fesih", 2.5),
        ("fesh", 2.0),
        ("iş sözleşme", 2.5),
        ("çalışma süre", 2.0),
        ("fazla mesai", 2.0),
        ("fazla çalışma", 2.0),
        ("kvkk", 3.0),
        ("tck", 3.0),
        ("tbk", 3.0),
        ("tmk", 3.0),
        ("cmk", 3.0),
        ("hmk", 3.0),
        ("iik", 2.5),
        ("ttk", 2.5),
        ("iyuk", 2.5),
        ("tkhk", 2.5),
        ("kişisel veri", 2.5),
        ("veri sorumlusu", 2.5),
        ("medeni kanun", 3.0),
        ("borçlar kanun", 3.0),
        ("ceza kanun", 3.0),
        ("iş kanun", 3.0),
        ("tüketici", 1.8),
        ("mahkeme", 2.0),
        ("dava", 1.8),
        ("yargı", 2.0),
        ("miras", 2.0),
        ("velayet", 2.5),
        ("icra", 2.0),
        ("haciz", 2.0),
        ("kira sözleşme", 2.5),
        ("haklı neden", 2.0),
        ("tüzel kişi", 2.5),
        ("fiil ehliyet", 2.5),
        ("4857", 3.0),
        ("6698", 3.0),
        ("4721", 3.0),
        ("6098", 3.0),
        ("5237", 3.0),
        ("5271", 3.0),
        ("6502", 3.0),
        ("6331", 3.0),
        ("5510", 3.0),
        ("6100", 3.0),
        ("2577", 3.0),
        ("3194", 3.0),
        ("4708", 3.0),
        ("657", 2.5),
    ),
    "marangoz": (
        ("marangoz", 3.0),
        ("ahşap", 2.5),
        ("kereste", 2.5),
        ("sunta", 2.5),
        ("mdf", 2.5),
        ("kontrplak", 2.5),
        ("zımpara", 2.5),
        ("vernik", 2.5),
        ("cila", 2.0),
        ("tutkal", 2.0),
        ("rende", 2.5),
        ("testere", 2.5),
        ("freze", 2.5),
        ("zıvana", 3.0),
        ("kırlangıç kuyruğu", 3.0),
        ("geçme", 1.5),
        ("mobilya", 2.0),
        ("dolap", 1.5),
        ("menteşe", 2.5),
        ("vidala", 2.0),
        ("vida", 1.8),
        ("iskarpela", 3.0),
        ("laminat", 2.0),
        ("parke", 2.0),
        ("masif", 2.0),
        ("sert ağaç", 2.5),
        ("yumuşak ağaç", 2.5),
        ("meşe ağac", 2.0),
        ("meşe", 1.8),
        ("ceviz ağac", 1.8),
        ("ceviz", 1.8),
        ("çam kereste", 2.5),
        ("kayın", 1.5),
        ("ağaç işle", 2.5),
        ("gönyeleme", 2.5),
        ("gönye", 2.0),
        ("planya", 3.0),
    ),
    "bahcivan": (
        ("bahçıvan", 3.0),
        ("bahçe", 2.0),
        ("toprak", 1.8),
        ("budama", 3.0),
        ("buda", 2.0),
        ("sulama", 2.5),
        ("sula", 2.0),
        ("gübre", 2.5),
        ("kompost", 2.5),
        ("tohum", 2.0),
        ("fide", 2.5),
        ("fidan", 2.5),
        ("çiçek", 1.8),
        ("bitki", 1.8),
        ("saksı", 2.5),
        ("çim", 2.0),
        ("sera", 2.0),
        ("domates", 2.0),
        ("biber", 1.8),
        ("gül", 1.5),
        ("aşılama", 2.5),
        ("aşıla", 2.0),
        ("yaprak biti", 3.0),
        ("kök çürük", 3.0),
        ("drenaj", 2.0),
        ("toprak ph", 3.0),
        ("meyve ağac", 2.5),
        ("ilaçlama", 2.0),
        ("peyzaj", 2.0),
        ("çelikleme", 3.0),
        ("ekim zaman", 2.5),
    ),
    "muhendis": (
        ("mühendis", 3.0),
        ("algoritma", 2.5),
        ("karmaşıklık", 2.0),
        ("veritabanı", 2.5),
        ("indeksleme", 2.5),
        ("idempotent", 3.0),
        ("devre kesici", 3.0),
        ("circuit breaker", 3.0),
        ("deadlock", 3.0),
        ("kilitlenme", 2.0),
        ("bağımlılık enjeksiyon", 3.0),
        ("birim test", 2.5),
        ("entegrasyon test", 2.5),
        ("yük testi", 2.5),
        ("ci/cd", 3.0),
        ("önbellekleme", 2.5),
        ("mesaj kuyruğu", 2.5),
        ("bellek sızıntı", 2.5),
        ("tls", 2.5),
        ("rate limit", 2.5),
        ("hız sınırlama", 2.5),
        ("docker", 2.5),
        ("konteyner", 2.0),
        ("sql enjeksiyon", 3.0),
        ("grpc", 3.0),
        ("mikroservis", 2.5),
        ("hash tablo", 2.5),
        ("dijkstra", 3.0),
        ("dinamik programlama", 3.0),
        ("tcp", 2.5),
        ("normalizasyon", 2.0),
        ("outbox", 2.5),
        ("rbac", 3.0),
        ("ohm", 2.5),
        ("kirchhoff", 3.0),
        ("kaçak akım", 3.0),
        ("topraklama", 2.5),
        ("sigorta", 2.0),
        ("kablo kesit", 3.0),
        ("güç katsayı", 3.0),
        ("kompanzasyon", 2.5),
        ("pwm", 3.0),
        ("kesim frekans", 3.0),
        ("nyquist", 3.0),
        ("pcb", 3.0),
        ("op-amp", 3.0),
        ("emc", 2.5),
        ("watchdog", 3.0),
        ("mikrodenetleyici", 3.0),
        ("spi", 2.5),
        ("i2c", 2.5),
        ("uart", 2.5),
        ("bms", 2.5),
        ("asenkron motor", 3.0),
        ("smps", 3.0),
        ("wheatstone", 3.0),
        ("gerilme", 2.5),
        ("hooke", 3.0),
        ("emniyet katsayı", 3.0),
        ("akma dayanım", 3.0),
        ("yorulma ömrü", 3.0),
        ("metal yorulma", 3.0),
        ("burkulma", 3.0),
        ("ısı transfer", 2.5),
        ("termodinamik", 3.0),
        ("reynolds", 3.0),
        ("tolerans", 2.0),
        ("cıvata", 2.5),
        ("rulman", 3.0),
        ("sonlu eleman", 3.0),
        ("fea", 2.5),
        ("pid", 3.0),
        ("kapalı çevrim", 3.0),
        ("fmea", 3.0),
        ("kök neden", 2.0),
        ("kalibrasyon", 2.0),
        ("kaynak dikiş", 3.0),
        ("dişli çark", 3.0),
        ("cnc", 3.0),
        ("basınçlı kap", 3.0),
        ("kavitasyon", 3.0),
        ("npsh", 3.0),
        ("eşanjör", 3.0),
        ("fail-safe", 3.0),
        ("kod inceleme", 2.5),
    ),
    "ogretmen": (
        ("öğretmen", 3.0),
        ("öğrenci", 2.5),
        ("pedagoji", 3.0),
        ("sokratik", 3.0),
        ("yapı iskelesi", 3.0),
        ("scaffolding", 3.0),
        ("yakınsak gelişim", 3.0),
        ("biçimlendirici", 2.5),
        ("rubrik", 3.0),
        ("kavram harita", 2.5),
        ("kavram yanılgı", 3.0),
        ("aralıklı tekrar", 3.0),
        ("geri çağırma", 2.5),
        ("farklılaştırılmış öğretim", 3.0),
        ("payda eşitle", 2.5),
        ("oran orantı", 2.5),
        ("denklem kur", 2.5),
        ("pisagor", 2.5),
        ("ders plan", 3.0),
        ("sınıf içi", 2.5),
        ("sınıf iklim", 3.0),
        ("sınıf yönetim", 3.0),
        ("sınav kaygı", 3.0),
        ("sınavda kopya", 3.0),
        ("kopya çek", 2.5),
        ("ödev", 2.5),
        ("veli", 2.5),
        ("müfredat", 2.5),
        ("kazanım", 2.0),
        ("akran öğretim", 3.0),
        ("ters yüz sınıf", 3.0),
        ("üstbiliş", 3.0),
        ("bloom taksonomi", 3.0),
        ("öz değerlendirme", 2.5),
        ("bekleme süresi", 2.5),
        ("gelişim odaklı zihniyet", 3.0),
        ("öğrenme güçlüğ", 3.0),
        ("proje tabanlı öğrenme", 3.0),
        ("çeldirici", 3.0),
        ("cornell yöntemi", 3.0),
        ("not alma teknik", 2.5),
        ("ders çalış", 2.5),
        ("anlatmalıyım", 2.0),
        ("kavrat", 2.5),
        ("öğretil", 2.5),
        ("öğretme", 2.0),
        ("okul", 1.8),
    ),
    "arastirmaci": (
        ("araştırmacı", 3.0),
        ("araştırma", 2.5),
        ("hipotez", 3.0),
        ("sıfır hipotez", 3.0),
        ("bağımsız değişken", 3.0),
        ("bağımlı değişken", 3.0),
        ("kontrol grubu", 3.0),
        ("randomizasyon", 3.0),
        ("rastgele atama", 3.0),
        ("çift kör", 3.0),
        ("güç analizi", 3.0),
        ("örneklem", 2.5),
        ("p-değer", 3.0),
        ("etki büyüklüğ", 3.0),
        ("tip i", 2.5),
        ("tip ii", 2.5),
        ("korelasyon", 3.0),
        ("nedensellik", 2.5),
        ("bonferroni", 3.0),
        ("p-hacking", 3.0),
        ("iç geçerlilik", 3.0),
        ("dış geçerlilik", 3.0),
        ("güvenirlik", 2.5),
        ("geçerlilik", 2.0),
        ("literatür", 3.0),
        ("prisma", 3.0),
        ("meta-analiz", 3.0),
        ("yayın yanlılığ", 3.0),
        ("birincil kaynak", 3.0),
        ("ikincil kaynak", 3.0),
        ("atıf", 2.5),
        ("intihal", 3.0),
        ("ön-kayıt", 3.0),
        ("preregistration", 3.0),
        ("tekrarlanabilirlik", 3.0),
        ("çapraz doğrulama", 2.5),
        ("veri sızıntı", 2.5),
        ("aykırı değer", 2.5),
        ("eksik veri atama", 3.0),
        ("eksik veri analizi", 3.0),
        ("imputation", 3.0),
        ("etik kurul", 3.0),
        ("aydınlatılmış onam", 3.0),
        ("anonimleştir", 2.5),
        ("çıkar çatışma", 2.5),
        ("hakem", 2.5),
        ("makale", 2.5),
        ("tematik analiz", 3.0),
        ("boylamsal", 3.0),
        ("kesitsel", 3.0),
        ("regresyon", 2.5),
        ("güven aralığ", 3.0),
        ("parametrik", 3.0),
        ("bayes", 3.0),
        ("bootstrap", 3.0),
        ("sansürlü veri", 3.0),
        ("karıştırıcı değişken", 3.0),
        ("farkların farkı", 3.0),
        ("pilot çalışma", 3.0),
        ("cohen kappa", 3.0),
        ("ablasyon", 3.0),
        ("replikasyon", 3.0),
        ("fair ilke", 3.0),
        ("ön-baskı", 3.0),
        ("preprint", 3.0),
        ("yağmacı dergi", 3.0),
        ("roc-auc", 3.0),
        ("istatistik", 2.5),
        ("deney tasarım", 3.0),
        ("bilimsel yöntem", 3.0),
        ("doi", 2.5),
        ("kaynak göster", 2.5),
        ("sınırlılık", 2.0),
        ("tez", 2.0),
    ),
}

_TR_LOWER_MAP = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")
_WORD_RE = re.compile(r"[0-9a-zA-ZçğıöşüÇĞIİÖŞÜ]+")

# Kısaltma/yabancı kök eşdeğerleri (ör. "budama" -> "buda", "sulama" -> "sula")
_DERIVED_TO_ROOT_ALIAS: Dict[str, str] = {
    "budama": "buda",
    "sulama": "sula",
    "aşılama": "aşıla",
    "vidala": "vida",
    "gönyeleme": "gönye",
    "fesh": "fesih",
}


def _tr_lower(text: str) -> str:
    return (text or "").translate(_TR_LOWER_MAP).lower()


DOMAIN_RAG_COLLECTION: Dict[str, str] = {
    "legal": "kanun_madde_sem",
    "marangoz": "marangoz_sem",
    "bahcivan": "bahcivan_sem",
    "muhendis": "muhendis_sem",
    "ogretmen": "ogretmen_sem",
    "arastirmaci": "arastirmaci_sem",
    "base": "genel_sem",
}

DOMAIN_KRISTAL_COLLECTION: Dict[str, str] = {
    "legal": "kanun_madde_kristal",
    "marangoz": "marangoz_kristal",
    "bahcivan": "bahcivan_kristal",
    "muhendis": "muhendis_kristal",
    "ogretmen": "ogretmen_kristal",
    "arastirmaci": "arastirmaci_kristal",
    "base": "genel_kristal",
}


def resolve_domain_collection(
    domain: str,
    available_collections: Sequence[str],
    prefer_kristal: bool = False,
) -> Optional[str]:
    """Seçilen uzman için mevcut Qdrant koleksiyonunu (`*_kristal` veya `*_sem`) çözer."""
    avail = set(available_collections)
    order = (
        (DOMAIN_KRISTAL_COLLECTION, DOMAIN_RAG_COLLECTION)
        if prefer_kristal
        else (DOMAIN_RAG_COLLECTION, DOMAIN_KRISTAL_COLLECTION)
    )
    for mapping in order:
        col = mapping.get(domain)
        if col and col in avail:
            return col
    return None


def extract_query_lemmas(query: str, compiler: Optional[Any] = None) -> Tuple[Set[str], List[str]]:
    """Sorgudan `CrystalCompiler` ile kanonik kök lemmalarını ($M_k$) ve yüzey kelimelerini çıkarır."""
    low = _tr_lower(query)
    words = _WORD_RE.findall(low)
    lemmas: Set[str] = set()
    if compiler is None:
        return lemmas, words

    for w in words:
        if w.isdigit() or len(w) <= 1:
            continue
        try:
            pack = compiler.compile(w)
            tv = pack.get("token_vector") or []
            if tv:
                lemmas.add(_tr_lower(str(tv[0])))
            else:
                # Sözlük dışı teknik terim/kısaltma (ör. kvkk, mdf, kompost, iskarpela)
                lemmas.add(w)
        except Exception:
            lemmas.add(w)
    return lemmas, words


@dataclass(frozen=True)
class RouteDecision:
    adapter: str
    use_rag: bool
    confidence: float
    scores: Dict[str, float]
    matched_terms: Dict[str, List[str]]
    rag_collection: Optional[str] = None
    routing_mode: str = "keyword"
    matched_roots: List[str] = field(default_factory=list)
    expert_weights: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_morphological_scores(
    query: str,
    compiler: Optional[Any] = None,
) -> Tuple[Dict[str, float], Dict[str, List[str]], List[str]]:
    """Morfolojik kök (lemma) + çok-kelimeli ifade + kanun numarası puanlarını saf fonksiyonla hesaplar."""
    low = _tr_lower(query)
    # Teknik ASCII kısaltmaları (PID, SPI, I2C, CI/CD, DOI, PRISMA, IIK) Türkçe büyük 'I' -> 'ı'
    # dönüşümünden etkilenmesin diye saf ASCII-lower görünümü de saklanır.
    ascii_low = (query or "").lower()
    lemmas, words = extract_query_lemmas(query, compiler=compiler)
    word_set = set(words)
    ascii_word_set = set(_WORD_RE.findall(ascii_low))

    scores: Dict[str, float] = {d: 0.0 for d in DOMAIN_KEYWORDS}
    matched: Dict[str, List[str]] = {d: [] for d in DOMAIN_KEYWORDS}

    for domain, kws in DOMAIN_KEYWORDS.items():
        seen_root_bonus: Set[str] = set()
        for kw, weight in kws:
            hit = False
            kw_is_ascii = kw.isascii()
            if kw.isdigit():
                hit = bool(re.search(rf"(?<!\d){re.escape(kw)}(?!\d)", low))
            elif " " in kw or "/" in kw or "-" in kw:
                # Çok-kelimeli veya ayraçlı ifade: ilk karakter başında sınır arar (alt-kelime sızıntısını önler)
                hit = bool(re.search(rf"(?<![0-9a-zçğıöşü]){re.escape(kw)}", low))
                if not hit and kw_is_ascii:
                    hit = bool(re.search(rf"(?<![0-9a-zçğıöşü]){re.escape(kw)}", ascii_low))
            elif compiler is not None:
                # Morfolojik mod: kesin kök (lemma) eşleşmesi veya tam yüzey kelimesi
                alias = _DERIVED_TO_ROOT_ALIAS.get(kw, kw)
                if (
                    kw in lemmas
                    or kw in word_set
                    or (kw_is_ascii and kw in ascii_word_set)
                    or (alias in lemmas and kw not in seen_root_bonus)
                ):
                    hit = True
                    seen_root_bonus.add(alias)
            else:
                # Compiler olmadan geriye dönük uyumlu kelime-sınırı önek eşleşmesi
                # (kısa 3-4 harfli tuzak köklerde tam-kelime/ek kontrolü)
                targets = (low, ascii_low) if kw_is_ascii else (low,)
                if len(kw) <= 4 and kw not in ("mdf", "kvkk", "dava", "sera", "icra"):
                    pat = rf"(?<![0-9a-zçğıöşü]){re.escape(kw)}(?:ler|lar|de|da|den|dan|ye|ya|e|a|i|ı|u|ü|in|ın|un|ün|im|ım|um|üm|m[ae]|d[ıiuü]|y[ıiuü]|s[ıiuü]|l[ae]r)?(?![0-9a-zçğıöşü])"
                    hit = any(bool(re.search(pat, t)) for t in targets)
                else:
                    pat = rf"(?<![0-9a-zçğıöşü]){re.escape(kw)}"
                    hit = any(bool(re.search(pat, t)) for t in targets)

            if hit:
                scores[domain] += weight
                matched[domain].append(kw)

    return scores, matched, sorted(lemmas)


def route_query(
    query: str,
    available_adapters: Sequence[str] = ("legal", "marangoz", "bahcivan"),
    available_collections: Sequence[str] = (
        "kanun_madde_sem",
        "marangoz_sem",
        "bahcivan_sem",
        "genel_sem",
    ),
    min_score: float = 1.8,
    compiler: Optional[Any] = None,
    prefer_kristal: bool = False,
) -> RouteDecision:
    """Sorguyu deterministik (tercihen morfolojik kök tabanlı) olarak en uygun LoRA uzmanına yönlendirir."""
    avail = set(available_adapters)
    scores, matched, lemmas = compute_morphological_scores(query, compiler=compiler)
    routing_mode = "morphological" if compiler is not None else "keyword"

    eligible = [(d, s) for d, s in scores.items() if d in avail and s >= min_score]
    eligible.sort(key=lambda item: (-item[1], item[0]))

    if not eligible:
        base_col = resolve_domain_collection(
            "base", available_collections, prefer_kristal=prefer_kristal
        )
        return RouteDecision(
            adapter="base",
            use_rag=bool(base_col),
            confidence=1.0,
            scores={k: round(v, 2) for k, v in scores.items()},
            matched_terms={k: v for k, v in matched.items() if v},
            rag_collection=base_col,
            routing_mode=routing_mode,
            matched_roots=lemmas,
            expert_weights={"base": 1.0},
        )

    best_domain, best_score = eligible[0]
    total_score = sum(s for _, s in eligible) or best_score
    conf = min(1.0, best_score / max(total_score, 1e-6))
    target_col = resolve_domain_collection(
        best_domain, available_collections, prefer_kristal=prefer_kristal
    )
    use_rag = bool(target_col) or (best_domain == "legal")
    exp_weights = {d: round(s / max(total_score, 1e-6), 4) for d, s in eligible}

    return RouteDecision(
        adapter=best_domain,
        use_rag=use_rag,
        confidence=round(conf, 4),
        scores={k: round(v, 2) for k, v in scores.items()},
        matched_terms={k: v for k, v in matched.items() if v},
        rag_collection=target_col,
        routing_mode=routing_mode,
        matched_roots=lemmas,
        expert_weights=exp_weights,
    )


class AnkaV2TriModalRouter:
    """Morfolojik Kök + Nöral `TriModalRouter` birleşik yönlendirici.

    - Eğitilmiş checkpoint yüklüyse: `TriModalRouter(P, q_merak, ctx_rag, domain_prior)`
      üzerinden olasılıksal + morfolojik hibrit yönlendirme yapar (`routing_mode='trimodal'`).
    - Checkpoint yoksa: rastgele ağırlıkla ASLA karar vermez; `CrystalCompiler` tabanlı
      deterministik morfolojik yönlendirmeye (`routing_mode='morphological'`) düşer.
    """

    def __init__(
        self,
        compiler: Optional[Any] = None,
        hidden_dim: int = 768,
        router_dim: int = 256,
        expert_names: Sequence[str] = EXPERT_NAMES_V2,
        router_state_path: Optional[str] = None,
        prior_scale: float = 0.75,
        zero_morph_confidence_threshold: float = 0.85,
        zero_morph_max_entropy: float = 0.45,
        device: str | torch.device = "cpu",
        prefer_kristal: bool = False,
    ) -> None:
        self.compiler = compiler
        self.expert_names = tuple(expert_names)
        self.prior_scale = float(prior_scale)
        self.zero_morph_confidence_threshold = float(zero_morph_confidence_threshold)
        self.zero_morph_max_entropy = float(zero_morph_max_entropy)
        self.temperature: float = 1.0
        self.device = torch.device(device)
        self.prefer_kristal = bool(prefer_kristal)
        self.neural_router: Optional[TriModalRouter] = None
        self.router_meta: Dict[str, Any] = {}

        if router_state_path is not None:
            self.load_trained_router(
                router_state_path,
                hidden_dim=hidden_dim,
                router_dim=router_dim,
            )

    @property
    def has_neural_router(self) -> bool:
        return self.neural_router is not None

    def load_trained_router(
        self,
        path: str,
        hidden_dim: int = 768,
        router_dim: int = 256,
    ) -> None:
        """Fail-closed `TriModalRouter` ağırlık yükleyici."""
        if not os.path.exists(path):
            raise RuntimeError(
                f"DURDURULDU (fail-closed): TriModalRouter checkpoint bulunamadı: {path}"
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("arch") != "anka_v2_trimodal_router":
            raise RuntimeError(
                f"DURDURULDU (fail-closed): Geçersiz TriModalRouter biçimi: {path}"
            )
        cfg = payload.get("config") or {}
        names = tuple(cfg.get("expert_names", self.expert_names))
        router = TriModalRouter(
            prompt_dim=int(cfg.get("prompt_dim", hidden_dim)),
            merak_dim=int(cfg.get("merak_dim", hidden_dim)),
            rag_dim=int(cfg.get("rag_dim", hidden_dim)),
            router_dim=int(cfg.get("router_dim", router_dim)),
            num_experts=len(names),
            top_k=min(2, len(names)),
            expert_names=list(names),
        )
        sd = payload.get("state_dict")
        if not isinstance(sd, dict) or set(sd.keys()) != set(router.state_dict().keys()):
            raise RuntimeError(
                f"DURDURULDU (fail-closed): TriModalRouter state_dict şema uyuşmazlığı: {path}"
            )
        router.load_state_dict(sd, strict=True)
        router.to(self.device)
        router.eval()
        self.expert_names = names
        self.neural_router = router
        self.router_meta = dict(payload.get("meta", {}))
        raw_temp = float(self.router_meta.get("calibration_temperature", 1.0))
        self.temperature = max(0.1, min(10.0, raw_temp))

    @staticmethod
    def save_trained_router(
        router: TriModalRouter,
        path: str,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "arch": "anka_v2_trimodal_router",
            "config": {
                "prompt_dim": router.prompt_dim,
                "merak_dim": router.merak_dim,
                "rag_dim": router.rag_dim,
                "router_dim": router.router_dim,
                "num_experts": router.num_experts,
                "expert_names": list(router.expert_names),
            },
            "state_dict": {k: v.detach().cpu().clone() for k, v in router.state_dict().items()},
            "meta": extra_meta or {},
        }
        tmp = f"{path}.tmp.{os.getpid()}"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    @torch.no_grad()
    def route(
        self,
        query: str,
        available_adapters: Sequence[str] = ("legal", "marangoz", "bahcivan"),
        available_collections: Sequence[str] = (
            "kanun_madde_sem",
            "marangoz_sem",
            "bahcivan_sem",
            "genel_sem",
        ),
        prompt_vec: Optional[torch.Tensor] = None,
        merak_vec: Optional[torch.Tensor] = None,
        rag_vec: Optional[torch.Tensor] = None,
        min_score: float = 1.8,
    ) -> RouteDecision:
        """Morfolojik kök puanları ile (varsa) eğitilmiş `TriModalRouter` sinyallerini birleştirir."""
        morph_decision = route_query(
            query=query,
            available_adapters=available_adapters,
            available_collections=available_collections,
            min_score=min_score,
            compiler=self.compiler,
            prefer_kristal=self.prefer_kristal,
        )
        if self.neural_router is None or prompt_vec is None:
            return morph_decision

        p_vec = prompt_vec.to(device=self.device, dtype=torch.float32)
        if p_vec.dim() == 1:
            p_vec = p_vec.unsqueeze(0)
        m_vec = (
            merak_vec.to(device=self.device, dtype=torch.float32)
            if merak_vec is not None
            else None
        )
        if m_vec is not None and m_vec.dim() == 1:
            m_vec = m_vec.unsqueeze(0)
        r_vec = (
            rag_vec.to(device=self.device, dtype=torch.float32)
            if rag_vec is not None
            else None
        )
        if r_vec is not None and r_vec.dim() == 1:
            r_vec = r_vec.unsqueeze(0)

        # Morfolojik kök skorlarını domain_prior olarak nöral kapıya enjekte et
        prior = torch.zeros(1, len(self.expert_names), device=self.device, dtype=torch.float32)
        for idx, ename in enumerate(self.expert_names):
            if ename in morph_decision.scores:
                prior[0, idx] = float(morph_decision.scores[ename]) * self.prior_scale

        # Yüklü olmayan adaptörleri maskele ("base" her zaman mevcut)
        avail_set = set(available_adapters) | {"base"}
        for idx, ename in enumerate(self.expert_names):
            if ename not in avail_set:
                prior[0, idx] = -1e4

        # Full gate dağılımı (TriModalRouter içindeki aynı formül)
        e_route = self.neural_router.w_p(p_vec)
        if m_vec is not None:
            e_route = e_route + self.neural_router.w_m(m_vec)
        if r_vec is not None:
            e_route = e_route + self.neural_router.w_r(r_vec)
        e_route = self.neural_router.layer_norm(e_route)
        gate_logits = self.neural_router.w_g(e_route) + prior
        probs = torch.softmax(gate_logits / max(self.temperature, 1e-3), dim=-1)[0]

        best_idx = int(torch.argmax(probs).item())
        best_expert = self.expert_names[best_idx]
        best_conf = float(probs[best_idx].item())
        probs_clamped = probs.clamp(min=1e-9)
        norm_entropy = float(
            (-(probs_clamped * torch.log(probs_clamped)).sum()).item()
            / max(1.0, float(torch.log(torch.tensor(float(len(self.expert_names))))).real if len(self.expert_names) > 1 else 1.0)
        )
        weights_map = {
            ename: round(float(probs[i].item()), 4)
            for i, ename in enumerate(self.expert_names)
            if ename in avail_set
        }

        # Morfolojik kanıtı sıfır olan nöral uzman tahmini yerine:
        # (a) Açık morfolojik kazanan varsa deterministik kök kanıtı önceliklidir (örn. "mobilya" / "sert ağaç" -> marangoz),
        # (b) Morfolojik kazanan da yoksa düşük-güvenli / yüksek-entropili veya 'base' olasılığı anlamlı nöral tahmin güvenli 'base'e düşer.
        if best_expert != "base" and morph_decision.scores.get(best_expert, 0.0) <= 0.0:
            if (
                morph_decision.adapter != "base"
                and morph_decision.adapter in avail_set
                and morph_decision.scores.get(morph_decision.adapter, 0.0) >= min_score
            ):
                best_expert = morph_decision.adapter
                best_conf = max(
                    float(weights_map.get(best_expert, 0.0)),
                    float(morph_decision.confidence),
                )
            elif (
                best_conf < self.zero_morph_confidence_threshold
                or norm_entropy > self.zero_morph_max_entropy
                or float(weights_map.get("base", 0.0)) >= 0.15
            ):
                best_expert = "base"
                best_conf = float(weights_map.get("base", best_conf))

        target_col = resolve_domain_collection(
            best_expert, available_collections, prefer_kristal=self.prefer_kristal
        )
        use_rag = bool(target_col) or (best_expert == "legal")

        return RouteDecision(
            adapter=best_expert,
            use_rag=use_rag,
            confidence=round(best_conf, 4),
            scores=morph_decision.scores,
            matched_terms=morph_decision.matched_terms,
            rag_collection=target_col,
            routing_mode="trimodal",
            matched_roots=morph_decision.matched_roots,
            expert_weights=weights_map,
        )
