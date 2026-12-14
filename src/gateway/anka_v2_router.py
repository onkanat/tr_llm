"""Anka v2 — Deterministik Türkçe Alan Yönlendiricisi (Domain Router).

Saf fonksiyon olarak çalışır (global değiştirilebilir durum yok, %100 izlenebilir):
Sorguyu `legal`, `marangoz`, `bahcivan` veya `base` uzmanına yönlendirir ve
mevzuat/kaynak sorgularında RAG (`kanun_madde_sem`) kullanımını önerir.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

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
        ("iskarpela", 3.0),
        ("laminat", 2.0),
        ("parke", 2.0),
        ("masif", 2.0),
        ("meşe ağac", 2.0),
        ("ceviz ağac", 1.8),
        ("çam kereste", 2.5),
        ("kayın", 1.5),
        ("ağaç işle", 2.5),
        ("gönyeleme", 2.5),
        ("planya", 3.0),
    ),
    "bahcivan": (
        ("bahçıvan", 3.0),
        ("bahçe", 2.0),
        ("toprak", 1.8),
        ("budama", 3.0),
        ("buda", 2.0),
        ("sulama", 2.5),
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
}

_TR_LOWER_MAP = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")


def _tr_lower(text: str) -> str:
    return (text or "").translate(_TR_LOWER_MAP).lower()


DOMAIN_RAG_COLLECTION: Dict[str, str] = {
    "legal": "kanun_madde_sem",
    "marangoz": "marangoz_sem",
    "bahcivan": "bahcivan_sem",
    "base": "genel_sem",
}


@dataclass(frozen=True)
class RouteDecision:
    adapter: str
    use_rag: bool
    confidence: float
    scores: Dict[str, float]
    matched_terms: Dict[str, List[str]]
    rag_collection: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def route_query(
    query: str,
    available_adapters: Sequence[str] = ("legal", "marangoz", "bahcivan"),
    available_collections: Sequence[str] = ("kanun_madde_sem", "marangoz_sem", "bahcivan_sem", "genel_sem"),
    min_score: float = 1.8,
) -> RouteDecision:
    """Sorguyu deterministik olarak en uygun LoRA uzmanına ve alan RAG koleksiyonuna yönlendirir."""
    low = _tr_lower(query)
    avail = set(available_adapters)
    avail_cols = set(available_collections)
    scores: Dict[str, float] = {d: 0.0 for d in DOMAIN_KEYWORDS}
    matched: Dict[str, List[str]] = {d: [] for d in DOMAIN_KEYWORDS}

    for domain, kws in DOMAIN_KEYWORDS.items():
        for kw, weight in kws:
            if kw.isdigit():
                hit = bool(re.search(rf"(?<!\d){re.escape(kw)}(?!\d)", low))
            else:
                hit = kw in low
            if hit:
                scores[domain] += weight
                matched[domain].append(kw)

    # Sadece yüklü adaptörler arasından en yüksek skoru seç
    eligible = [(d, s) for d, s in scores.items() if d in avail and s >= min_score]
    eligible.sort(key=lambda item: (-item[1], item[0]))

    if not eligible:
        base_col = DOMAIN_RAG_COLLECTION["base"]
        has_base_col = base_col in avail_cols
        return RouteDecision(
            adapter="base",
            use_rag=has_base_col,
            confidence=1.0,
            scores={k: round(v, 2) for k, v in scores.items()},
            matched_terms={k: v for k, v in matched.items() if v},
            rag_collection=base_col if has_base_col else None,
        )

    best_domain, best_score = eligible[0]
    total_score = sum(s for _, s in eligible) or best_score
    conf = min(1.0, best_score / max(total_score, 1e-6))
    target_col = DOMAIN_RAG_COLLECTION.get(best_domain)
    has_col = bool(target_col and target_col in avail_cols)
    use_rag = has_col or (best_domain == "legal")

    return RouteDecision(
        adapter=best_domain,
        use_rag=use_rag,
        confidence=round(conf, 4),
        scores={k: round(v, 2) for k, v in scores.items()},
        matched_terms={k: v for k, v in matched.items() if v},
        rag_collection=target_col if has_col else None,
    )
