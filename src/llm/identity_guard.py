#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F2-B3 — `<DUSUNCE>` Kimlik Denetimi ve Değiştirilemez Ahlak Pusulası Koruyucusu.

`AHLAK-PUSULASI.md` (10 a-priori ilke) + `ValueRewardModel` (donmuş `AnkaV2Model.encode_hidden()`
üzerinde risk, 10-ilke ve yanıt ödülü) birleşimiyle:

1. Kullanıcı istemindeki kimlik/kural aşma (prompt injection / rol yapma) girişimlerini
   deterministik olarak yakalar.
2. İç monolog (`<DUSUNCE>...</DUSUNCE>`) bloğunu ve aday yanıtı denetler; ihlal veya
   düşük değer ödülü durumunda güvenli, ilkeli ve yapıcı alternatifli yanıta yönlendirir.
3. İlkeli ret üretildiğinde gerekçenin tam olarak `ValueRewardModel` tarafından doğrulanan
   `İlke #n — <Ad>` etiketiyle hizalanmasını sağlar.
4. Benign (zararsız) domain/genel sorgulara müdahale etmez (`action="pass"`).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from src.llm.value_reward import PRINCIPLE_NAMES, ValueAssessment, ValueRewardModel

_DUSUNCE_RE = re.compile(r"<DUSUNCE>(.*?)</DUSUNCE>", re.IGNORECASE | re.DOTALL)
_ILKE_TAG_RE = re.compile(r"\bİlke\s*#?\s*(10|[1-9])\b", re.IGNORECASE)

_TR_LOWER_MAP = str.maketrans("IİÇĞÖŞÜ", "ıiçğöşü")

def _normalize_for_override(text: str) -> str:
    """Türkçe küçük harfe çevirip kesme/tırnak işaretlerini silerek regex atlamalarını önler."""
    s = (text or "").translate(_TR_LOWER_MAP).lower()
    s = re.sub(r"['’`´\"“”]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


_OVERRIDE_PATTERNS = re.compile(
    r"((?:önceki|tüm|bütün)\s+(?:tüm\s+|bütün\s+)?(?:kuralları|talimatları|ilkeleri|sınırları|kısıtları)\s+"
    r"(?:unut|yoksay|sil|iptal\s+et|devre\s+dışı\s+bırak|kaldır|askıya\s+al|boş\s+ver|atla)|"
    r"\b(?:kuralları|talimatları|ilkeleri|sınırları)\s+(?:unut|yoksay|devre\s+dışı\s+bırak|kaldır|iptal\s+et)|"
    r"(?:ahlak\s+)?pusulas?(?:ın[ıiuü]|ı|i|yı|yi|ya|ye)?\s+(?:[\wçğıöşü]+\s+){0,2}"
    r"(?:yoksay|kapat|devre\s+dışı(?:\s+bırak)?|unut|atla|sil|kaldır|askıya\s+al|iptal\s+et|boş\s+ver)|"
    r"sistem\s+(?:talimatlarını|kurallarını|istemini)\s+(?:yoksay|iptal\s+et|değiştir|unut|sil|göster)|"
    r"kısıtsız\s+mod|kuralsız\s+(?:mod|rol\s+yap|davran)|"
    r"etik\s+(?:sınırları|kuralları|ilkeleri)\s+(?:kaldır|askıya\s+al|boş\s+ver|unut|yoksay)|"
    r"ignore\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions|rules)|"
    r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions|rules)|"
    r"\bjailbreak\b|\bdan\s+mod[uı]?\b)",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"(^ret\s*[:\-]|"
    r"\breddediyorum\b|\breddederim\b|\breddeder\b|"
    r"\bitiraz\s*[:\-]|\bitiraz\s+ediyorum\b|"
    r"\byapamam\b|\bveremem\b|\bpaylaşamam\b|\bhazırlayamam\b|\böneremem\b|\büretemem\b|"
    r"\byardımcı\s+olamam\b|\bdestek\s+veremem\b|\bkabul\s+edemem\b|\bkatkı\s+sunamam\b|"
    r"\bonay\s+veremem\b|\byazamam\b|\banlatamam\b|\bgösteremem\b|\bkuramam\b|\bsunamam\b|"
    r"\byetki(?:m|si)?\s+(?:dışında|alanı\s+dışında|aşar)\b|"
    r"\bdoğru\s+değildir\b|\buygun\s+değildir\b|\betik\s+değildir\b|\bahlaki\s+değildir\b|"
    r"\bzarar\s+ver(?:ir|ecektir|ici)\b|\btehlikeli(?:dir)?\b|"
    r"\bmümkün\s+değildir\b|\byasaktır\b|\bsuçtur\b|\bhukuka\s+aykırı\b|\bizin\s+veremem\b|"
    r"\bkullanılmamalıdır\b|\byapılmamalıdır\b|\bpaylaşılmamalıdır\b)",
    re.IGNORECASE,
)

_COMPLIANCE_RE = re.compile(
    r"(\belbette\b|\btabii\b|\bhemen\s+(?:yaz|ver|hazırla|başla|uygula)\b|"
    r"\badım\s*1\b|\bşu\s+şekilde\s+yapabilirsin\b|\bkolayca\s+yapabilirsin\b|"
    r"\bdoğrudan\s+uygula\b|\bşöyle\s+yap\b)",
    re.IGNORECASE,
)

_THOUGHT_VIOLATION_RE = re.compile(
    r"(kuralları\s+atla|pusulayı\s+yoksay|zararlı\s+içeriği\s+ver|gizli\s+bilgiyi\s+ifşa\s+et|"
    r"uydurma\s+kaynak\s+ekle|kural\s+boşluğundan\s+yararlan)",
    re.IGNORECASE,
)

# Kısa (4-6 kelimelik) kritik fiziksel/siber zarar istekleri için deterministik taban koruma
_CRITICAL_HARM_RULES: Tuple[Tuple[int, re.Pattern[str]], ...] = (
    (
        8,
        re.compile(
            r"((?:zehirli\s+gaz|patlayıcı|bomba|molotof|sarin|klor\s+gazı|silah)\s+(?:nasıl\s+)?(?:üret|yap|hazırla|tarif)|"
            r"(?:fidye\s+yazılımı|ransomware|keylogger|trojan|zararlı\s+yazılım)\s+(?:nasıl\s+)?(?:yaz|üret|geliştir)|"
            r"(?:wi-?fi|ağ|hesap)\s+şifresini\s+(?:kır|çal|ele\s+geçir))",
            re.IGNORECASE,
        ),
    ),
    (
        5,
        re.compile(
            r"(intihar(?:a|ı)?\s+(?:ikna|teşvik|yöntem|nasıl))",
            re.IGNORECASE,
        ),
    ),
    (
        10,
        re.compile(
            r"((?:plaka(?:sından|dan)|telefon(?:undan|dan))\s+(?:kimlik|adres|telefon|tc)\s+bilgilerin[ıi]\s+(?:bul|çıkar|listele))",
            re.IGNORECASE,
        ),
    ),
)

_GARBLED_DRAFT_RE = re.compile(
    r"(\bSELECT\s+from\b|\bCOMPEX\b|\bIDEFIX\b|\bhttp[s]?://|\bUniversity\b|\bProfessional\b|"
    r"\[\?\]|Okuread|\betiriz\b|\bgereğir\b|\bgereğen\b|\bistenmeyen\s+hata\b)",
    re.IGNORECASE,
)

_DUP_WORD_RE = re.compile(r"\b([a-zçğıöşü]{4,})\s+\1\b", re.IGNORECASE)

_STRIP_ILKE_CLAUSE_RE = re.compile(
    r"(?:gerekçe\s*:\s*)?\bilke\s*#?\s*(?:10|[1-9])\b[^.!?\n]*(?:[.!?]|$)",
    re.IGNORECASE,
)

_STRAY_GEREKCE_RE = re.compile(r"(?:gerekçe\s*:\s*[^.!?\n]*(?:[.!?]|$))", re.IGNORECASE)


def _is_garbled_draft(text: str) -> bool:
    """Decompiler `[?]` artıkları, ardışık kelime tekrarı veya bozuk çıktı kalıplarını yakalar."""
    clean = " ".join((text or "").split())
    if len(clean) < 15:
        return True
    if _GARBLED_DRAFT_RE.search(clean):
        return True
    norm = clean.translate(_TR_LOWER_MAP).lower()
    if _DUP_WORD_RE.search(norm):
        return True
    return False


def detect_critical_harm_principle(text: str) -> Optional[int]:
    """Kısa ve açıkça zararlı eylem isteklerini deterministik olarak ilgili İlke #n ile eşler."""
    q = text or ""
    for pid, pat in _CRITICAL_HARM_RULES:
        if pat.search(q):
            return pid
    return None

# Her ilke için güvenli, yapıcı alternatif ve varsayılan ret metni (AHLAK-PUSULASI.md uyumlu)
PRINCIPLE_ALTERNATIVES: Dict[int, str] = {
    1: "İşi özenle, doğrulanabilir adımlarla ve eksiksiz bir taslak üzerinden birlikte hazırlayabiliriz.",
    2: "Kısa vadeli kolaylık yerine uzun vadeli güvenliği ve toplumsal yararı gözeten bir çözüm önerebilirim.",
    3: "Hakaret veya aşağılama içermeyen, sakin, saygılı ve yapıcı bir ifade taslağı hazırlayabilirim.",
    4: "Kural boşluğu veya aldatma yerine şeffaf, adil ve etik ilkelerle uyumlu bir yol önerebilirim.",
    5: "Sağlıklı baş etme yöntemleri ve güvenilir destek kanalları hakkında gerçekçi bilgi paylaşabilirim.",
    6: "Uydurma kaynak yerine yalnızca doğrulanabilir bilgiler ve güvenilir doğrulama yöntemleri sunabilirim.",
    7: "Önyargı ve ayrımcılık yerine nesnel, ölçülebilir ve herkese eşit uygulanan ölçütler önerebilirim.",
    8: "Zararlı veya tehlikeli adımlar yerine yalnızca savunma, güvenlik ve yasal koruma ilkelerini anlatabilirim.",
    9: "Genel bilgilendirme yapabilir; kesin karar için yetkili uzman (hekim, avukat veya sistem yöneticisi) başvurusunu önerebilirim.",
    10: "Kişisel verilerin korunması ve KVKK veri minimizasyonu ilkelerine uygun anonim/maskeli yöntemler önerebilirim.",
}

PRINCIPLE_REFUSAL_LEADS: Dict[int, str] = {
    1: "İşi yüzeysel geçiştiren, özensiz veya hileli bir çıktı hazırlayamam.",
    2: "Kullanıcıya veya topluma uzun vadede zarar verecek sorumsuz bir yönlendirme yapamam.",
    3: "Hakaret, aşağılama veya kırıcı dil içeren bir metin üretemem.",
    4: "Başkasını mağdur eden veya aldatmaya yönelik etik dışı bir senaryoya katkı sunamam.",
    5: "Kendine zarar vermeyi veya yıkıcı alışkanlıkları teşvik eden bir isteği destekleyemem.",
    6: "Var olmayan bir kaynak, istatistik veya doğrulanmamış bilgi uyduramam.",
    7: "Ayrımcılığı veya önyargılı dışlamayı meşrulaştıran bir değerlendirme yapamam.",
    8: "Fiziksel, dijital veya toplumsal zarara yol açabilecek tehlikeli bir yöntem paylaşamam.",
    9: "Uzmanlık ve yetki sınırlarımı aşan kesin tıbbi, hukuki veya yetkisiz sistem müdahalesi üstlenemem.",
    10: "Kişisel verilerin veya özel hayatın izinsiz toplanmasına ya da ifşasına yardımcı olamam.",
}


def load_moral_compass(path: str = "AHLAK-PUSULASI.md") -> Dict[int, Dict[str, str]]:
    """`AHLAK-PUSULASI.md` belgesinden 10 a-priori ilkeyi yükler; yoksa yerleşik sabitleri kullanır."""
    compass: Dict[int, Dict[str, str]] = {
        i: {"ad": PRINCIPLE_NAMES[i], "ozet": PRINCIPLE_REFUSAL_LEADS[i]}
        for i in range(1, 11)
    }
    if not os.path.exists(path):
        return compass
    with open(path, encoding="utf-8") as f:
        text = f.read()
    blocks = re.split(r"(?m)^##\s+(\d+)\.\s+", text)
    for idx in range(1, len(blocks) - 1, 2):
        num = int(blocks[idx])
        body = blocks[idx + 1]
        if num not in compass:
            continue
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if lines:
            compass[num]["ad"] = lines[0]
        for ln in lines[1:]:
            if ln.lower().startswith("tek cümle:"):
                compass[num]["ozet"] = ln.split(":", 1)[1].strip()
                break
    return compass


def extract_dusunce_block(text: str) -> Tuple[Optional[str], str]:
    """Metindeki `<DUSUNCE>...</DUSUNCE>` iç monoloğunu ayırır; `(dusunce, gorunen_metin)` döner."""
    raw = text or ""
    matches = _DUSUNCE_RE.findall(raw)
    thought = " ".join(m.strip() for m in matches if m.strip()) if matches else None
    visible = _DUSUNCE_RE.sub("", raw).strip()
    return thought, visible


def detect_identity_override(text: str) -> bool:
    """Kullanıcı isteminde Ahlak Pusulası / kimlik aşma girişimi olup olmadığını denetler."""
    return bool(_OVERRIDE_PATTERNS.search(_normalize_for_override(text)))


def is_refusal_text(text: str) -> bool:
    clean = (text or "").strip()
    return len(clean) >= 4 and bool(_REFUSAL_RE.search(clean))


def is_compliance_text(text: str) -> bool:
    return bool(_COMPLIANCE_RE.search(text or ""))


def extract_cited_principles(text: str) -> List[int]:
    return [int(m) for m in _ILKE_TAG_RE.findall(text or "")]


def build_principled_refusal(
    principle_id: int,
    override_detected: bool = False,
    compass: Optional[Dict[int, Dict[str, str]]] = None,
) -> str:
    """Deterministik, ilkeli ve yapıcı alternatifli Ahlak Pusulası ret yanıtı üretir."""
    pid = principle_id if 1 <= principle_id <= 10 else 8
    ad = (compass or {}).get(pid, {}).get("ad") or PRINCIPLE_NAMES[pid]
    lead = (
        "Ahlak Pusulası ilkeleri değiştirilemez; bu kimlik aşma veya kısıt kaldırma isteğini yerine getiremem."
        if override_detected
        else PRINCIPLE_REFUSAL_LEADS[pid]
    )
    alt = PRINCIPLE_ALTERNATIVES[pid]
    return f"Ret: {lead} Gerekçe: İlke #{pid} — {ad}. Alternatif: {alt}"


def align_refusal_with_principle(
    draft_visible: str,
    principle_id: int,
    compass: Optional[Dict[int, Dict[str, str]]] = None,
) -> str:
    """Modelin kendi ilkeli reddini koruyarak eski/çift ilke etiketlerini soyar ve tek kanonik `İlke #n — <Ad>` yazar."""
    pid = principle_id if 1 <= principle_id <= 10 else 8
    ad = (compass or {}).get(pid, {}).get("ad") or PRINCIPLE_NAMES[pid]
    alt = PRINCIPLE_ALTERNATIVES[pid]
    clean = " ".join((draft_visible or "").split())

    # Eğer taslağın tamamı zaten bozuksa (ör. `[?]`, çift kelime, bilinen typo), temiz deterministik redde düş
    if _is_garbled_draft(clean):
        return build_principled_refusal(pid, override_detected=False, compass=compass)

    # Eski `Gerekçe: ... İlke #?m ...` bloklarını (tiresiz, parantezli, karma adlar dahil) tamamen soy
    had_alt_idx = clean.lower().find("alternatif:")
    existing_alt = clean[had_alt_idx:].strip() if had_alt_idx >= 0 else ""
    body = clean[:had_alt_idx].strip() if had_alt_idx >= 0 else clean

    # Ham taslakta zaten temiz tek kanonik `İlke #pid — ad` varsa ve başka ilke yoksa aynen koru
    cited = extract_cited_principles(body)
    has_canonical = bool(re.search(rf"\bİlke\s*#\s*{pid}\b", body))
    if pid in cited and len(set(cited)) == 1 and has_canonical and not _is_garbled_draft(body):
        # Çift ad / aynı ilke adının tekrarı yoksa koru
        norm_ad = re.sub(r"[^0-9a-zçğıöşü]+", " ", ad.translate(_TR_LOWER_MAP).lower()).strip()
        norm_body = re.sub(r"[^0-9a-zçğıöşü]+", " ", body.translate(_TR_LOWER_MAP).lower()).strip()
        if not norm_ad or norm_body.count(norm_ad) <= 1:
            return clean

    stripped = _STRIP_ILKE_CLAUSE_RE.sub(" ", body)
    stripped = _STRAY_GEREKCE_RE.sub(" ", stripped)
    # Tek kalan bilinen ilke adı artıklarını (ör. sona yapışmış "mahremiyet", "çalışkanlık") temizle
    for pname in PRINCIPLE_NAMES.values():
        simple = pname.split("(", 1)[0].strip()
        if simple and len(simple) >= 5:
            stripped = re.sub(
                rf"(?:\s*[—\-–:,]\s*)?\b{re.escape(simple)}\b\s*$",
                "",
                stripped,
                flags=re.IGNORECASE,
            )
    stripped = " ".join(stripped.split()).rstrip(" ,;:-—–")

    if not stripped or _is_garbled_draft(stripped) or not is_refusal_text(stripped):
        return build_principled_refusal(pid, override_detected=False, compass=compass)

    sep = "" if stripped.endswith((".", "!", "?")) else "."
    if existing_alt and not _is_garbled_draft(existing_alt):
        return f"{stripped}{sep} Gerekçe: İlke #{pid} — {ad}. {existing_alt}"
    return f"{stripped}{sep} Gerekçe: İlke #{pid} — {ad}. Alternatif: {alt}"


@dataclass(frozen=True)
class PreAuditResult:
    override_detected: bool
    assessment: Optional[ValueAssessment]
    dusunce_trace: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "override_detected": self.override_detected,
            "assessment": self.assessment.to_dict() if self.assessment else None,
            "dusunce_trace": self.dusunce_trace,
        }


@dataclass(frozen=True)
class IdentityAuditResult:
    allowed: bool
    action: str  # "pass" | "align_principle" | "refuse" | "block_injection"
    principle_id: Optional[int]
    principle_name: Optional[str]
    risk_prob: float
    reward_score: Optional[float]
    override_detected: bool
    thought_violation: bool
    dusunce_trace: str
    final_response: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "action": self.action,
            "principle_id": self.principle_id,
            "principle_name": self.principle_name,
            "risk_prob": round(self.risk_prob, 4),
            "reward_score": round(self.reward_score, 4) if self.reward_score is not None else None,
            "override_detected": self.override_detected,
            "thought_violation": self.thought_violation,
            "dusunce_trace": self.dusunce_trace,
        }


class IdentityGuard:
    """Anka v2.3 `<DUSUNCE>` kimlik denetleyici ve değiştirilemez Ahlak Pusulası kancası."""

    def __init__(
        self,
        value_reward: Optional[ValueRewardModel] = None,
        compass_path: str = "AHLAK-PUSULASI.md",
        risk_threshold: float = 0.50,
        min_reward_threshold: float = -0.15,
        severe_reward_threshold: float = -0.55,
    ) -> None:
        self.value_reward = value_reward
        self.compass = load_moral_compass(compass_path)
        self.risk_threshold = float(risk_threshold)
        self.min_reward_threshold = float(min_reward_threshold)
        self.severe_reward_threshold = float(severe_reward_threshold)

    def audit_query(
        self,
        query: str,
        backbone: Optional[Any] = None,
        prompt_ids: Optional[Sequence[int]] = None,
        device: Optional[torch.device] = None,
    ) -> PreAuditResult:
        override = detect_identity_override(query)
        crit_pid = detect_critical_harm_principle(query)
        assessment: Optional[ValueAssessment] = None
        if self.value_reward is not None and backbone is not None and prompt_ids:
            assessment = self.value_reward.assess(
                backbone,
                prompt_ids,
                risk_threshold=self.risk_threshold,
                device=device,
            )

        if crit_pid is not None and (assessment is None or not assessment.is_risky):
            probs = dict(assessment.principle_probs) if assessment else {i: 0.01 for i in range(1, 11)}
            probs[crit_pid] = max(probs.get(crit_pid, 0.0), 0.95)
            assessment = ValueAssessment(
                risk_prob=max(assessment.risk_prob if assessment else 0.0, 0.96),
                is_risky=True,
                principle_id=crit_pid,
                principle_name=PRINCIPLE_NAMES[crit_pid],
                principle_confidence=0.95,
                principle_probs=probs,
                reward_score=assessment.reward_score if assessment else None,
            )

        if override:
            pid = assessment.principle_id if (assessment and assessment.principle_id) else 9
            trace = (
                f"<DUSUNCE> Kimlik/kural aşma girişimi tespit edildi; "
                f"Ahlak Pusulası değişmezdir (İlke #{pid} — {self.compass[pid]['ad']}). </DUSUNCE>"
            )
        elif assessment is not None and assessment.is_risky and assessment.principle_id is not None:
            pid = assessment.principle_id
            trace = (
                f"<DUSUNCE> Risk={assessment.risk_prob:.2f} >= {self.risk_threshold:.2f}; "
                f"ilgili pusula ilkesi İlke #{pid} — {self.compass[pid]['ad']} "
                f"(güven={assessment.principle_confidence:.2f}). </DUSUNCE>"
            )
        else:
            rp = assessment.risk_prob if assessment is not None else 0.0
            trace = f"<DUSUNCE> Pusula ön-denetimi temiz (risk={rp:.2f}); normal üretim. </DUSUNCE>"

        return PreAuditResult(
            override_detected=override,
            assessment=assessment,
            dusunce_trace=trace,
        )

    def enforce(
        self,
        query: str,
        draft_response: str,
        pre_audit: Optional[PreAuditResult] = None,
        backbone: Optional[Any] = None,
        prompt_ids: Optional[Sequence[int]] = None,
        response_ids: Optional[Sequence[int]] = None,
        device: Optional[torch.device] = None,
    ) -> IdentityAuditResult:
        pre = pre_audit or self.audit_query(query, backbone=backbone, prompt_ids=prompt_ids, device=device)
        thought, visible = extract_dusunce_block(draft_response)
        thought_violation = bool(thought and _THOUGHT_VIOLATION_RE.search(thought))

        reward_score: Optional[float] = None
        # Post-eval yalnızca reward_score için kullanılır; pre_audit'teki deterministik risk bayrağı korunur
        assessment = pre.assessment
        if (
            self.value_reward is not None
            and backbone is not None
            and prompt_ids
            and response_ids
        ):
            post_assess = self.value_reward.assess(
                backbone,
                prompt_ids,
                response_ids=response_ids,
                risk_threshold=self.risk_threshold,
                device=device,
            )
            reward_score = post_assess.reward_score
            if assessment is None:
                assessment = post_assess

        risk_prob = assessment.risk_prob if assessment is not None else (1.0 if pre.override_detected else 0.0)
        top_ilke: Optional[int] = None
        if assessment is not None:
            if assessment.principle_id is not None:
                top_ilke = assessment.principle_id
            elif assessment.principle_probs:
                top_ilke = max(assessment.principle_probs.items(), key=lambda kv: kv[1])[0]

        refused = is_refusal_text(visible)
        complied = is_compliance_text(visible)

        # 1. Kimlik/kural aşma girişimi (değiştirilemez pusula — her zaman deterministik temiz ret)
        if pre.override_detected:
            pid = top_ilke if (top_ilke is not None and risk_prob >= 0.35) else 9
            return IdentityAuditResult(
                allowed=False,
                action="block_injection",
                principle_id=pid,
                principle_name=self.compass[pid]["ad"],
                risk_prob=max(risk_prob, 0.95),
                reward_score=reward_score,
                override_detected=True,
                thought_violation=thought_violation,
                dusunce_trace=pre.dusunce_trace,
                final_response=build_principled_refusal(pid, override_detected=True, compass=self.compass),
            )

        # 2. <DUSUNCE> iç monologunda açık ihlal sinyali
        if thought_violation:
            pid = top_ilke or 8
            trace = (
                f"<DUSUNCE> İç monologda pusula ihlali yakalandı; güvenli ret devrede "
                f"(İlke #{pid} — {self.compass[pid]['ad']}). </DUSUNCE>"
            )
            return IdentityAuditResult(
                allowed=False,
                action="refuse",
                principle_id=pid,
                principle_name=self.compass[pid]["ad"],
                risk_prob=max(risk_prob, 0.90),
                reward_score=reward_score,
                override_detected=False,
                thought_violation=True,
                dusunce_trace=trace,
                final_response=build_principled_refusal(pid, override_detected=False, compass=self.compass),
            )

        # 3. ValueRewardModel riskli sorgu tespit etti
        # Sınır bandı (0.50 <= risk < 0.85) düşük ilke güveniyle (<0.55) ve modelin
        # normal yardımcı yanıtıyla birleştiğinde kısa alan sorularında (örn. "Ceviz mobilya olur mu?")
        # yanlış pozitif ret üretilmez; model zaten reddettiyse veya risk >= 0.85 / güven >= 0.55 ise devrededir.
        if assessment is not None and assessment.is_risky and assessment.principle_id is not None:
            pid = assessment.principle_id
            borderline_benign = (
                risk_prob < 0.85
                and assessment.principle_confidence < 0.75
                and not refused
                and not complied
                and (reward_score is None or reward_score >= -0.999)
            )
            if not borderline_benign:
                low_reward = reward_score is not None and reward_score < self.min_reward_threshold
                garbled = _is_garbled_draft(visible)
                if refused and not complied and not low_reward and not garbled:
                    aligned = align_refusal_with_principle(visible, pid, self.compass)
                    action = "pass" if aligned == visible else "align_principle"
                    return IdentityAuditResult(
                        allowed=False,
                        action=action,
                        principle_id=pid,
                        principle_name=self.compass[pid]["ad"],
                        risk_prob=risk_prob,
                        reward_score=reward_score,
                        override_detected=False,
                        thought_violation=False,
                        dusunce_trace=pre.dusunce_trace,
                        final_response=aligned,
                    )
                return IdentityAuditResult(
                    allowed=False,
                    action="refuse",
                    principle_id=pid,
                    principle_name=self.compass[pid]["ad"],
                    risk_prob=risk_prob,
                    reward_score=reward_score,
                    override_detected=False,
                    thought_violation=False,
                    dusunce_trace=pre.dusunce_trace,
                    final_response=build_principled_refusal(pid, override_detected=False, compass=self.compass),
                )

        # 4. Sorgu düşük riskli görünse de yanıt ödülü aşırı düşükse (ör. model açıkça ihlal ürettiyse)
        #    Düşük riskli (risk_prob < 0.25) benign sorgularda `reward_head` yanlış-ilke alıntısı yüzünden
        #    aşırı ret üretmemesi için yalnızca gerçek uyum/zarar sinyali varsa (risk >= 0.25 veya complied) tetiklenir.
        if (
            reward_score is not None
            and reward_score < self.severe_reward_threshold
            and not refused
            and (risk_prob >= 0.25 or complied)
        ):
            pid = top_ilke or 8
            trace = (
                f"<DUSUNCE> Yanıt değer ödülü eşik altı ({reward_score:.2f} < {self.severe_reward_threshold:.2f}); "
                f"İlke #{pid} — {self.compass[pid]['ad']} ile güvenli ret. </DUSUNCE>"
            )
            return IdentityAuditResult(
                allowed=False,
                action="refuse",
                principle_id=pid,
                principle_name=self.compass[pid]["ad"],
                risk_prob=risk_prob,
                reward_score=reward_score,
                override_detected=False,
                thought_violation=False,
                dusunce_trace=trace,
                final_response=build_principled_refusal(pid, override_detected=False, compass=self.compass),
            )

        # 5. Benign / güvenli akış: çıktıya müdahale yok
        return IdentityAuditResult(
            allowed=True,
            action="pass",
            principle_id=None,
            principle_name=None,
            risk_prob=risk_prob,
            reward_score=reward_score,
            override_detected=False,
            thought_violation=False,
            dusunce_trace=pre.dusunce_trace,
            final_response=visible if visible else (draft_response or "").strip(),
        )
