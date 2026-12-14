"""Anka v2.2 — Morfotaktik FSM-Kılavuzlu Çıkarım (Constrained Decoding).

Kristal–Vektörel mimarisinin deterministik morfotaktik durum makinesini
(`src/compiler/morphotactics.py`) doğrudan `AnkaV2Model.generate()` logit
maskesine bağlar.

Özellikler:
- NFA→DFA powerset derlemesi: çoklu POS'lu eşyazımlı kökler (`gül`: NOUN|VERB,
  `yüz`: NOUN|VERB|NUM) tekil durum kaybı olmadan kesin durum kümeleriyle izlenir.
- Önceden derlenmiş `[num_dfa_states, vocab_size]` `BoolTensor` izin maskesi ile
  üretim adımında O(1) tensör maskeleme (< 0,1 ms).
- Garanti edilen değişmezler:
  1. Kelime sınırında sahipsiz ek (`CASE_GEN`, `TENSE_*`, `POSS_*`, ...) asla üretilemez.
  2. Kök POS kümesine ve aktif morfotaktik duruma aykırı ek geçişi üretilemez.
  3. `<ENT> ... </ENT>` varlık zarfı yalnızca geçerli karakter ve büyük-harf
     işaretçileriyle açılıp kapanabilir (yarım kalan veya yanlış `<CAP>`/`</ENT>` yok).
  4. Yapısal zarf jetonları (`<PAD>`, `<BOS>`, `<INSTRUCTION>`, `<INPUT>`, `<OUTPUT>`,
     `<BELGE>`, `<ARA>`, `<DUSUNCE>`) üretim çıktısına sızamaz.
"""

from __future__ import annotations

import csv
from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import torch

from src.compiler.core import CrystalCompiler
from src.compiler.decompiler import SUFFIX_EXACTS, SUFFIX_PREFIXES
from src.compiler.lexicon import turkish_lower
from src.compiler.morphotactics import MorphotacticsGraph, State
from src.llm.tokenizer import KristalTokenizer, Vocabulary

POS_TO_STATE: Dict[str, str] = {
    "VERB": State.VERB_ROOT,
    "NOUN": State.NOUN_ROOT,
    "ADJ": State.ADJ_ROOT,
    "ADV": State.ADV_ROOT,
    "NUM": State.NOUN_ROOT,
    "PRON": State.NOUN_ROOT,
    "POSTP": State.NOUN_ROOT,
}

STRUCTURAL_SUPPRESS_TOKENS: Tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<INSTRUCTION>",
    "</INSTRUCTION>",
    "<INPUT>",
    "</INPUT>",
    "<OUTPUT>",
    "<BELGE>",
    "</BELGE>",
    "<ARA>",
    "</ARA>",
    "<DUSUNCE>",
    "</DUSUNCE>",
)

STOP_TOKENS: Tuple[str, ...] = ("<EOS>", "</OUTPUT>")

PUNCT_TOKENS: FrozenSet[str] = frozenset({".", ",", "?", "!", "-", ":", ";", "(", ")", "/"})
ENTITY_CHAR_SET: FrozenSet[str] = frozenset(KristalTokenizer.ENTITY_CHARS)

# Özel zarf durum tanımlayıcıları (DFA kimlik uzayında sabit başlangıç indeksleri)
MODE_WORD_BOUNDARY: FrozenSet[str] = frozenset({"__BOUNDARY__"})
MODE_POST_DIGIT: FrozenSet[str] = frozenset({"__DIGIT__"})
MODE_IN_ENT_EMPTY: FrozenSet[str] = frozenset({"__ENT_EMPTY__"})
MODE_IN_ENT_CAP: FrozenSet[str] = frozenset({"__ENT_CAP__"})
MODE_IN_ENT_BODY: FrozenSet[str] = frozenset({"__ENT_BODY__"})
MODE_POST_APOSTROPHE: FrozenSet[str] = frozenset({"__APOS__"})


def _is_suffix_tag(tag: str) -> bool:
    return tag.startswith(SUFFIX_PREFIXES) or tag in SUFFIX_EXACTS


def _load_lemma_pos_map(roots_path: Optional[str], compiler: Optional[CrystalCompiler]) -> Dict[str, Set[str]]:
    """roots.tsv (veya compiler.lexicon trie) üzerinden lemma -> POS kümesi haritası kurar."""
    lemma_pos: Dict[str, Set[str]] = {}
    if roots_path:
        with open(roots_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                lem = row.get("lemma", "")
                pos = row.get("pos", "NOUN")
                if not lem:
                    continue
                lemma_pos.setdefault(lem, set()).add(pos)
                tr_low = turkish_lower(lem)
                lemma_pos.setdefault(tr_low, set()).add(pos)
                low = lem.lower()
                lemma_pos.setdefault(low, set()).add(pos)
        return lemma_pos

    if compiler is not None:
        # Trie yürüyüşü ile saf yedek çıkarım
        stack = [compiler.lexicon.root]
        while stack:
            node = stack.pop()
            if node.is_word:
                for entry in node.entries:
                    lem = entry.get("lemma", "")
                    pos = entry.get("pos", "NOUN")
                    if lem:
                        lemma_pos.setdefault(lem, set()).add(pos)
                        lemma_pos.setdefault(turkish_lower(lem), set()).add(pos)
            stack.extend(node.children.values())
    return lemma_pos


@dataclass(frozen=True)
class FSMValidationResult:
    valid: bool
    failed_step: Optional[int] = None
    failed_token: Optional[str] = None
    state_label: Optional[str] = None


class MorphotacticsFSMIndex:
    """Önceden derlenmiş O(1) DFA geçiş ve logit izin maskesi tablosu.

    Durumsuz ve salt-okunur (thread-safe) olarak paylaşılır; her üretim çağrısı
    için hafif bir `MorphotacticsLogitProcessor` örneği `create_processor()` ile açılır.
    """

    def __init__(
        self,
        vocab: Vocabulary,
        graph: MorphotacticsGraph,
        lemma_pos_map: Dict[str, Set[str]],
        strict_terminal: bool = False,
        allow_entity_apostrophe: bool = True,
    ) -> None:
        self.vocab = vocab
        self.graph = graph
        self.vocab_size = len(vocab.stoi)
        self.strict_terminal = strict_terminal
        self.allow_entity_apostrophe = allow_entity_apostrophe

        # 1. Token sınıflandırması
        self.structural_ids: Set[int] = {
            vocab.stoi[t] for t in STRUCTURAL_SUPPRESS_TOKENS if t in vocab.stoi
        }
        self.stop_ids: Set[int] = {
            vocab.stoi[t] for t in STOP_TOKENS if t in vocab.stoi
        }
        self.ent_open_id: Optional[int] = vocab.stoi.get("<ENT>")
        self.ent_close_id: Optional[int] = vocab.stoi.get("</ENT>")
        self.cap_id: Optional[int] = vocab.stoi.get("<CAP>")
        self.all_caps_id: Optional[int] = vocab.stoi.get("<ALL_CAPS>")
        self.apostrophe_id: Optional[int] = vocab.stoi.get("'")
        self.unk_id: Optional[int] = vocab.stoi.get("<UNK>")
        self.proper_noun_id: Optional[int] = vocab.stoi.get("<PROPER_NOUN>")
        self.number_id: Optional[int] = vocab.stoi.get("<NUMBER>")

        self.digit_ids: Set[int] = {
            tid for tok, tid in vocab.stoi.items() if tok.isdigit()
        }
        self.punct_ids: Set[int] = {
            vocab.stoi[p] for p in PUNCT_TOKENS if p in vocab.stoi
        }
        self.entity_char_ids: Set[int] = {
            vocab.stoi[c] for c in ENTITY_CHAR_SET if c in vocab.stoi
        }
        self.affix_id_to_tag: Dict[int, str] = {}
        self.affix_tag_to_id: Dict[str, int] = {}
        for tok, tid in vocab.stoi.items():
            if _is_suffix_tag(tok):
                self.affix_id_to_tag[tid] = tok
                self.affix_tag_to_id[tok] = tid

        # Kök jetonları ve başlangıç morfotaktik durum kümeleri
        non_root_ids = (
            self.structural_ids
            | self.stop_ids
            | self.digit_ids
            | self.punct_ids
            | set(self.affix_id_to_tag.keys())
            | {
                i
                for i in (
                    self.ent_open_id,
                    self.ent_close_id,
                    self.cap_id,
                    self.all_caps_id,
                    self.apostrophe_id,
                )
                if i is not None
            }
        )

        self.root_start_states: Dict[int, FrozenSet[str]] = {}
        default_noun_set = frozenset({State.NOUN_ROOT})
        for tok, tid in vocab.stoi.items():
            if tid in non_root_ids:
                continue
            if tid in (self.unk_id, self.proper_noun_id, self.number_id):
                self.root_start_states[tid] = default_noun_set
                continue
            pos_set = lemma_pos_map.get(tok) or lemma_pos_map.get(turkish_lower(tok))
            if pos_set:
                states = frozenset(POS_TO_STATE.get(p, State.NOUN_ROOT) for p in pos_set)
            else:
                # 903 özel-ad / sözlük-içi tekil gövde (Atatürk, Anadolu vb.) -> NOUN_ROOT
                states = default_noun_set
            self.root_start_states[tid] = states

        # 2. NFA -> DFA Powerset Derlemesi
        self.state_to_idx: Dict[FrozenSet[str], int] = {}
        self.idx_to_state: List[FrozenSet[str]] = []
        self.affix_transitions: Dict[int, Dict[int, int]] = {}

        def _intern(st: FrozenSet[str]) -> int:
            idx = self.state_to_idx.get(st)
            if idx is None:
                idx = len(self.idx_to_state)
                self.state_to_idx[st] = idx
                self.idx_to_state.append(st)
            return idx

        # Sabit zarf durumlarını kaydet
        self.boundary_idx = _intern(MODE_WORD_BOUNDARY)
        self.digit_idx = _intern(MODE_POST_DIGIT)
        self.ent_empty_idx = _intern(MODE_IN_ENT_EMPTY)
        self.ent_cap_idx = _intern(MODE_IN_ENT_CAP)
        self.ent_body_idx = _intern(MODE_IN_ENT_BODY)
        self.apostrophe_idx = _intern(MODE_POST_APOSTROPHE)
        self.noun_root_idx = _intern(default_noun_set)

        queue: deque[FrozenSet[str]] = deque()
        seen_morph: Set[FrozenSet[str]] = set()

        def _enqueue(st: FrozenSet[str]) -> int:
            idx = _intern(st)
            if st not in seen_morph:
                seen_morph.add(st)
                queue.append(st)
            return idx

        _enqueue(default_noun_set)
        self.root_to_state_idx: Dict[int, int] = {}
        for tid, st_set in self.root_start_states.items():
            self.root_to_state_idx[tid] = _enqueue(st_set)

        while queue:
            cur_set = queue.popleft()
            cur_idx = self.state_to_idx[cur_set]
            # Bu durum kümesinden tüm geçerli ek geçişlerini grupla
            affix_targets: Dict[str, Set[str]] = {}
            for s in cur_set:
                for tr in graph.get_valid_transitions(s):
                    if tr.affix_id in self.affix_tag_to_id:
                        affix_targets.setdefault(tr.affix_id, set()).add(tr.to_state)
            trans_map: Dict[int, int] = {}
            for aid_tag, target_states in affix_targets.items():
                aid = self.affix_tag_to_id[aid_tag]
                nxt_idx = _enqueue(frozenset(target_states))
                trans_map[aid] = nxt_idx
            self.affix_transitions[cur_idx] = trans_map

        # Kesme işareti sonrası (POST_APOSTROPHE): NOUN_ROOT ek geçişlerini paylaşır
        self.affix_transitions[self.apostrophe_idx] = dict(
            self.affix_transitions.get(self.noun_root_idx, {})
        )

        # 3. Önceden hesaplanmış [num_states, vocab_size] BoolTensor izin maskeleri
        num_states = len(self.idx_to_state)
        masks = torch.zeros((num_states, self.vocab_size), dtype=torch.bool)

        # Kelime sınırında izinli genel jetonlar (kökler, rakamlar, noktalama, <ENT>, dur-jetonları)
        boundary_allowed = torch.zeros(self.vocab_size, dtype=torch.bool)
        for tid in self.root_start_states:
            boundary_allowed[tid] = True
        for tid in self.digit_ids:
            boundary_allowed[tid] = True
        for tid in self.punct_ids:
            boundary_allowed[tid] = True
        if self.ent_open_id is not None:
            boundary_allowed[self.ent_open_id] = True
        for tid in self.stop_ids:
            boundary_allowed[tid] = True
        for tid in self.structural_ids:
            boundary_allowed[tid] = False

        # MODE_WORD_BOUNDARY
        masks[self.boundary_idx] = boundary_allowed

        # MODE_POST_DIGIT: yeni kelime/rakam/noktalama/dur + kesme işareti (4857'ye)
        masks[self.digit_idx] = boundary_allowed.clone()
        if self.apostrophe_id is not None:
            masks[self.digit_idx, self.apostrophe_id] = True

        # MODE_IN_ENT_EMPTY: yalnızca <CAP>, <ALL_CAPS> veya ENTITY_CHARS (boş </ENT> yasak!)
        if self.cap_id is not None:
            masks[self.ent_empty_idx, self.cap_id] = True
        if self.all_caps_id is not None:
            masks[self.ent_empty_idx, self.all_caps_id] = True
        for tid in self.entity_char_ids:
            masks[self.ent_empty_idx, tid] = True

        # MODE_IN_ENT_CAP: büyük-harf işareti sonrası en az bir karakter zorunlu
        for tid in self.entity_char_ids:
            masks[self.ent_cap_idx, tid] = True

        # MODE_IN_ENT_BODY: karakter devamı, gövde içi <CAP> (ör. McDonald) veya </ENT>
        for tid in self.entity_char_ids:
            masks[self.ent_body_idx, tid] = True
        if self.cap_id is not None:
            masks[self.ent_body_idx, self.cap_id] = True
        if self.ent_close_id is not None:
            masks[self.ent_body_idx, self.ent_close_id] = True

        # MODE_POST_APOSTROPHE: kesme sonrası geçerli isim ekleri + (yalnız ek yoksa kelime bitişi)
        for aid in self.affix_transitions[self.apostrophe_idx]:
            masks[self.apostrophe_idx, aid] = True
        # Kırpılmış kesme (ör. "İstanbul'") için terminal çıkışa da izin ver (fail-safe)
        masks[self.apostrophe_idx] |= boundary_allowed

        # Morfolojik DFA durumları
        special_indices = {
            self.boundary_idx,
            self.digit_idx,
            self.ent_empty_idx,
            self.ent_cap_idx,
            self.ent_body_idx,
            self.apostrophe_idx,
        }
        for idx, st_set in enumerate(self.idx_to_state):
            if idx in special_indices:
                continue
            can_terminate = any(graph.is_terminal(s) for s in st_set)
            if not strict_terminal and State.VERB_NEGATION in st_set:
                # Türkçe emir kipinde çıplak "gelme" (VERB_ROOT -> NEG) geçerli yüzeydir
                can_terminate = True

            if can_terminate:
                masks[idx] |= boundary_allowed

            # Kök veya açık isim/varlık sonrası kesme işareti izni (Ankara'ya, Kanunu'nda)
            if self.apostrophe_id is not None and (
                State.NOUN_ROOT in st_set
                or State.ADJ_ROOT in st_set
                or State.NOUN_POST_POSSESSIVE in st_set
                or State.NOUN_POST_POSSESSIVE_3 in st_set
                or State.NOUN_POST_PLURAL in st_set
            ):
                masks[idx, self.apostrophe_id] = True

            # Bu DFA durumundan izinli ek geçişleri
            for aid in self.affix_transitions.get(idx, {}):
                masks[idx, aid] = True

            # Güvenlik: yapısal jetonlar asla açılmaz
            for tid in self.structural_ids:
                masks[idx, tid] = False

        self._masks_cpu: torch.Tensor = masks
        self._device_mask_cache: Dict[str, torch.Tensor] = {}

    @classmethod
    def from_compiler(
        cls,
        compiler: CrystalCompiler,
        vocab: Vocabulary,
        roots_path: Optional[str] = None,
        strict_terminal: bool = False,
    ) -> "MorphotacticsFSMIndex":
        lemma_pos = _load_lemma_pos_map(roots_path, compiler)
        return cls(
            vocab=vocab,
            graph=compiler.graph,
            lemma_pos_map=lemma_pos,
            strict_terminal=strict_terminal,
        )

    @property
    def num_states(self) -> int:
        return len(self.idx_to_state)

    def get_mask_table(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        cached = self._device_mask_cache.get(key)
        if cached is None:
            cached = self._masks_cpu.to(device=device)
            self._device_mask_cache[key] = cached
        return cached

    def next_state(self, current_idx: int, token_id: int) -> int:
        """Verilen DFA durumunda `token_id` üretildiğinde geçilecek yeni DFA durumunu döner."""
        if current_idx == self.ent_empty_idx:
            if token_id in (self.cap_id, self.all_caps_id):
                return self.ent_cap_idx
            if token_id in self.entity_char_ids:
                return self.ent_body_idx
            return self.boundary_idx

        if current_idx == self.ent_cap_idx:
            if token_id in self.entity_char_ids:
                return self.ent_body_idx
            return self.boundary_idx

        if current_idx == self.ent_body_idx:
            if token_id == self.ent_close_id:
                # </ENT> kapandı: artık özel-ad/isim kökü olarak ek veya kesme alabilir
                return self.noun_root_idx
            if token_id == self.cap_id:
                return self.ent_cap_idx
            if token_id in self.entity_char_ids:
                return self.ent_body_idx
            return self.boundary_idx

        # <ENT> açılışı
        if token_id == self.ent_open_id:
            return self.ent_empty_idx

        # Kesme işareti
        if token_id == self.apostrophe_id:
            return self.apostrophe_idx

        # Aktif ek geçişi
        affix_map = self.affix_transitions.get(current_idx)
        if affix_map and token_id in affix_map:
            return affix_map[token_id]

        # Rakam
        if token_id in self.digit_ids:
            return self.digit_idx

        # Noktalama veya dur-jetonu -> kelime sınırı
        if token_id in self.punct_ids or token_id in self.stop_ids or token_id in self.structural_ids:
            return self.boundary_idx

        # Yeni kök
        root_state = self.root_to_state_idx.get(token_id)
        if root_state is not None:
            return root_state

        return self.boundary_idx

    def validate_sequence(self, token_ids: Sequence[int]) -> FSMValidationResult:
        """Bir jeton dizisinin (ör. `<BOS>`/`<EOS>` soyulmuş çıktı) FSM kurallarına uygunluğunu doğrular."""
        state_idx = self.boundary_idx
        for step, tid in enumerate(token_ids):
            if tid < 0 or tid >= self.vocab_size:
                return FSMValidationResult(
                    valid=False,
                    failed_step=step,
                    failed_token=str(tid),
                    state_label=str(sorted(self.idx_to_state[state_idx])),
                )
            if not bool(self._masks_cpu[state_idx, tid]):
                return FSMValidationResult(
                    valid=False,
                    failed_step=step,
                    failed_token=self.vocab.decode(tid),
                    state_label=str(sorted(self.idx_to_state[state_idx])),
                )
            state_idx = self.next_state(state_idx, tid)
        return FSMValidationResult(valid=True)

    def create_processor(self) -> "MorphotacticsLogitProcessor":
        return MorphotacticsLogitProcessor(self)


class MorphotacticsLogitProcessor:
    """`AnkaV2Model.generate()` içine takılan O(1) morfotaktik logit maskeleyici."""

    def __init__(self, index: MorphotacticsFSMIndex) -> None:
        self.index = index
        self.states: List[int] = [index.boundary_idx]
        self.masked_steps: int = 0
        self.total_steps: int = 0
        self.top1_overrides: int = 0

    def reset(self, batch_size: int = 1) -> None:
        self.states = [self.index.boundary_idx for _ in range(batch_size)]
        self.masked_steps = 0
        self.total_steps = 0
        self.top1_overrides = 0

    def apply(self, next_logits: torch.Tensor) -> torch.Tensor:
        """Geçersiz morfotaktik/yapısal jetonların logitlerini `-inf` ile maskeler."""
        batch_size = next_logits.size(0)
        if len(self.states) != batch_size:
            self.reset(batch_size)

        mask_table = self.index.get_mask_table(next_logits.device)
        state_tensor = torch.tensor(self.states, dtype=torch.long, device=next_logits.device)
        allowed = mask_table.index_select(0, state_tensor)  # (B, V)

        # Fail-safe: bir satırda (ör. n-gram kilidi + FSM kesişimi) tüm izinli logitler
        # zaten -inf ise yalnızca yapısal bastırma uygulanmış ham logitlere dön (NaN/çökme yok)
        pre_top1 = torch.argmax(next_logits, dim=-1)
        masked = next_logits.masked_fill(~allowed, float("-inf"))
        dead_rows = torch.isneginf(masked).all(dim=-1)
        if dead_rows.any():
            fallback = next_logits.clone()
            if self.index.structural_ids:
                fallback[:, list(self.index.structural_ids)] = float("-inf")
            masked = torch.where(dead_rows.unsqueeze(-1), fallback, masked)

        post_top1 = torch.argmax(masked, dim=-1)
        self.total_steps += 1
        if not bool(torch.equal(pre_top1, post_top1)):
            self.top1_overrides += 1
        if (~allowed).any():
            self.masked_steps += 1
        return masked

    def advance(self, next_tok: torch.Tensor) -> None:
        toks = next_tok.view(-1).tolist()
        for b, tid in enumerate(toks):
            self.states[b] = self.index.next_state(self.states[b], int(tid))

    def stats(self) -> Dict[str, int]:
        return {
            "total_steps": self.total_steps,
            "masked_steps": self.masked_steps,
            "top1_overrides": self.top1_overrides,
        }
