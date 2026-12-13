import json
import re
import unicodedata
from typing import List, Dict
from src.compiler.core import CrystalCompiler


class Vocabulary:
    def __init__(self):
        # We start with some special tokens and prompt control markers.
        self.stoi = {
            "<UNK>": 0,
            "<PAD>": 1,
            "<BOS>": 2,
            "<EOS>": 3,
            "<INSTRUCTION>": 4,
            "</INSTRUCTION>": 5,
            "<INPUT>": 6,
            "</INPUT>": 7,
            "<OUTPUT>": 8,
            "</OUTPUT>": 9,
            "<NUMBER>": 10,
            "<PROPER_NOUN>": 11,
        }
        self.itos = {v: k for k, v in self.stoi.items()}
        self._next_id = 12
        self.frozen = False

    def freeze(self):
        """Freezes vocabulary so no new tokens can be dynamically added."""
        self.frozen = True

    def unfreeze(self):
        """Unfreezes vocabulary allowing new tokens to be added."""
        self.frozen = False

    def add_token(self, token: str):
        if self.frozen:
            return
        if token not in self.stoi:
            self.stoi[token] = self._next_id
            self.itos[self._next_id] = token
            self._next_id += 1

    def register_new_tokens(self, new_tokens: List[str]) -> List[int]:
        """
        Safely registers new tokens into vocabulary even if frozen,
        assigns unique IDs, and returns the assigned token IDs.
        """
        was_frozen = self.frozen
        self.unfreeze()
        added_ids = []
        for tok in new_tokens:
            tok = tok.strip()
            if not tok:
                continue
            if tok not in self.stoi:
                new_id = self._next_id
                self.stoi[tok] = new_id
                self.itos[new_id] = tok
                self._next_id += 1
                added_ids.append(new_id)
            else:
                added_ids.append(self.stoi[tok])
        if was_frozen:
            self.freeze()
        return added_ids

    def encode(self, token: str) -> int:
        return self.stoi.get(token, self.stoi["<UNK>"])

    def decode(self, token_id: int) -> str:
        return self.itos.get(token_id, "<UNK>")

    def save(self, filepath: str):
        """Saves the vocabulary state to a JSON file."""
        data = {
            "stoi": self.stoi,
            "next_id": self._next_id,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, filepath: str, freeze: bool = True):
        """Loads the vocabulary state from a JSON file and freezes it by default."""
        import os
        if not os.path.exists(filepath):
            return
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.stoi = data.get("stoi", self.stoi)
            self.itos = {int(v): k for k, v in self.stoi.items()}
            self._next_id = data.get("next_id", self._next_id)
        if freeze:
            self.freeze()

class KristalTokenizer:
    CONTROL_TOKENS = {
        "<INSTRUCTION>", "</INSTRUCTION>",
        "<INPUT>", "</INPUT>",
        "<OUTPUT>", "</OUTPUT>",
        "<ARA>", "</ARA>",
        "<BELGE>", "</BELGE>",
        "<DUSUNCE>", "</DUSUNCE>",
    }
    ENTITY_MARKERS = ["<ENT>", "</ENT>", "<CAP>", "<ALL_CAPS>"]
    ENTITY_CHARS = list("abcdefghijklmnopqrstuvwxyzçğıöşü") + ["'", "/"]

    def __init__(
        self,
        compiler: CrystalCompiler,
        vocab: Vocabulary,
        verbose: bool = False,
        literal_entity_mode: bool = False,
        zero_oov_lower: bool = False,
    ):
        self.compiler = compiler
        self.vocab = vocab
        self.verbose = verbose
        self.literal_entity_mode = literal_entity_mode
        self.zero_oov_lower = zero_oov_lower
        for token in self.CONTROL_TOKENS:
            self.vocab.add_token(token)
        if self.literal_entity_mode:
            self.ensure_entity_tokens()

    def ensure_entity_tokens(self):
        """Registers entity markers and lowercase Turkish/Latin character tokens."""
        new_toks = self.ENTITY_MARKERS + self.ENTITY_CHARS
        self.vocab.register_new_tokens(new_toks)

    def _render_structured_prompt(self, item: Dict[str, str]) -> str:
        instruction = item.get("instruction", "").strip()
        input_text = item.get("input", "").strip()
        output_text = item.get("output", "").strip()

        parts = []
        if instruction:
            parts.extend(["<INSTRUCTION>", instruction, "</INSTRUCTION>"])
        if input_text or input_text == "":
            parts.extend(["<INPUT>", input_text, "</INPUT>"])
        if output_text or output_text == "":
            parts.extend(["<OUTPUT>", output_text, "</OUTPUT>"])
        return " ".join(parts).strip()

    def _normalize_text(self, text: str) -> str:
        raw = text.strip()
        raw = unicodedata.normalize('NFC', raw)
        if not raw:
            return raw

        # JSON / JSONL handling: convert structured items into prompt
        # templates.
        if raw.startswith("{") or raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return self._render_structured_prompt(parsed)
                if isinstance(parsed, list):
                    prompts = []
                    for item in parsed:
                        if isinstance(item, dict):
                            prompts.append(self._render_structured_prompt(item))
                    return "\n".join(prompts)
            except json.JSONDecodeError:
                pass

        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        prompts = []
        for line in lines:
            if line.startswith("{") and line.endswith("}"):
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        prompts.append(
                            self._render_structured_prompt(item)
                        )
                        continue
                except json.JSONDecodeError:
                    pass
            prompts.append(line)
        return " \n ".join(prompts)

    # Türkçe-farkındalıklı küçültme tablosu: Python'un .lower() ile
    # 'İ' (U+0130) → 'i\u0307' (i + U+0307 birleşik nokta) üretmesi sorununu giderir.
    # ENTITY_CHARS'ta yalnızca 'i' (U+0069) kayıtlıdır; bu tablo İ'yi doğru 'i'ye çevirir.
    _TR_LOWER = str.maketrans("İI", "iı")

    def _turkish_lower(self, text: str) -> str:
        """Türkçeye uygun küçültme: İ→i, I→ı, diğerleri Python .lower()."""
        return unicodedata.normalize("NFC", text.translate(self._TR_LOWER).lower())

    _CIRCUMFLEX_MAP = {"â": "a", "î": "i", "û": "u"}

    def _encode_entity_chars(self, word: str, preserve_case: bool = False) -> List[int]:
        """Encodes an out-of-vocabulary entity into <ENT> ... </ENT> char sequence."""
        self.ensure_entity_tokens()
        lower_word = self._turkish_lower(word)
        if preserve_case:
            char_ids = []
            for ch in lower_word:
                if ch in self.vocab.stoi:
                    char_ids.append(self.vocab.stoi[ch])
                else:
                    mapped = self._CIRCUMFLEX_MAP.get(ch)
                    if mapped is not None and mapped in self.vocab.stoi:
                        char_ids.append(self.vocab.stoi[mapped])
            if not char_ids:
                return [self.vocab.encode("<UNK>")]
            token_ids = [self.vocab.encode("<ENT>")]
            if word.isupper() and len(word) > 1:
                token_ids.append(self.vocab.encode("<ALL_CAPS>"))
            elif word and word[0].isupper():
                token_ids.append(self.vocab.encode("<CAP>"))
            token_ids.extend(char_ids)
            token_ids.append(self.vocab.encode("</ENT>"))
            return token_ids

        token_ids = [self.vocab.encode("<ENT>")]
        if word.isupper() and len(word) > 1:
            token_ids.append(self.vocab.encode("<ALL_CAPS>"))
            for ch in lower_word:
                token_ids.append(self.vocab.encode(ch))
        else:
            token_ids.append(self.vocab.encode("<CAP>"))
            for ch in lower_word:
                token_ids.append(self.vocab.encode(ch))
        token_ids.append(self.vocab.encode("</ENT>"))
        return token_ids

    def _parse_proper_noun_suffixes(self, stem: str, suffix_str: str) -> List[str]:
        """Parses inflectional affixes attached to a proper noun via apostrophe."""
        from src.compiler.morphotactics import State
        target = (stem + suffix_str).lower()
        res = []
        init_path = [{"type": "ROOT", "id": stem, "surface": stem.lower(), "pos": "NOUN", "attributes": "-"}]
        self.compiler._find_paths_recursive(target, stem.lower(), State.NOUN_ROOT, init_path, res)
        if res:
            scored = self.compiler._score_paths(res)
            return [m["id"] for m in scored[0]["morphemes"][1:]]

        # Fallback for acronyms (e.g. TBMM'ye) or irregular foreign stems:
        # Test against canonical noun anchors (front/back vowel, front/back consonant)
        for anchor in ("kedi", "masa", "ev", "kol"):
            anchor_target = (anchor + suffix_str).lower()
            a_res = []
            a_path = [{"type": "ROOT", "id": anchor, "surface": anchor, "pos": "NOUN", "attributes": "-"}]
            self.compiler._find_paths_recursive(anchor_target, anchor, State.NOUN_ROOT, a_path, a_res)
            if a_res:
                scored = self.compiler._score_paths(a_res)
                return [m["id"] for m in scored[0]["morphemes"][1:]]
        return []

    def encode(self, text: str) -> List[int]:
        """
        Tokenizes text by splitting into tokens, running the Kristal
        Compiler on each, and returning integer IDs for the resulting semantic
        token vectors.
        """
        text = self._normalize_text(text)
        token_ids = [self.vocab.encode("<BOS>")]

        PUNCT_SET = {".", ",", "?", "!", "-", ":", ";", "(", ")"}
        tokens = re.findall(r"<[^>]+>|[\w'’]+|[.,!?;:()\"—–-]", text, flags=re.UNICODE)
        for token in tokens:
            if token in self.CONTROL_TOKENS:
                token_ids.append(self.vocab.encode(token))
                continue

            if token in PUNCT_SET:
                token_ids.append(self.vocab.encode(token))
                continue

            clean_word = token.strip(".,!?\"…—«»/()-;:")
            if not clean_word:
                continue

            if clean_word.isdigit():
                for d in clean_word:
                    token_ids.append(self.vocab.encode(d))
                continue

            # Check if token is already a known token in vocabulary
            if clean_word in self.vocab.stoi:
                token_ids.append(self.vocab.encode(clean_word))
                continue

            # Check for apostrophe (proper noun inflection)
            # Tipografik kesme (U+2019) → düz kesme (U+0027) normalize (yalnızca bu dal; mode=False yolu etkilenmez)
            has_apostrophe = ("'" in clean_word or "\u2019" in clean_word)
            # Boş gövde koruması (Faz-1 kalite-inceleme): kesme kelimeyi
            # çerçeveliyorsa (ör. ’Merhaba’ — alıntı/tırnak) inflection dalı
            # anlamsızdır; girilirse gövde <UNK> olur ve kelime içeriği kaybolur.
            # Stem boşsa dalı hiç girme: kelime aşağıdaki genel derleme yoluna
            # düşer (kesmeler soyulup compiler.compile), içerik korunur.
            stem = ""
            if has_apostrophe:
                stem = re.split(r"['\u2019]", clean_word.replace("\u2019", "'"), maxsplit=1)[0]
            if self.literal_entity_mode and has_apostrophe and stem:
                # U+2019 → U+0027 normalize: sözlük tek kesme tokeni tanıdığından
                normalized_word = clean_word.replace("\u2019", "'")
                parts = re.split(r"['\u2019]", normalized_word, maxsplit=1)
                stem = parts[0]
                suffix_str = parts[1] if len(parts) > 1 else ""

                # Encode stem
                if stem.isdigit():
                    # (b) Rakam gövdesi: her hane ayrı rakam tokeni
                    for d in stem:
                        token_ids.append(self.vocab.encode(d))
                elif stem in self.vocab.stoi:
                    token_ids.append(self.vocab.encode(stem))
                elif stem and stem[0].isupper():
                    token_ids.extend(self._encode_entity_chars(stem, preserve_case=self.zero_oov_lower))
                else:
                    res_stem = self.compiler.compile(stem)
                    if res_stem.get("token_vector"):
                        vec = res_stem["token_vector"]
                        if (
                            self.zero_oov_lower
                            and self.vocab.frozen
                            and any(mid not in self.vocab.stoi for mid in vec)
                        ):
                            token_ids.extend(self._encode_entity_chars(stem, preserve_case=True))
                        else:
                            for mid in vec:
                                token_ids.append(self.vocab.encode(mid))
                    elif self.zero_oov_lower:
                        token_ids.extend(self._encode_entity_chars(stem, preserve_case=True))
                    else:
                        token_ids.append(self.vocab.encode("<UNK>"))

                # (d) Kesme işaretinin kendisini token olarak yaz
                apostrophe_id = self.vocab.stoi.get("'")
                if apostrophe_id is not None:
                    token_ids.append(apostrophe_id)

                # Parse and encode suffixes
                if suffix_str:
                    affix_tags = self._parse_proper_noun_suffixes(stem, suffix_str)
                    if not affix_tags:
                        # (e) Ek çözülemedi: sessizce geçme, bildir
                        if self.verbose:
                            print(f"[APOSTROPHE] Ek çözülemedi: stem={stem!r} suffix={suffix_str!r}")
                    for atag in affix_tags:
                        token_ids.append(self.vocab.encode(atag))
                continue

            compile_word = clean_word.replace("'", "").replace("’", "")

            result = self.compiler.compile(compile_word)

            if result.get("token_vector"):
                vec = result["token_vector"]
                if (
                    self.literal_entity_mode
                    and self.zero_oov_lower
                    and self.vocab.frozen
                    and any(mid not in self.vocab.stoi for mid in vec)
                ):
                    token_ids.extend(self._encode_entity_chars(clean_word, preserve_case=True))
                else:
                    for morpheme_id in vec:
                        if morpheme_id in self.vocab.stoi:
                            token_ids.append(self.vocab.encode(morpheme_id))
                        elif not self.vocab.frozen:
                            self.vocab.add_token(morpheme_id)
                            token_ids.append(self.vocab.encode(morpheme_id))
                        else:
                            if self.literal_entity_mode and (morpheme_id[0].isupper() or clean_word[0].isupper()):
                                token_ids.extend(self._encode_entity_chars(clean_word))
                            elif morpheme_id[0].isupper() or clean_word[0].isupper():
                                token_ids.append(self.vocab.encode("<PROPER_NOUN>"))
                            else:
                                token_ids.append(self.vocab.encode("<UNK>"))
            else:
                if clean_word[0].isupper():
                    if self.literal_entity_mode:
                        token_ids.extend(self._encode_entity_chars(clean_word, preserve_case=self.zero_oov_lower))
                    else:
                        token_ids.append(self.vocab.encode("<PROPER_NOUN>"))
                elif self.literal_entity_mode and self.zero_oov_lower:
                    token_ids.extend(self._encode_entity_chars(clean_word, preserve_case=True))
                else:
                    if self.verbose:
                        print(f"Warning OOV: {clean_word!r}")
                    token_ids.append(self.vocab.encode("<UNK>"))

        token_ids.append(self.vocab.encode("<EOS>"))
        return token_ids

    def decode(self, token_ids: List[int]) -> str:
        """
        Decodes a sequence of integer IDs back into semantic morpheme tags.
        """
        return " ".join([self.vocab.decode(tid) for tid in token_ids])


def get_morpheme_weight(tag: str) -> float:
    """
    Returns the architectural weight multiplier based on morpheme category.
    - LOGICAL_OPERATOR (NEG, IMPOTENTIAL_NEG, ama, fakat): 4.0
    - LEXICAL_ROOT (lowercase tag, or <PROPER_NOUN>): 3.5
    - DERIVATION_AFFIX (starts with DERIV_): 1.5
    - INFLECTION_AFFIX (starts with TENSE_, PERSON_, POSS_, CASE_, COPULA_, etc.): 0.1
    - CONTROL_TOKENS: 0.1
    """
    if tag in [
        "<BOS>", "<EOS>", "<PAD>", "<UNK>",
        "<INSTRUCTION>", "</INSTRUCTION>",
        "<INPUT>", "</INPUT>", "<OUTPUT>", "</OUTPUT>",
        "<NUMBER>", "<SYMBOL>"
    ]:
        return 0.1
    
    if tag in ("NEG", "IMPOTENTIAL_NEG", "ama", "fakat"):
        return 4.0
        
    if tag in ("<PROPER_NOUN>", "<ENT>", "</ENT>", "<CAP>", "<ALL_CAPS>"):
        return 3.5
        
    if tag.startswith("DERIV_"):
        return 1.5
        
    inflection_prefixes = (
        "TENSE_", "PERSON_", "POSS_", "CASE_", "COPULA_", 
        "PART_", "INF_", "GERUND_"
    )
    if (
        tag.startswith(inflection_prefixes) or 
        tag in ("PLURAL", "POTENTIAL")
    ):
        return 0.1
        
    return 3.5


