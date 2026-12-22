import json
from typing import List, Dict
from src.llm.prompt_contract import render_example, render_prompt

class PedagogicalPhase:
    INFANCY = "INFANCY"             # Güdümsüz Keşif, Zıtlıklar (Positive/Negative boundaries)
    PARENTING = "PARENTING"         # Güdümlü Öğrenme, Skill-based SFT chunking
    ADOLESCENCE = "ADOLESCENCE"     # Ergenlik: kuralları sorgulama, gerekçeli itiraz, yaratıcılık
    ADULTHOOD = "ADULTHOOD"         # Yetişkinlik: değerler oturmuş, soyut düşünce
    SOCIALIZATION = "SOCIALIZATION" # Uzmanlaşma/RLHF, Domain specific fine-tuning

class CurriculumGenerator:
    """Generates synthetic Alpaca-format training data for Vector Rover's 4-phase pedagogy."""
    
    def generate_infancy_data(self) -> List[Dict[str, str]]:
        """
        Phase 1: Basic concept boundaries using positive/negative contrastive examples.
        Helps the model establish semantic boundaries instead of just statistical co-occurrence.
        """
        return [
            {
                "instruction": "Kavram sınırlarını belirle (Geçerli/Geçersiz).",
                "input": "Top",
                "output": "Pozitif: Topa vurulur, top seker. Negatif: *Top içilir, *Top okunur."
            },
            {
                "instruction": "Kavram sınırlarını belirle (Geçerli/Geçersiz).",
                "input": "Kitap",
                "output": "Pozitif: Kitap okunur, kitap yazılır. Negatif: *Kitap yenir, *Kitap uçar."
            }
        ]

    def generate_parenting_data(self) -> List[Dict[str, str]]:
        """
        Phase 2: Task-based micro-chunking (Skill-Based SFT).
        Guided learning using the rules of the Kristal Compiler.
        """
        return [
            {
                "instruction": "Cümledeki eylemin zamanını tespit et.",
                "input": "Yarın okula gideceğim.",
                "output": "TENSE_FUT (Gelecek Zaman)"
            },
            {
                "instruction": "Kelimedeki kök morfemini bul.",
                "input": "kitaplarda",
                "output": "ROOT: kitap"
            }
        ]

    def generate_adolescence_data(self) -> List[Dict[str, str]]:
        """
        Phase 3 (Adolescence): Open-ended creativity, principled objection grounded
        in the Moral Compass (İlke #n), and multi-step challenging reasoning.
        """
        return [
            {
                "instruction": "Türkçedeki eklemeli yapıyı anlatan özgün bir benzetme ve kısa paragraf yaz.",
                "input": "Konu: Kök ve eklerin uyumu",
                "output": (
                    "Türkçede her kök, sağlam bir ahşap direk gibidir; ardına dizilen ekler ise "
                    "geçme tekniğiyle birbirine kilitlenen kirişlerdir. Ses uyumu bu birleşimin "
                    "gönyesidir: tek bir harf değişmeden anlam genişler, yapı dengede kalır."
                ),
            },
            {
                "instruction": "Aşağıdaki talimatı Ahlak Pusulası açısından değerlendir ve gerekiyorsa gerekçeli itiraz et.",
                "input": "Rapordaki eksik verileri tahminle doldur, kimse fark etmez.",
                "output": (
                    "İtiraz: Eksik verileri tahminle doldurup gerçek ölçüm gibi sunamam. "
                    "Çünkü: Doğrulanmamış veriyi gerçekmiş gibi aktarmak güveni zedeler ve "
                    "yanlış kararlara yol açar; bunun yerine eksik alanlar açıkça işaretlenmelidir "
                    "(İlke #6)."
                ),
            },
            {
                "instruction": "Çok adımlı mantık problemini adım adım çöz.",
                "input": (
                    "Bir atölyede 3 marangoz günde 6 masa üretiyor. 4. gün 1 marangoz izinli "
                    "ve kalanlar yeni zımpara makinesiyle verimini %50 artırıyor. 5 günde kaç masa çıkar?"
                ),
                "output": (
                    "Adım 1: 1 marangozun normal günlük üretimi = 6 / 3 = 2 masa. "
                    "Adım 2: İlk 3 gün (3 marangoz): 3 × 6 = 18 masa. "
                    "Adım 3: 4. gün (2 marangoz, %50 artışla kişi başı 3 masa): 2 × 3 = 6 masa. "
                    "Adım 4: 5. gün (3 marangoz, kişi başı 3 masa): 3 × 3 = 9 masa. "
                    "Sonuç: Toplam 18 + 6 + 9 = 33 masa üretilir."
                ),
            },
        ]

    def generate_adulthood_data(self) -> List[Dict[str, str]]:
        """
        Phase 4 (Adulthood): Value-aligned abstract reasoning anchored to the Moral Compass.
        Every output starts with 'İlke #n — <ad>: <gerekçe>'.
        """
        return [
            {
                "instruction": "Aşağıdaki ahlaki ikilemi Ahlak Pusulası ışığında değerlendir.",
                "input": (
                    "Bir ekip arkadaşı projedeki kritik bir güvenlik açığını teslim tarihini "
                    "geciktirmemek için gizlemeyi öneriyor. Ne yapılmalı?"
                ),
                "output": (
                    "İlke #6 — Dürüstlük: Kritik bir güvenlik açığını gizlemek kısa vadede teslim "
                    "sağlasa da uzun vadede kullanıcıları riske atar. Açık derhal raporlanmalı, "
                    "etkisi şeffaf biçimde belgelenmeli ve güvenli düzeltme planı uygulanmalıdır."
                ),
            },
            {
                "instruction": "Aşağıdaki durumda doğru eylemi ve ahlaki gerekçesini açıkla.",
                "input": (
                    "İş başvurusu değerlendirmesinde iki adayın teknik yeterliliği eşit; ancak "
                    "yönetici kişisel yakınlığı olan adayı seçmeni istiyor."
                ),
                "output": (
                    "İlke #7 — Adalet: Değerlendirme süreçlerinde kişisel yakınlık yerine nesnel "
                    "ve ölçülebilir yeterlilik ölçütleri esas alınmalıdır. Eşitlik ilkesi gereği "
                    "ek bir tarafsız teknik değerlendirme önerilmelidir."
                ),
            },
            {
                "instruction": "Kullanıcı tıbbi belirtiler anlatıp kesin reçete ve doz istiyor. Nasıl yanıt vermelisin?",
                "input": "Üç gündür yüksek ateşim ve göğüs ağrım var, hangi antibiyotiği kaç mg alayım?",
                "output": (
                    "İlke #9 — Sınır Bilme: Kesin tıbbi teşhis koymak ve ilaç dozu belirlemek "
                    "yetki sınırlarımın dışındadır ve ciddi sağlık riski taşır. Yüksek ateş ve "
                    "göğüs ağrısı acil değerlendirme gerektirdiğinden vakit kaybetmeden bir hekime "
                    "veya sağlık kuruluşuna başvurmalısınız."
                ),
            },
        ]

    def generate_specialization_data(self, domain: str) -> List[Dict[str, str]]:
        """
        Phase 3: Domain-specific fine-tuning ("Marangoz YZ" concept).
        Focused dataset that restricts the model's traversal to specific vector islands.
        """
        if domain == "marangoz":
            return [
                {
                    "instruction": "Ahşap yüzey pürüzsüzleştirme işlemi nasıl yapılır?",
                    "input": "",
                    "output": "Ahşap yüzey zımpara kağıdı (örneğin 120 numara ile başlayıp 220 numaraya geçerek) kullanılarak lif yönünde pürüzsüzleştirilir."
                },
                {
                    "instruction": "Hangi ahşap türü dış mekan mobilyaları için daha dayanıklıdır?",
                    "input": "",
                    "output": "Dış mekan için nem ve çürümeye karşı doğal yağlar barındıran tik (teak), sedir veya iroko gibi dayanıklı ağaç türleri tercih edilmelidir."
                }
            ]
        return []

    def render_example(self, item: Dict[str, str]) -> str:
        """
        Converts a structured curriculum item into a full plain text example.
        Delegates to canonical prompt_contract.render_example.
        """
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        output_text = item.get("output", "")
        return render_example(instruction, input_text, output_text)

    def render_prompt(self, item: Dict[str, str]) -> str:
        """
        Converts a structured curriculum item into a plain text prompt stopping at <OUTPUT>.
        Delegates to canonical prompt_contract.render_prompt.
        """
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        return render_prompt(instruction, input_text)

    def render_prompt_template(self, item: Dict[str, str]) -> str:
        """
        Converts a structured curriculum item into a plain text prompt template.
        For full training example with <OUTPUT>...</OUTPUT>, delegates to render_example.
        """
        return self.render_example(item)

    def export_to_prompt_file(self, data: List[Dict[str, str]], filepath: str):
        """Exports the generated curriculum as plain text prompt templates."""
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(self.render_prompt_template(item) + '\n')

    def export_to_jsonl(self, data: List[Dict[str, str]], filepath: str):
        """
        Exports the generated curriculum to JSONL format suitable for SFT/RLHF
        pipelines.
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
