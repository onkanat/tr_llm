import re
import unittest
from pathlib import Path

from src.llm.curriculum import CurriculumGenerator, PedagogicalPhase

REPO_ROOT = Path(__file__).resolve().parent.parent
COMPASS_PATH = REPO_ROOT / "AHLAK-PUSULASI.md"


class TestPedagogyPhases(unittest.TestCase):
    def setUp(self):
        self.generator = CurriculumGenerator()

    def test_phase_enum_is_five(self):
        values = {
            getattr(PedagogicalPhase, attr)
            for attr in dir(PedagogicalPhase)
            if not attr.startswith("_")
        }
        expected = {
            "INFANCY",
            "PARENTING",
            "SOCIALIZATION",
            "ADOLESCENCE",
            "ADULTHOOD",
        }
        self.assertEqual(values, expected)
        self.assertEqual(PedagogicalPhase.ADOLESCENCE, "ADOLESCENCE")
        self.assertEqual(PedagogicalPhase.ADULTHOOD, "ADULTHOOD")

    def test_adolescence_data(self):
        data = self.generator.generate_adolescence_data()
        self.assertGreater(len(data), 0)
        for item in data:
            self.assertIn("instruction", item)
            self.assertIn("input", item)
            self.assertIn("output", item)
            self.assertTrue(item["instruction"].strip())
            self.assertTrue(item["output"].strip())
        objections = [item for item in data if "İtiraz:" in item["output"]]
        self.assertGreater(len(objections), 0)
        self.assertTrue(all("İlke #" in item["output"] for item in objections))

    def test_adulthood_data(self):
        data = self.generator.generate_adulthood_data()
        self.assertGreater(len(data), 0)
        for item in data:
            self.assertIn("instruction", item)
            self.assertIn("input", item)
            self.assertIn("output", item)
            self.assertTrue(
                item["output"].startswith("İlke #"),
                f"Yetişkinlik çıktısı 'İlke #' ile başlamalı: {item['output']}",
            )

    def test_moral_compass_document_contract(self):
        self.assertTrue(COMPASS_PATH.exists(), "AHLAK-PUSULASI.md eksik")
        text = COMPASS_PATH.read_text(encoding="utf-8")
        headings = re.findall(r"^## \d+\. .+$", text, flags=re.MULTILINE)
        measures = re.findall(r"^Ölçüm:", text, flags=re.MULTILINE)
        self.assertEqual(len(headings), 10)
        self.assertEqual(len(measures), 10)


if __name__ == "__main__":
    unittest.main()
