import os
import unittest

from bot.pdf_generator import VocalHealthPDFGenerator
from bot.report_presentation import format_voice_summary


class VoiceSummaryTests(unittest.TestCase):
    def test_summary_uses_plain_language_and_existing_metrics(self):
        text = format_voice_summary(
            {"available": True, "emotion_ru": "Усталость", "confidence": 75},
            {"stress_index": 75},
        )

        self.assertIn("Предполагаемая эмоция: Усталость (75% уверенности)", text)
        self.assertIn("Уровень стресса: высокий (75%)", text)
        self.assertNotIn("Показать подробный анализ", text)
        self.assertNotIn("jitter", text.lower())
        self.assertNotIn("hnr", text.lower())
        self.assertNotIn("паркинсон", text.lower())

    def test_summary_handles_unavailable_models_and_metrics(self):
        text = format_voice_summary(
            {"available": False},
            {},
        )

        self.assertIn("Эмоция: пока не определена", text)
        self.assertIn("Уровень стресса: не удалось оценить", text)

    def test_fallback_pdf_is_generated_without_clinical_screening(self):
        path = VocalHealthPDFGenerator().generate_voice_summary(
            123,
            {
                "transcript": "Пример распознанного текста",
                "analysis_text": "Короткий текстовый анализ.",
                "emotion_prediction": {
                    "available": True,
                    "emotion_ru": "Усталость",
                    "confidence": 75,
                },
                "biomarkers": {
                    "stress_index": 72,
                    "vocal_energy": 50,
                    "fatigue_index": 64,
                    "articulation_clarity": 81,
                },
            },
            "кумыкская",
        )
        try:
            with open(path, "rb") as pdf_file:
                self.assertTrue(pdf_file.read(5).startswith(b"%PDF-"))
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
