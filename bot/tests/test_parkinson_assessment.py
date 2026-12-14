import unittest
from unittest.mock import patch

from reportlab.platypus import Paragraph, Table

from bot.pdf_generator import VocalHealthPDFGenerator
from bot.vocal_health_analyzer import VocalHealthAnalyzer


def _feature_result(pitch_std_hz: float, voiced_fraction: float) -> dict:
    return {
        "jitter": 0.5,
        "shimmer": 5.0,
        "pitch_variance": 10.0,
        "hnr": 20.0,
        "duration": 55.0,
        "snr_db": 20.0,
        "tremor": {
            "tremor_type": "no_tremor",
            "parkinson_risk": False,
            "band_ratio": 0.162,
        },
        "amplitude_decay": {
            "amplitude_decay_risk": False,
            "decay_ratio": 1.04,
            "slope": 0.0,
        },
        "pitch_monotonicity": {
            "monotonicity_risk": False,
            "pitch_std_hz": pitch_std_hz,
            "voiced_fraction": voiced_fraction,
            "reason": "normal_intonation",
        },
    }


def _analyze(features: dict, age: int = 66) -> dict:
    analyzer = VocalHealthAnalyzer()
    with patch.object(analyzer, "extract_audio_features", return_value=features):
        return analyzer.analyze_health(
            current_audio_path="unused.wav",
            baseline_features={
                "jitter": 0.5,
                "shimmer": 5.0,
                "pitch_variance": 10.0,
            },
            user_data={"age": age, "age_group": "age_over_60"},
        )


def _flowable_text(flowable) -> list[str]:
    if isinstance(flowable, Paragraph):
        return [flowable.text]
    if isinstance(flowable, Table):
        return [
            text
            for row in flowable._cellvalues
            for cell in row
            for text in _flowable_text(cell)
        ]
    if isinstance(flowable, (list, tuple)):
        return [text for item in flowable for text in _flowable_text(item)]
    return [flowable] if isinstance(flowable, str) else []


def _render_pdf_text(praat_result: dict) -> str:
    story = []
    with patch("bot.pdf_generator.SimpleDocTemplate") as document_factory:
        document_factory.return_value.build.side_effect = story.extend
        VocalHealthPDFGenerator()._build(
            path="unused.pdf",
            user_id=1,
            pr=praat_result,
            baseline={"jitter": 0.5, "shimmer": 5.0},
            ethno_group="кумыкская",
        )
    return "\n".join(
        text for flowable in story for text in _flowable_text(flowable)
    )


class ParkinsonAssessmentTests(unittest.TestCase):
    def test_patient_metrics_outside_reference_are_indeterminate(self):
        result = _analyze(_feature_result(138.7, 0.33))

        self.assertEqual(result["parkinson_assessment_status"], "indeterminate")
        self.assertEqual(result["parkinson_signals_fired"], 0)
        self.assertFalse(result["parkinson_confirmed"])
        self.assertFalse(result["_markers"]["parkinson_risk"])
        self.assertIn("Неопределённый результат", result["cns_diagnostic"])
        self.assertIn("Вероятность не рассчитана", result["cns_diagnostic"])
        self.assertIn("консультация невролога", result["cns_diagnostic"])

    def test_in_range_zero_signal_result_has_clear_interpretation(self):
        result = _analyze(_feature_result(20.0, 0.95))

        self.assertEqual(result["parkinson_assessment_status"], "assessed")
        self.assertEqual(result["parkinson_signals_fired"], 0)
        self.assertEqual(result["parkinson_probability"], 0.0)
        self.assertIn("Существенных отклонений", result["cns_diagnostic"])

    def test_age_gate_is_reported_as_not_assessed(self):
        result = _analyze(_feature_result(20.0, 0.95), age=45)

        self.assertEqual(result["parkinson_assessment_status"], "not_assessed")
        self.assertIn("не проводилась", result["cns_diagnostic"])
        self.assertNotIn("в норме", result["cns_diagnostic"])

    def test_pdf_avoids_zero_probability_for_indeterminate_metrics(self):
        result = _analyze(_feature_result(138.7, 0.33))
        report_text = _render_pdf_text(result)

        self.assertIn("Не определена", report_text)
        self.assertIn("Требуется консультация", report_text)
        self.assertIn("оценка неопределённая", report_text)
        self.assertIn("Алгоритм адаптирован под этнические особенности речи", report_text)
        self.assertIn("клиническая валидность", report_text)
        self.assertNotIn("<b>0%</b>", report_text)
        self.assertNotIn("Dagestan Calibration System", report_text)
        self.assertNotIn("асимметрия спектра", report_text)
        self.assertNotIn("ларингоскопия", report_text)

    def test_pdf_has_neutral_zero_signal_text_without_laryngoscopy(self):
        result = _analyze(_feature_result(20.0, 0.95))
        result["hnr_value_db"] = 20.0
        report_text = _render_pdf_text(result)

        self.assertIn("Существенных отклонений не выявлено", report_text)
        self.assertNotIn("асимметрия спектра", report_text)
        self.assertNotIn("ларингоскопия", report_text)

    def test_pdf_does_not_show_laryngoscopy_at_zero_parkinson_signals(self):
        result = _analyze(_feature_result(20.0, 0.95))
        result["hnr_value_db"] = 12.0
        report_text = _render_pdf_text(result)

        self.assertNotIn("асимметрия спектра", report_text)
        self.assertNotIn("ларингоскопия", report_text)
        self.assertIn("по маркерам Паркинсона", report_text)

    def test_pdf_does_not_show_zero_probability_when_age_gate_applies(self):
        result = _analyze(_feature_result(20.0, 0.95), age=45)
        report_text = _render_pdf_text(result)

        self.assertIn("Не оценивалась", report_text)
        self.assertIn("оценка не проводилась", report_text)
        self.assertNotIn("<b>0%</b>", report_text)


if __name__ == "__main__":
    unittest.main()
