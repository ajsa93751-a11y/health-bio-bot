"""User-facing, plain-language presentation helpers for voice reports."""

from __future__ import annotations

import math


def format_voice_summary(
    emotion_prediction: dict | None,
    biomarkers: dict | None,
) -> str:
    """Build a brief summary using already-computed emotion and stress values."""
    emotion_prediction = emotion_prediction or {}
    biomarkers = biomarkers or {}

    if emotion_prediction.get("available"):
        emotion = str(emotion_prediction.get("emotion_ru") or "не определена").strip()
        try:
            confidence = float(emotion_prediction.get("confidence", 0))
            if not math.isfinite(confidence):
                confidence = 0.0
        except (TypeError, ValueError):
            confidence = 0.0
        emotion_line = f"🎭 Предполагаемая эмоция: {emotion} ({confidence:.0f}% уверенности)."
    else:
        emotion_line = "🎭 Эмоция: пока не определена."

    try:
        stress = float(biomarkers.get("stress_index"))
        if not math.isfinite(stress):
            raise ValueError("stress index is not finite")
    except (TypeError, ValueError):
        stress_line = "📊 Уровень стресса: не удалось оценить."
        recommendation = "Если чувствуешь усталость, сделай небольшой перерыв."
    else:
        stress = min(100.0, max(0.0, stress))
        if stress > 70:
            stress_line = f"📊 Уровень стресса: высокий ({stress:.0f}%)."
            recommendation = "Дай голосу отдохнуть и сделай короткий перерыв."
        else:
            stress_line = f"📊 Уровень стресса: не повышен ({stress:.0f}%)."
            recommendation = "Если чувствуешь усталость, сделай небольшой перерыв."

    return (
        "Привет! Анализ голоса готов.\n"
        f"{emotion_line}\n"
        f"{stress_line}\n"
        f"💡 Совет: {recommendation}"
    )
