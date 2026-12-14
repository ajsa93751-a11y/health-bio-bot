"""
Multiclass Medical Voice Screener — Inference Module
=====================================================
4 класса:
  HC  — Healthy Control (здоровые)
  PD  — Parkinson's Disease (болезнь Паркинсона)
  TH  — Thyroid / Iodine deficiency (гипотиреоз / йододефицит)
  FD  — Iron Deficiency anemia (железодефицитная анемия)

Загружает обученный RandomForest из medical_model.pkl,
принимает словарь с акустическими метриками,
возвращает вероятности по 4 классам + клинически безопасный вывод.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_DIR = os.path.dirname(__file__)
_MODEL_PATH  = os.path.join(_DIR, "medical_model.pkl")
_SCALER_PATH = os.path.join(_DIR, "medical_scaler.pkl")
_META_PATH   = os.path.join(_DIR, "medical_model_meta.json")

# ── Описания классов ────────────────────────────────────────────────────
CLASS_INFO: dict[str, dict] = {
    "HC": {
        "icon":  "🟢",
        "label": "Норма (Healthy Control)",
        "hint":  "Акустические параметры соответствуют профилю здоровых испытуемых.",
    },
    "PD": {
        "icon":  "🔴",
        "label": "Паттерн болезни Паркинсона",
        "hint":  (
            "Обнаружены признаки, схожие с паттернами пациентов с "
            "болезнью Паркинсона. Требуется консультация невролога."
        ),
    },
    "TH": {
        "icon":  "🟠",
        "label": "Паттерн гипотиреоза / йододефицита",
        "hint":  (
            "Очень низкий основной тон и высокая амплитудная нестабильность "
            "голоса характерны для отёка связок при гипофункции щитовидной железы "
            "или дефиците йода. Рекомендуется консультация эндокринолога "
            "с анализом ТТГ/Т4/УЗИ щитовидной железы."
        ),
    },
    "FD": {
        "icon":  "🟡",
        "label": "Паттерн железодефицитной анемии",
        "hint":  (
            "Воздушный (breathy) голос с низкой гармоничностью и выраженным "
            "амплитудным угасанием — акустический признак мышечной слабости "
            "при дефиците железа. Рекомендуется общий анализ крови + ферритин."
        ),
    },
}

# ── Кавказская поправка (применяется до скалирования) ──────────────────
_CAUCASIAN_CORRECTION: dict[str, float] = {
    "jitter":   0.07,
    "shimmer":  0.60,
    "hnr":     -0.80,
    "f0_std":  -1.50,
}

_CAUCASIAN_KEYWORDS = {
    "кавказ", "дагестан", "авар", "дарг", "лакск", "лезг",
    "чечен", "ингуш", "карач", "балкар", "кабард", "осетин",
    "горн", "caucasian", "dagestan",
}

FEATURES = [
    "f0_mean", "jitter", "shimmer", "hnr",
    "band_ratio", "f0_std", "amp_decay_ratio", "voiced_fraction",
]


def _load_artifacts() -> tuple[object | None, object | None, dict]:
    try:
        with open(_MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(_SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        meta = {}
        if os.path.exists(_META_PATH):
            with open(_META_PATH, encoding="utf-8") as f:
                meta = json.load(f)
        logger.info("Multiclass screener loaded. Classes: %s", getattr(model, "classes_", []))
        return model, scaler, meta
    except Exception as exc:
        logger.error("Failed to load multiclass model: %s", exc)
        return None, None, {}


_model, _scaler, _meta = _load_artifacts()


@dataclass
class MulticlassResult:
    predicted_class: str             # "HC" / "PD" / "TH" / "FD"
    probabilities: dict[str, float]  # {class: probability}
    confidence: str                  # "LOW" / "MEDIUM" / "HIGH"
    top2: list[tuple[str, float]]    # два наиболее вероятных класса
    icon: str
    label: str
    interpretation: str
    recommendation: str
    caucasian_applied: bool = False
    model_accuracy: str = "—"


def predict(
    features: dict,
    ethno_group: str = "стандартная",
) -> MulticlassResult | None:
    """
    Предсказывает класс голосового профиля.

    Аргументы:
        features   — словарь из praat_result
        ethno_group — для кавказской поправки

    Возвращает MulticlassResult или None, если модель не загружена.
    """
    if _model is None or _scaler is None:
        return None

    is_caucasian = any(kw in ethno_group.lower() for kw in _CAUCASIAN_KEYWORDS)

    # ── Извлекаем признаки в нужном порядке ────────────────────────────
    raw = {
        "f0_mean":          float(features.get("f0_mean",          0.0)),
        "jitter":           float(features.get("jitter",           0.0)),
        "shimmer":          float(features.get("shimmer",          0.0)),
        "hnr":              float(features.get("hnr_value_db",     features.get("hnr", 0.0))),
        "band_ratio":       float(features.get("parkinson_band_ratio", features.get("band_ratio", 0.0))),
        "f0_std":           float(features.get("pitch_std_hz",     features.get("f0_std", 0.0)) or 0.0),
        "amp_decay_ratio":  float(features.get("amplitude_decay_ratio", features.get("amp_decay_ratio", 1.0))),
        "voiced_fraction":  float(features.get("voiced_fraction",  0.0)),
    }

    # Кавказская поправка
    adj = dict(raw)
    if is_caucasian:
        for key, delta in _CAUCASIAN_CORRECTION.items():
            if key in adj:
                adj[key] -= delta

    vec = [[adj[f] for f in FEATURES]]
    vec_scaled = _scaler.transform(vec)

    proba_arr = _model.predict_proba(vec_scaled)[0]
    classes   = list(_model.classes_)
    proba_map = {cls: round(float(p), 3) for cls, p in zip(classes, proba_arr)}

    top2 = sorted(proba_map.items(), key=lambda x: -x[1])[:2]
    predicted = top2[0][0]
    top_prob  = top2[0][1]

    if top_prob >= 0.70:
        confidence = "HIGH"
    elif top_prob >= 0.45:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    info = CLASS_INFO.get(predicted, CLASS_INFO["HC"])
    interp, rec = _build_output(predicted, proba_map, top2, is_caucasian)

    acc = _meta.get("test_acc")
    acc_str = f"{acc:.0%}" if isinstance(acc, float) else "—"

    return MulticlassResult(
        predicted_class=predicted,
        probabilities=proba_map,
        confidence=confidence,
        top2=top2,
        icon=info["icon"],
        label=info["label"],
        interpretation=interp,
        recommendation=rec,
        caucasian_applied=is_caucasian,
        model_accuracy=acc_str,
    )


def _build_output(
    predicted: str,
    proba: dict[str, float],
    top2: list[tuple[str, float]],
    is_caucasian: bool,
) -> tuple[str, str]:
    eth = " (кавказская поправка применена)" if is_caucasian else ""
    info = CLASS_INFO.get(predicted, {})

    interp = (
        f"Классификатор Random Forest (4 класса, обучен на {_meta.get('n_train','—')} "
        f"образцах) определил наибольшее сходство с группой: "
        f"{info.get('label', predicted)}{eth}. "
        f"Вероятность: {proba.get(predicted, 0):.0%}. "
        + info.get("hint", "")
    )

    recs = {
        "HC": "Акустические маркеры в норме. Плановый мониторинг 1 раз в 6–12 месяцев.",
        "PD": (
            "Рекомендуется очная консультация невролога "
            "(ЭМГ, МРТ головного мозга, сцинтиграфия ДАТ). "
            "Это скрининг, НЕ клинический диагноз."
        ),
        "TH": (
            "Рекомендуется: анализ крови на ТТГ, свободный Т4, "
            "УЗИ щитовидной железы. Консультация эндокринолога."
        ),
        "FD": (
            "Рекомендуется: общий анализ крови с лейкоцитарной формулой, "
            "ферритин, сывороточное железо, ТИBC. Консультация терапевта."
        ),
    }
    rec = recs.get(predicted, "Обратитесь к специалисту.")
    return interp, rec


def format_multiclass_message(result: MulticlassResult) -> str:
    """Форматирует вывод 4-классового скрининга для Telegram (plain text)."""
    bar = "━━━━━━━━━━━━━━"
    lines = [
        f"{result.icon} МУЛЬТИКЛАССОВЫЙ МЕДИЦИНСКИЙ СКРИНИНГ ГОЛОСА",
        bar,
        f"Класс: {result.label}",
        f"Уверенность: {result.confidence}  |  Точность модели: {result.model_accuracy}",
        "",
        "Вероятности по 4 классам:",
    ]

    # Сортируем по убыванию
    sorted_proba = sorted(result.probabilities.items(), key=lambda x: -x[1])
    for cls, prob in sorted_proba:
        info = CLASS_INFO.get(cls, {})
        bar_len = int(prob * 20)
        filled  = "█" * bar_len + "░" * (20 - bar_len)
        lines.append(
            f"  {info.get('icon','⚪')} {cls}  {filled}  {prob:.0%}  {info.get('label','')}"
        )

    if result.caucasian_applied:
        lines.append("  (кавказская артикуляционная поправка применена)")

    lines.append("")
    lines.append(result.interpretation)
    lines.append("")
    lines.append(f"Рекомендация: {result.recommendation}")
    lines.append(bar)
    lines.append(
        "4-классовая модель: HC (норма) | PD (Паркинсон) | "
        "TH (щитовидка) | FD (анемия).\n"
        "Это акустический скрининг — НЕ медицинский диагноз."
    )
    return "\n".join(lines)
