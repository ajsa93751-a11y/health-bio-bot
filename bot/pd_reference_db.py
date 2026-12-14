"""
PD vs HC Reference Database — Binary Comparative Analysis
==========================================================
Эталонные базы:
  PD (Parkinson's Disease): 40 записей фонации "А" верифицированных пациентов
  HC (Healthy Controls):    41 запись фонации "А" здоровых испытуемых

Классификатор: Gaussian Naive Bayes с взвешиванием по Cohen's d,
               поправка на кавказскую артикуляцию.

Принцип работы:
  1. Для каждого признака вычисляется гауссовское правдоподобие P(x|PD) и P(x|HC)
  2. Правдоподобия взвешены по дискриминирующей силе признака (Cohen's d)
  3. Байесовский апостериорный P(PD|x) определяет итоговый класс
  4. Выходной вывод клинически безопасен (не ставит диагноз)
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_DIR = os.path.dirname(__file__)
_PD_STATS_PATH = os.path.join(_DIR, "pd_reference_stats.json")
_HC_STATS_PATH = os.path.join(_DIR, "hc_reference_stats.json")


# ── Cohen's d (из анализа обоих датасетов) — дискриминирующая сила ────────
# Порядок убывания: f0_mean > voiced_fraction > amp_decay_ratio > f0_std > band_ratio
_COHENS_D: dict[str, float] = {
    "f0_mean":          0.480,
    "voiced_fraction":  0.335,
    "amp_decay_ratio":  0.323,
    "f0_std":           0.112,
    "band_ratio":       0.108,
    "hnr":              0.077,
    "shimmer":          0.089,
    "jitter":           0.055,
}

# ── Знак разницы: 1 = PD>HC, -1 = HC>PD ──────────────────────────────────
_PD_HIGHER: dict[str, int] = {
    "f0_mean":          1,    # PD: 180.7 vs HC: 158.3
    "voiced_fraction":  -1,   # PD: 0.934 vs HC: 0.952 (HC выше)
    "amp_decay_ratio":  1,    # PD: 1.12  vs HC: 0.90
    "f0_std":           1,    # PD: 10.7  vs HC: 8.9
    "band_ratio":       1,    # PD: 0.182 vs HC: 0.170
    "hnr":              1,    # PD: 17.9  vs HC: 17.6
    "shimmer":          -1,   # PD: 6.77  vs HC: 7.04 (HC выше)
    "jitter":           -1,   # PD: 0.59  vs HC: 0.61 (HC выше)
}

# ── Кавказская/Дагестанская артикуляционная поправка ──────────────────────
# Снижает ложно-позитивные срабатывания из-за увулярных/абруптивных звуков
_CAUCASIAN_CORRECTION: dict[str, float] = {
    "jitter":           0.07,   # вычитаем (смещение от увулярной вибрации)
    "shimmer":          0.60,
    "hnr":             -0.80,
    "f0_std":          -1.50,
    "band_ratio":       0.0,
    "amp_decay_ratio":  0.0,
    "f0_mean":          0.0,
    "voiced_fraction":  0.0,
}

_CAUCASIAN_KEYWORDS = {
    "кавказ", "дагестан", "авар", "дарг", "лакск", "лезг",
    "чечен", "ингуш", "карач", "балкар", "кабард", "осетин",
    "горн", "caucasian", "dagestan",
}


def _load_stats(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.error("Cannot load reference stats %s: %s", path, exc)
        return {}


_pd_data: dict = _load_stats(_PD_STATS_PATH)
_hc_data: dict = _load_stats(_HC_STATS_PATH)


def _gauss_log_pdf(x: float, mean: float, std: float) -> float:
    """Логарифм гауссовского PDF (числовая стабильность)."""
    if std < 1e-9:
        return 0.0
    return -0.5 * ((x - mean) / std) ** 2 - math.log(std * math.sqrt(2 * math.pi))


def _cohen_weight(key: str) -> float:
    """Взвешивание по дискриминирующей силе: d → w = 1 + 2·d."""
    return 1.0 + 2.0 * _COHENS_D.get(key, 0.05)


@dataclass
class BinaryComparisonResult:
    pd_probability: float           # 0.0–1.0, апостериорная P(PD|x)
    hc_probability: float           # 1 - pd_probability
    predicted_class: str            # "PD" или "HC"
    confidence: str                 # "LOW" / "MEDIUM" / "HIGH"
    icon: str                       # 🔴/🟡/🟢
    pd_markers: list[str]           # признаки, указывающие на PD
    hc_markers: list[str]           # признаки, указывающие на HC
    feature_details: list[dict]     # детали по каждому признаку
    interpretation: str             # клинически безопасный вывод
    recommendation: str
    caucasian_applied: bool = False
    n_pd: int = 40
    n_hc: int = 41


def compare_to_pd_hc(
    features: dict,
    ethno_group: str = "стандартная",
) -> BinaryComparisonResult:
    """
    Бинарная классификация: PD vs HC.

    Аргументы:
        features   — словарь из praat_result (hnr_value_db, jitter, shimmer и т.д.)
        ethno_group — для кавказской поправки

    Возвращает BinaryComparisonResult.
    """
    if not _pd_data or not _hc_data:
        return _fallback_result()

    is_caucasian = any(kw in ethno_group.lower() for kw in _CAUCASIAN_KEYWORDS)

    # ── Извлечение и нормализация признаков ──────────────────────────────
    raw = {
        "jitter":          float(features.get("jitter",          0.0)),
        "shimmer":         float(features.get("shimmer",         0.0)),
        "hnr":             float(features.get("hnr_value_db",    features.get("hnr", 0.0))),
        "band_ratio":      float(features.get("parkinson_band_ratio", features.get("band_ratio", 0.0))),
        "f0_std":          float(features.get("pitch_std_hz",    features.get("f0_std", 0.0)) or 0.0),
        "amp_decay_ratio": float(features.get("amplitude_decay_ratio", features.get("amp_decay_ratio", 1.0))),
        "f0_mean":         float(features.get("f0_mean",         0.0)),
        "voiced_fraction": float(features.get("voiced_fraction", 0.0)),
    }

    # Кавказская поправка: смещаем значения к «нейтральной» норме
    adj = dict(raw)
    if is_caucasian:
        for key, delta in _CAUCASIAN_CORRECTION.items():
            adj[key] = adj.get(key, 0.0) - delta

    pd_feats = _pd_data.get("features", {})
    hc_feats = _hc_data.get("features", {})

    # ── Взвешенный Gaussian Naive Bayes ──────────────────────────────────
    log_pd = 0.0   # log P(x|PD)
    log_hc = 0.0   # log P(x|HC)
    pd_markers:  list[str] = []
    hc_markers:  list[str] = []
    feat_details: list[dict] = []

    for key in _COHENS_D:
        if key not in pd_feats or key not in hc_feats:
            continue
        val = adj.get(key, 0.0)
        pd_stat = pd_feats[key]
        hc_stat = hc_feats[key]
        w = _cohen_weight(key)

        lpd = _gauss_log_pdf(val, pd_stat["mean"], max(pd_stat["std"], 0.001))
        lhc = _gauss_log_pdf(val, hc_stat["mean"], max(hc_stat["std"], 0.001))

        log_pd += w * lpd
        log_hc += w * lhc

        diff = lpd - lhc          # >0 → больше похоже на PD
        sign  = _PD_HIGHER.get(key, 1)
        raw_v = raw[key]          # отображаем исходное (до коррекции) значение

        label_pd, label_hc = _feature_labels(key, raw_v, pd_stat["mean"], hc_stat["mean"])
        if diff > 0.5:
            pd_markers.append(label_pd)
        elif diff < -0.5:
            hc_markers.append(label_hc)

        feat_details.append({
            "feature":   key,
            "value":     round(raw_v, 4),
            "pd_mean":   round(pd_stat["mean"], 4),
            "hc_mean":   round(hc_stat["mean"], 4),
            "log_diff":  round(diff, 3),
            "weight":    round(w, 2),
            "favors":    "PD" if diff > 0 else "HC",
        })

    # Байесовский апостериорный (prior = 50/50)
    log_sum = _log_sum_exp(log_pd, log_hc)
    pd_prob = math.exp(log_pd - log_sum) if math.isfinite(log_pd) else 0.5
    pd_prob = max(0.01, min(0.99, pd_prob))
    hc_prob = 1.0 - pd_prob

    predicted = "PD" if pd_prob >= 0.5 else "HC"
    margin    = abs(pd_prob - 0.5) * 2   # 0→неопределённо, 1→максимально уверен

    if margin >= 0.50:
        confidence, icon = "HIGH",   "🔴" if predicted == "PD" else "🟢"
    elif margin >= 0.20:
        confidence, icon = "MEDIUM", "🟡"
    else:
        confidence, icon = "LOW",    "⚪"

    interpretation, recommendation = _build_interp(
        predicted, pd_prob, confidence, pd_markers, hc_markers, is_caucasian
    )

    return BinaryComparisonResult(
        pd_probability=round(pd_prob, 3),
        hc_probability=round(hc_prob, 3),
        predicted_class=predicted,
        confidence=confidence,
        icon=icon,
        pd_markers=pd_markers,
        hc_markers=hc_markers,
        feature_details=feat_details,
        interpretation=interpretation,
        recommendation=recommendation,
        caucasian_applied=is_caucasian,
        n_pd=_pd_data.get("n_recordings", 40),
        n_hc=_hc_data.get("n_recordings", 41),
    )


# ── Обратная совместимость — старый API ───────────────────────────────────
def compare_to_pd_reference(features: dict, ethno_group: str = "стандартная"):
    return compare_to_pd_hc(features, ethno_group)


def _log_sum_exp(a: float, b: float) -> float:
    m = max(a, b)
    if not math.isfinite(m):
        return 0.0
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _feature_labels(
    key: str, val: float, pd_mean: float, hc_mean: float
) -> tuple[str, str]:
    """Текстовые описания для маркеров PD и HC."""
    fmt = {
        "jitter":          (f"Jitter {val:.3f}%",          f"pd_ref={pd_mean:.3f}%", f"hc_ref={hc_mean:.3f}%"),
        "shimmer":         (f"Shimmer {val:.2f}%",          f"pd_ref={pd_mean:.2f}%", f"hc_ref={hc_mean:.2f}%"),
        "hnr":             (f"HNR {val:.1f} дБ",            f"pd={pd_mean:.1f}", f"hc={hc_mean:.1f}"),
        "band_ratio":      (f"Тремор 4–8 Гц {val:.3f}",    f"pd={pd_mean:.3f}", f"hc={hc_mean:.3f}"),
        "f0_std":          (f"Монотонность SD F0 {val:.1f} Гц", f"pd={pd_mean:.1f}", f"hc={hc_mean:.1f}"),
        "amp_decay_ratio": (f"Амплит. спад {val:.2f}",     f"pd={pd_mean:.2f}", f"hc={hc_mean:.2f}"),
        "f0_mean":         (f"Средний F0 {val:.0f} Гц",    f"pd={pd_mean:.0f}", f"hc={hc_mean:.0f}"),
        "voiced_fraction": (f"Voiced-доля {val:.0%}",      f"pd={pd_mean:.0%}", f"hc={hc_mean:.0%}"),
    }.get(key, (key, "", ""))
    label_pd = f"{fmt[0]} [{fmt[1]}]"
    label_hc = f"{fmt[0]} [{fmt[2]}]"
    return label_pd, label_hc


def _build_interp(
    predicted: str,
    pd_prob: float,
    confidence: str,
    pd_markers: list[str],
    hc_markers: list[str],
    is_caucasian: bool,
) -> tuple[str, str]:
    eth_note = " (с учётом кавказской артикуляционной поправки)" if is_caucasian else ""

    if predicted == "PD" and confidence == "HIGH":
        interp = (
            f"Акустический профиль голоса обнаруживает признаки, схожие "
            f"с паттернами подтверждённых пациентов с болезнью Паркинсона "
            f"из эталонной базы{eth_note}. "
            f"Апостериорная вероятность класса PD: {pd_prob:.0%} "
            f"(оба эталона: {_pd_data.get('n_recordings',40)} PD / "
            f"{_hc_data.get('n_recordings',41)} HC). "
            f"Совпавших PD-маркеров: {len(pd_markers)}."
        )
        rec = (
            "Настоятельно рекомендуется очная консультация невролога "
            "с нейрофизиологическим обследованием "
            "(ЭМГ, МРТ головного мозга, сцинтиграфия ДАТ). "
            "Данный вывод — результат акустического скрининга, НЕ клинический диагноз."
        )
    elif predicted == "PD" and confidence == "MEDIUM":
        interp = (
            f"Часть акустических параметров частично перекрывается "
            f"с диапазоном PD-паттернов{eth_note}. "
            f"Вероятность PD-класса: {pd_prob:.0%} — промежуточная зона."
        )
        rec = (
            "Рекомендуется повторный скрининг через 7–14 дней "
            "и плановая консультация невролога."
        )
    elif predicted == "HC":
        interp = (
            f"Акустический профиль голоса преимущественно соответствует "
            f"паттернам здоровых испытуемых (HC){eth_note}. "
            f"Вероятность HC-класса: {pd_prob:.0%} PD / {1-pd_prob:.0%} HC. "
            f"HC-маркеров совпало: {len(hc_markers)}."
        )
        rec = (
            "Акустически значимых признаков PD не выявлено. "
            "Плановый профилактический мониторинг — 1 раз в 6–12 месяцев."
        )
    else:
        interp = (
            f"Акустический профиль находится в зоне неопределённости "
            f"между PD и HC{eth_note}. Вероятность PD: {pd_prob:.0%}."
        )
        rec = "Повторите скрининг через 24–48 часов в условиях тишины."

    return interp, rec


def _fallback_result() -> BinaryComparisonResult:
    return BinaryComparisonResult(
        pd_probability=0.5, hc_probability=0.5,
        predicted_class="UNKNOWN", confidence="LOW", icon="⚪",
        pd_markers=[], hc_markers=[], feature_details=[],
        interpretation="Эталонные базы недоступны — сравнение невозможно.",
        recommendation="Обратитесь к специалисту при наличии симптомов.",
    )


def format_pd_comparison_message(result: BinaryComparisonResult) -> str:  # type: ignore[override]
    """Форматирует сравнение голосовых показателей понятным русским текстом."""
    bar = "━━━━━━━━━━━━━━━━━━━"
    confidence_labels = {
        "LOW": "Низкая",
        "MEDIUM": "Средняя",
        "HIGH": "Высокая",
    }
    feature_labels = {
        "jitter": ("Дрожание частоты голоса", " %", 1.0),
        "shimmer": ("Колебания громкости голоса", " %", 1.0),
        "hnr": ("Соотношение гармоник и шума", " дБ", 1.0),
        "band_ratio": ("Тремор голоса в диапазоне 4–8 Гц", "", 1.0),
        "f0_std": ("Разброс высоты голоса", " Гц", 1.0),
        "amp_decay_ratio": ("Изменение громкости в конце фразы", "", 1.0),
        "f0_mean": ("Средняя частота основного тона", " Гц", 1.0),
        "voiced_fraction": ("Доля звонких участков речи", " %", 100.0),
    }

    if result.predicted_class not in ("PD", "HC"):
        return "\n".join([
            "🧠 *ПРОВЕРКА ГОЛОСА НА ПРИЗНАКИ ПАРКИНСОНА*",
            bar,
            "🔍 Сравнение выполнить не удалось: эталонные данные недоступны.",
            "При жалобах обратитесь к врачу; для повторной проверки запишите голос "
            "в тихом месте.",
            bar,
            "Акустический скрининг, не медицинский диагноз.",
        ])

    pd_probability = float(result.pd_probability)
    if pd_probability > 0.70:
        outcome = (
            "Обнаружены признаки, схожие с паттернами болезни Паркинсона."
        )
    elif pd_probability < 0.30:
        outcome = (
            "Признаков болезни Паркинсона не обнаружено, профиль близок к норме."
        )
    else:
        outcome = "Пограничный результат, рекомендуем консультацию врача."

    lines = [
        "🧠 *ПРОВЕРКА ГОЛОСА НА ПРИЗНАКИ ПАРКИНСОНА*",
        bar,
        f"📈 *Вероятность паттерна Паркинсона: {pd_probability:.0%}*",
        (
            "👥 *Вероятность близости к контрольной группе: "
            f"{float(result.hc_probability):.0%}*"
        ),
        f"🔍 *Результат:* {outcome}",
        (
            "📊 *Уверенность оценки:* "
            f"{confidence_labels.get(result.confidence, 'Не определена')}"
        ),
        "",
        "📚 *Эталонные записи:* "
        f"{result.n_pd} записей с болезнью Паркинсона и "
        f"{result.n_hc} контрольных записей",
        "",
        "*Показатели голоса:*",
    ]

    sorted_features = sorted(
        result.feature_details,
        key=lambda detail: abs(detail.get("log_diff", 0.0)),
        reverse=True,
    )

    def display_value(feature: str, value: float) -> str:
        _, unit, multiplier = feature_labels.get(
            feature, ("Дополнительный акустический показатель", "", 1.0)
        )
        number = f"{float(value) * multiplier:.3f}".rstrip("0").rstrip(".")
        return f"{number}{unit}"

    for detail in sorted_features:
        feature = str(detail.get("feature", ""))
        feature_label = feature_labels.get(
            feature, ("Дополнительный акустический показатель", "", 1.0)
        )[0]
        lines.extend([
            f"• *{feature_label}*",
            f"  Ваш показатель: {display_value(feature, detail.get('value', 0.0))}",
            (
                "  Среднее контрольной группы (ориентир): "
                f"{display_value(feature, detail.get('hc_mean', 0.0))}"
            ),
            (
                "  Среднее группы с болезнью Паркинсона: "
                f"{display_value(feature, detail.get('pd_mean', 0.0))}"
            ),
            (
                "  Сопоставление ближе к: "
                f"{'группе с болезнью Паркинсона' if detail.get('favors') == 'PD' else 'контрольной группе'}"
            ),
        ])

    if not sorted_features:
        lines.append("Подробные показатели для сравнения недоступны.")

    if result.caucasian_applied:
        lines.extend([
            "",
            "Учтены особенности кавказской артикуляции.",
        ])

    lines.extend([
        "",
        (
            "⚠️ Среднее контрольной группы — ориентир для сравнения, "
            "а не клиническая норма."
        ),
        "💡 При жалобах обсудите изменения голоса с врачом.",
        bar,
        "Акустический скрининг, не медицинский диагноз.",
    ])
    return "\n".join(lines)
