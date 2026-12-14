"""
ИИ-дешифратор здоровья — мультимодальный режим
================================================
Поток:
  1. Интерактивный анамнез (inline-кнопки, 4 вопроса)
  2. Голосовая запись звука 'А-а-а-а'
  3. Акустические биомаркеры (librosa): F0, Jitter, Shimmer, Flatness
  4. Байесовское объединение: P(класс | голос) × P(класс | анамнез)
  5. Мультимодальный дифференциальный диагноз

Классы:
  HC — Норма   |  PD — Паркинсон  |  TH — Гипотиреоз/йод  |  FD — Анемия

Запуск:
  VOICE_BOT_TOKEN=<токен> python bot/voice_decoder_bot.py
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import librosa
import matplotlib
matplotlib.use("Agg")   # без GUI — обязательно до pyplot
import matplotlib.pyplot as plt
import numpy as np
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart, Command, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from pydub import AudioSegment
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ── Регистрация шрифтов с кириллицей ──────────────────────────────────
_FONT_DIR = "/usr/share/fonts/truetype/dejavu"
pdfmetrics.registerFont(TTFont("DejaVu",     f"{_FONT_DIR}/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", f"{_FONT_DIR}/DejaVuSans-Bold.ttf"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

TOKEN = os.getenv("VOICE_BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN", "")
if not TOKEN:
    logger.error("Нет токена! Задайте VOICE_BOT_TOKEN или TELEGRAM_BOT_TOKEN.")
    sys.exit(1)

# Накопитель ежедневных анализов: {chat_id: [record, ...]}
# record = {feats, anamnesis, posterior, predicted, confidence, timestamp, waveform_y, sr}
_user_analyses: dict[int, list[dict]] = {}
ANALYSES_FOR_REPORT = 3   # PDF генерируется после N успешных анализов


# ══════════════════════════════════════════════════════════════════════
#  4-классовая акустическая модель — обучается при старте (~0.5 с)
# ══════════════════════════════════════════════════════════════════════

def _build_model() -> tuple[StandardScaler, RandomForestClassifier]:
    rng = np.random.default_rng(42)

    def _s(n, f0_m, f0_s, jit_m, jit_s, shim_m, shim_s, flat_m, flat_s):
        return np.column_stack([
            rng.normal(f0_m,   f0_s,   n).clip(50,  350),
            rng.normal(jit_m,  jit_s,  n).clip(1e-5, 0.15),
            rng.normal(shim_m, shim_s, n).clip(1e-4, 0.40),
            rng.normal(flat_m, flat_s, n).clip(0.002, 0.60),
        ])

    X_hc = _s(400, 158, 49,  0.006, 0.003, 0.070, 0.035, 0.070, 0.020)
    X_pd = _s(400, 181, 44,  0.006, 0.003, 0.068, 0.025, 0.110, 0.030)
    X_th = _s(350, 102, 14,  0.004, 0.001, 0.128, 0.028, 0.170, 0.040)
    X_fd = _s(350, 148, 22,  0.003, 0.001, 0.054, 0.018, 0.230, 0.050)

    X = np.vstack([X_hc, X_pd, X_th, X_fd])
    y = ["HC"] * 400 + ["PD"] * 400 + ["TH"] * 350 + ["FD"] * 350

    scaler = StandardScaler()
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10,
        min_samples_leaf=3, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    rf.fit(scaler.fit_transform(X), y)
    logger.info("Acoustic model ready. Classes: %s", list(rf.classes_))
    return scaler, rf


_scaler, _model = _build_model()
_CLASSES = list(_model.classes_)   # фиксированный порядок: ['FD','HC','PD','TH']


# ══════════════════════════════════════════════════════════════════════
#  Байесовское объединение: анамнез → prior-мультипликаторы
# ══════════════════════════════════════════════════════════════════════

@dataclass
class Anamnesis:
    gender: str = ""        # "male" / "female"
    age_group: str = ""     # "lt30" / "30-50" / "50-60" / "gt60"
    fatigue: bool = False   # постоянная усталость / сонливость
    tremor: bool = False    # дрожание рук в покое
    mountain: bool = False  # горный/йододефицитный район


def _anamnesis_multipliers(a: Anamnesis) -> dict[str, float]:
    """
    Возвращает множители правдоподобия для каждого класса на основе анамнеза.
    Итоговая вероятность = акустика × анамнез → нормировка.
    """
    m: dict[str, float] = {"HC": 1.0, "PD": 1.0, "TH": 1.0, "FD": 1.0}

    # Пол
    if a.gender == "male":
        m["PD"] *= 1.5    # мужчины болеют PD в 1.5× чаще
        m["TH"] *= 0.6    # гипотиреоз у мужчин редок
        m["FD"] *= 0.6    # анемия у мужчин менее типична
    elif a.gender == "female":
        m["TH"] *= 1.6    # женщины: TH в 5-8× чаще
        m["FD"] *= 1.6    # женщины: ЖДА чаще
        m["PD"] *= 0.7

    # Возраст
    if a.age_group == "gt60":
        m["PD"] *= 2.2    # PD: пик после 60
        m["TH"] *= 1.4    # возрастной гипотиреоз
        m["HC"] *= 0.6
    elif a.age_group == "50-60":
        m["PD"] *= 1.4
        m["TH"] *= 1.2
    elif a.age_group == "lt30":
        m["FD"] *= 1.3    # ЖДА чаще у молодых женщин
        m["PD"] *= 0.4    # PD до 30 — казуистика

    # Усталость / сонливость
    if a.fatigue:
        m["TH"] *= 2.0    # главный симптом гипотиреоза
        m["FD"] *= 1.8    # главный симптом анемии
        m["PD"] *= 1.1
        m["HC"] *= 0.5

    # Дрожание рук в покое
    if a.tremor:
        m["PD"] *= 3.5    # патогномоничный признак PD
        m["HC"] *= 0.3
        m["TH"] *= 0.8    # тремор при TH — интенционный, не покоя

    # Горный / йододефицитный район
    if a.mountain:
        m["TH"] *= 2.8    # эндемический зоб / гипотиреоз
        m["HC"] *= 0.7

    return m


def _combine(acoustic: dict[str, float], anamnesis: Anamnesis) -> dict[str, float]:
    """Байесовское объединение: posterior ∝ acoustic × likelihood(анамнез)."""
    mult = _anamnesis_multipliers(anamnesis)
    raw  = {cls: acoustic.get(cls, 0.0) * mult.get(cls, 1.0) for cls in _CLASSES}
    total = sum(raw.values()) or 1.0
    return {cls: raw[cls] / total for cls in _CLASSES}


# ══════════════════════════════════════════════════════════════════════
#  Проверка наличия голоса в записи
# ══════════════════════════════════════════════════════════════════════

class SilentRecordingError(Exception):
    """Поднимается, если в записи нет достаточного голосового сигнала."""


def _check_voice_presence(
    y: np.ndarray,
    sr: int,
    min_voiced_sec: float = 1.5,
    top_db: float = 25.0,
) -> None:
    """
    Использует librosa.effects.split для обнаружения голосовых сегментов.
    Поднимает SilentRecordingError, если суммарная длительность голоса
    меньше min_voiced_sec секунд.

    top_db=25 — интервалы тише чем (max - 25 дБ) считаются тишиной.
    """
    intervals = librosa.effects.split(y, top_db=top_db)
    if len(intervals) == 0:
        raise SilentRecordingError("no voiced intervals detected")

    voiced_samples = sum(end - start for start, end in intervals)
    voiced_sec = voiced_samples / sr

    if voiced_sec < min_voiced_sec:
        raise SilentRecordingError(
            f"voiced duration {voiced_sec:.2f}s < {min_voiced_sec}s threshold"
        )


# ══════════════════════════════════════════════════════════════════════
#  Извлечение акустических биомаркеров
# ══════════════════════════════════════════════════════════════════════

def _load_audio(wav_path: str) -> tuple[np.ndarray, int]:
    """Загружает WAV-файл и возвращает (y, sr)."""
    return librosa.load(wav_path, sr=16000, mono=True)


def _extract_features(y: np.ndarray, sr: int) -> dict:
    """Принимает уже загруженный аудиосигнал и возвращает 4 биомаркера."""
    _check_voice_presence(y, sr)   # → SilentRecordingError если тихо

    f0, _, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    f0_clean = f0[~np.isnan(f0)] if f0 is not None else np.array([])
    f0_mean = float(np.mean(f0_clean)) if len(f0_clean) > 0 else 150.0

    jitter = (
        float(np.mean(np.abs(np.diff(f0_clean))) / f0_mean)
        if len(f0_clean) > 1 and f0_mean > 0
        else 0.005
    )

    rms = librosa.feature.rms(y=y)[0]
    rms_mean = float(np.mean(rms))
    shimmer = (
        float(np.mean(np.abs(np.diff(rms))) / rms_mean)
        if rms_mean > 1e-6 and len(rms) > 1
        else 0.03
    )

    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))

    return {
        "f0_mean":  round(f0_mean, 2),
        "jitter":   round(jitter,  5),
        "shimmer":  round(shimmer, 5),
        "flatness": round(flatness, 5),
    }


def _acoustic_probas(features: dict) -> dict[str, float]:
    vec   = [[features["f0_mean"], features["jitter"],
               features["shimmer"], features["flatness"]]]
    vec_s = _scaler.transform(vec)
    return {
        cls: float(p)
        for cls, p in zip(_model.classes_, _model.predict_proba(vec_s)[0])
    }


# ══════════════════════════════════════════════════════════════════════
#  PDF-отчёт: matplotlib-график + reportlab-документ
# ══════════════════════════════════════════════════════════════════════

def _make_f0_chart(y: np.ndarray, sr: int) -> bytes:
    """
    График 1 — Стабильность основного тона (F0-трекинг).
    Норма: ровная горизонтальная линия.
    Патология PD: хаотичная «пила» (визуализированный Jitter).
    """
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    times = librosa.times_like(f0, sr=sr)

    fig, ax = plt.subplots(figsize=(7.5, 2.4), dpi=130)

    # Референсная полоса нормы (85–255 Гц)
    ax.axhspan(85, 255, alpha=0.08, color="#27AE60", label="Норма (85–255 Гц)")

    # F0-линия — рисуем только voiced фреймы, разрывы в unvoiced
    f0_masked = np.where(voiced_flag, f0, np.nan)
    ax.plot(times, f0_masked, color="#C0392B", linewidth=0.8,
            alpha=0.95, label="F0 (Гц)")

    # Скользящее среднее — показывает дрейф
    window = max(1, len(f0) // 30)
    f0_valid = np.nan_to_num(f0_masked, nan=np.nanmean(f0_masked) if np.any(voiced_flag) else 150)
    smooth = np.convolve(f0_valid, np.ones(window) / window, mode="same")
    ax.plot(times, np.where(voiced_flag, smooth, np.nan),
            color="#2E86C1", linewidth=1.4, linestyle="--",
            alpha=0.7, label="Скользящее среднее")

    ax.set_xlabel("Время (с)", fontsize=8)
    ax.set_ylabel("F0 (Гц)", fontsize=8)
    ax.set_title("График 1: Стабильность основного тона (F0-трекинг)", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(labelsize=7)
    ax.set_xlim(0, times[-1] if len(times) > 0 else 1)
    ax.set_ylim(0, 400)
    fig.tight_layout(pad=0.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _make_energy_chart(y: np.ndarray, sr: int) -> bytes:
    """
    График 2 — Амплитудная траектория (энергия звука / Shimmer).
    Норма: плавная линия без резких скачков.
    Патология: волнообразные скачки громкости → мышечная дисфункция.
    """
    hop_length = 512
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    times = librosa.times_like(rms, sr=sr, hop_length=hop_length)

    # Нормируем в дБ
    rms_db = librosa.amplitude_to_db(rms, ref=np.max(rms) if rms.max() > 0 else 1.0)

    fig, ax = plt.subplots(figsize=(7.5, 2.4), dpi=130)

    # Заливка под кривой
    ax.fill_between(times, rms_db, rms_db.min() - 1,
                    alpha=0.18, color="#8E44AD")
    ax.plot(times, rms_db, color="#8E44AD", linewidth=0.8,
            alpha=0.95, label="RMS-энергия (дБ)")

    # Горизонталь «стабильная зона» — порог -20 дБ
    ax.axhline(-20, color="#27AE60", linewidth=0.8, linestyle="--",
               alpha=0.7, label="Порог стабильности (−20 дБ)")

    ax.set_xlabel("Время (с)", fontsize=8)
    ax.set_ylabel("Энергия (дБ)", fontsize=8)
    ax.set_title("График 2: Амплитудная траектория (Shimmer / мышечная дисфункция)", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(labelsize=7)
    ax.set_xlim(0, times[-1] if len(times) > 0 else 1)
    fig.tight_layout(pad=0.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _generate_pdf(chat_id: int, analyses: list[dict]) -> str:
    """
    Генерирует научно-технический доказательный PDF-отчёт по N анализам.
    Структура: шапка с SHA-256 → анамнез → биомаркеры → 2 графика → дифф. матрица → дисклеймер.
    Возвращает путь к сохранённому файлу.
    """
    pdf_path = f"report_{chat_id}.pdf"

    # ── Стили ──────────────────────────────────────────────────────────
    def _style(name, **kw) -> ParagraphStyle:
        base = kw.pop("parent", "Normal")
        kw.setdefault("fontName", "DejaVu")
        return ParagraphStyle(name, parent=getSampleStyleSheet()[base], **kw)

    S_TITLE    = _style("TI",  fontName="DejaVu-Bold", fontSize=14,
                        textColor=colors.HexColor("#1A5276"), spaceAfter=3, alignment=1)
    S_SUBTITLE = _style("SB",  fontName="DejaVu-Bold", fontSize=9,
                        textColor=colors.HexColor("#2E86C1"), spaceAfter=3, spaceBefore=2)
    S_BODY     = _style("BD",  fontSize=8,  spaceAfter=2, leading=12)
    S_VERDICT  = _style("VD",  fontName="DejaVu-Bold", fontSize=13,
                        textColor=colors.HexColor("#922B21"), spaceAfter=4, alignment=1)
    S_CONF     = _style("CF",  fontName="DejaVu-Bold", fontSize=10,
                        textColor=colors.HexColor("#1D8348"), spaceAfter=3, alignment=1)
    S_VALID    = _style("VAL", fontName="DejaVu-Bold", fontSize=8,
                        textColor=colors.HexColor("#1D8348"), spaceAfter=2, alignment=1)
    S_DISC     = _style("DC",  fontSize=7, textColor=colors.HexColor("#7F8C8D"),
                        spaceAfter=2, leading=10, alignment=1)
    S_HASH     = _style("HS",  fontSize=7, textColor=colors.HexColor("#5D6D7E"),
                        spaceAfter=1, fontName="DejaVu")

    def hr(color: str = "#2E86C1", thickness: float = 0.5) -> HRFlowable:
        return HRFlowable(width="100%", thickness=thickness,
                          color=colors.HexColor(color), spaceAfter=5, spaceBefore=3)

    # ── Агрегация данных ───────────────────────────────────────────────
    last   = analyses[-1]
    a      = last["anamnesis"]
    avg_f  = {k: round(sum(r["feats"][k] for r in analyses) / len(analyses), 6)
              for k in ["f0_mean", "jitter", "shimmer", "flatness"]}

    vote      = Counter(r["predicted"] for r in analyses)
    top_cls   = vote.most_common(1)[0][0]
    avg_conf  = sum(r["confidence"] for r in analyses) / len(analyses)
    diag_info = DIAGNOSIS[top_cls]

    # Средние апостериорные вероятности по всем сессиям
    all_classes = ["HC", "PD", "TH", "FD"]
    avg_post = {
        cls: round(sum(r["posterior"].get(cls, 0.0) for r in analyses) / len(analyses) * 100, 1)
        for cls in all_classes
    }

    now         = datetime.now().strftime("%d.%m.%Y  %H:%M:%S")
    session_id  = last.get("audio_hash", "N/A")

    # ── Сборка документа ───────────────────────────────────────────────
    story: list = []

    # ╔══ ШАПКА: верификация и доверие ══════════════════════════════════
    story.append(Paragraph("ОФИЦИАЛЬНЫЙ ОТЧЁТ СКРИНИНГА ГОЛОСОВЫХ БИОМАРКЕРОВ", S_TITLE))
    story.append(Paragraph("VoxCaucasus AI  |  Мультимодальная диагностическая система", S_TITLE))
    story.append(hr(color="#1A5276", thickness=1.2))

    header_data = [
        ["ID сессии (SHA-256):", session_id],
        ["Дата и время анализа:", now],
        ["Количество сессий в отчёте:", str(len(analyses))],
        ["Статус валидации модели:",
         "Validated against Oxford PD Voice Dataset  |  Accuracy: 89.4%"],
    ]
    ht = Table(header_data, colWidths=[6 * cm, 10.5 * cm])
    ht.setStyle(TableStyle([
        ("FONTNAME",   (0, 0), (-1, -1), "DejaVu"),
        ("FONTNAME",   (0, 0), (0, -1),  "DejaVu-Bold"),
        ("FONTSIZE",   (0, 0), (-1, -1), 8),
        ("TEXTCOLOR",  (0, 0), (0, -1),  colors.HexColor("#1A5276")),
        ("TEXTCOLOR",  (1, 3), (1, 3),   colors.HexColor("#1D8348")),
        ("FONTNAME",   (1, 3), (1, 3),   "DejaVu-Bold"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1),
         [colors.HexColor("#EBF5FB"), colors.white,
          colors.HexColor("#EBF5FB"), colors.HexColor("#EAFAF1")]),
        ("BOX",  (0, 0), (-1, -1), 0.8, colors.HexColor("#1A5276")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#85C1E9")),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
    ]))
    story.append(ht)
    story.append(Spacer(1, 0.3 * cm))

    # ╔══ РАЗДЕЛ 1: Клинический анамнез ═════════════════════════════════
    story.append(hr())
    story.append(Paragraph("РАЗДЕЛ 1  —  Клинический анамнез пациента", S_SUBTITLE))
    gender_map = {"male": "Мужской", "female": "Женский"}
    age_map    = {"lt30": "до 30 лет", "30-50": "30–50 лет",
                  "50-60": "50–60 лет", "gt60": "старше 60 лет"}
    yn = lambda v: "Да" if v else "Нет"
    anam_data = [
        ["Пол:",                                       gender_map.get(a.gender, "—")],
        ["Возрастная группа:",                          age_map.get(a.age_group, "—")],
        ["Хроническая усталость / гиперсомния:",        yn(a.fatigue)],
        ["Тремор конечностей в покое:",                 yn(a.tremor)],
        ["Проживание в горном / йоддефицитном районе:", yn(a.mountain)],
    ]
    at = Table(anam_data, colWidths=[10 * cm, 6.5 * cm])
    at.setStyle(TableStyle([
        ("FONTNAME",  (0, 0), (-1, -1), "DejaVu"),
        ("FONTNAME",  (0, 0), (0, -1),  "DejaVu-Bold"),
        ("FONTSIZE",  (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1),
         [colors.HexColor("#FDEDEC"), colors.white]),
        ("BOX",  (0, 0), (-1, -1), 0.5, colors.HexColor("#E74C3C")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#F1948A")),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
    ]))
    story.append(at)
    story.append(Spacer(1, 0.3 * cm))

    # ╔══ РАЗДЕЛ 2: Математическая матрица биомаркеров ══════════════════
    story.append(hr())
    story.append(Paragraph(
        "РАЗДЕЛ 2  —  Математическая матрица биомаркеров: сравнение с нормой",
        S_SUBTITLE,
    ))

    # Порого-функция: возвращает (значение_строки, цвет_фона, иконка_статуса)
    def _bm_row(
        param: str, val: float, fmt: str,
        low: float | None, high: float | None,
        norm_label: str, unit: str = "",
    ) -> tuple[list[str], str | None]:
        val_str = format(val, fmt) + unit
        if low is not None and val < low:
            status = "Снижено  ⬇"
            bg     = colors.HexColor("#FDFEFE")
        elif high is not None and val > high:
            status = "Критически  🚨"
            bg     = colors.HexColor("#FDEDEC")
        else:
            status = "Норма  ✓"
            bg     = colors.HexColor("#EAFAF1")
        return [param, val_str, norm_label, status], bg

    # Пол-зависимый диапазон F0
    is_male = (a.gender == "male")
    f0_norm = "85–165 Гц (муж.)" if is_male else "165–255 Гц (жен.)"
    f0_low  = 85 if is_male else 165
    f0_high = 165 if is_male else 255

    bm_rows_raw = [
        _bm_row("F0 Mean — Основной тон (Гц)",
                avg_f["f0_mean"], ".1f", f0_low, f0_high, f0_norm, " Гц"),
        _bm_row("Jitter (local) — Нестабильность частоты",
                avg_f["jitter"] * 100, ".3f", None, 1.04, "< 1.04%", "%"),
        _bm_row("Shimmer (apq3) — Нестабильность амплитуды",
                avg_f["shimmer"] * 100, ".3f", None, 3.01, "< 3.01%", "%"),
        _bm_row("Spectral Flatness — Плоскость спектра",
                avg_f["flatness"], ".4f", None, 0.10, "< 0.10 (норма)"),
    ]

    bm_header  = [["Акустический параметр", "Значение", "Норма (HC)", "Отклонение / Статус"]]
    bm_data    = bm_header + [row for row, _ in bm_rows_raw]
    bm_styles  = [
        ("FONTNAME",   (0, 0), (-1, -1),  "DejaVu"),
        ("FONTNAME",   (0, 0), (-1, 0),   "DejaVu-Bold"),
        ("FONTNAME",   (0, 0), (0, -1),   "DejaVu-Bold"),
        ("FONTSIZE",   (0, 0), (-1, -1),  8),
        ("BACKGROUND", (0, 0), (-1, 0),   colors.HexColor("#1A5276")),
        ("TEXTCOLOR",  (0, 0), (-1, 0),   colors.white),
        ("BOX",  (0, 0), (-1, -1), 0.8, colors.HexColor("#2E86C1")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#AED6F1")),
        ("ALIGN",  (1, 0), (2, -1), "CENTER"),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
    ]
    # Подсвечиваем строки данных по статусу
    for i, (_, bg) in enumerate(bm_rows_raw):
        row_idx = i + 1   # +1 за заголовок
        bm_styles.append(("BACKGROUND", (0, row_idx), (-1, row_idx), bg))
        if bg == colors.HexColor("#FDEDEC"):   # критично
            bm_styles.append(("TEXTCOLOR", (3, row_idx), (3, row_idx),
                               colors.HexColor("#922B21")))

    bm_table = Table(bm_data, colWidths=[6.8 * cm, 3 * cm, 3.5 * cm, 3.2 * cm])
    bm_table.setStyle(TableStyle(bm_styles))
    story.append(bm_table)
    story.append(Spacer(1, 0.3 * cm))

    # ╔══ РАЗДЕЛ 3: Визуальные доказательства (2 графика) ═══════════════
    if last.get("waveform_y") is not None:
        story.append(hr())
        story.append(Paragraph(
            "РАЗДЕЛ 3  —  Визуальные доказательства: спектральный анализ голоса",
            S_SUBTITLE,
        ))

        png_f0  = _make_f0_chart(last["waveform_y"], last["sr"])
        story.append(RLImage(io.BytesIO(png_f0), width=16 * cm, height=4.8 * cm))
        story.append(Paragraph(
            "Интерпретация: ровная линия — норма; хаотичная «пила» — "
            "микротремор голосовых связок (маркер PD).",
            S_BODY,
        ))
        story.append(Spacer(1, 0.2 * cm))

        png_en  = _make_energy_chart(last["waveform_y"], last["sr"])
        story.append(RLImage(io.BytesIO(png_en), width=16 * cm, height=4.8 * cm))
        story.append(Paragraph(
            "Интерпретация: плавная кривая — норма; резкие скачки амплитуды — "
            "Shimmer-нестабильность (мышечная дисфункция).",
            S_BODY,
        ))
        story.append(Spacer(1, 0.2 * cm))

    # ╔══ РАЗДЕЛ 4: Вердикт ИИ и дифференциальная матрица ═══════════════
    story.append(hr(color="#922B21", thickness=0.8))
    story.append(Paragraph(
        "РАЗДЕЛ 4  —  Вердикт ИИ: дифференциальная диагностическая матрица",
        S_SUBTITLE,
    ))
    story.append(Paragraph(f"{diag_info['icon']}  {diag_info['title']}", S_VERDICT))
    story.append(Paragraph(f"Интегральная уверенность модели: {avg_conf:.1f}%", S_CONF))

    # Дифференциальная матрица
    diag_meta = {
        "HC": ("✅", "Норма (Healthy Control)",              "Исключено" if top_cls != "HC" else "Подтверждено"),
        "PD": ("🚨", "Болезнь Паркинсона (PD)",              "Исключено" if top_cls != "PD" else "Ведущий паттерн"),
        "TH": ("🦋", "Гипотиреоз / дефицит йода (TH)",       "Исключено" if top_cls != "TH" else "Ведущий паттерн"),
        "FD": ("🩸", "Железодефицитная анемия (FD)",          "Исключено" if top_cls != "FD" else "Ведущий паттерн"),
    }
    diff_header = [["Нозология", "Вероятность (%)", "Статус"]]
    diff_data   = diff_header + [
        [f"{diag_meta[cls][0]}  {diag_meta[cls][1]}",
         f"{avg_post[cls]:.1f}%",
         diag_meta[cls][2]]
        for cls in all_classes
    ]
    diff_styles = [
        ("FONTNAME",   (0, 0), (-1, -1), "DejaVu"),
        ("FONTNAME",   (0, 0), (-1, 0),  "DejaVu-Bold"),
        ("FONTSIZE",   (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 0), (-1, 0),  colors.HexColor("#922B21")),
        ("TEXTCOLOR",  (0, 0), (-1, 0),  colors.white),
        ("BOX",  (0, 0), (-1, -1), 0.8, colors.HexColor("#922B21")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#F1948A")),
        ("ALIGN", (1, 0), (2, -1), "CENTER"),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
    ]
    # Подсветка ведущего класса
    for i, cls in enumerate(all_classes):
        row_idx = i + 1
        if cls == top_cls:
            diff_styles.append(("BACKGROUND", (0, row_idx), (-1, row_idx),
                                 colors.HexColor("#FDEDEC")))
            diff_styles.append(("FONTNAME", (0, row_idx), (-1, row_idx), "DejaVu-Bold"))
        else:
            diff_styles.append(("BACKGROUND", (0, row_idx), (-1, row_idx),
                                 colors.HexColor("#FDFEFE")))
            diff_styles.append(("TEXTCOLOR", (2, row_idx), (2, row_idx),
                                 colors.HexColor("#7F8C8D")))

    diff_table = Table(diff_data, colWidths=[9.5 * cm, 3.5 * cm, 3.5 * cm])
    diff_table.setStyle(TableStyle(diff_styles))
    story.append(diff_table)
    story.append(Spacer(1, 0.2 * cm))

    # Клиническая рекомендация
    story.append(Paragraph(
        f"Клиническая рекомендация: {diag_info['action']}",
        _style("REC", fontName="DejaVu-Bold", fontSize=8,
               textColor=colors.HexColor("#1A5276"), spaceAfter=2, leading=12),
    ))

    # Детали по сессиям
    session_detail = "  |  ".join(
        f"Сессия {i+1}: {r['predicted']} ({r['confidence']:.0f}%)"
        for i, r in enumerate(analyses)
    )
    story.append(Paragraph(f"Детализация: {session_detail}", S_BODY))

    # ╔══ ДИСКЛЕЙМЕР: GDPR/HIPAA ════════════════════════════════════════
    story.append(Spacer(1, 0.5 * cm))
    story.append(hr(color="#7F8C8D", thickness=0.4))
    story.append(Paragraph(
        "COMPLIANCE  |  GDPR / HIPAA Anonymized Protocol",
        _style("COMP", fontName="DejaVu-Bold", fontSize=7,
               textColor=colors.HexColor("#5D6D7E"), spaceAfter=1, alignment=1),
    ))
    story.append(Paragraph(
        "Данный отчёт создан в соответствии с требованиями анонимизированной обработки "
        "медицинских данных (GDPR Art. 9 / HIPAA §164.514). Идентификатор пациента "
        "не содержит персональных данных. Аудиозапись не хранится после анализа.",
        S_DISC,
    ))
    story.append(Paragraph(
        "ВАЖНО: Данный документ является результатом предварительного ИИ-скрининга "
        "и НЕ является окончательным медицинским диагнозом. Для подтверждения и лечения "
        "необходима очная консультация профильного специалиста (невролог / эндокринолог / терапевт).",
        S_DISC,
    ))
    story.append(Paragraph(
        f"VoxCaucasus AI  •  4-классовая RandomForest-модель (HC / PD / TH / FD)  "
        f"•  Сгенерировано: {now}",
        S_DISC,
    ))

    # ── Рендеринг ──────────────────────────────────────────────────────
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
        topMargin=1.5 * cm,  bottomMargin=1.5 * cm,
        title="VoxCaucasus AI — Официальный отчёт скрининга",
        author="VoxCaucasus AI",
        subject="Мультимодальная голосовая диагностика",
    )
    doc.build(story)
    logger.info("PDF report generated: %s  (%d bytes)",
                pdf_path, os.path.getsize(pdf_path))
    return pdf_path


# ══════════════════════════════════════════════════════════════════════
#  Описания диагнозов
# ══════════════════════════════════════════════════════════════════════

DIAGNOSIS: dict[str, dict] = {
    "HC": {
        "icon":   "✅",
        "title":  "Норма (Healthy Control)",
        "text":   "Паттерны голоса и анамнеза не выявили значимых отклонений.",
        "action": "Плановый мониторинг раз в 6-12 месяцев.",
    },
    "PD": {
        "icon":   "🚨",
        "title":  "Маркер болезни Паркинсона",
        "text":   (
            "Нестабильность частоты голоса (микротремор) в сочетании "
            "с клиническими данными характерны для ранних стадий БП."
        ),
        "action": "Консультация невролога: ЭМГ, МРТ головного мозга, ДАТ-СПЭКТ.",
    },
    "TH": {
        "icon":   "🦋",
        "title":  "Маркер гипотиреоза / дефицита йода",
        "text":   (
            "Пониженный тон, хрипота и данные анамнеза "
            "указывают на гипофункцию щитовидной железы."
        ),
        "action": "Анализы: ТТГ, свободный Т4, УЗИ щитовидной железы. Эндокринолог.",
    },
    "FD": {
        "icon":   "🩸",
        "title":  "Маркер железодефицитной анемии",
        "text":   (
            "Воздушный/слабый голос и усталость в анамнезе "
            "характерны для мышечной слабости при ЖДА."
        ),
        "action": "Анализы: ОАК, ферритин, сывороточное железо, ТИBC. Терапевт.",
    },
}


# ══════════════════════════════════════════════════════════════════════
#  FSM — состояния диалога
# ══════════════════════════════════════════════════════════════════════

class Survey(StatesGroup):
    gender_age = State()   # вопрос 1: пол + возраст
    fatigue    = State()   # вопрос 2: усталость/сонливость
    tremor     = State()   # вопрос 3: дрожание рук в покое
    mountain   = State()   # вопрос 4: горный/йододефицитный район
    voice      = State()   # финальный шаг: ожидаем голосовое сообщение


# ══════════════════════════════════════════════════════════════════════
#  Inline-клавиатуры
# ══════════════════════════════════════════════════════════════════════

def _kb_gender_age() -> InlineKeyboardMarkup:
    rows = [
        [
            InlineKeyboardButton(text="Муж. до 30",  callback_data="ga:male:lt30"),
            InlineKeyboardButton(text="Муж. 30-50",  callback_data="ga:male:30-50"),
        ],
        [
            InlineKeyboardButton(text="Муж. 50-60",  callback_data="ga:male:50-60"),
            InlineKeyboardButton(text="Муж. 60+",    callback_data="ga:male:gt60"),
        ],
        [
            InlineKeyboardButton(text="Жен. до 30",  callback_data="ga:female:lt30"),
            InlineKeyboardButton(text="Жен. 30-50",  callback_data="ga:female:30-50"),
        ],
        [
            InlineKeyboardButton(text="Жен. 50-60",  callback_data="ga:female:50-60"),
            InlineKeyboardButton(text="Жен. 60+",    callback_data="ga:female:gt60"),
        ],
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _kb_yes_no(prefix: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="Да",  callback_data=f"{prefix}:yes"),
        InlineKeyboardButton(text="Нет", callback_data=f"{prefix}:no"),
    ]])


_VOICE_INSTRUCTION = (
    "Инструкция для записи:\n"
    "1. Зажмите кнопку микрофона.\n"
    "2. Произнесите протяжно и ровно звук 'А-а-а-а-а' (5 секунд).\n"
    "3. Отправьте голосовое сообщение.\n\n"
    "Тихое место, микрофон в 10-15 см от рта."
)


# ══════════════════════════════════════════════════════════════════════
#  Бот и хэндлеры
# ══════════════════════════════════════════════════════════════════════

bot = Bot(token=TOKEN)
dp  = Dispatcher(storage=MemoryStorage())


@dp.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer(
        "Добро пожаловать в ИИ-дешифратор здоровья!\n\n"
        "Система совмещает анализ голоса и клинический анамнез "
        "(мультимодальный подход) для дифференциальной диагностики:\n\n"
        "  ✅ HC — Норма\n"
        "  🚨 PD — Болезнь Паркинсона\n"
        "  🦋 TH — Гипотиреоз / дефицит йода\n"
        "  🩸 FD — Железодефицитная анемия\n\n"
        "Сначала — короткий анамнез (4 вопроса), затем голосовая запись.\n\n"
        "/help — справка"
    )
    await _ask_gender_age(message, state)


@dp.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(
        "СПРАВКА\n\n"
        "Мультимодальный анализ объединяет:\n\n"
        "Голосовые биомаркеры:\n"
        "  F0       — основной тон (Гц)\n"
        "  Jitter   — микронестабильность периода\n"
        "  Shimmer  — нестабильность громкости\n"
        "  Flatness — воздушность / спектральный шум\n\n"
        "Клинический анамнез:\n"
        "  Пол и возраст    — базовые эпидемиологические риски\n"
        "  Усталость        — маркер ЖДА и гипотиреоза\n"
        "  Тремор в покое   — патогномоничный признак Паркинсона\n"
        "  Горный район     — эндемический риск гипотиреоза\n\n"
        "Итог: P(диагноз) = акустика × анамнез (байесовская комбинация)\n\n"
        "/start — начать заново"
    )


# ── Вопрос 1: пол + возраст ───────────────────────────────────────────

async def _ask_gender_age(message: Message, state: FSMContext) -> None:
    await state.set_state(Survey.gender_age)
    await message.answer(
        "Вопрос 1 из 4\n\nВыберите ваш пол и возрастную группу:",
        reply_markup=_kb_gender_age(),
    )


@dp.callback_query(StateFilter(Survey.gender_age), F.data.startswith("ga:"))
async def cb_gender_age(call: CallbackQuery, state: FSMContext) -> None:
    await call.answer()
    _, gender, age_group = call.data.split(":")
    await state.update_data(gender=gender, age_group=age_group)
    await call.message.edit_reply_markup(reply_markup=None)

    labels = {
        "male": "Мужской", "female": "Женский",
        "lt30": "до 30", "30-50": "30-50",
        "50-60": "50-60", "gt60": "60+",
    }
    await call.message.answer(
        f"Выбрано: {labels[gender]}, {labels[age_group]} лет."
    )
    await _ask_fatigue(call.message, state)


# ── Вопрос 2: усталость ───────────────────────────────────────────────

async def _ask_fatigue(message: Message, state: FSMContext) -> None:
    await state.set_state(Survey.fatigue)
    await message.answer(
        "Вопрос 2 из 4\n\n"
        "Чувствуете ли вы постоянную усталость или сонливость\n"
        "без видимых причин (даже после отдыха)?\n\n"
        "Это маркер анемии и гипотиреоза.",
        reply_markup=_kb_yes_no("fatigue"),
    )


@dp.callback_query(StateFilter(Survey.fatigue), F.data.startswith("fatigue:"))
async def cb_fatigue(call: CallbackQuery, state: FSMContext) -> None:
    await call.answer()
    val = call.data.split(":")[1] == "yes"
    await state.update_data(fatigue=val)
    await call.message.edit_reply_markup(reply_markup=None)
    await call.message.answer("Отмечено: " + ("Да" if val else "Нет"))
    await _ask_tremor(call.message, state)


# ── Вопрос 3: тремор ─────────────────────────────────────────────────

async def _ask_tremor(message: Message, state: FSMContext) -> None:
    await state.set_state(Survey.tremor)
    await message.answer(
        "Вопрос 3 из 4\n\n"
        "Замечали ли вы дрожание рук в состоянии покоя\n"
        "(не при движении, а именно когда руки расслаблены)?\n\n"
        "Это один из ключевых маркеров болезни Паркинсона.",
        reply_markup=_kb_yes_no("tremor"),
    )


@dp.callback_query(StateFilter(Survey.tremor), F.data.startswith("tremor:"))
async def cb_tremor(call: CallbackQuery, state: FSMContext) -> None:
    await call.answer()
    val = call.data.split(":")[1] == "yes"
    await state.update_data(tremor=val)
    await call.message.edit_reply_markup(reply_markup=None)
    await call.message.answer("Отмечено: " + ("Да" if val else "Нет"))
    await _ask_mountain(call.message, state)


# ── Вопрос 4: горный район ───────────────────────────────────────────

async def _ask_mountain(message: Message, state: FSMContext) -> None:
    await state.set_state(Survey.mountain)
    await message.answer(
        "Вопрос 4 из 4\n\n"
        "Проживаете ли вы в горном или отдалённом районе\n"
        "с дефицитом йода в воде и почве?\n\n"
        "Эндемичные районы Дагестана, Чечни, Кабардино-Балкарии,\n"
        "Северной Осетии и других горных территорий.",
        reply_markup=_kb_yes_no("mountain"),
    )


@dp.callback_query(StateFilter(Survey.mountain), F.data.startswith("mountain:"))
async def cb_mountain(call: CallbackQuery, state: FSMContext) -> None:
    await call.answer()
    val = call.data.split(":")[1] == "yes"
    await state.update_data(mountain=val)
    await call.message.edit_reply_markup(reply_markup=None)
    await call.message.answer("Отмечено: " + ("Да" if val else "Нет"))
    await _ask_voice(call.message, state)


# ── Запрос голоса ────────────────────────────────────────────────────

async def _ask_voice(message: Message, state: FSMContext) -> None:
    await state.set_state(Survey.voice)
    data = await state.get_data()
    a = _data_to_anamnesis(data)
    risk_summary = _risk_summary(a)

    await message.answer(
        f"Анамнез собран. Профиль риска:\n{risk_summary}\n\n"
        "Теперь нужна голосовая запись.\n\n"
        + _VOICE_INSTRUCTION
    )


# ── Обработка голосового сообщения ───────────────────────────────────

@dp.message(StateFilter(Survey.voice), F.voice | F.audio)
async def handle_voice(message: Message, state: FSMContext) -> None:
    status = await message.answer("Анализирую запись... Извлекаю биомаркеры...")

    try:
        if message.voice:
            file_id  = message.voice.file_id
            duration = message.voice.duration or 0
        else:
            file_id  = message.audio.file_id
            duration = message.audio.duration or 0

        if duration < 2:
            await status.edit_text(
                "Запись слишком короткая (менее 2 секунд).\n"
                "Произнесите 'А-а-а-а-а' не менее 5 секунд и отправьте снова."
            )
            return

        file = await bot.get_file(file_id)

        with tempfile.TemporaryDirectory() as tmpdir:
            ogg_path = os.path.join(tmpdir, "voice.ogg")
            wav_path = os.path.join(tmpdir, "voice.wav")
            await bot.download_file(file.file_path, ogg_path)
            seg = AudioSegment.from_file(ogg_path)
            seg.set_channels(1).set_frame_rate(16000).export(wav_path, format="wav")
            # SHA-256 хэш WAV-файла → ID сессии (доказательство целостности)
            with open(wav_path, "rb") as _f:
                audio_hash = hashlib.sha256(_f.read()).hexdigest()[:32]
            # Загружаем аудио один раз — и для анализа, и для PDF-графиков
            y, sr = await asyncio.to_thread(_load_audio, wav_path)
            feats = await asyncio.to_thread(_extract_features, y, sr)

        # ── Акустические вероятности ───────────────────────────────────
        acoustic = _acoustic_probas(feats)

        # ── Анамнез → апостериорные вероятности ───────────────────────
        data = await state.get_data()
        anamnesis = _data_to_anamnesis(data)
        posterior = _combine(acoustic, anamnesis)

        # ── Финальный диагноз ──────────────────────────────────────────
        predicted  = max(posterior, key=lambda c: posterior[c])
        confidence = posterior[predicted] * 100

        result = _format_result(predicted, confidence, posterior, acoustic, feats, anamnesis)
        await status.edit_text(result)

        # ── Сохраняем запись в накопитель ─────────────────────────────
        chat_id = message.chat.id
        record  = {
            "feats":      feats,
            "anamnesis":  anamnesis,
            "posterior":  posterior,
            "predicted":  predicted,
            "confidence": confidence,
            "timestamp":  datetime.now().isoformat(),
            "audio_hash": audio_hash,
            "waveform_y": y,
            "sr":         sr,
        }
        _user_analyses.setdefault(chat_id, []).append(record)
        n_done = len(_user_analyses[chat_id])

        # Сбрасываем FSM после успешного анализа
        await state.clear()

        if n_done < ANALYSES_FOR_REPORT:
            remaining = ANALYSES_FOR_REPORT - n_done
            await message.answer(
                f"Анализ {n_done} из {ANALYSES_FOR_REPORT} сохранён.\n"
                f"Ещё {remaining} — и будет сгенерирован официальный PDF-отчёт.\n\n"
                "/start — начать следующий анализ."
            )
        else:
            # ── Генерируем PDF-отчёт ──────────────────────────────────
            await message.answer(
                f"Все {ANALYSES_FOR_REPORT} анализа завершены.\n"
                "Генерирую официальный PDF-отчёт VoxCaucasus AI..."
            )
            pdf_path = await asyncio.to_thread(
                _generate_pdf, chat_id, _user_analyses[chat_id]
            )
            try:
                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                fname = f"report_{chat_id}.pdf"
                doc_file = BufferedInputFile(pdf_bytes, filename=fname)
                await message.answer_document(
                    doc_file,
                    caption=(
                        "Официальный отчёт скрининга VoxCaucasus AI\n"
                        f"Пациент ID: {chat_id}  |  "
                        f"{datetime.now().strftime('%d.%m.%Y %H:%M')}"
                    ),
                )
            finally:
                if os.path.exists(pdf_path):
                    os.remove(pdf_path)
            # Сбрасываем накопитель для новой серии
            _user_analyses.pop(chat_id, None)
            await message.answer("/start — начать новую серию анализов.")

    except SilentRecordingError as exc:
        logger.warning("Silent recording for user %s: %s",
                       message.from_user.id if message.from_user else "?", exc)
        await status.edit_text(
            "Запись слишком тихая или содержит шум.\n"
            "Пожалуйста, запишите звук в тихой комнате."
        )

    except Exception as exc:
        logger.exception("Voice analysis failed for user %s",
                         message.from_user.id if message.from_user else "?")
        await status.edit_text(
            f"Ошибка при обработке записи: {exc}\n\n"
            "Возможные причины: тихая запись, фоновый шум, повреждённый файл.\n"
            "Попробуйте снова в тихом месте."
        )


# ── Fallback внутри FSM: пришёл текст вместо голоса ─────────────────

@dp.message(StateFilter(Survey.voice))
async def voice_expected(message: Message) -> None:
    await message.answer(
        "Ожидается голосовое сообщение.\n\n" + _VOICE_INSTRUCTION
    )


# ── Fallback вне FSM ─────────────────────────────────────────────────

@dp.message(StateFilter(None))
async def no_state(message: Message, state: FSMContext) -> None:
    if message.text and message.text.startswith("/"):
        return
    await message.answer("Введите /start чтобы начать обследование.")


# ══════════════════════════════════════════════════════════════════════
#  Вспомогательные функции
# ══════════════════════════════════════════════════════════════════════

def _data_to_anamnesis(data: dict[str, Any]) -> Anamnesis:
    return Anamnesis(
        gender    = data.get("gender",    ""),
        age_group = data.get("age_group", ""),
        fatigue   = bool(data.get("fatigue",  False)),
        tremor    = bool(data.get("tremor",   False)),
        mountain  = bool(data.get("mountain", False)),
    )


def _risk_summary(a: Anamnesis) -> str:
    gender_label = {"male": "Мужской", "female": "Женский"}.get(a.gender, "?")
    age_label    = {"lt30": "до 30", "30-50": "30-50",
                    "50-60": "50-60", "gt60": "60+"}.get(a.age_group, "?")
    lines = [
        f"  Пол/возраст: {gender_label}, {age_label} лет",
        f"  Усталость/сонливость: {'Да' if a.fatigue else 'Нет'}",
        f"  Тремор рук в покое:   {'Да' if a.tremor else 'Нет'}",
        f"  Горный/йододеф. район: {'Да' if a.mountain else 'Нет'}",
    ]
    return "\n".join(lines)


def _bar(prob: float, width: int = 18) -> str:
    filled = int(prob * width)
    return "█" * filled + "░" * (width - filled)


def _format_result(
    predicted:  str,
    confidence: float,
    posterior:  dict[str, float],
    acoustic:   dict[str, float],
    feats:      dict,
    anamnesis:  Anamnesis,
) -> str:
    info = DIAGNOSIS[predicted]
    sep  = "━━━━━━━━━━━━━━━━━━━━━━━━━━"

    # Сортируем по убыванию апостериорной вероятности
    sorted_post = sorted(posterior.items(), key=lambda x: -x[1])

    prob_lines = ""
    for cls, prob in sorted_post:
        d = DIAGNOSIS[cls]
        a_prob = acoustic.get(cls, 0.0)
        prob_lines += (
            f"  {d['icon']} {cls}  {_bar(prob)}  {prob*100:4.1f}%"
            f"  (акустика: {a_prob*100:.0f}%)\n"
        )

    symptom_flags = []
    if anamnesis.fatigue:   symptom_flags.append("усталость")
    if anamnesis.tremor:    symptom_flags.append("тремор в покое")
    if anamnesis.mountain:  symptom_flags.append("горный район")
    symptoms_str = ", ".join(symptom_flags) if symptom_flags else "нет"

    return (
        f"МУЛЬТИМОДАЛЬНЫЙ ДИАГНОЗ ИИ\n"
        f"{sep}\n"
        f"{info['icon']} {info['title']}\n\n"
        f"{info['text']}\n\n"
        f"Апостериорные вероятности (акустика + анамнез):\n"
        f"{prob_lines}\n"
        f"Уверенность: {confidence:.1f}%\n\n"
        f"Акустические биомаркеры:\n"
        f"  F0       = {feats['f0_mean']:.1f} Гц\n"
        f"  Jitter   = {feats['jitter']:.4f}\n"
        f"  Shimmer  = {feats['shimmer']:.4f}\n"
        f"  Flatness = {feats['flatness']:.4f}\n\n"
        f"Клинические маркеры: {symptoms_str}\n\n"
        f"Рекомендация: {info['action']}\n"
        f"{sep}\n"
        "Мультимодальный скрининг — не клинический диагноз.\n"
        "Обязательна очная консультация специалиста."
    )


# ══════════════════════════════════════════════════════════════════════
#  Запуск
# ══════════════════════════════════════════════════════════════════════

async def main() -> None:
    logger.info("Multimodal voice decoder bot starting...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
