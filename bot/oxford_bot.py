"""
Oxford Parkinson's Voice Screener Bot
======================================
Dataset: UCI ML Repository — Parkinson's Disease Dataset (Oxford, 2008)
         Max A. Little, Patrick E. McSharry et al.
         https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/

Model:   SVM (linear kernel) на 22 акустических биомаркерах голоса.
         Типичная точность на тестовой выборке: 85–92 %.

Bot:     aiogram 3.x, async.

Usage:
    Set TELEGRAM_BOT_TOKEN env var, then:
    python bot/oxford_bot.py
"""

import asyncio
import csv
import io
import logging
import os
import sys
from dataclasses import dataclass, field

import requests
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import Message
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "parkinsons/parkinsons.data"
)

# ─── Описания параметров для подсказки пользователю ────────────────────────
FEATURE_NAMES = [
    "MDVP:Fo(Hz)",       # Средняя основная частота голоса
    "MDVP:Fhi(Hz)",      # Максимальная основная частота
    "MDVP:Flo(Hz)",      # Минимальная основная частота
    "MDVP:Jitter(%)",    # Джиттер — нестабильность частоты (%)
    "MDVP:Jitter(Abs)",  # Абсолютный джиттер
    "MDVP:RAP",          # Relative average perturbation
    "MDVP:PPQ",          # Five-point period perturbation quotient
    "Jitter:DDP",        # Average abs diff of differences of periods
    "MDVP:Shimmer",      # Шиммер — нестабильность амплитуды
    "MDVP:Shimmer(dB)",  # Шиммер в дБ
    "Shimmer:APQ3",      # Amplitude perturbation quotient (3 периода)
    "Shimmer:APQ5",      # Amplitude perturbation quotient (5 периодов)
    "MDVP:APQ",          # MDVP amplitude perturbation quotient
    "Shimmer:DDA",       # Average abs diff of differences of amplitudes
    "NHR",               # Noise-to-harmonics ratio
    "HNR",               # Harmonics-to-noise ratio (дБ)
    "RPDE",              # Recurrence period density entropy
    "DFA",               # Detrended fluctuation analysis
    "spread1",           # Нелинейные меры вариации F0 — spread1
    "spread2",           # Нелинейные меры вариации F0 — spread2
    "D2",                # Размерность корреляции
    "PPE",               # Pitch period entropy
]
N_FEATURES = len(FEATURE_NAMES)   # 22


# ─── Загрузка и обучение ───────────────────────────────────────────────────

@dataclass
class OxfordModel:
    scaler: StandardScaler = field(default_factory=StandardScaler)
    clf: SVC = field(default_factory=lambda: SVC(kernel="linear", probability=True))
    accuracy: float = 0.0
    n_train: int = 0
    n_test: int = 0


def _download_dataset() -> list[dict]:
    logger.info("Скачивание Оксфордского датасета: %s", DATASET_URL)
    resp = requests.get(DATASET_URL, timeout=30)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    rows = list(reader)
    logger.info("Загружено %d записей голосовых биомаркеров", len(rows))
    return rows


def _build_model(rows: list[dict]) -> OxfordModel:
    X, y = [], []
    for row in rows:
        try:
            features = [float(row[col]) for col in FEATURE_NAMES]
            label = int(row["status"])
            X.append(features)
            y.append(label)
        except (KeyError, ValueError) as exc:
            logger.warning("Пропущена строка: %s", exc)

    if len(X) < 10:
        raise RuntimeError("Слишком мало данных для обучения модели")

    model = OxfordModel()
    X_scaled = model.scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    model.clf.fit(X_train, y_train)
    model.accuracy = model.clf.score(X_test, y_test)
    model.n_train  = len(X_train)
    model.n_test   = len(X_test)
    logger.info(
        "Модель обучена: %d обуч. / %d тест. | Точность: %.1f%%",
        model.n_train, model.n_test, model.accuracy * 100,
    )
    return model


def initialize_model() -> OxfordModel:
    rows  = _download_dataset()
    model = _build_model(rows)
    return model


# ─── Telegram Bot ──────────────────────────────────────────────────────────

FEATURE_HINT = (
    "Ожидается 22 числа через запятую (порядок параметров):\n"
    + "\n".join(f"  {i+1}. {name}" for i, name in enumerate(FEATURE_NAMES))
    + "\n\nПример из реального датасета:\n"
    "119.992, 157.302, 74.997, 0.00784, 0.00007, 0.0037, 0.00554, 0.01109,\n"
    "0.04374, 0.426, 0.02182, 0.0313, 0.02971, 0.06545, 0.02211, 21.033,\n"
    "0.414783, 0.815285, -4.813031, 0.266482, 2.301442, 0.284654"
)

START_TEXT = (
    "Добро пожаловать в Oxford Parkinson Voice Screener!\n\n"
    "Алгоритм обучен на верифицированной базе данных Оксфордского университета "
    "(UCI ML Repository, Max A. Little et al., 2008) — 195 записей устойчивой "
    "фонации гласных от 31 испытуемого.\n\n"
    "22 биомаркера: Jitter (нестабильность основного тона), Shimmer (амплитудные "
    "флуктуации), HNR (гармоничность), RPDE, DFA, PPE и нелинейные меры вариации F0.\n\n"
    f"Точность SVM на тестовой выборке: {{}}\n\n"
    "Отправьте 22 акустических параметра голоса в виде чисел через запятую.\n\n"
    f"Команды:\n/start — это меню\n/params — список параметров\n/example — пример строки\n\n"
    "ПРЕДУПРЕЖДЕНИЕ: Это исследовательский инструмент, НЕ клинический диагноз. "
    "При любых подозрениях обратитесь к неврологу."
)


def _make_bot(token: str, model: OxfordModel) -> tuple[Bot, Dispatcher]:
    bot = Bot(token=token)
    dp  = Dispatcher()

    @dp.message(Command("start"))
    async def cmd_start(message: Message) -> None:
        await message.answer(START_TEXT.format(f"{model.accuracy:.1%}"))

    @dp.message(Command("params"))
    async def cmd_params(message: Message) -> None:
        await message.answer(FEATURE_HINT)

    @dp.message(Command("example"))
    async def cmd_example(message: Message) -> None:
        example = (
            "119.992, 157.302, 74.997, 0.00784, 0.00007, 0.0037, 0.00554, 0.01109, "
            "0.04374, 0.426, 0.02182, 0.0313, 0.02971, 0.06545, 0.02211, 21.033, "
            "0.414783, 0.815285, -4.813031, 0.266482, 2.301442, 0.284654"
        )
        await message.answer(
            f"Пример реальной строки из датасета (статус: Паркинсон):\n\n{example}\n\n"
            "Скопируйте и отправьте — бот покажет предсказание модели."
        )

    @dp.message(F.text)
    async def predict(message: Message) -> None:
        text = (message.text or "").strip()

        # Попытка разобрать CSV-строку пользователя
        try:
            parts = [x.strip() for x in text.replace(";", ",").split(",")]
            values = [float(p) for p in parts if p]
        except ValueError:
            await message.reply(
                "Не удалось распознать числа.\n"
                "Отправьте 22 числа через запятую. Пример: /example"
            )
            return

        if len(values) != N_FEATURES:
            await message.reply(
                f"Получено {len(values)} чисел, ожидается {N_FEATURES}.\n"
                "Полный список параметров: /params\n"
                "Пример корректной строки: /example"
            )
            return

        # Предсказание
        scaled = model.scaler.transform([values])
        pred   = model.clf.predict(scaled)[0]
        proba  = model.clf.predict_proba(scaled)[0]

        if pred == 1:
            verdict = (
                "ОБНАРУЖЕНЫ биомаркеры, характерные для болезни Паркинсона\n\n"
                f"Вероятность по модели: {proba[1]:.1%}\n\n"
                "Рекомендуется очная консультация невролога с нейрофизиологическим "
                "обследованием (ЭМГ, МРТ головного мозга).\n\n"
                "Это НЕ клинический диагноз — результат алгоритмического скрининга."
            )
            icon = "🔴"
        else:
            verdict = (
                "Голосовые паттерны соответствуют норме (Healthy Control)\n\n"
                f"Вероятность отсутствия патологии: {proba[0]:.1%}\n\n"
                "Акустические маркеры не выявлены — плановый контроль через 6–12 месяцев.\n\n"
                "Это НЕ клинический диагноз — результат алгоритмического скрининга."
            )
            icon = "🟢"

        report = (
            f"{icon} OXFORD SVM SCREENER\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            f"{verdict}\n\n"
            "Модель: SVM linear, обучена на UCI Parkinson's Dataset\n"
            f"Обучено: {model.n_train} записей | Тест: {model.n_test} записей\n"
            f"Точность теста: {model.accuracy:.1%}"
        )
        await message.reply(report)

    return bot, dp


# ─── Entry point ───────────────────────────────────────────────────────────

async def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        logger.error("TELEGRAM_BOT_TOKEN не задан в переменных окружения")
        sys.exit(1)

    logger.info("Инициализация модели на Оксфордском датасете...")
    model = await asyncio.to_thread(initialize_model)
    logger.info(
        "SVM готова: точность %.1f%% | %d признаков",
        model.accuracy * 100, N_FEATURES,
    )

    bot, dp = _make_bot(token, model)
    logger.info("Запуск бота Oxford Parkinson Voice Screener...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
