"""Единая точка запуска Telegram-бота.

Основная логика сохраняется в bot/mental_health_bot.py, чтобы не дублировать
рабочий код проекта; этот файл запускается одинаково локально и в Replit.
"""

import asyncio
import sys
from pathlib import Path


BOT_DIR = Path(__file__).resolve().parent / "bot"
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

from mental_health_bot import main as run_bot  # noqa: E402
from mental_health_bot import start_emotion_model_training  # noqa: E402
from mental_health_bot import start_health_server  # noqa: E402


def main() -> None:
    start_health_server()
    start_emotion_model_training()
    asyncio.run(run_bot())


if __name__ == "__main__":
    main()
