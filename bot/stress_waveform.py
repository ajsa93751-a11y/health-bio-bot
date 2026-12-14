"""Генерация графика волны голоса и динамики стресса."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from pydub import AudioSegment


DEFAULT_SAMPLE_RATE = 16_000
BACKGROUND = "#1a1a2e"


def _decode_audio(audio_bytes: bytes, sample_rate: int) -> tuple[np.ndarray, int]:
    """Декодирует WAV/OGG/Opus, а затем использует raw int16 как fallback."""
    if not audio_bytes:
        raise ValueError("audio_bytes не может быть пустым")

    try:
        segment = (
            AudioSegment.from_file(io.BytesIO(audio_bytes))
            .set_channels(1)
            .set_frame_rate(sample_rate)
            .set_sample_width(2)
        )
        samples = np.asarray(segment.get_array_of_samples(), dtype=np.float32)
        detected_rate = int(segment.frame_rate)
    except Exception:
        # Fallback оставляет совместимость с исходным примером, если на входе
        # действительно сырой PCM int16, а не контейнер Telegram.
        if len(audio_bytes) % 2:
            raise ValueError("Не удалось декодировать аудио и размер raw PCM нечётный")
        samples = np.frombuffer(audio_bytes, dtype="<i2").astype(np.float32)
        detected_rate = sample_rate

    if samples.size == 0:
        raise ValueError("В аудиофайле нет сэмплов")

    peak = float(np.max(np.abs(samples)))
    if peak > 0:
        samples = samples / peak
    return samples, detected_rate


def _clean_stress_levels(stress_levels: Sequence[float]) -> np.ndarray:
    values = np.asarray(list(stress_levels), dtype=np.float32)
    if values.size == 0:
        raise ValueError("stress_levels должен содержать хотя бы одно значение")
    if not np.all(np.isfinite(values)):
        raise ValueError("stress_levels содержит NaN или бесконечность")
    return np.clip(values, 0.0, 100.0)


def draw_stress_waveform(
    audio_bytes: bytes,
    stress_levels: Sequence[float],
    output_path: str | Path = "stress_waveform.png",
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> str:
    """Сохраняет PNG с волной голоса и уровнем стресса по времени.

    ``audio_bytes`` может быть WAV/OGG/Opus или raw PCM int16.
    ``stress_levels`` должен содержать значения от 0 до 100; значения за
    пределами автоматически ограничиваются этим диапазоном.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate должен быть положительным")

    audio_array, detected_rate = _decode_audio(audio_bytes, sample_rate)
    levels = _clean_stress_levels(stress_levels)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    duration = len(audio_array) / detected_rate
    time = np.arange(len(audio_array), dtype=np.float32) / detected_rate
    stress_time = np.linspace(0.0, max(duration, 1e-3), len(levels))

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(8, 6),
        sharex=False,
        gridspec_kw={"height_ratios": (1.15, 1)},
    )
    fig.patch.set_facecolor(BACKGROUND)

    try:
        # Снижаем число точек только для отрисовки длинных записей, чтобы PNG
        # не становился чрезмерно тяжёлым.
        max_plot_samples = 80_000
        stride = max(1, len(audio_array) // max_plot_samples)
        ax1.plot(
            time[::stride],
            audio_array[::stride],
            color="#4ecdc4",
            linewidth=0.7,
            alpha=0.85,
        )
        ax1.set_title("Волна голоса", color="white", loc="left")
        ax1.set_ylabel("Амплитуда", color="white")
        ax1.set_ylim(-1.05, 1.05)
        ax1.set_facecolor(BACKGROUND)

        ax2.plot(
            stress_time,
            levels,
            color="#ff6b6b",
            linewidth=2,
            marker="o" if len(levels) <= 20 else None,
            markersize=3,
        )
        ax2.fill_between(stress_time, 0, levels, color="#ff6b6b", alpha=0.3)
        ax2.set_title("Динамика стресса", color="white", loc="left")
        ax2.set_xlabel("Время (с)", color="white")
        ax2.set_ylabel("Уровень (%)", color="white")
        ax2.set_ylim(0, 100)
        ax2.set_xlim(0, max(duration, 1e-3))
        ax2.set_facecolor(BACKGROUND)

        for axis in (ax1, ax2):
            axis.tick_params(colors="white")
            for spine in axis.spines.values():
                spine.set_color("#4a4a6a")
            axis.grid(alpha=0.15, color="white")

        fig.tight_layout()
        fig.savefig(
            output,
            format="png",
            dpi=130,
            facecolor=fig.get_facecolor(),
            bbox_inches="tight",
        )
    finally:
        plt.close(fig)

    return str(output)


def _make_test_wav(duration: float = 3.0, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Создаёт короткий WAV для локальной проверки без внешних файлов."""
    t = np.arange(int(duration * sample_rate), dtype=np.float32) / sample_rate
    signal = 0.35 * np.sin(2 * np.pi * 180 * t)
    pcm = np.clip(signal * 32767, -32768, 32767).astype("<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return output.getvalue()


if __name__ == "__main__":
    test_path = draw_stress_waveform(
        _make_test_wav(),
        [18, 24, 31, 42, 38, 55, 49, 64, 58, 46],
        output_path="stress_waveform.png",
    )
    print(test_path)