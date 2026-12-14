"""Круговая визуализация стресса, энергии и утомляемости."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


BACKGROUND = "#1a1a2e"
TRACK = "#3d3d5c"


def _validate_values(values: Sequence[float]) -> list[float]:
    if len(values) != 3:
        raise ValueError("Нужно передать ровно три значения: stress, energy, fatigue")

    cleaned: list[float] = []
    for value in values:
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError("Значения не могут быть NaN или бесконечностью")
        cleaned.append(float(np.clip(numeric, 0.0, 100.0)))
    return cleaned


def draw_stress_circle(
    stress: float,
    energy: float,
    fatigue: float,
    output_path: str | Path = "stress_circles.png",
) -> str:
    """Сохраняет PNG с тремя кольцевыми индикаторами.

    Значения принимаются в процентах и автоматически ограничиваются диапазоном
    от 0 до 100, чтобы некорректный вход не ломал геометрию графика.
    """
    values = _validate_values((stress, energy, fatigue))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    colors = ("#ff6b6b", "#4ecdc4", "#ffe66d")
    labels = ("Стресс", "Энергия", "Утомляемость")
    positions = ((0.2, 0.56), (0.5, 0.56), (0.8, 0.56))

    fig, ax = plt.subplots(figsize=(6, 6), dpi=130)
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    try:
        for (x, y), color, label, value in zip(
            positions, colors, labels, values
        ):
            radius = 0.145
            ring_width = 0.035

            ax.add_patch(
                patches.Circle(
                    (x, y),
                    radius,
                    facecolor="none",
                    edgecolor=TRACK,
                    linewidth=ring_width * 220,
                )
            )

            if value > 0:
                angle = 360.0 * value / 100.0
                # Заполнение идёт по часовой стрелке от верхней точки.
                ax.add_patch(
                    patches.Wedge(
                        (x, y),
                        radius,
                        theta1=90.0 - angle,
                        theta2=90.0,
                        width=ring_width,
                        facecolor=color,
                        edgecolor="none",
                    )
                )

            ax.text(
                x,
                y,
                f"{value:.0f}%",
                color="white",
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
            )
            ax.text(
                x,
                y - 0.24,
                label,
                color="white",
                ha="center",
                va="center",
                fontsize=10,
            )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.16, 0.85)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.tight_layout(pad=0.5)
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


if __name__ == "__main__":
    print(draw_stress_circle(57, 68, 43))