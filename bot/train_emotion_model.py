"""Обучение CNN-LSTM модели эмоций на CREMA-D.

Запуск из корня проекта:
    python bot/train_emotion_model.py --epochs 15 --batch-size 32

CREMA-D распространяется с условиями лицензии датасета. TFDS скачает его
автоматически, если зеркало доступно; при необходимости передайте
--data-dir с каталогом TFDS.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Iterator

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from emotion_model import (
    EMOTION_LABELS,
    MODEL_PATH,
    SAMPLE_RATE,
    audio_to_mfcc,
    canonicalize_label,
    create_emotion_model,
)

logger = logging.getLogger("train_emotion_model")


def _normalise_dataset_audio(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.5:
        audio = audio / 32768.0
    return audio


def _feature_generator(
    dataset: tf.data.Dataset,
    label_names: list[str],
) -> Iterator[tuple[np.ndarray, np.int32]]:
    for example in dataset.as_numpy_iterator():
        audio = _normalise_dataset_audio(example["audio"])
        raw_label = label_names[int(example["label"])]
        label = EMOTION_LABELS.index(canonicalize_label(raw_label))
        yield audio_to_mfcc(audio, SAMPLE_RATE), np.int32(label)


def build_datasets(
    data_dir: str | None,
    batch_size: int,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, int, int, int]:
    """Загружает CREMA-D и создаёт фиксированные 80/20 train/validation split."""
    dataset, info = tfds.load(
        "crema_d",
        split="train",
        as_supervised=False,
        with_info=True,
        shuffle_files=False,
        data_dir=data_dir,
        download=True,
    )
    total = int(info.splits["train"].num_examples)
    if total < 10:
        raise RuntimeError(f"CREMA-D содержит неожиданное число примеров: {total}")

    label_names = list(info.features["label"].names)
    shuffled = dataset.shuffle(
        buffer_size=total,
        seed=seed,
        reshuffle_each_iteration=False,
    )
    train_count = int(total * 0.8)
    train_raw = shuffled.take(train_count)
    validation_raw = shuffled.skip(train_count)
    signature = (
        tf.TensorSpec(shape=(40, 100, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )

    train_ds = tf.data.Dataset.from_generator(
        lambda: _feature_generator(train_raw, label_names),
        output_signature=signature,
    ).repeat().batch(batch_size).prefetch(tf.data.AUTOTUNE)
    validation_ds = tf.data.Dataset.from_generator(
        lambda: _feature_generator(validation_raw, label_names),
        output_signature=signature,
    ).repeat().batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return train_ds, validation_ds, total, train_count, total - train_count


def train(
    data_dir: str | None = None,
    model_path: str | Path = MODEL_PATH,
    epochs: int = 15,
    batch_size: int = 32,
) -> dict[str, float | int | str]:
    train_ds, validation_ds, total, train_count, validation_count = build_datasets(
        data_dir, batch_size
    )
    model = create_emotion_model()
    model.summary()
    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=epochs,
        steps_per_epoch=math.ceil(train_count / batch_size),
        validation_steps=math.ceil(validation_count / batch_size),
        shuffle=False,
        verbose=1,
    )
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    final = {
        "dataset": "CREMA-D",
        "examples": total,
        "epochs": epochs,
        "batch_size": batch_size,
        "model_path": str(model_path),
        "val_accuracy": float(history.history["val_accuracy"][-1]),
        "val_loss": float(history.history["val_loss"][-1]),
    }
    meta_path = model_path.with_suffix(".json")
    meta_path.write_text(
        json.dumps(
            {
                **final,
                "labels": list(EMOTION_LABELS),
                "labels_ru": {
                    "neutral": "нейтральная",
                    "happy": "радость",
                    "sad": "грусть",
                    "angry": "гнев",
                    "fear": "страх",
                    "disgust": "отвращение",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Model saved to %s; metadata saved to %s", model_path, meta_path)
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CREMA-D emotion CNN-LSTM")
    parser.add_argument("--data-dir", default=None, help="TFDS data directory")
    parser.add_argument("--model-path", default=str(MODEL_PATH))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = train(
        data_dir=args.data_dir,
        model_path=args.model_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()