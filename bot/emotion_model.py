"""Локальная CNN-LSTM модель эмоций для голосовых сообщений.

Модель обучается на CREMA-D через tensorflow-datasets и принимает
моно-аудио 16 kHz, нормализованное до 3 секунд и 40 MFCC-признаков.
TensorFlow импортируется лениво, чтобы отсутствие обученной модели
не мешало запуску Telegram-бота.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import librosa
import numpy as np

SAMPLE_RATE = 16_000
CLIP_SAMPLES = SAMPLE_RATE * 3
N_MFCC = 40
MFCC_FRAMES = 100

EMOTION_LABELS = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
)
EMOTION_LABELS_RU = {
    "neutral": "нейтральная",
    "happy": "радость",
    "sad": "грусть",
    "angry": "гнев",
    "fear": "страх",
    "disgust": "отвращение",
}
MODEL_PATH = Path(__file__).with_name("emotion_model.h5")

_model_lock = threading.Lock()
_cached_model: Any | None = None
_cached_model_path: Path | None = None


def create_emotion_model(input_shape: tuple[int, int, int] = (40, 100, 1)):
    """Создаёт CNN-LSTM классификатор шести эмоций."""
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Reshape((-1, 128)),
            tf.keras.layers.LSTM(64, return_sequences=True),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(len(EMOTION_LABELS), activation="softmax"),
        ],
        name="crema_d_emotion_cnn_lstm",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _fix_audio_length(audio: np.ndarray) -> np.ndarray:
    """Обрезает или дополняет аудио до ровно трёх секунд."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size > CLIP_SAMPLES:
        start = (audio.size - CLIP_SAMPLES) // 2
        audio = audio[start:start + CLIP_SAMPLES]
    elif audio.size < CLIP_SAMPLES:
        audio = np.pad(audio, (0, CLIP_SAMPLES - audio.size))
    return audio


def audio_to_mfcc(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Преобразует waveform в нормализованный тензор формы (40, 100, 1)."""
    audio = _fix_audio_length(audio)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.5:
        audio = audio / 32768.0
    if np.max(np.abs(audio)) > 1e-6:
        audio = librosa.util.normalize(audio)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=1024,
        hop_length=480,
        win_length=1024,
    )
    if mfcc.shape[1] < MFCC_FRAMES:
        mfcc = np.pad(mfcc, ((0, 0), (0, MFCC_FRAMES - mfcc.shape[1])))
    elif mfcc.shape[1] > MFCC_FRAMES:
        start = (mfcc.shape[1] - MFCC_FRAMES) // 2
        mfcc = mfcc[:, start:start + MFCC_FRAMES]

    mean = np.mean(mfcc, axis=1, keepdims=True)
    std = np.std(mfcc, axis=1, keepdims=True)
    mfcc = (mfcc - mean) / np.maximum(std, 1e-6)
    return mfcc.astype(np.float32)[..., np.newaxis]


def audio_file_to_mfcc(audio_path: str | Path) -> np.ndarray:
    """Загружает аудиофайл и возвращает MFCC-тензор модели."""
    audio, sample_rate = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    return audio_to_mfcc(audio, sample_rate)


def load_emotion_model(model_path: str | Path = MODEL_PATH):
    """Загружает H5-модель один раз; возвращает None до обучения."""
    global _cached_model, _cached_model_path
    path = Path(model_path)
    if not path.exists():
        return None
    with _model_lock:
        if _cached_model is None or _cached_model_path != path:
            import tensorflow as tf

            _cached_model = tf.keras.models.load_model(path, compile=False)
            _cached_model_path = path
    return _cached_model


def predict_emotion(
    audio_path: str | Path,
    model_path: str | Path = MODEL_PATH,
) -> dict[str, Any]:
    """Возвращает эмоцию, confidence и вероятности по WAV/аудиофайлу."""
    model = load_emotion_model(model_path)
    if model is None:
        return {
            "available": False,
            "emotion": None,
            "emotion_ru": None,
            "confidence": None,
            "probabilities": {},
            "reason": "emotion_model_not_trained",
        }

    features = audio_file_to_mfcc(audio_path)
    with _model_lock:
        probabilities = np.asarray(model.predict(features[np.newaxis, ...], verbose=0)[0])
    index = int(np.argmax(probabilities))
    emotion = EMOTION_LABELS[index]
    return {
        "available": True,
        "emotion": emotion,
        "emotion_ru": EMOTION_LABELS_RU[emotion],
        "confidence": round(float(probabilities[index]) * 100, 1),
        "probabilities": {
            label: round(float(probabilities[i]) * 100, 2)
            for i, label in enumerate(EMOTION_LABELS)
        },
    }


def canonicalize_label(label: str) -> str:
    """Приводит имя класса TFDS к порядку классов модели."""
    normalized = label.strip().lower()
    aliases = {
        "ang": "angry",
        "anger": "angry",
        "dis": "disgust",
        "joy": "happy",
        "happiness": "happy",
        "hap": "happy",
        "sadness": "sad",
        "sad": "sad",
        "neu": "neutral",
        "neutrality": "neutral",
        "fea": "fear",
        "fearful": "fear",
        "fear": "fear",
        "dislike": "disgust",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in EMOTION_LABELS:
        raise ValueError(f"Unknown CREMA-D emotion label: {label!r}")
    return normalized