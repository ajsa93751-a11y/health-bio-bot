#!/usr/bin/env python3
# Fine-tune a multilingual Wav2Vec2 CTC model on the Kumyk gold dataset.
#
# Google Colab quick start:
# 1. Upload this script, the filled CSV, and every referenced audio file to
#    Google Drive (for example, keep them in MyDrive/kumyk_dataset/).
# 2. In a Colab cell, install dependencies and mount Drive:
#    %pip install "transformers>=4.46,<5" "accelerate>=1.0" "jiwer>=4.0"
#    !apt-get -qq update && apt-get -qq install -y ffmpeg
#    from google.colab import drive
#    drive.mount("/content/drive")
# 3. Validate paths and audio first, then start training. Adjust example paths:
#    !python /content/drive/MyDrive/kumyk_dataset/train_model.py --validate-only \
#        --csv /content/drive/MyDrive/kumyk_dataset/audio_dataset.csv \
#        --audio-dir /content/drive/MyDrive/kumyk_dataset
#    !python /content/drive/MyDrive/kumyk_dataset/train_model.py \
#        --csv /content/drive/MyDrive/kumyk_dataset/audio_dataset.csv \
#        --audio-dir /content/drive/MyDrive/kumyk_dataset \
#        --output-dir /content/drive/MyDrive/kumyk_dataset/model-output
#
# The CSV must contain file_name, transcription, and translation columns.
# Only transcription is used for ASR training; translation is intentionally ignored.

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = SCRIPT_DIR / "dataset_gold" / "audio_dataset.csv"
DEFAULT_AUDIO_DIR = SCRIPT_DIR / "dataset_gold"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "generated-artifacts" / "kumyk-wav2vec2"
SAMPLE_RATE = 16_000
RECOMMENDED_MINIMUM_EXAMPLES = 50


class DatasetValidationError(ValueError):
    """Raised when the CSV/audio pair cannot be used safely for training."""


@dataclass(frozen=True)
class AudioRecord:
    file_name: str
    audio_path: Path
    transcription: str


def normalize_transcription(text: str) -> str:
    """Normalize Unicode and whitespace without rewriting the words."""
    text = unicodedata.normalize("NFC", text).strip()
    return re.sub(r"\s+", " ", text)


def _resolve_audio_path(audio_dir: Path, file_name: str) -> Path:
    relative_path = Path(file_name.replace("\\", "/"))
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise DatasetValidationError(
            f"Имя файла должно указывать внутрь папки с аудио: {file_name!r}"
        )

    root = audio_dir.expanduser().resolve()
    resolved = (root / relative_path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise DatasetValidationError(
            f"Путь выходит за пределы папки с аудио: {file_name!r}"
        ) from exc
    return resolved


def read_manifest(csv_path: Path, audio_dir: Path) -> tuple[list[AudioRecord], int]:
    """Load valid rows, skipping blank transcriptions and reporting bad paths."""
    csv_path = csv_path.expanduser().resolve()
    audio_dir = audio_dir.expanduser().resolve()
    if not csv_path.is_file():
        raise DatasetValidationError(f"CSV-файл не найден: {csv_path}")
    if not audio_dir.is_dir():
        raise DatasetValidationError(f"Папка с аудио не найдена: {audio_dir}")

    records: list[AudioRecord] = []
    problems: list[str] = []
    blank_transcriptions = 0
    seen_audio: set[Path] = set()

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if not reader.fieldnames:
                raise DatasetValidationError("CSV-файл пустой или не содержит заголовка.")
            reader.fieldnames = [name.strip() if name else "" for name in reader.fieldnames]
            required_columns = {"file_name", "transcription", "translation"}
            missing_columns = sorted(required_columns - set(reader.fieldnames))
            if missing_columns:
                raise DatasetValidationError(
                    "В CSV отсутствуют обязательные колонки: "
                    + ", ".join(missing_columns)
                )

            for line_number, row in enumerate(reader, start=2):
                normalized_row = {
                    (key.strip() if key else ""): value
                    for key, value in row.items()
                }
                file_name = (normalized_row.get("file_name") or "").strip()
                transcription = normalize_transcription(
                    normalized_row.get("transcription") or ""
                )

                if not file_name:
                    problems.append(f"строка {line_number}: пустое поле file_name")
                    continue

                try:
                    audio_path = _resolve_audio_path(audio_dir, file_name)
                except DatasetValidationError as exc:
                    problems.append(f"строка {line_number}: {exc}")
                    continue

                if not audio_path.is_file():
                    problems.append(
                        f"строка {line_number}: аудиофайл не найден: {audio_path}"
                    )
                    continue
                if audio_path in seen_audio:
                    problems.append(
                        f"строка {line_number}: файл повторяется в таблице: {file_name}"
                    )
                    continue
                seen_audio.add(audio_path)

                if not transcription:
                    blank_transcriptions += 1
                    continue

                records.append(
                    AudioRecord(
                        file_name=file_name,
                        audio_path=audio_path,
                        transcription=transcription,
                    )
                )
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            "CSV должен быть сохранён в кодировке UTF-8."
        ) from exc
    except csv.Error as exc:
        raise DatasetValidationError(f"Не удалось прочитать CSV: {exc}") from exc

    if problems:
        preview = "\n".join(f"- {problem}" for problem in problems[:20])
        extra = (
            f"\n... ещё ошибок: {len(problems) - 20}"
            if len(problems) > 20
            else ""
        )
        raise DatasetValidationError(
            f"Обнаружены проблемы в манифесте ({len(problems)}):\n{preview}{extra}"
        )

    if blank_transcriptions:
        print(
            f"Пропущено строк без transcription: {blank_transcriptions}. "
            "Заполните их в CSV, чтобы включить эти записи в обучение.",
            file=sys.stderr,
        )
    if not records:
        raise DatasetValidationError(
            "Нет обучающих строк с заполненным transcription. "
            "В проектной таблице сейчас пустые тексты; используйте заполненный CSV "
            "или внесите транскрипции в dataset_gold/audio_dataset.csv."
        )

    return records, blank_transcriptions


def _find_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise DatasetValidationError(
            "Не найден ffmpeg. Установите ffmpeg (в Google Colab: "
            "`!apt-get -qq install -y ffmpeg`) и запустите снова."
        )
    return ffmpeg


def _probe_duration(audio_path: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        return None
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def decode_audio(
    audio_path: Path, *, max_audio_seconds: float, ffmpeg: str
) -> Any:
    """Decode an audio file as mono float32 at 16 kHz using ffmpeg."""
    duration = _probe_duration(audio_path)
    if duration is not None and duration > max_audio_seconds:
        raise DatasetValidationError(
            f"{audio_path.name}: длительность {duration:.1f} с превышает "
            f"лимит {max_audio_seconds:.1f} с. Укажите больший --max-audio-seconds "
            "или подготовьте более короткие фрагменты."
        )

    try:
        result = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "pipe:1",
            ],
            check=False,
            capture_output=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired as exc:
        raise DatasetValidationError(
            f"Тайм-аут при декодировании аудио: {audio_path.name}"
        ) from exc
    if result.returncode != 0:
        reason = result.stderr.decode("utf-8", errors="replace")[-600:].strip()
        raise DatasetValidationError(
            f"Не удалось прочитать аудио {audio_path.name}: {reason or 'ошибка ffmpeg'}"
        )

    try:
        import numpy as np
    except ImportError as exc:
        raise DatasetValidationError(
            "Для подготовки аудио установите NumPy: `pip install numpy`."
        ) from exc

    audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise DatasetValidationError(f"Аудиофайл пустой: {audio_path.name}")
    actual_duration = audio.size / SAMPLE_RATE
    if actual_duration > max_audio_seconds:
        raise DatasetValidationError(
            f"{audio_path.name}: длительность {actual_duration:.1f} с превышает "
            f"лимит {max_audio_seconds:.1f} с."
        )
    return audio


def validate_dataset(
    records: list[AudioRecord], *, max_audio_seconds: float
) -> list[float]:
    """Decode all files once, so validation also catches corrupt audio."""
    ffmpeg = _find_ffmpeg()
    durations: list[float] = []
    failures: list[str] = []
    for index, record in enumerate(records, start=1):
        try:
            audio = decode_audio(
                record.audio_path,
                max_audio_seconds=max_audio_seconds,
                ffmpeg=ffmpeg,
            )
            durations.append(len(audio) / SAMPLE_RATE)
            print(f"[{index}/{len(records)}] OK  {record.file_name}")
        except DatasetValidationError as exc:
            failures.append(str(exc))

    if failures:
        raise DatasetValidationError(
            "Не удалось проверить часть аудиофайлов:\n"
            + "\n".join(f"- {failure}" for failure in failures)
        )
    return durations


def split_records(
    records: list[AudioRecord], *, validation_ratio: float, seed: int
) -> tuple[list[AudioRecord], list[AudioRecord]]:
    """Keep a small held-out set when at least five labeled clips are available."""
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < 5:
        print(
            "Предупреждение: меньше 5 размеченных записей — проверочная часть "
            "не выделяется, WER не будет рассчитан.",
            file=sys.stderr,
        )
        return shuffled, []

    validation_count = max(2, round(len(shuffled) * validation_ratio))
    validation_count = min(validation_count, len(shuffled) - 2)
    return shuffled[validation_count:], shuffled[:validation_count]


def _build_processor(
    records: list[AudioRecord], output_dir: Path
) -> Any:
    try:
        from transformers import (
            Wav2Vec2CTCTokenizer,
            Wav2Vec2FeatureExtractor,
            Wav2Vec2Processor,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Не установлены Transformers. В Google Colab выполните "
            '`%pip install "transformers>=4.46,<5" "accelerate>=1.0" jiwer`.'
        ) from exc

    alphabet: set[str] = {"|"}
    for record in records:
        for char in record.transcription.lower():
            alphabet.add("|" if char.isspace() else char)

    vocab = {char: index for index, char in enumerate(sorted(alphabet))}
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)
    tokenizer_dir = output_dir / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = tokenizer_dir / "vocab.json"
    vocab_path.write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_path),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        do_lower_case=False,
    )
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=SAMPLE_RATE,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )
    return Wav2Vec2Processor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
    )


def _prepare_examples(
    records: list[AudioRecord], processor: Any, *, max_audio_seconds: float
) -> list[dict[str, Any]]:
    ffmpeg = _find_ffmpeg()
    examples: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        try:
            audio = decode_audio(
                record.audio_path,
                max_audio_seconds=max_audio_seconds,
                ffmpeg=ffmpeg,
            )
        except DatasetValidationError as exc:
            raise DatasetValidationError(
                f"Ошибка подготовки строки {record.file_name}: {exc}"
            ) from exc

        input_values = processor.feature_extractor(
            audio,
            sampling_rate=SAMPLE_RATE,
        ).input_values[0]
        labels = processor.tokenizer(
            record.transcription.lower(),
            add_special_tokens=False,
        ).input_ids
        if not labels:
            raise DatasetValidationError(
                f"Для {record.file_name} не удалось сформировать текстовые метки."
            )
        examples.append({"input_values": input_values, "labels": labels})
        print(f"Подготовлено [{index}/{len(records)}]: {record.file_name}")
    return examples


def _load_training_libraries() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import numpy as np
        import torch
        import jiwer
        from transformers import Trainer, TrainingArguments, Wav2Vec2ForCTC
    except ImportError as exc:
        raise RuntimeError(
            "Для обучения нужны PyTorch, Transformers, Accelerate и jiwer. "
            "В Google Colab выполните `%pip install "
            '"transformers>=4.46,<5" "accelerate>=1.0" "jiwer>=4.0"`.'
        ) from exc
    return np, torch, jiwer, Trainer, (TrainingArguments, Wav2Vec2ForCTC)


def train(args: argparse.Namespace, records: list[AudioRecord]) -> None:
    np, torch, jiwer, Trainer, trainer_types = _load_training_libraries()
    TrainingArguments, Wav2Vec2ForCTC = trainer_types

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    else:
        print(
            "Предупреждение: GPU не обнаружен; обучение Wav2Vec2 на CPU будет "
            "медленным. В Colab выберите Среда выполнения → Сменить тип среды "
            "выполнения → GPU.",
            file=sys.stderr,
        )

    if len(records) < RECOMMENDED_MINIMUM_EXAMPLES:
        print(
            f"Предупреждение: найдено {len(records)} размеченных записей. "
            f"Для более надёжного обучения и проверки желательно иметь хотя бы "
            f"{RECOMMENDED_MINIMUM_EXAMPLES} разнообразных примеров. Текущий "
            "результат может переобучиться и не доказывает качество на новых голосах.",
            file=sys.stderr,
        )

    train_records, validation_records = split_records(
        records,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    processor = _build_processor(records, output_dir)

    print(f"Загружается базовая модель: {args.model_name}")
    model = Wav2Vec2ForCTC.from_pretrained(
        args.model_name,
        vocab_size=len(processor.tokenizer),
        pad_token_id=processor.tokenizer.pad_token_id,
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,
        ignore_mismatched_sizes=True,
    )
    model.config.vocab_size = len(processor.tokenizer)
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.ctc_zero_infinity = True
    if args.freeze_feature_encoder:
        model.freeze_feature_encoder()

    train_examples = _prepare_examples(
        train_records, processor, max_audio_seconds=args.max_audio_seconds
    )
    validation_examples = (
        _prepare_examples(
            validation_records,
            processor,
            max_audio_seconds=args.max_audio_seconds,
        )
        if validation_records
        else []
    )

    class SpeechDataset(torch.utils.data.Dataset):
        def __init__(self, examples: list[dict[str, Any]]) -> None:
            self.examples = examples

        def __len__(self) -> int:
            return len(self.examples)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return self.examples[index]

    class CTCDataCollator:
        def __init__(self, processor: Any) -> None:
            self.processor = processor

        def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
            audio_features = [
                {"input_values": feature["input_values"]} for feature in features
            ]
            label_features = [
                {"input_ids": feature["labels"]} for feature in features
            ]
            batch = self.processor.feature_extractor.pad(
                audio_features,
                padding=True,
                return_tensors="pt",
            )
            labels_batch = self.processor.tokenizer.pad(
                label_features,
                padding=True,
                return_tensors="pt",
            )
            batch["labels"] = labels_batch["input_ids"].masked_fill(
                labels_batch["attention_mask"].ne(1), -100
            )
            return batch

    def compute_metrics(prediction: Any) -> dict[str, float]:
        logits = prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        predicted_ids = np.argmax(logits, axis=-1)
        label_ids = prediction.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hypotheses = processor.batch_decode(predicted_ids)
        references = processor.batch_decode(label_ids, group_tokens=False)

        def normalize_for_wer(text: str) -> str:
            text = unicodedata.normalize("NFC", text.lower())
            text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
            return re.sub(r"\s+", " ", text).strip()

        return {
            "wer": float(
                jiwer.wer(
                    [normalize_for_wer(text) for text in references],
                    [normalize_for_wer(text) for text in hypotheses],
                )
            )
        }

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        warmup_ratio=0.1,
        eval_strategy="epoch" if validation_examples else "no",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_total_limit=2,
        load_best_model_at_end=bool(validation_examples),
        metric_for_best_model="wer" if validation_examples else None,
        greater_is_better=False if validation_examples else None,
        fp16=args.fp16 and torch.cuda.is_available(),
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=SpeechDataset(train_examples),
        eval_dataset=SpeechDataset(validation_examples)
        if validation_examples
        else None,
        data_collator=CTCDataCollator(processor),
        compute_metrics=compute_metrics if validation_examples else None,
        processing_class=processor,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))
    trainer.save_state()

    final_metrics = (
        trainer.evaluate()
        if validation_examples
        else {"eval_wer": None, "note": "Проверочная выборка не сформирована."}
    )
    metadata = {
        "base_model": args.model_name,
        "sample_rate_hz": SAMPLE_RATE,
        "training_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "training_args": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
        },
        "final_metrics": final_metrics,
        "warning": (
            "A small dataset can overfit; evaluation metrics from a few clips "
            "are not a reliable estimate of performance on unseen speakers."
        ),
    }
    (output_dir / "training_info.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"Модель, токенизатор и метаданные сохранены: {output_dir}")
    if validation_examples:
        print(f"Метрики на проверочной части: {final_metrics}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Дообучение мультиязычной Wav2Vec2 CTC на размеченной речи."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"CSV-манифест (по умолчанию: {DEFAULT_CSV})",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=DEFAULT_AUDIO_DIR,
        help=f"Папка с аудиофайлами (по умолчанию: {DEFAULT_AUDIO_DIR})",
    )
    parser.add_argument(
        "--model-name",
        default="facebook/wav2vec2-large-xlsr-53",
        help="Базовая multilingual Wav2Vec2-модель из Hugging Face.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Куда сохранять модель (по умолчанию: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--epochs", type=float, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--max-audio-seconds", type=float, default=60)
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Использовать смешанную точность на GPU (по умолчанию включено).",
    )
    parser.add_argument(
        "--freeze-feature-encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Заморозить акустический feature encoder для небольшого набора данных.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Путь к checkpoint для продолжения прерванного обучения.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Проверить CSV и декодирование аудио, не загружая модель.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.epochs <= 0:
        parser.error("--epochs должно быть больше нуля")
    if args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        parser.error("Размер batch и накопление градиента должны быть не меньше 1")
    if not 0 < args.validation_ratio < 0.5:
        parser.error("--validation-ratio должен быть между 0 и 0.5")
    if args.max_audio_seconds <= 0:
        parser.error("--max-audio-seconds должен быть больше нуля")
    if args.logging_steps < 1:
        parser.error("--logging-steps должен быть не меньше 1")

    try:
        records, skipped = read_manifest(args.csv, args.audio_dir)
        print(
            f"В таблице найдено обучающих записей: {len(records)}"
            + (f"; пропущено пустых транскрипций: {skipped}" if skipped else "")
        )
        if args.validate_only:
            durations = validate_dataset(
                records,
                max_audio_seconds=args.max_audio_seconds,
            )
            average_duration = sum(durations) / len(durations)
            print(
                f"Проверка пройдена: {len(records)} аудио декодированы в mono "
                f"{SAMPLE_RATE} Hz; средняя длительность {average_duration:.2f} с."
            )
            return 0

        train(args, records)
        return 0
    except (DatasetValidationError, RuntimeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
