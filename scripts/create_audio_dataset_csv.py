#!/usr/bin/env python3
"""Create or refresh a blank transcription/translation CSV for dataset_gold audio."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


AUDIO_EXTENSIONS = {
    ".aac",
    ".flac",
    ".m4a",
    ".mp3",
    ".ogg",
    ".opus",
    ".wav",
}
CSV_COLUMNS = ("file_name", "transcription", "translation")


def read_existing_labels(csv_path: Path) -> dict[str, dict[str, str]]:
    """Keep any labels already entered when the CSV is regenerated."""
    if not csv_path.is_file():
        return {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        return {
            row["file_name"]: {
                "transcription": row.get("transcription", ""),
                "translation": row.get("translation", ""),
            }
            for row in csv.DictReader(csv_file)
            if row.get("file_name")
        }


def create_audio_dataset_csv(dataset_dir: Path) -> tuple[Path, int]:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dataset_dir / "audio_dataset.csv"
    existing_labels = read_existing_labels(csv_path)
    audio_files = sorted(
        (
            path
            for path in dataset_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
        ),
        key=lambda path: path.relative_to(dataset_dir).as_posix().casefold(),
    )

    # UTF-8 with BOM opens cleanly in common spreadsheet programs.
    with csv_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for audio_file in audio_files:
            file_name = audio_file.relative_to(dataset_dir).as_posix()
            labels = existing_labels.get(
                file_name, {"transcription": "", "translation": ""}
            )
            writer.writerow(
                {
                    "file_name": file_name,
                    "transcription": labels["transcription"],
                    "translation": labels["translation"],
                }
            )

    return csv_path, len(audio_files)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Create dataset_gold/audio_dataset.csv from audio files."
    )
    parser.add_argument(
        "--directory",
        type=Path,
        default=project_root / "dataset_gold",
        help="Folder to scan and where audio_dataset.csv will be written.",
    )
    args = parser.parse_args()

    dataset_dir = args.directory.expanduser().resolve()
    csv_path, file_count = create_audio_dataset_csv(dataset_dir)
    print(f"CSV created: {csv_path}")
    print(f"Audio files found: {file_count}")
    if file_count == 0:
        print(
            f"No supported audio files found in {dataset_dir}. "
            "Add .ogg, .m4a, .mp3, .wav, .flac, .aac, or .opus files and run again."
        )


if __name__ == "__main__":
    main()
