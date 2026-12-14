"""
VocalHealthAnalyzer — Multi-stage Verification System (5 filters)

Filter 1: Audio Quality (SNR / duration gate)
Filter 2: HNR differential — inflammation vs stress
Filter 3: Neurological — Parkinson's (4-8 Hz rhythmic) vs fatigue (chaotic)
Filter 4: Triage questionnaire — user_triage dict adjusts weights
Filter 5: Longitudinal control — critical markers confirmed only after 3+ sessions / 7 days
"""

import json
import time
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.io import wavfile
from scipy.signal import find_peaks

# ── Thresholds ──────────────────────────────────────────────────────────────
SNR_THRESHOLD_DB = 10.0          # below → reject recording
FLATNESS_THRESHOLD = 0.35        # above → too noisy
HNR_INFLAMMATION_DB = 15.0       # below → physical inflammation, block stress
PARKINSON_BAND_RATIO = 0.35      # 4-8 Hz power share threshold (used for mild/chaotic labeling)
PARKINSON_PEAK_DOMINANCE = 0.50  # single-peak dominance threshold (descriptive only)

# ── Feature #1: Amplitude decay (RMS energy) — hypokinetic dysarthria marker ──
# Речь пациентов с гипокинетической дизартрией (частый спутник Паркинсона) угасает
# к концу фразы/записи: громкость плавно и стабильно падает почти до шёпота.
AMPLITUDE_DECAY_FRAME_MS = 50        # окно RMS-анализа, мс
AMPLITUDE_DECAY_SILENCE_RATIO = 0.05  # отсекаем кадры тише 5% от максимума (тишина)
AMPLITUDE_DECAY_MIN_FRAMES = 30      # минимум кадров для статистически значимого расчёта
AMPLITUDE_DECAY_SLOPE_THRESHOLD = -1e-5  # наклон тренда громкости должен быть отрицательным
AMPLITUDE_DECAY_END_TO_START_RATIO = 0.65  # конец записи тише начала более чем на 35%

# ── Feature #2: Pitch monotonicity — «деревянная» речь Паркинсона ──
# У здорового человека при рассказе стандартное отклонение F0 > 20-30 Гц.
# При гипокинетической дизартрии SD F0 падает ниже 15 Гц — речь как у робота.
PITCH_MONOTONICITY_STD_THRESHOLD = 15.0   # Гц — ниже → монотонность
PITCH_MONOTONICITY_MIN_VOICED = 50        # минимум voiced-кадров для надёжного расчёта
PARKINSON_REFERENCE_FILES = (
    "pd_reference_stats.json",
    "hc_reference_stats.json",
)
PARKINSON_REFERENCE_FEATURES = {
    "pitch_std_hz": "f0_std",
    "voiced_fraction": "voiced_fraction",
}

# ── Feature #3: Diadochokinesis (DDK) — «па-па-па» артикуляционный тест ──
# Норма: ~5-7 слогов/сек (IOI 143–200 мс), ритмичность CV < 0.20.
# При Паркинсоне: замедление (IOI > 250 мс) и/или нарушение ритма (CV > 0.25).
DDK_FRAME_MS = 10               # окно RMS-огибающей, мс
DDK_PEAK_HEIGHT = 0.30          # минимальная высота пика слога (от нормированного максимума)
DDK_MIN_PEAK_DISTANCE_MS = 80   # минимальное расстояние между пиками слогов, мс
DDK_MIN_PEAKS = 5               # меньше 5 пиков → запись неинформативна
DDK_SLOW_IOI_MS = 250.0         # медленная артикуляция — IOI выше нормы
DDK_IRREGULAR_CV = 0.25         # нерегулярность ритма — коэф. вариации IOI

# ── Age-group-aware rational tremor threshold (FFT peak amplitude vs mean spectral noise) ──
# Iron Lock #1: users under 46 are hard-blocked — Parkinson's screening does not apply.
# Groups without an entry here (age_under_30, age_30_45) are treated as blocked.
AGE_GROUP_TREMOR_THRESHOLDS: dict[str, float] = {
    "age_46_60":   4.5,  # stricter — needs a strong peak to rule out false alarms
    "age_over_60": 3.0,  # more sensitive — a 3x-over-noise peak is enough to flag
}


@lru_cache(maxsize=1)
def _load_parkinson_reference_ranges() -> dict[str, tuple[float, float]]:
    """Load observed ranges from the existing sustained-vowel PD/HC references."""
    reference_ranges: dict[str, list[float]] = {
        feature: [] for feature in PARKINSON_REFERENCE_FEATURES
    }
    reference_dir = Path(__file__).resolve().parent

    try:
        for filename in PARKINSON_REFERENCE_FILES:
            with (reference_dir / filename).open(encoding="utf-8") as reference_file:
                reference = json.load(reference_file)
            features = reference["features"]

            for feature, reference_key in PARKINSON_REFERENCE_FEATURES.items():
                bounds = features[reference_key]
                reference_ranges[feature].extend(
                    [float(bounds["min"]), float(bounds["max"])]
                )
    except (OSError, ValueError, KeyError, TypeError):
        return {}

    if any(not bounds for bounds in reference_ranges.values()):
        return {}
    return {
        feature: (min(bounds), max(bounds))
        for feature, bounds in reference_ranges.items()
    }


def _parkinson_reference_range_issue(pitch_metrics: dict) -> dict | None:
    """Return a metric outside the available reference envelope, if any."""
    if pitch_metrics.get("reason") in {
        "insufficient_voiced_frames",
        "analysis_error",
    }:
        return {"feature": "audio_quality"}

    reference_ranges = _load_parkinson_reference_ranges()
    if not reference_ranges:
        return {"feature": "reference_data"}

    for feature in PARKINSON_REFERENCE_FEATURES:
        value = pitch_metrics.get(feature)
        if value is None:
            return {"feature": feature}

        lower, upper = reference_ranges[feature]
        try:
            value = float(value)
        except (TypeError, ValueError):
            return {"feature": feature}
        if not np.isfinite(value) or value < lower or value > upper:
            return {
                "feature": feature,
                "value": value,
                "lower": lower,
                "upper": upper,
            }
    return None


class VocalHealthAnalyzer:
    def __init__(self):
        self.ethno_weights = {
            "аварская":    {"jitter_allowance": 1.30, "shimmer_allowance": 1.20, "pitch_var_norm": 1.40},
            "даргинская":  {"jitter_allowance": 1.25, "shimmer_allowance": 1.25, "pitch_var_norm": 1.35},
            "кумыкская":   {"jitter_allowance": 1.10, "shimmer_allowance": 1.15, "pitch_var_norm": 1.20},
            "лезгинская":  {"jitter_allowance": 1.35, "shimmer_allowance": 1.20, "pitch_var_norm": 1.40},
            "стандартная": {"jitter_allowance": 1.00, "shimmer_allowance": 1.00, "pitch_var_norm": 1.00},
        }

    # ────────────────────────────────────────────────────────────────────────
    # FILTER 1 — Audio Quality Gate
    # ────────────────────────────────────────────────────────────────────────
    def _check_audio_quality(self, audio_path: str, min_duration: float = 40.0) -> dict:
        try:
            y, sr = librosa.load(audio_path, sr=None, mono=True)
        except Exception as e:
            return {"ok": False, "error_code": "LOAD_ERROR", "error_message": str(e)}

        duration = len(y) / sr
        if duration < min_duration:
            return {
                "ok": False,
                "error_code": "TOO_SHORT",
                "error_message": (
                    f"Запись слишком короткая: {duration:.0f} сек. "
                    f"Нужно минимум {min_duration:.0f} секунд."
                ),
            }

        # RMS energy — compare speech (80th pct) vs noise floor (20th pct)
        frame_len = int(0.025 * sr)
        hop_len = int(0.010 * sr)
        rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop_len)[0]
        rms = rms[rms > 0]

        if len(rms) == 0:
            return {"ok": False, "error_code": "SILENT", "error_message": "Запись почти беззвучная."}

        noise_floor = float(np.percentile(rms, 20))
        speech_level = float(np.percentile(rms, 80))
        snr_db = 20.0 * np.log10(speech_level / max(noise_floor, 1e-10))

        # Spectral flatness: close to 1 = white noise, close to 0 = tonal speech
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))

        snr_ok = snr_db >= SNR_THRESHOLD_DB and flatness < FLATNESS_THRESHOLD
        if not snr_ok:
            return {
                "ok": False,
                "error_code": "HIGH_BACKGROUND_NOISE",
                "error_message": (
                    f"Слишком много фонового шума (SNR={snr_db:.1f} дБ, "
                    f"шумность={flatness:.2f}). "
                    "Запишись в тихом месте и попробуй снова."
                ),
                "snr_db": round(snr_db, 1),
                "flatness": round(flatness, 3),
            }

        return {
            "ok": True,
            "snr_db": round(snr_db, 1),
            "flatness": round(flatness, 3),
            "duration": round(duration, 1),
        }

    # ────────────────────────────────────────────────────────────────────────
    # FEATURE #1 — Amplitude decay (RMS energy trend) → hypokinetic dysarthria
    # ────────────────────────────────────────────────────────────────────────
    def _check_amplitude_decay(self, audio_path: str) -> dict:
        """
        Тест на затухание громкости речи (амплитудный спад) через RMS-энергию.

        Гипокинетическая дизартрия — частый спутник болезни Паркинсона: речь
        начинается с нормальной громкостью и неуклонно угасает к концу записи,
        иногда почти до шёпота. Здесь это выявляется через линейный тренд RMS
        по 50-мс кадрам plus сравнение начала/середины/конца записи.

        Ожидает путь к WAV-файлу (моно или стерео, любой sample rate).
        """
        try:
            sample_rate, data = wavfile.read(audio_path)

            # Стерео → моно (берём один канал)
            if data.ndim > 1:
                data = data[:, 0]

            data = data.astype(np.float64)
            max_abs = float(np.max(np.abs(data))) if data.size else 0.0
            if max_abs < 1e-10:
                return {"amplitude_decay_risk": False, "decay_ratio": 1.0, "slope": 0.0}

            # Нормализация в диапазон [-1.0, 1.0]
            data = data / max_abs

            # RMS по кадрам окна AMPLITUDE_DECAY_FRAME_MS
            frame_length = max(1, int(sample_rate * (AMPLITUDE_DECAY_FRAME_MS / 1000.0)))
            rms = []
            for i in range(0, len(data), frame_length):
                frame = data[i:i + frame_length]
                if len(frame) > 0:
                    rms.append(float(np.sqrt(np.mean(frame ** 2))))
            rms = np.array(rms)

            if rms.size == 0:
                return {"amplitude_decay_risk": False, "decay_ratio": 1.0, "slope": 0.0}

            # Отсекаем тишину/паузы (кадры тише 5% от максимума громкости)
            rms_filtered = rms[rms > np.max(rms) * AMPLITUDE_DECAY_SILENCE_RATIO]

            if len(rms_filtered) < AMPLITUDE_DECAY_MIN_FRAMES:
                return {"amplitude_decay_risk": False, "decay_ratio": 1.0, "slope": 0.0}

            # Начало / середина / конец записи
            chunks = np.array_split(rms_filtered, 3)
            mean_start = float(np.mean(chunks[0]))
            mean_mid = float(np.mean(chunks[1]))
            mean_end = float(np.mean(chunks[2]))

            # Линейный тренд наклона громкости по всей отфильтрованной записи
            x = np.arange(len(rms_filtered))
            slope, _ = np.polyfit(x, rms_filtered, 1)

            decay_ratio = mean_end / mean_start if mean_start > 1e-10 else 1.0

            # Условие Паркинсона: громкость неуклонно и плавно падает (спад >35%)
            amplitude_decay_risk = bool(
                slope < AMPLITUDE_DECAY_SLOPE_THRESHOLD
                and mean_start > mean_mid > mean_end
                and decay_ratio < AMPLITUDE_DECAY_END_TO_START_RATIO
            )

            return {
                "amplitude_decay_risk": amplitude_decay_risk,
                "decay_ratio": round(decay_ratio, 3),
                "slope": round(float(slope), 6),
            }
        except Exception:
            return {"amplitude_decay_risk": False, "decay_ratio": 1.0, "slope": 0.0}

    # ────────────────────────────────────────────────────────────────────────
    # FEATURE #3 — Diadochokinesis: «па-па-па» артикуляционный тест
    # ────────────────────────────────────────────────────────────────────────
    def analyze_diadochokinesis(self, audio_path: str) -> dict:
        """
        Тест на скорость и ритмичность артикуляции (диадохокинез).

        Пользователь 10 секунд повторяет «па-па-па» (или «та-та-та»).
        Алгоритм:
          1. RMS-огибающая с окном 10 мс → детектирование пиков слогов
          2. IOI (Inter-Onset Intervals) — временны́е интервалы между пиками
          3. CV (коэффициент вариации) = std(IOI) / mean(IOI) → ритмичность
          4. Скорость = 1000 / mean_ioi (слогов/сек)

        Норма: 5–7 слогов/сек, CV < 0.20.
        Паркинсон: IOI > 250 мс (замедление) И/ИЛИ CV > 0.25 (нарушение ритма).
        """
        try:
            sample_rate, data = wavfile.read(audio_path)

            if data.ndim > 1:
                data = data[:, 0]
            data = data.astype(np.float64)

            max_abs = float(np.max(np.abs(data))) if data.size else 0.0
            if max_abs < 1e-10:
                return {"ddk_risk": False, "reason": "silent_recording",
                        "syllable_count": 0, "syllables_per_sec": 0.0,
                        "mean_ioi_ms": 0.0, "cv": 0.0}

            # ── RMS-огибающая с шагом DDK_FRAME_MS ──
            frame_len = max(1, int(sample_rate * DDK_FRAME_MS / 1000.0))
            rms = np.array([
                np.sqrt(np.mean(data[i:i + frame_len] ** 2))
                for i in range(0, len(data), frame_len)
            ])
            rms_norm = rms / np.max(rms)

            # ── Детектирование пиков слогов ──
            min_dist_frames = max(1, int(DDK_MIN_PEAK_DISTANCE_MS / DDK_FRAME_MS))
            peaks, _ = find_peaks(
                rms_norm,
                height=DDK_PEAK_HEIGHT,
                distance=min_dist_frames,
            )

            syllable_count = len(peaks)
            if syllable_count < DDK_MIN_PEAKS:
                return {
                    "ddk_risk": False,
                    "reason": "too_few_peaks",
                    "syllable_count": syllable_count,
                    "syllables_per_sec": 0.0,
                    "mean_ioi_ms": 0.0,
                    "std_ioi_ms": 0.0,
                    "cv": 0.0,
                }

            # ── IOI и метрики ритмичности ──
            ioi_ms = np.diff(peaks).astype(float) * DDK_FRAME_MS
            mean_ioi = float(np.mean(ioi_ms))
            std_ioi = float(np.std(ioi_ms))
            cv = std_ioi / mean_ioi if mean_ioi > 1e-10 else 0.0
            syllables_per_sec = 1000.0 / mean_ioi if mean_ioi > 1e-10 else 0.0

            ddk_slow = mean_ioi > DDK_SLOW_IOI_MS
            ddk_irregular = cv > DDK_IRREGULAR_CV
            ddk_risk = ddk_slow or ddk_irregular

            # Диагностическое объяснение
            if ddk_slow and ddk_irregular:
                reason = "slow_and_irregular"
            elif ddk_slow:
                reason = "slow_articulation"
            elif ddk_irregular:
                reason = "irregular_rhythm"
            else:
                reason = "normal"

            return {
                "ddk_risk": ddk_risk,
                "ddk_slow": ddk_slow,
                "ddk_irregular": ddk_irregular,
                "reason": reason,
                "syllable_count": syllable_count,
                "syllables_per_sec": round(syllables_per_sec, 2),
                "mean_ioi_ms": round(mean_ioi, 1),
                "std_ioi_ms": round(std_ioi, 1),
                "cv": round(cv, 3),
            }

        except Exception as exc:
            return {"ddk_risk": False, "reason": f"error: {exc}",
                    "syllable_count": 0, "syllables_per_sec": 0.0,
                    "mean_ioi_ms": 0.0, "cv": 0.0}

    # ────────────────────────────────────────────────────────────────────────
    # FEATURE #2 — Pitch monotonicity (SD of F0) → «деревянная» речь Паркинсона
    # ────────────────────────────────────────────────────────────────────────
    def _check_pitch_monotonicity(self, pitch) -> dict:
        """
        Тест на «речевую монотонность» через стандартное отклонение основного тона (F0).

        У здорового человека при рассказе истории интонации скачут вверх-вниз:
        SD F0 обычно 20–40 Гц. При гипокинетической дизартрии (характерна для
        болезни Паркинсона) речь становится плоской как у робота — SD F0 < 15 Гц.

        Принимает объект parselmouth Pitch, уже вычисленный в extract_audio_features,
        чтобы не делать двойной работы.
        """
        try:
            pv = pitch.selected_array["frequency"]
            voiced = pv[pv > 0]

            if len(voiced) < PITCH_MONOTONICITY_MIN_VOICED:
                return {
                    "monotonicity_risk": False,
                    "pitch_std_hz": None,
                    "voiced_fraction": round(len(voiced) / max(len(pv), 1), 3),
                    "reason": "insufficient_voiced_frames",
                }

            pitch_std = float(np.std(voiced))
            voiced_fraction = round(len(voiced) / max(len(pv), 1), 3)

            monotonicity_risk = pitch_std < PITCH_MONOTONICITY_STD_THRESHOLD

            return {
                "monotonicity_risk": monotonicity_risk,
                "pitch_std_hz": round(pitch_std, 2),
                "voiced_fraction": voiced_fraction,
                "reason": "flat_f0" if monotonicity_risk else "normal_intonation",
            }
        except Exception:
            return {
                "monotonicity_risk": False,
                "pitch_std_hz": None,
                "voiced_fraction": 0.0,
                "reason": "analysis_error",
            }

    # ────────────────────────────────────────────────────────────────────────
    # FILTER 3 — Neurological: Parkinson's (4-8 Hz rhythmic) vs Fatigue
    # ────────────────────────────────────────────────────────────────────────
    def _detect_tremor_type(self, pitch, age_group: str = "age_under_30") -> dict:
        """
        Рациональный поиск вокального тремора Паркинсона (4-8 Гц) с учётом возрастной группы.

        Iron Lock #1 (age-group aware): пользователи младше 46 лет (age_under_30,
        age_30_45) полностью исключены из поиска — нагрузка 0%, тремор физиологически
        не относится к болезни Паркинсона в этом возрасте.

        Для 46+ решение принимается не по комбинации band_ratio/peak_dominance, а по
        рациональному порогу: пик амплитуды в окне 4-8 Гц сравнивается со средним
        уровнем шума всего спектра, умноженным на возрастной коэффициент строгости.
        """
        try:
            pv = pitch.selected_array["frequency"]
            voiced = pv[pv > 0]
            if len(voiced) < 80:
                return {"tremor_type": "insufficient_data", "parkinson_risk": False, "band_ratio": 0.0, "peak_dominance": 0.0}

            # Pitch is sampled at 0.01 s steps → effective Fs = 100 Hz
            pitch_step = 0.01
            f0 = voiced - np.mean(voiced)  # detrend

            fft_vals = np.abs(np.fft.rfft(f0))
            fft_freqs = np.fft.rfftfreq(len(f0), d=pitch_step)

            total_power = float(np.sum(fft_vals ** 2))
            if total_power < 1e-10:
                return {"tremor_type": "no_tremor", "parkinson_risk": False, "band_ratio": 0.0, "peak_dominance": 0.0}

            # 4–8 Hz = Parkinson's tremor window
            park_mask = (fft_freqs >= 4.0) & (fft_freqs <= 8.0)
            park_power = float(np.sum(fft_vals[park_mask] ** 2))
            band_ratio = park_power / total_power

            # Single dominant peak in band → rhythmic (Parkinson's) vs spread → chaotic (fatigue)
            if park_mask.any() and fft_vals[park_mask].size > 0:
                peak_in_band = float(np.max(fft_vals[park_mask]))
                peak_total = float(np.max(fft_vals))
                peak_dominance = peak_in_band / peak_total if peak_total > 1e-10 else 0.0
            else:
                peak_in_band = 0.0
                peak_dominance = 0.0

            # ── Iron Lock #1 (age-group aware): under 46 → hard block, 0% нагрузка ──
            threshold_multiplier = AGE_GROUP_TREMOR_THRESHOLDS.get(age_group)
            if threshold_multiplier is None:
                tremor_type = "chaotic_fatigue" if band_ratio > 0.15 else "no_tremor"
                return {
                    "tremor_type": tremor_type,
                    "parkinson_risk": False,
                    "band_ratio": round(band_ratio, 3),
                    "peak_dominance": round(peak_dominance, 3),
                }

            # ── Рациональный порог: пик тремора vs средний уровень шума спектра ──
            average_noise = float(np.mean(fft_vals))
            amplitude_threshold = average_noise * threshold_multiplier
            parkinson_risk = peak_in_band > amplitude_threshold

            if parkinson_risk:
                tremor_type = "rhythmic_4_8hz"      # Parkinson's candidate
            elif band_ratio > 0.15:
                tremor_type = "mild_rhythmic"        # Minor periodic component, likely stress
            else:
                tremor_type = "chaotic_fatigue"      # Chaotic jitter → fatigue / burnout

            return {
                "tremor_type": tremor_type,
                "parkinson_risk": parkinson_risk,
                "band_ratio": round(band_ratio, 3),
                "peak_dominance": round(peak_dominance, 3),
            }
        except Exception:
            return {"tremor_type": "analysis_error", "parkinson_risk": False, "band_ratio": 0.0, "peak_dominance": 0.0}

    # ────────────────────────────────────────────────────────────────────────
    # Core feature extraction (used for both baseline and runtime)
    # ────────────────────────────────────────────────────────────────────────
    def extract_audio_features(self, audio_path: str, min_duration: float = 40.0, age_group: str = "age_under_30") -> dict:
        quality = self._check_audio_quality(audio_path, min_duration=min_duration)
        if not quality["ok"]:
            return {
                "error": quality["error_message"],
                "error_code": quality.get("error_code", "QUALITY_FAIL"),
            }

        try:
            sound = parselmouth.Sound(audio_path)
            pitch = call(sound, "To Pitch", 0.0, 75.0, 600.0)

            pv = pitch.selected_array["frequency"]
            voiced = pv[pv > 0]
            if len(voiced) < 10:
                return {
                    "error": "Мало голосовых фреймов. Говори чуть громче и ближе к микрофону.",
                    "error_code": "LOW_VOICED_FRAMES",
                }

            pitch_variance = float(np.std(voiced))
            point_process = call(sound, "To PointProcess (periodic, cc)", 75.0, 600.0)

            local_jitter = call(
                point_process, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3
            )
            local_shimmer = call(
                [sound, point_process], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6
            )

            harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 4.5)
            hnr = float(call(harmonicity, "Get mean", 0.0, 0.0))

            tremor = self._detect_tremor_type(pitch, age_group=age_group)
            amplitude_decay = self._check_amplitude_decay(audio_path)
            pitch_monotonicity = self._check_pitch_monotonicity(pitch)

            return {
                "jitter": local_jitter * 100,
                "shimmer": local_shimmer * 100,
                "pitch_variance": pitch_variance,
                "hnr": hnr,
                "duration": quality["duration"],
                "snr_db": quality["snr_db"],
                "tremor": tremor,
                "amplitude_decay": amplitude_decay,
                "pitch_monotonicity": pitch_monotonicity,
            }
        except Exception as e:
            return {"error": f"Ошибка акустического анализа: {e}", "error_code": "PRAAT_ERROR"}

    # ────────────────────────────────────────────────────────────────────────
    # FILTER 2 + 4 + 5 — Full analysis: differential HNR + triage + longitudinal
    # ────────────────────────────────────────────────────────────────────────
    def analyze_health(
        self,
        current_audio_path: str,
        baseline_features: dict,
        ethno_group: str = "стандартная",
        user_triage: dict | None = None,
        analysis_history: list[dict] | None = None,
        user_data: dict | None = None,
    ) -> dict:
        # ── Null-safety: ensure user_data is always a dict ──
        if not isinstance(user_data, dict):
            user_data = {}

        # ── FILTER 4: Triage context ──
        triage = user_triage or {}
        has_sore_throat: bool = bool(triage.get("has_sore_throat", False))
        is_smoking: bool = bool(triage.get("is_smoking", False))
        region_elevation: bool = bool(triage.get("region_elevation", False))

        # Age from user_data (default 20 = young, no Parkinson's risk)
        age: int = int(user_data.get("age", 20))
        # Age group drives the FFT tremor threshold (Iron Lock #1 gate below 46)
        age_group: str = user_data.get("age_group", "age_under_30")

        # History from user_data["history"] if provided, else fall back to analysis_history param
        history: list[dict] = user_data.get("history") or analysis_history or []

        current = self.extract_audio_features(current_audio_path, age_group=age_group)
        if "error" in current:
            return {
                "status": "Error",
                "error_code": current.get("error_code", "UNKNOWN"),
                "error_message": current["error"],
            }

        weights = dict(self.ethno_weights.get(ethno_group, self.ethno_weights["стандартная"]))
        # Smokers: relax thresholds — voice quality is naturally degraded
        if is_smoking:
            weights = {k: v * 1.3 for k, v in weights.items()}

        # ── FILTER 2: HNR differential ──
        is_inflammation = current["hnr"] < HNR_INFLAMMATION_DB
        stress_blocked = is_inflammation or has_sore_throat
        stress_block_reason: str | None = None
        stress_score = 0

        if stress_blocked:
            if is_inflammation:
                stress_block_reason = (
                    f"HNR = {current['hnr']:.1f} дБ < {HNR_INFLAMMATION_DB} дБ — "
                    "физическое воспаление гортани"
                )
            else:
                stress_block_reason = "Триаж: болит горло — стресс-оценка обнулена, приоритет — отдых"
        else:
            jitter_delta = (current["jitter"] - baseline_features["jitter"]) / weights["jitter_allowance"]
            shimmer_delta = (current["shimmer"] - baseline_features["shimmer"]) / weights["shimmer_allowance"]
            pv_delta = (current["pitch_variance"] - baseline_features["pitch_variance"]) / weights["pitch_var_norm"]
            stress_score = int(np.clip(np.mean([jitter_delta, shimmer_delta, pv_delta]) * 10, 0, 10))

        # ── FILTER 3 + Iron Lock #1: Multi-signal Parkinson screening with AGE GATE ──
        # Three independent acoustic signals:
        #   Signal A — rhythmic 4-8 Hz tremor (FFT, age-conditioned threshold)
        #   Signal B — amplitude decay: громкость угасает к концу (гипокинезия)
        #   Signal C — pitch monotonicity: F0 SD < 15 Гц, речь как у робота
        tremor = current.get("tremor", {})
        amplitude_decay = current.get("amplitude_decay", {})
        pitch_monotonicity = current.get("pitch_monotonicity", {})

        _signal_tremor: bool = bool(tremor.get("parkinson_risk", False))
        _signal_decay: bool = bool(amplitude_decay.get("amplitude_decay_risk", False))
        _signal_mono: bool = bool(pitch_monotonicity.get("monotonicity_risk", False))
        _signals_fired: int = sum([_signal_tremor, _signal_decay, _signal_mono])
        reference_range_issue = _parkinson_reference_range_issue(
            pitch_monotonicity
        )

        now_ts = time.time()
        week_ago = now_ts - 7 * 86400

        if age < 50:
            # Iron Lock #1 — force block: Parkinson's does not apply under 50
            parkinson_assessment_status = "not_assessed"
            parkinson_risk_now = False
            parkinson_probability = 0.0
            cns_diagnostic = (
                "Оценка маркеров Паркинсона этим скринингом не проводилась "
                "из-за возрастного ограничения. Нулевое значение не является "
                "подтверждением отсутствия заболевания."
            )
        elif reference_range_issue:
            parkinson_assessment_status = "indeterminate"
            parkinson_risk_now = False
            parkinson_probability = 0.0
            issue_labels = {
                "pitch_std_hz": "разброс высоты голоса",
                "voiced_fraction": "доля звонких кадров",
                "audio_quality": "качество голосового сигнала",
                "reference_data": "доступные эталонные данные",
            }
            issue_feature = reference_range_issue["feature"]
            issue_label = issue_labels.get(issue_feature, "акустический показатель")
            if "value" in reference_range_issue:
                value = reference_range_issue["value"]
                lower = reference_range_issue["lower"]
                upper = reference_range_issue["upper"]
                issue_detail = (
                    f" Значение {value:g} вне доступного диапазона "
                    f"{lower:g}–{upper:g}."
                )
            else:
                issue_detail = ""
            cns_diagnostic = (
                f"Неопределённый результат: {issue_label} нельзя надёжно "
                f"интерпретировать по имеющимся референсам для протяжного "
                f"звука «А».{issue_detail} "
                "Вероятность не рассчитана; результат не подтверждает и не "
                "исключает заболевание. Рекомендуется консультация невролога."
            )
        elif _signals_fired >= 1:
            parkinson_assessment_status = "assessed"
            # Iron Lock #2 — 3-confirmation rule (longitudinal)
            previous_tremors = sum(
                1 for evt in history
                if evt.get("markers", {}).get("parkinson_risk")
                and evt.get("ts", 0) >= week_ago
            )
            parkinson_risk_now = True

            # Вероятность зависит от числа сигналов И числа подтверждений
            if _signals_fired >= 2 and previous_tremors >= 2:
                parkinson_probability = 0.90
                active = []
                if _signal_tremor: active.append("гортанный тремор 4-8 Гц")
                if _signal_decay:  active.append("угасание громкости")
                if _signal_mono:   active.append("монотонность речи")
                cns_diagnostic = (
                    f"Внимание: {_signals_fired} из 3 независимых маркеров дизартрии "
                    f"подтверждены в нескольких сессиях ({', '.join(active)}). "
                    "Рекомендуется плановая консультация невролога."
                )
            elif _signals_fired >= 2:
                parkinson_probability = 0.50
                cns_diagnostic = (
                    f"Обнаружено {_signals_fired} акустических маркера гипокинетической дизартрии. "
                    f"Маркер не подтверждён ({previous_tremors + 1}/3 сессий). "
                    "Повторите тест в другой день."
                )
            elif previous_tremors >= 2:
                parkinson_probability = 0.65
                cns_diagnostic = (
                    "Устойчивый акустический маркер в нескольких сессиях. "
                    "Рекомендуется консультация невролога для исключения патологии."
                )
            else:
                parkinson_probability = 0.25
                cns_diagnostic = (
                    f"Обнаружен 1 акустический маркер — одиночное наблюдение. "
                    f"Маркер не подтверждён ({previous_tremors + 1}/3 сессий). "
                    "Повторите тест."
                )
        else:
            parkinson_assessment_status = "assessed"
            parkinson_risk_now = False
            parkinson_probability = 0.0
            cns_diagnostic = (
                "Существенных отклонений по акустическим маркерам "
                "Паркинсона не выявлено."
            )

        parkinson_confirmed = (
            parkinson_assessment_status == "assessed"
            and parkinson_probability >= 0.85
        )

        # ── FILTER 5: Longitudinal gate (inflammation track) ──
        def _days_with_marker(key: str) -> int:
            days: set[str] = set()
            for evt in history:
                if evt.get("markers", {}).get(key) and evt.get("ts", 0) >= week_ago:
                    days.add(str(int(evt["ts"] // 86400)))
            return len(days)

        inflammation_days = _days_with_marker("low_hnr")
        inflammation_confirmed = is_inflammation and inflammation_days >= 2

        longitudinal_warnings: list[str] = []
        if is_inflammation:
            total = inflammation_days + 1
            if total < 3:
                longitudinal_warnings.append(
                    f"⚠️ HNR<15 дБ: сессия {total}/3 за 7 дней — нужно ещё {3 - total} для подтверждения"
                )
            else:
                longitudinal_warnings.append(
                    "🔴 HNR<15 дБ подтверждён в 3+ сессиях за неделю — рекомендуется консультация ЛОР"
                )

        # ── Context summary ──
        if stress_blocked:
            context = "Физическое воспаление гортани. Стресс-анализ заблокирован."
        else:
            context = "Голосовой аппарат чист. Анализ психосоматики активен."

        if has_sore_throat and not is_inflammation:
            context += " (триаж: болит горло — приоритет отдых, стресс-оценка обнулена)"
        if region_elevation:
            context += " [высокогорный маркер: возможен дефицит йода]"

        return {
            "status": "Success",
            "context": context,
            # HNR / inflammation
            "hnr_value_db": round(current["hnr"], 2),
            "is_inflammation": is_inflammation,
            "inflammation_confirmed": inflammation_confirmed,
            # Stress
            "stress_analysis_blocked": stress_blocked,
            "stress_block_reason": stress_block_reason,
            "stress_score_out_of_10": stress_score,
            # Tremor / Parkinson — multi-signal (age filter applied)
            "tremor_type": tremor.get("tremor_type", "unknown"),
            "parkinson_risk": parkinson_risk_now,
            "parkinson_confirmed": parkinson_confirmed,
            "parkinson_probability": parkinson_probability,
            "parkinson_assessment_status": parkinson_assessment_status,
            "parkinson_signals_fired": _signals_fired,
            "parkinson_band_ratio": tremor.get("band_ratio", 0.0),
            "cns_diagnostic": cns_diagnostic,
            # Feature #1 — Amplitude decay
            "amplitude_decay_risk": _signal_decay,
            "amplitude_decay_ratio": amplitude_decay.get("decay_ratio", 1.0),
            "amplitude_decay_slope": amplitude_decay.get("slope", 0.0),
            # Feature #2 — Pitch monotonicity
            "pitch_monotonicity_risk": _signal_mono,
            "pitch_std_hz": pitch_monotonicity.get("pitch_std_hz"),
            "pitch_voiced_fraction": pitch_monotonicity.get("voiced_fraction", 0.0),
            # Audio quality
            "snr_db": current.get("snr_db", 0.0),
            # Raw features
            "jitter": round(current["jitter"], 4),
            "shimmer": round(current["shimmer"], 4),
            "pitch_variance": round(current["pitch_variance"], 2),
            # Longitudinal
            "longitudinal_warnings": longitudinal_warnings,
            # For storage by caller (used by Filter 5 longitudinal gate)
            "_markers": {
                "low_hnr": is_inflammation,
                "parkinson_risk": parkinson_risk_now,
                "amplitude_decay_risk": _signal_decay,
                "pitch_monotonicity_risk": _signal_mono,
                "high_stress": stress_score >= 7,
            },
            "triage_applied": {
                "has_sore_throat": has_sore_throat,
                "is_smoking": is_smoking,
                "region_elevation": region_elevation,
                "age": age,
            },
        }
