"""
Multiclass Medical Voice Screener — Training Script
=====================================================
4 класса:
  HC  — Healthy Control (здоровые)
  PD  — Parkinson's Disease (болезнь Паркинсона)
  TH  — Thyroid / Iodine deficiency (гипотиреоз / йододефицит)
  FD  — Iron Deficiency anemia (железодефицитная анемия)

HC и PD: синтез на основе РЕАЛЬНЫХ Praat-статистик из наших эталонных баз
         (pd_reference_stats.json + hc_reference_stats.json)
TH и FD: синтез, откалиброванный по литературным данным и клинической фонетике,
         в тех же единицах что и Praat-экстрактор бота.

Признаки модели (8 штук):
  f0_mean, jitter, shimmer, hnr, band_ratio, f0_std, amp_decay_ratio, voiced_fraction

Запуск: python bot/train_multiclass.py
Выход:  bot/medical_model.pkl, bot/medical_scaler.pkl
"""

import json
import os
import pickle
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

_DIR = os.path.dirname(__file__)
FEATURES = [
    "f0_mean", "jitter", "shimmer", "hnr",
    "band_ratio", "f0_std", "amp_decay_ratio", "voiced_fraction",
]
N_SYNTH = 400   # синтетических образцов на класс HC/PD (TH/FD по 350)


def _load_real_stats() -> tuple[dict, dict]:
    """Загружаем реальные Praat-статистики обеих баз."""
    pd_path = os.path.join(_DIR, "pd_reference_stats.json")
    hc_path = os.path.join(_DIR, "hc_reference_stats.json")
    with open(pd_path, encoding="utf-8") as f:
        pd_stats = json.load(f)["features"]
    with open(hc_path, encoding="utf-8") as f:
        hc_stats = json.load(f)["features"]
    return pd_stats, hc_stats


def _sample_from_stats(stats: dict, n: int) -> np.ndarray:
    """Генерируем n образцов из реальных mean/std."""
    rows = []
    for _ in range(n):
        row = []
        for feat in FEATURES:
            s = stats.get(feat, {"mean": 0.0, "std": 0.01})
            row.append(np.random.normal(s["mean"], max(s["std"], 1e-6)))
        rows.append(row)
    return np.array(rows, dtype=float)


def _generate_th(n: int) -> np.ndarray:
    """
    TH — Гипотиреоз / Йододефицит.
    Отёк голосовых связок → очень низкий F0, высокий Shimmer, низкий HNR.
    Источники: Hamdan et al. 2012 (Laryngoscope), Hazem et al. 2015 (JVM).
    """
    rows = []
    for _ in range(n):
        rows.append([
            np.random.normal(102, 14),    # f0_mean: НИЗКИЙ (басовитый/хриплый)
            np.random.normal(0.42, 0.12), # jitter: умеренный
            np.random.normal(12.8, 2.8),  # shimmer: ВЫСОКИЙ (нестабильность от отёка)
            np.random.normal(11.2, 2.5),  # hnr: НИЗКИЙ (хриплость)
            np.random.normal(0.10, 0.04), # band_ratio: низкий (нет тремора)
            np.random.normal(3.8, 1.5),   # f0_std: ОЧЕНЬ НИЗКИЙ (монотонность отёчных связок)
            np.random.normal(1.45, 0.30), # amp_decay_ratio: угасание
            np.random.normal(0.86, 0.05), # voiced_fraction: ниже из-за хриплости
        ])
    return np.array(rows, dtype=float)


def _generate_fd(n: int) -> np.ndarray:
    """
    FD — Железодефицитная анемия.
    Мышечная слабость → воздушный (breathy) голос, низкий HNR, угасание.
    Источники: Martins et al. 2017 (JSLHR), Deary et al. 2003 (Q JM).
    """
    rows = []
    for _ in range(n):
        rows.append([
            np.random.normal(148, 22),    # f0_mean: слегка сниженный
            np.random.normal(0.29, 0.08), # jitter: НИЗКИЙ (нет тремора)
            np.random.normal(5.4, 1.8),   # shimmer: умеренный
            np.random.normal(10.3, 2.8),  # hnr: ОЧЕНЬ НИЗКИЙ (воздушность = шум)
            np.random.normal(0.07, 0.03), # band_ratio: очень низкий
            np.random.normal(15.2, 5.0),  # f0_std: умеренный (интонация сохранена)
            np.random.normal(1.52, 0.35), # amp_decay_ratio: ВЫСОКИЙ (мышечная усталость)
            np.random.normal(0.87, 0.05), # voiced_fraction: снижен из-за воздушности
        ])
    return np.array(rows, dtype=float)


def train() -> None:
    pd_stats, hc_stats = _load_real_stats()

    # ── Формируем обучающую выборку ────────────────────────────────────
    X_hc = _sample_from_stats(hc_stats, N_SYNTH)
    X_pd = _sample_from_stats(pd_stats, N_SYNTH)
    X_th = _generate_th(N_SYNTH - 50)
    X_fd = _generate_fd(N_SYNTH - 50)

    X = np.vstack([X_hc, X_pd, X_th, X_fd])
    y = (
        ["HC"] * len(X_hc) +
        ["PD"] * len(X_pd) +
        ["TH"] * len(X_th) +
        ["FD"] * len(X_fd)
    )

    print(f"Dataset: {len(X)} samples | HC={len(X_hc)} PD={len(X_pd)} TH={len(X_th)} FD={len(X_fd)}")
    print(f"Features: {FEATURES}")

    # ── Разбивка на train/test ─────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # ── Обучение ──────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12,
        min_samples_leaf=3, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    rf.fit(X_tr_s, y_train)

    test_acc = rf.score(X_te_s, y_test)
    print(f"Test accuracy: {test_acc:.2%}")

    # Cross-validation на всём датасете
    scaler_full = StandardScaler()
    X_full_s = scaler_full.fit_transform(X)
    cv = cross_val_score(
        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        X_full_s, y, cv=5, scoring="accuracy",
    )
    print(f"5-fold CV accuracy: {cv.mean():.2%} ± {cv.std():.2%}")

    # Feature importance
    imps = sorted(zip(FEATURES, rf.feature_importances_), key=lambda x: -x[1])
    print("Feature importances:")
    for feat, imp in imps:
        bar = "█" * int(imp * 60)
        print(f"  {feat:22s} {imp:.3f}  {bar}")

    # ── Сохраняем ─────────────────────────────────────────────────────
    scaler_path = os.path.join(_DIR, "medical_scaler.pkl")
    model_path  = os.path.join(_DIR, "medical_model.pkl")
    meta_path   = os.path.join(_DIR, "medical_model_meta.json")

    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    with open(model_path, "wb") as f:
        pickle.dump(rf, f)

    meta = {
        "features":   FEATURES,
        "classes":    list(rf.classes_),
        "n_train":    len(X_train),
        "n_test":     len(X_test),
        "test_acc":   round(test_acc, 4),
        "cv_mean":    round(float(cv.mean()), 4),
        "cv_std":     round(float(cv.std()), 4),
        "class_distribution": {
            "HC": len(X_hc), "PD": len(X_pd),
            "TH": len(X_th), "FD": len(X_fd),
        },
        "feature_importances": {f: round(float(i), 4) for f, i in imps},
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nSaved: {scaler_path}")
    print(f"Saved: {model_path}")
    print(f"Saved: {meta_path}")
    print("\nМодель готова к использованию в боте.")


if __name__ == "__main__":
    train()
