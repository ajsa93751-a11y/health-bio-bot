"""
Baseline store — persistent JSON storage for:
  - per-user acoustic baseline (jitter / shimmer / pitch_variance / hnr / ethno_group)
  - longitudinal analysis history (markers + timestamps for Filter 5)
"""

import json
import time
from pathlib import Path

_BASELINE_FILE = Path(__file__).parent / "baselines.json"


# ── Internal I/O ─────────────────────────────────────────────────────────────

def _load_all() -> dict:
    if not _BASELINE_FILE.exists():
        return {}
    try:
        with open(_BASELINE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_all(data: dict) -> None:
    tmp = _BASELINE_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(_BASELINE_FILE)


def _user_record(all_data: dict, user_id: int) -> dict:
    """Return the user sub-dict, migrating old flat format if needed."""
    rec = all_data.get(str(user_id), {})
    # Old format: flat dict with jitter/shimmer/... at top level
    if rec and "baseline" not in rec and "jitter" in rec:
        rec = {"baseline": rec, "history": []}
    elif not rec:
        rec = {"baseline": None, "history": []}
    return rec


# ── Public API ────────────────────────────────────────────────────────────────

def has_baseline(user_id: int) -> bool:
    rec = _user_record(_load_all(), user_id)
    return rec.get("baseline") is not None


def load_baseline(user_id: int) -> dict | None:
    rec = _user_record(_load_all(), user_id)
    return rec.get("baseline")


def load_user_profile(user_id: int) -> dict | None:
    """Load demographics, falling back to values stored with legacy baselines."""
    rec = _user_record(_load_all(), user_id)
    profile = rec.get("profile") or {}
    baseline = rec.get("baseline") or {}
    values = {
        "age_group": profile.get("age_group") or baseline.get("age_group"),
        "age": profile.get("age") or baseline.get("age"),
        "ethno_group": profile.get("ethno_group") or baseline.get("ethno_group"),
    }
    return values if values["age_group"] or values["ethno_group"] else None


def save_user_profile(user_id: int, profile_data: dict) -> None:
    """Save demographics without replacing the user's acoustic baseline/history."""
    if not profile_data.get("age_group") or not profile_data.get("ethno_group"):
        raise ValueError("age_group and ethno_group are required")

    all_data = _load_all()
    rec = _user_record(all_data, user_id)
    profile = {
        "age_group": profile_data["age_group"],
        "age": profile_data.get("age"),
        "ethno_group": profile_data["ethno_group"],
    }
    rec["profile"] = profile

    # Keep legacy consumers of baseline metadata in sync, without touching the
    # acoustic calibration values.
    baseline = rec.get("baseline")
    if isinstance(baseline, dict):
        baseline.update(profile)

    all_data[str(user_id)] = rec
    _save_all(all_data)


def save_baseline(user_id: int, baseline_data: dict) -> None:
    all_data = _load_all()
    rec = _user_record(all_data, user_id)
    rec["baseline"] = baseline_data
    if "history" not in rec:
        rec["history"] = []
    all_data[str(user_id)] = rec
    _save_all(all_data)


def save_analysis_event(user_id: int, markers: dict) -> None:
    """Append a timestamped marker event to the user's longitudinal history."""
    all_data = _load_all()
    rec = _user_record(all_data, user_id)
    if "history" not in rec:
        rec["history"] = []
    rec["history"].append({"ts": time.time(), "markers": markers})
    # Keep only last 90 events to bound file size
    rec["history"] = rec["history"][-90:]
    all_data[str(user_id)] = rec
    _save_all(all_data)


def get_analysis_history(user_id: int) -> list[dict]:
    """Return the full longitudinal history list for the user."""
    rec = _user_record(_load_all(), user_id)
    return rec.get("history", [])
