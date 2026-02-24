"""
utils/session_store.py — Session-state analytics store for Waste Classifier
============================================================================
Manages the per-session scan history stored in st.session_state.
Each scan record contains:
  {
    "timestamp": "2024-02-23 10:32:11",
    "filename":  "bottle.jpg",
    "category":  "plastic",
    "confidence": 0.94,
    "top_results": [{"class": "plastic", "confidence": 0.94}, ...]
  }
"""

from __future__ import annotations

import datetime
import streamlit as st
from typing import Any

HISTORY_KEY = "waste_scan_history"


def _ensure_history() -> None:
    """Initialise history list in session state if absent."""
    if HISTORY_KEY not in st.session_state:
        st.session_state[HISTORY_KEY] = []


def add_scan(
    filename: str,
    category: str,
    confidence: float,
    top_results: list[dict],
) -> None:
    """Append a new scan record to session history."""
    _ensure_history()
    record: dict[str, Any] = {
        "timestamp":   datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename":    filename,
        "category":    category,
        "confidence":  round(confidence, 4),
        "top_results": top_results,
    }
    st.session_state[HISTORY_KEY].append(record)


def get_history() -> list[dict]:
    """Return full scan history (newest first)."""
    _ensure_history()
    return list(reversed(st.session_state[HISTORY_KEY]))


def get_category_counts() -> dict[str, int]:
    """Return {category: count} for all scans."""
    _ensure_history()
    counts: dict[str, int] = {}
    for record in st.session_state[HISTORY_KEY]:
        cat = record["category"]
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def get_total_scans() -> int:
    """Return total number of scans this session."""
    _ensure_history()
    return len(st.session_state[HISTORY_KEY])


def get_most_common() -> str | None:
    """Return the most frequently detected category this session."""
    counts = get_category_counts()
    if not counts:
        return None
    return max(counts, key=lambda k: counts[k])


def get_avg_confidence() -> float | None:
    """Return average confidence across all scans."""
    _ensure_history()
    history = st.session_state[HISTORY_KEY]
    if not history:
        return None
    return sum(r["confidence"] for r in history) / len(history)


def clear_history() -> None:
    """Wipe all scan history from session state."""
    st.session_state[HISTORY_KEY] = []


def seed_demo_data() -> None:
    """
    Pre-populate session with mock scans so the Analytics tab is meaningful
    even without running real predictions. Only seeds once per session.
    """
    _ensure_history()
    if st.session_state[HISTORY_KEY]:
        return  # already has data

    import random, datetime as dt

    demo_records = [
        ("bottle.jpg",       "plastic",   0.96),
        ("newspaper.jpg",    "paper",     0.91),
        ("coke_can.jpg",     "metal",     0.88),
        ("banana_peel.jpg",  "organic",   0.83),
        ("cardboard.jpg",    "cardboard", 0.94),
        ("wine_glass.jpg",   "glass",     0.79),
        ("plastic_bag.jpg",  "plastic",   0.85),
        ("junk_mail.jpg",    "paper",     0.72),
        ("steel_tin.jpg",    "metal",     0.90),
        ("food_scraps.jpg",  "organic",   0.76),
        ("pizza_box.jpg",    "cardboard", 0.88),
        ("old_laptop.jpg",   "e-waste",   0.93),
        ("tshirt.jpg",       "clothes",   0.81),
        ("aa_battery.jpg",   "batteries", 0.95),
        ("plastic_straw.jpg","plastic",   0.87),
    ]

    base_time = dt.datetime.now() - dt.timedelta(minutes=len(demo_records) * 3)
    for i, (fname, cat, conf) in enumerate(demo_records):
        ts = (base_time + dt.timedelta(minutes=i * 3)).strftime("%Y-%m-%d %H:%M:%S")
        st.session_state[HISTORY_KEY].append({
            "timestamp":   ts,
            "filename":    fname,
            "category":    cat,
            "confidence":  conf,
            "top_results": [{"class": cat, "confidence": conf}],
        })
