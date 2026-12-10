"""Shared paths and constants for the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"  # docs/ is served by GitHub Pages

START = "2025-12-01 00:00"
END = "2026-11-30 23:00"

# Chronological split (no shuffling, so the model never sees the future):
#   train      Dec 2025 - Aug 2026  (fit models; also used to pick stations)
#   validation Sep 2026             (early stopping / model selection)
#   test       Oct - Nov 2026       (touched once, for the final numbers)
TRAIN_END = "2026-08-31 23:00"
VALID_END = "2026-09-30 23:00"

N_STATIONS = 50
SEED = 42
