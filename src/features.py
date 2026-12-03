"""Teammates' hand-crafted PPG feature sets, re-implemented on the app's standard input.

Every function takes one cleaned window (shape (625,) or (1, 625): mean removed, band-passed 0.5-5 Hz,
divided by its max |value|; see preprocess.py) and returns a dict in the order of its *_NAMES tuple.
Missing values (e.g. fewer than two beats) are NaN; each model's pipeline imputes them.

What changed from the originals, and why (the app's standard input is PPG only, already cleaned):
  * ECG and ECG-to-PPG features are dropped (Katherine's LightGBM, Charis's RF / AdaBoost; Sophia's SVR
    was PPG only already).
  * "raw" PPG statistics are dropped: the raw signal is not part of the standard input (Charis).
  * NeuroKit2 is not in the app runtime, so its calls are replaced by scipy equivalents: peaks come from
    find_peaks, signal quality is a template-match correlation.
Amplitude-based features are on the normalized scale ([-1, 1]), not the original sensor units.

    python -m src.features      # build every feature cache for the dataset (scripts/evaluate.py does it too)
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, welch
from scipy.stats import iqr, kurtosis, skew

from .preprocess import CACHE_VERSION, TARGET_FS

FS = TARGET_FS
NAN = float("nan")


def _peaks(w: np.ndarray, distance_s: float = 0.33, prominence: float | None = 0.2) -> np.ndarray:
    """Systolic peaks; the same detector as preprocess.extract_features by default."""
    peaks, _ = find_peaks(w, distance=int(distance_s * FS), prominence=prominence)
    return peaks


def _pulses(w: np.ndarray, peaks: np.ndarray) -> list[np.ndarray]:
    """Peak-to-next-peak segments (Charis's pulse definition)."""
    return [w[peaks[i]:peaks[i + 1] + 1] for i in range(len(peaks) - 1)]


def _template_quality(w: np.ndarray, peaks: np.ndarray) -> float:
    """Mean correlation of each beat with the average beat (~ nk.ppg_quality, method "templatematch")."""
    if len(peaks) < 3:
        return NAN
    half = int(np.median(np.diff(peaks)) // 2)
    beats = np.array([w[p - half:p + half] for p in peaks if p - half >= 0 and p + half <= len(w)])
    if len(beats) < 2:
        return NAN
    template = beats.mean(axis=0)
    r = [np.corrcoef(b, template)[0, 1] for b in beats]
    return float(np.nanmean(r)) if np.isfinite(r).any() else NAN


# ---------------------------------------------------------------------------
# Zarwah: Random Forest, 12 PPG features (origin/zarwah, RF-zarwah/features.md)
# ---------------------------------------------------------------------------

ZARWAH_NAMES = ("ppg_mean", "ppg_std", "ppg_min", "ppg_max", "ppg_range", "ppg_peak_count",
                "mean_peak_interval", "std_peak_interval", "mean_heart_rate", "std_heart_rate",
                "mean_quality", "mean_peak_amplitude")


def zarwah_features(window: np.ndarray) -> dict:
    w = np.asarray(window, dtype=float).ravel()
    peaks = _peaks(w)
    ibi = np.diff(peaks) / FS
    hr = 60 / ibi if len(ibi) else np.array([])
    return {
        "ppg_mean": float(w.mean()), "ppg_std": float(w.std()), "ppg_min": float(w.min()),
        "ppg_max": float(w.max()), "ppg_range": float(w.max() - w.min()), "ppg_peak_count": float(len(peaks)),
        "mean_peak_interval": float(ibi.mean()) if len(ibi) else NAN,
        "std_peak_interval": float(ibi.std()) if len(ibi) else NAN,
        "mean_heart_rate": float(hr.mean()) if len(hr) else NAN,
        "std_heart_rate": float(hr.std()) if len(hr) else NAN,
        "mean_quality": _template_quality(w, peaks),
        "mean_peak_amplitude": float(w[peaks].mean()) if len(peaks) else NAN,
    }


# ---------------------------------------------------------------------------
# Katherine: LightGBM, 6 PPG statistics (origin/katherine, notebooks/Cuffless.ipynb; her 6 ECG ones dropped)
# ---------------------------------------------------------------------------

KATHERINE_NAMES = ("PPG_mean", "PPG_std", "PPG_min", "PPG_max", "PPG_median", "PPG_range")


def katherine_features(window: np.ndarray) -> dict:
    w = np.asarray(window, dtype=float).ravel()
    w = (w - w.mean()) / w.std() if w.std() > 0 else w        # her normalize(): z-score per window
    return {"PPG_mean": float(w.mean()), "PPG_std": float(w.std()), "PPG_min": float(w.min()),
            "PPG_max": float(w.max()), "PPG_median": float(np.median(w)), "PPG_range": float(w.max() - w.min())}


# ---------------------------------------------------------------------------
# Charis: Random Forest and AdaBoost, 30 of her 37 PPG features (Charis-results/features.md;
# the 7 raw-PPG statistics are dropped because the standard input is the cleaned window)
# ---------------------------------------------------------------------------

_STATS7 = ("mean", "std", "iqr", "skew", "kurtosis", "p05", "p95")
CHARIS_NAMES = (tuple(f"{p}_{s}" for p in ("ppg_clean", "vpg", "apg") for s in _STATS7)
                + ("ppg_dominant_frequency_hz", "ppg_high_frequency_fraction", "ppg_hr_bpm", "ppg_interval_std",
                   "ppg_interval_cv", "ppg_amplitude_mean", "ppg_amplitude_std", "ppg_half_height_duration",
                   "ppg_baseline_subtracted_area"))


def _stats7(x: np.ndarray, prefix: str) -> dict:
    p05, p95 = np.percentile(x, [5, 95])
    return {f"{prefix}_mean": x.mean(), f"{prefix}_std": x.std(), f"{prefix}_iqr": iqr(x),
            f"{prefix}_skew": skew(x), f"{prefix}_kurtosis": kurtosis(x), f"{prefix}_p05": p05, f"{prefix}_p95": p95}


def charis_features(window: np.ndarray) -> dict:
    w = np.asarray(window, dtype=float).ravel()
    vpg = np.gradient(w, 1 / FS)
    apg = np.gradient(vpg, 1 / FS)
    out = {**_stats7(w, "ppg_clean"), **_stats7(vpg, "vpg"), **_stats7(apg, "apg")}

    f, pxx = welch(w, fs=FS, nperseg=256)
    band = (f >= 0.5) & (f <= 5)
    hf = (f >= 2) & (f <= 5)
    total = pxx[band].sum()
    out["ppg_dominant_frequency_hz"] = f[band][np.argmax(pxx[band])] if band.any() else NAN
    out["ppg_high_frequency_fraction"] = pxx[hf].sum() / total if total > 0 else NAN

    peaks = _peaks(w, distance_s=41 / FS, prominence=None)      # her detector: spacing 41 samples, no prominence
    for k in ("ppg_hr_bpm", "ppg_interval_std", "ppg_interval_cv", "ppg_amplitude_mean", "ppg_amplitude_std",
              "ppg_half_height_duration", "ppg_baseline_subtracted_area"):
        out[k] = NAN
    if len(peaks) >= 2:
        ibi = np.diff(peaks) / FS
        pulses = _pulses(w, peaks)
        amps = np.array([w[peaks[i]] - p.min() for i, p in enumerate(pulses)])
        widths = [(p > p.min() + a / 2).sum() / FS for p, a in zip(pulses, amps)]
        areas = [np.trapezoid(p - p.min(), dx=1 / FS) for p in pulses]
        out.update(ppg_hr_bpm=60 / np.median(ibi), ppg_interval_std=ibi.std(),
                   ppg_interval_cv=ibi.std() / ibi.mean(), ppg_amplitude_mean=amps.mean(),
                   ppg_amplitude_std=amps.std(), ppg_half_height_duration=np.mean(widths),
                   ppg_baseline_subtracted_area=np.mean(areas))
    return {k: float(out[k]) for k in CHARIS_NAMES}


# ---------------------------------------------------------------------------
# Sophia: SVR, 44 PPG features (origin/sophia, notebooks/features.py). Her window was NeuroKit-cleaned
# (nk.ppg_process); here it is the standard window, peaks come from _peaks, and nk.signal_zerocrossings /
# nk.entropy_shannon(symbolize=10) are re-implemented below.
# ---------------------------------------------------------------------------

_STATS10 = ("mean", "median", "std", "var", "iqr", "skew", "kurtosis", "shannon_entropy", "tkeo_var", "zcr")
SOPHIA_NAMES = (("ppg_hr_bpm", "ppg_interval_std", "ppg_amplitude_mean", "ppg_amplitude_std", "ppg_pulse_width_mean",
                 "ppg_pulse_area_mean", "ppg_apg_ba_ratio",
                 "ppg_dia_sys_ratio", "ppg_notch_sys_ratio", "t_foot_to_sys", "t_foot_to_notch", "t_foot_to_dia",
                 "t_sys_to_dia", "n_pulses_with_notch")
                + tuple(f"{p}_stat_{s}" for p in ("ppg", "vpg", "apg") for s in _STATS10))


def _zerocrossings(x: np.ndarray, direction: str = "both") -> np.ndarray:
    """Same as nk.signal_zerocrossings: indices where the sign changes."""
    d = np.diff(np.sign(x))
    if direction == "up":
        return np.nonzero(d > 0)[0]
    if direction == "down":
        return np.nonzero(d < 0)[0]
    return np.nonzero(d != 0)[0]


def _shannon_entropy_10bins(x: np.ndarray) -> float:
    """nk.entropy_shannon(x, symbolize=10): Shannon entropy (bits) of x cut into 10 equal-width bins."""
    if np.ptp(x) == 0:
        return 0.0
    counts, _ = np.histogram(x, bins=10)
    p = counts[counts > 0] / len(x)
    return float(-(p * np.log2(p)).sum())


def _stats10(x: np.ndarray, prefix: str) -> dict:
    tkeo = x[1:-1] ** 2 - x[:-2] * x[2:]
    return {f"{prefix}_mean": x.mean(), f"{prefix}_median": np.median(x), f"{prefix}_std": x.std(),
            f"{prefix}_var": x.var(), f"{prefix}_iqr": iqr(x), f"{prefix}_skew": skew(x),
            f"{prefix}_kurtosis": kurtosis(x), f"{prefix}_shannon_entropy": _shannon_entropy_10bins(x),
            f"{prefix}_tkeo_var": np.var(tkeo), f"{prefix}_zcr": len(_zerocrossings(x - x.mean())) / (len(x) / FS)}


def _sophia_fiducial(w: np.ndarray, vpg: np.ndarray, peaks: np.ndarray) -> dict:
    """Her extract_ppg_fiducial_features: dicrotic notch = first upward VPG zero crossing after the systolic
    peak, diastolic peak = the next downward one; averaged over the beats where both are found."""
    rows = []
    for i in range(1, len(peaks) - 1):
        foot = peaks[i - 1] + np.argmin(w[peaks[i - 1]:peaks[i] + 1])
        next_foot = peaks[i] + np.argmin(w[peaks[i]:peaks[i + 1] + 1])
        vseg = vpg[peaks[i]:next_foot + 1]
        up = _zerocrossings(vseg, "up")
        if not len(up):
            continue
        down = _zerocrossings(vseg[up[0]:], "down")
        if not len(down):
            continue
        notch, dia = peaks[i] + up[0], peaks[i] + up[0] + down[0]
        sys_amp = w[peaks[i]] - w[foot]
        if sys_amp <= 0:
            continue
        rows.append(((w[dia] - w[foot]) / sys_amp, (w[notch] - w[foot]) / sys_amp, (peaks[i] - foot) / FS,
                     (notch - foot) / FS, (dia - foot) / FS, (dia - peaks[i]) / FS))
    keys = ("ppg_dia_sys_ratio", "ppg_notch_sys_ratio", "t_foot_to_sys", "t_foot_to_notch", "t_foot_to_dia",
            "t_sys_to_dia")
    if not rows:
        return {**dict.fromkeys(keys, NAN), "n_pulses_with_notch": NAN}
    return {**dict(zip(keys, np.mean(rows, axis=0))), "n_pulses_with_notch": len(rows)}


def sophia_features(window: np.ndarray) -> dict:
    w = np.asarray(window, dtype=float).ravel()
    vpg = np.gradient(w)                       # per sample, as in her code (np.gradient without spacing)
    apg = np.gradient(vpg)
    out = {**_stats10(w, "ppg_stat"), **_stats10(vpg, "vpg_stat"), **_stats10(apg, "apg_stat"),
           "ppg_apg_ba_ratio": apg.min() / apg.max() if apg.max() != 0 else NAN}

    peaks = _peaks(w)
    for k in ("ppg_hr_bpm", "ppg_interval_std", "ppg_amplitude_mean", "ppg_amplitude_std", "ppg_pulse_width_mean",
              "ppg_pulse_area_mean"):
        out[k] = NAN
    if len(peaks) >= 2:
        ibi = np.diff(peaks) / FS
        pulses = [w[peaks[i]:peaks[i + 1]] for i in range(len(peaks) - 1)]     # her slice excludes the next peak
        amps = np.array([w[peaks[i]] - p.min() for i, p in enumerate(pulses)])
        widths = [(p > (w[peaks[i]] + p.min()) / 2).sum() / FS for i, p in enumerate(pulses)]
        areas = [np.trapezoid(p) / FS for p in pulses]
        out.update(ppg_hr_bpm=60 / ibi.mean(), ppg_interval_std=ibi.std(), ppg_amplitude_mean=amps.mean(),
                   ppg_amplitude_std=amps.std(), ppg_pulse_width_mean=np.mean(widths),
                   ppg_pulse_area_mean=np.mean(areas))
    out.update(_sophia_fiducial(w, vpg, peaks))                                # NaN with fewer than 3 peaks
    return {k: float(out[k]) for k in SOPHIA_NAMES}


# ---------------------------------------------------------------------------
# Registry of feature sets + batch extraction with an on-disk cache
# ---------------------------------------------------------------------------

FEATURE_SETS = {
    "zarwah": (zarwah_features, ZARWAH_NAMES),
    "katherine": (katherine_features, KATHERINE_NAMES),
    "charis": (charis_features, CHARIS_NAMES),
    "sophia": (sophia_features, SOPHIA_NAMES),
}
# bump when a feature definition changes, so stale caches are rebuilt
FEATURES_VERSION = "f1"


def feature_names(feature_set: str) -> tuple[str, ...]:
    return FEATURE_SETS[feature_set][1]


def compute_features(feature_set: str, X) -> np.ndarray:
    """(n, 1, 625) windows -> (n, k) float array in feature_names(feature_set) order."""
    fn, names = FEATURE_SETS[feature_set]
    out = np.empty((len(X), len(names)), dtype=np.float64)
    for i in range(len(X)):
        d = fn(X[i])
        out[i] = [d[k] for k in names]
    out[~np.isfinite(out)] = np.nan
    return out


def _chunk_worker(args):
    x_path, feature_set, start, stop = args
    X = np.load(x_path, mmap_mode="r")
    return start, compute_features(feature_set, X[start:stop])


def cached_features(feature_set: str, x_path: Path, cache_dir: Path, n_jobs: int | None = None,
                    chunk: int = 4096, verbose: bool = True) -> np.ndarray:
    """Features for every window of the dataset cache at x_path, computed once (in parallel) and saved."""
    out_path = cache_dir / f"features_{feature_set}_{FEATURES_VERSION}_{CACHE_VERSION}.npy"
    n = len(np.load(x_path, mmap_mode="r"))
    if out_path.exists():
        F = np.load(out_path)
        if len(F) == n:
            return F
    t0 = time.time()
    F = np.empty((n, len(feature_names(feature_set))), dtype=np.float64)
    jobs = [(str(x_path), feature_set, s, min(s + chunk, n)) for s in range(0, n, chunk)]
    workers = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (start, part) in enumerate(ex.map(_chunk_worker, jobs)):
            F[start:start + len(part)] = part
            if verbose and (k + 1) % 20 == 0:
                print(f"  [{feature_set}] {start + len(part):,} / {n:,} windows ({time.time() - t0:.0f} s)")
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_path, F)
    if verbose:
        print(f"  [{feature_set}] {F.shape[1]} features for {n:,} windows in {time.time() - t0:.0f} s -> {out_path}")
    return F


def main() -> None:
    from .paths import Paths
    from .preprocess import _cache_files, load_dataset

    paths = Paths()
    load_dataset(paths)                          # builds the window cache if needed
    x_path, _ = _cache_files(paths.cache_dir)
    for name in FEATURE_SETS:
        cached_features(name, x_path, paths.cache_dir)


if __name__ == "__main__":
    main()
