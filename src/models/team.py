"""Teammates' feature-based models, retrained by scripts/evaluate.py on the shared split (data/splits.json).

Each class keeps the teammate's model family and settings and swaps in their feature set re-implemented
on the standard input (src/features.py says what had to change). Their originally reported numbers came
from their own data subsets and splits, so they are kept in `reported` for reference only and are never
compared with the app's metrics as if they were the same test.

Artifacts are joblib pickles: like the ResNet checkpoint, load only team-trusted files.
"""
from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from ..features import compute_features, feature_names
from .base import BPModel, check_output

TARGETS = ("sbp", "dbp")
SEED = 42


class FeatureModel(BPModel):
    """A scikit-learn style model on one of the feature sets in src/features.py.

    Subclasses set `feature_set` and implement `make_estimator(target)`; with `joint = True` one estimator
    predicts [SBP, DBP] together (make_estimator(None)), otherwise there is one per target.
    """

    input_kind = "features"
    feature_set: ClassVar[str]
    trained_by: ClassVar[str]
    source: ClassVar[str]                        # where the original lives
    changes: ClassVar[str]                       # what differs from the original, in one sentence
    reported: ClassVar[dict] = {}                # the teammate's own test MAE (their data subset and split)
    joint: ClassVar[bool] = False
    # cap on training windows per recording (None = all): keeps long recordings from dominating and
    # bounds training time / artifact size; the evaluation always uses every validation / test window
    train_windows_per_recording: ClassVar[int | None] = 10

    def __init__(self, estimators: dict | None = None, importances: dict | None = None):
        self.estimators = estimators
        self.importances = importances

    @property
    def feature_names(self) -> tuple[str, ...]:
        return feature_names(self.feature_set)

    def featurize(self, X: np.ndarray) -> np.ndarray:
        return compute_features(self.feature_set, X)

    def make_estimator(self, target: str | None):
        raise NotImplementedError

    def fit(self, F: np.ndarray, y: np.ndarray) -> "FeatureModel":
        F, y = np.asarray(F, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if self.joint:
            self.estimators = {"joint": self.make_estimator(None).fit(F, y)}
        else:
            self.estimators = {t: self.make_estimator(t).fit(F, y[:, k]) for k, t in enumerate(TARGETS)}
        self.importances = self._importances()
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        if self.estimators is None:
            raise RuntimeError(f"{self.name} is not fitted")
        F = np.asarray(F, dtype=np.float64)
        if len(F) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        if self.joint:
            pred = self.estimators["joint"].predict(F)
        else:
            pred = np.column_stack([self.estimators[t].predict(F) for t in TARGETS])
        return check_output(pred, len(F))

    # -- explanation: global feature importance (the same for every window) ---------------------------

    def _importances(self) -> dict:
        def native(est):
            step = est.steps[-1][1] if isinstance(est, Pipeline) else est
            imp = getattr(step, "feature_importances_", None)
            if imp is None:
                return None
            imp = np.asarray(imp, dtype=float)
            return imp / imp.sum() if imp.sum() > 0 else imp

        if self.joint:
            imp = native(self.estimators["joint"])
            if imp is not None:
                return {t: imp.tolist() for t in TARGETS}        # one forest for both targets
        else:
            imps = {t: native(self.estimators[t]) for t in TARGETS}
            if all(v is not None for v in imps.values()):
                return {t: v.tolist() for t, v in imps.items()}
        return {}                                                # no built-in importance

    def explain(self, X: np.ndarray) -> dict:
        if not self.importances:
            return {"method": "none"}
        return {
            "method": self.importance_method,
            "description": self.importance_description,
            "features": {n: {"sbp": self.importances["sbp"][i], "dbp": self.importances["dbp"][i]}
                         for i, n in enumerate(self.feature_names)},
        }

    importance_method: ClassVar[str] = "impurity_importance"
    importance_description: ClassVar[str] = ("global importance learned in training (the same for every recording), "
                                             "normalized to sum to 1 per target")

    # -- persistence ---------------------------------------------------------------------------------

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"name": self.name, "feature_set": self.feature_set, "feature_names": list(self.feature_names),
                     "estimators": self.estimators, "importances": self.importances}, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "FeatureModel":
        # joblib = pickle: team-trusted files only (same caveat as the ResNet checkpoint)
        d = joblib.load(Path(path))
        if d.get("name") != cls.name or list(d["feature_names"]) != list(feature_names(cls.feature_set)):
            raise ValueError(f"{path} was saved for {d.get('name')!r} with different features; rerun scripts/evaluate.py")
        return cls(d["estimators"], d["importances"])

    def info(self) -> dict:
        return {**super().info(), "trained_by": self.trained_by, "source": self.source, "changes": self.changes,
                "feature_set": self.feature_set, "n_features": len(self.feature_names), "reported": self.reported,
                "retrained": True}


def _imputed(est):
    return make_pipeline(SimpleImputer(strategy="median"), est)


class ZarwahRandomForest(FeatureModel):
    name = "rf_zarwah"
    display_name = "Random Forest (12 features)"
    feature_set = "zarwah"
    trained_by = "Zarwah"
    source = "origin/zarwah, train_random_forest.py; results in RF-zarwah/ on main"
    changes = ("12 features recomputed on the cleaned standard window (signal quality = template correlation "
               "instead of NeuroKit); min_samples_leaf 50 instead of 1 so the forest fits the app's memory.")
    reported = {"sbp_mae": 15.45, "dbp_mae": 8.23, "data": "Part 1, own 70/15/15 split"}
    joint = True

    def make_estimator(self, target):
        # her settings: 100 trees, random_state 42, one forest for [SBP, DBP]
        return _imputed(RandomForestRegressor(n_estimators=100, min_samples_leaf=50, random_state=SEED, n_jobs=-1))


class CharisRandomForest(FeatureModel):
    name = "rf_charis"
    display_name = "Random Forest (30 features)"
    feature_set = "charis"
    trained_by = "Charis"
    source = "origin/charis, notebooks/experiments/rf_ensemble; results in Charis-results/RandomForest"
    changes = ("PPG only: her 31 ECG features and 7 raw-PPG statistics are dropped (30 of 68 inputs kept); "
               "min_samples_leaf 50 instead of 5 so the forest fits the app's memory.")
    reported = {"sbp_mae": 9.91, "dbp_mae": 5.34, "data": "Part 1, PPG + ECG, own 70/15/15 split",
                "ppg_only_sbp_mae": 11.82, "ppg_only_dbp_mae": 6.47}
    joint = True

    def make_estimator(self, target):
        # her settings: 200 trees, max_features 0.8, joint output, training-median imputation
        return _imputed(RandomForestRegressor(n_estimators=200, min_samples_leaf=50, max_features=0.8,
                                              random_state=SEED, n_jobs=-1))


class CharisAdaBoost(FeatureModel):
    name = "adaboost_charis"
    display_name = "AdaBoost"
    feature_set = "charis"
    trained_by = "Charis"
    source = "origin/charis, notebooks/experiments/rf_ensemble; results in Charis-results/AdaBoost"
    changes = "PPG only: her 31 ECG features and 7 raw-PPG statistics are dropped (30 of 68 inputs kept)."
    reported = {"sbp_mae": 13.65, "dbp_mae": 7.59, "data": "Part 1, PPG + ECG, own 70/15/15 split",
                "ppg_only_sbp_mae": 15.10, "ppg_only_dbp_mae": 8.41}

    def make_estimator(self, target):
        # her settings, one regressor per target: 50 rounds, lr 0.05, linear loss, depth-6 trees, leaf 10
        tree = DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=SEED)
        return _imputed(AdaBoostRegressor(tree, n_estimators=50, learning_rate=0.05, loss="linear",
                                          random_state=SEED))


class KatherineLightGBM(FeatureModel):
    name = "lgbm_katherine"
    display_name = "LightGBM"
    feature_set = "katherine"
    trained_by = "Katherine"
    source = "origin/katherine, notebooks/Cuffless.ipynb; results in Katherine-LightGBM/ on main"
    changes = ("PPG only: her 6 ECG statistics are dropped (6 of 12 inputs kept), and the PPG is the cleaned "
               "standard window instead of NeuroKit-cleaned.")
    reported = {"sbp_mae": 13.38, "dbp_mae": 6.83, "data": "Part 1, PPG + ECG, own 80/20 split"}
    importance_method = "split_gain"

    def make_estimator(self, target):
        from lightgbm import LGBMRegressor
        # her settings, one model per target; LightGBM handles missing values itself
        return LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=SEED,
                             importance_type="gain", verbose=-1)


class DropMostlyMissing(BaseEstimator, TransformerMixin):
    """Drops the columns missing in more than `max_missing` of the training rows (Sophia's column filter:
    the dicrotic-notch features are found in only a few windows). Dropped columns get zero importance."""

    def __init__(self, max_missing: float = 0.5):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        self.keep_ = np.isnan(np.asarray(X, dtype=float)).mean(axis=0) <= self.max_missing
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]


class SophiaSVR(FeatureModel):
    name = "svr_sophia"
    display_name = "SVR (RBF kernel)"
    feature_set = "sophia"
    trained_by = "Sophia"
    source = "origin/sophia, notebooks/svr_model.py; results in SVR-sophia/ on main"
    changes = ("44 features recomputed on the cleaned standard window (scipy instead of NeuroKit); her tuned "
               "settings are reused, not re-searched; 2 training windows per recording instead of 10 to keep "
               "SVR training time (which grows with the square of the rows) to minutes.")
    reported = {"sbp_mae": 13.12, "dbp_mae": 6.80, "data": "Part 1, own 80/20 split by recording"}
    train_windows_per_recording = 2            # ~17k rows, close to the ~19k she trained on
    importance_method = "permutation_importance"
    importance_description = ("global permutation importance (increase in training-sample MAE when the feature is "
                              "shuffled, negatives set to 0), the same for every recording, normalized to sum to 1 "
                              "per target")
    # her RandomizedSearchCV results (SVR-sophia/summary.md)
    PARAMS: ClassVar[dict] = {"sbp": {"C": 291.5, "epsilon": 5, "gamma": 0.01},
                              "dbp": {"C": 6.34, "epsilon": 1, "gamma": 0.05}}
    PERMUTATION_ROWS: ClassVar[int] = 1000

    def make_estimator(self, target):
        # her pipeline: drop mostly-missing columns -> median imputation -> StandardScaler -> RBF SVR, per target
        return make_pipeline(DropMostlyMissing(0.5), SimpleImputer(strategy="median"), StandardScaler(),
                             SVR(kernel="rbf", cache_size=1000, **self.PARAMS[target]))

    def fit(self, F, y):
        self._fit_data = (np.asarray(F, dtype=np.float64), np.asarray(y, dtype=np.float64))
        try:
            return super().fit(F, y)
        finally:
            del self._fit_data

    def _importances(self) -> dict:
        # an RBF SVR has no built-in importance; like her notebook, use permutation importance
        F, y = self._fit_data
        rows = np.random.default_rng(SEED).choice(len(F), min(self.PERMUTATION_ROWS, len(F)), replace=False)
        out = {}
        for k, t in enumerate(TARGETS):
            imp = permutation_importance(self.estimators[t], F[rows], y[rows, k], scoring="neg_mean_absolute_error",
                                         n_repeats=3, random_state=SEED).importances_mean
            imp = np.clip(np.nan_to_num(imp), 0, None)
            out[t] = (imp / imp.sum() if imp.sum() > 0 else imp).tolist()
        return out


# Not added (too costly for this app): Emily's Keras ResNet (needs a PyTorch port and about an hour of CPU
# training).
TEAM_FEATURE_MODELS: list[type[FeatureModel]] = [CharisRandomForest, CharisAdaBoost, KatherineLightGBM,
                                                 ZarwahRandomForest, SophiaSVR]
