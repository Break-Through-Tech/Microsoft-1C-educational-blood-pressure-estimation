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
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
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
            "description": "global importance learned in training (the same for every recording), "
                           "normalized to sum to 1 per target",
            "features": {n: {"sbp": self.importances["sbp"][i], "dbp": self.importances["dbp"][i]}
                         for i, n in enumerate(self.feature_names)},
        }

    importance_method: ClassVar[str] = "impurity_importance"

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
    display_name = "Random Forest (Zarwah)"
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
    display_name = "Random Forest (Charis)"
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
    display_name = "AdaBoost (Charis)"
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
    display_name = "LightGBM (Katherine)"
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


# Not added (too costly for this app): Sophia's SVR (training time grows with the square of the rows, and
# her 44 features take ~15 min to extract for the dataset) and Emily's Keras ResNet (needs a PyTorch port and
# about an hour of CPU training).
TEAM_FEATURE_MODELS: list[type[FeatureModel]] = [CharisRandomForest, CharisAdaBoost, KatherineLightGBM,
                                                 ZarwahRandomForest]
