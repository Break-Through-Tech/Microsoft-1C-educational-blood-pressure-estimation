"""Teammates' feature models: feature extraction on standard windows, fit / predict / save / load, explanations."""
import numpy as np
import pytest

from src.demo_data import make_demo_samples
from src.features import FEATURE_SETS, compute_features, feature_names
from src.models.team import TEAM_FEATURE_MODELS


@pytest.fixture(scope="module")
def samples():
    s = make_demo_samples()
    return s["X"], s["y"]


@pytest.mark.parametrize("fset", sorted(FEATURE_SETS))
def test_features_have_declared_columns(samples, fset):
    X, _ = samples
    F = compute_features(fset, X)
    assert F.shape == (len(X), len(feature_names(fset)))
    assert np.isfinite(F).mean() > 0.9            # NaN only where a feature is undefined (e.g. too few beats)


def test_features_handle_a_flat_window():
    flat = np.zeros((1, 1, 625), dtype=np.float32)
    for fset in FEATURE_SETS:
        assert compute_features(fset, flat).shape == (1, len(feature_names(fset)))


@pytest.mark.parametrize("cls", TEAM_FEATURE_MODELS, ids=lambda c: c.name)
def test_fit_predict_save_load(samples, cls, tmp_path):
    X, y = samples
    model = cls()
    F = model.featurize(X)
    model.fit(F, y)
    pred = model.predict(F)
    assert pred.shape == (len(X), 2) and np.isfinite(pred).all()

    path = tmp_path / cls.name / "model.joblib"
    model.save(path)
    loaded = cls.load(path)
    np.testing.assert_allclose(loaded.predict(F), pred, rtol=1e-6)

    e = loaded.explain(F[:1])
    assert set(e["features"]) == set(model.feature_names)
    for t in ("sbp", "dbp"):
        total = sum(v[t] for v in e["features"].values())
        assert total == pytest.approx(1.0, abs=1e-6) or total == 0
    info = loaded.info()
    assert info["retrained"] and info["trained_by"] and info["input_kind"] == "features"


def test_load_rejects_another_models_artifact(samples, tmp_path):
    X, y = samples
    a, b = TEAM_FEATURE_MODELS[0], TEAM_FEATURE_MODELS[1]
    m = a()
    m.fit(m.featurize(X), y)
    m.save(tmp_path / "m.joblib")
    with pytest.raises(ValueError):
        b.load(tmp_path / "m.joblib")
