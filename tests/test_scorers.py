import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

from tabulatrack import scorers

X = np.array([[0.0, 1.0], [1.0, 0.0], [np.inf, 2.0], [3.0, 1.0]])
Y = np.array([0, 0, 0, 1])


class _Fake:
    """Stand-in for a classifier package: records its arguments, predicts 0.75."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_Fake":
        self.seen = np.asarray(X)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile([0.25, 0.75], (len(X), 1))

    def ensemble_predict_proba(self, X: np.ndarray, **kw: Any) -> np.ndarray:
        self.ensemble_kw = kw
        return self.predict_proba(X)


def _module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any) -> None:
    monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))


def test_prior_balanced_divides_by_prior() -> None:
    p = scorers.PriorBalanced(_Fake()).fit(X, Y).predict_proba(X)
    # prior (0.75, 0.25): (0.25 / 0.75, 0.75 / 0.25) normalized
    np.testing.assert_allclose(p[0], [0.1, 0.9])


def test_single_class_safe() -> None:
    clf = scorers.SingleClassSafe(_Fake()).fit(X, np.zeros(4, int))
    assert clf.predict_proba(X).shape == (4, 1)
    clf = scorers.SingleClassSafe(_Fake()).fit(X, Y)
    assert clf.predict_proba(X).shape == (4, 2)


@pytest.mark.parametrize(
    ("name", "version", "temperature", "n"),
    [
        ("tabpfn-v3.5", "V3_5", 1.0, 8),
        ("tabpfn-v3.5-fast", "V3_5_FAST", 1.0, 4),
        ("tabpfn-v3", "V3", 0.9, 8),
        ("tabpfn-v2", "V2", 0.9, 8),
    ],
)
def test_tabpfn_pinned_arguments(
    monkeypatch: pytest.MonkeyPatch, name: str, version: str, temperature: float, n: int
) -> None:
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    seen: dict[str, Any] = {}

    def fake(cls: Any, v: Any, **kw: Any) -> str:
        seen.update(kw, version=v)
        return "clf"

    monkeypatch.setattr(
        TabPFNClassifier, "create_default_for_version", classmethod(fake)
    )
    assert scorers.make_classifier(name, 8, "cpu") == "clf"
    assert seen["version"] == getattr(ModelVersion, version)
    assert seen["softmax_temperature"] == temperature
    assert seen["n_estimators"] == n
    assert seen["average_before_softmax"] is False
    assert seen["balance_probabilities"] is True


def test_tabicl_causilo_catboost(monkeypatch: pytest.MonkeyPatch) -> None:
    _module(monkeypatch, "tabicl", TabICLClassifier=_Fake)
    _module(monkeypatch, "causilo", CausiloClassifier=_Fake)
    _module(monkeypatch, "catboost", CatBoostClassifier=_Fake)

    tabicl = scorers.make_classifier("tabicl-v2", 4, "cpu")
    inner = tabicl.clf.clf
    assert inner.kwargs["softmax_temperature"] == 0.9
    assert inner.kwargs["checkpoint_version"].startswith("tabicl-classifier-v2")

    causilo = scorers.make_classifier("causilo", 4, "cuda")
    causilo.fit(X, Y)
    p = causilo.predict_proba(X)
    infnan = causilo.clf.clf
    assert infnan.clf.kwargs["device"] == "cuda:0"
    assert np.isnan(infnan.clf.seen[2, 0])  # inf passed on as NaN
    assert p.shape == (4, 2)

    catboost = scorers.make_classifier("catboost", 4, "cpu").fit(X, Y)
    assert catboost.predict_proba(X).shape == (4, 2)


def test_tabdpt(monkeypatch: pytest.MonkeyPatch) -> None:
    _module(monkeypatch, "tabdpt", TabDPTClassifier=_Fake)
    clf = scorers.make_classifier("tabdpt-1.3", 3, "cpu").fit(X, Y)
    assert clf.predict_proba(X).shape == (4, 2)
    assert clf.clf.clf.model.ensemble_kw == {"n_ensembles": 3, "seed": 0}


class _FakeKumo:
    def __init__(self, **kw: Any) -> None:
        self.kw = kw

    def clear(self) -> None:
        self.fitted = False

    def fit(self, x: Any, y: Any, num_estimators: int, generator: Any) -> None:
        self.fitted, self.num_estimators = True, num_estimators

    def predict(self, x: Any) -> Any:
        p = torch.tensor([[0.25, 0.75]]).repeat(len(x), 1)
        return types.SimpleNamespace(numerical=p)


@pytest.mark.parametrize("size", ["medium", "large"])
def test_kumo(monkeypatch: pytest.MonkeyPatch, size: str) -> None:
    _module(monkeypatch, "sdm", models=types.SimpleNamespace(KumoTabular=_FakeKumo))
    scorers._kumo_model.cache_clear()
    clf = scorers.make_classifier(f"kumo-{size}", 2, "cpu").fit(X, Y)
    assert clf.predict_proba(X).shape == (4, 2)
    model = scorers._kumo_model(size, "cpu")
    assert model.kw["size"] == size and model.num_estimators == 2
    scorers._kumo_model.cache_clear()


def test_unknown_model() -> None:
    with pytest.raises(KeyError):
        scorers.make_classifier("no-such-model", 1, "cpu")
