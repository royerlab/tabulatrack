from functools import cache
from typing import Any

import numpy as np


class PriorBalanced:
    """Divide a classifier's probabilities by the class prior of its labels."""

    def __init__(self, clf: Any) -> None:
        self.clf = clf

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PriorBalanced":
        """Fit on the context rows ``X`` with labels ``y``."""
        self.clf.fit(X, y)
        self.classes_ = np.asarray(self.clf.classes_)
        counts = np.array([(np.asarray(y) == c).sum() for c in self.classes_])
        self.prior_ = counts / counts.sum()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities of the rows ``X``."""
        p = np.asarray(self.clf.predict_proba(X), dtype=np.float64) / self.prior_
        out: np.ndarray = p / p.sum(axis=1, keepdims=True)
        return out


class SingleClassSafe:
    """Classifier wrapper that accepts a context with a single class."""

    def __init__(self, clf: Any) -> None:
        self.clf = clf

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SingleClassSafe":
        """Fit on the context rows ``X`` with labels ``y``."""
        self.classes_ = np.unique(y)
        self._single = self.classes_.size == 1
        if not self._single:
            self.clf.fit(X, y)
            self.classes_ = np.asarray(self.clf.classes_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities of the rows ``X``."""
        if self._single:
            return np.ones((len(X), 1))
        p: np.ndarray = self.clf.predict_proba(X)
        return p


def _tabpfn(version: str, temperature: float, n_estimators: int, device: str) -> Any:
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    return TabPFNClassifier.create_default_for_version(
        getattr(ModelVersion, version),
        n_estimators=n_estimators,
        softmax_temperature=temperature,
        average_before_softmax=False,  # tabpfn >= 10.1 defaults to 'auto'
        balance_probabilities=True,
        ignore_pretraining_limits=True,
        device=device,
        random_state=0,
    )


def _tabicl(n_estimators: int, device: str) -> Any:
    from tabicl import TabICLClassifier

    return TabICLClassifier(
        n_estimators=n_estimators,
        softmax_temperature=0.9,
        average_logits=True,
        kv_cache=True,
        checkpoint_version="tabicl-classifier-v2-20260212.ckpt",
        device=device,
        use_amp=True,
        use_fa3=False,
        random_state=0,
        verbose=False,
    )


class _InfAsNaN:
    def __init__(self, clf: Any) -> None:
        self.clf = clf

    @staticmethod
    def _clean(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.where(np.isinf(X), np.nan, X)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_InfAsNaN":
        """Fit on the context rows ``X`` with labels ``y``."""
        self.clf.fit(self._clean(X), y)
        self.classes_ = np.asarray(self.clf.classes_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities of the rows ``X``."""
        p: np.ndarray = self.clf.predict_proba(self._clean(X))
        return p


def _causilo(n_estimators: int, device: str) -> Any:
    from causilo import CausiloClassifier

    return _InfAsNaN(
        CausiloClassifier(
            n_estimators=n_estimators,
            random_state=0,
            device="cuda:0" if device == "cuda" else device,
            use_kv_cache=False,
            retain_preprocessing=True,
        )
    )


@cache
def _kumo_model(size: str, device: str) -> Any:
    import sdm

    return sdm.models.KumoTabular(task="classification", size=size, device=device)


class Kumo:
    """KumoTabular classifier with a scikit-learn interface."""

    def __init__(self, size: str, n_estimators: int, device: str) -> None:
        self.size, self.n_estimators, self.device = size, n_estimators, device

    def _autocast(self) -> Any:
        import torch

        return torch.autocast(
            "cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Kumo":
        """Fit on the context rows ``X`` with labels ``y``."""
        import torch

        self.classes_ = np.unique(y)
        model = _kumo_model(self.size, self.device)
        x = torch.as_tensor(np.asarray(X, np.float32), device=self.device)
        codes = np.searchsorted(self.classes_, y)
        yy = torch.as_tensor(codes, dtype=torch.int64, device=self.device)[:, None]
        gen = torch.Generator(device=self.device).manual_seed(0)
        model.clear()
        with torch.no_grad(), self._autocast():
            model.fit(x=x, y=yy, num_estimators=self.n_estimators, generator=gen)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities of the rows ``X``."""
        import torch

        model = _kumo_model(self.size, self.device)
        x = torch.as_tensor(np.asarray(X, np.float32), device=self.device)
        parts = []
        with torch.no_grad(), self._autocast():
            for i in range(0, len(x), 16384):
                out = model.predict(x[i : i + 16384])
                parts.append(out.numerical.float().cpu().numpy())
        return np.concatenate(parts)


class TabDPT:
    """TabDPT classifier with a scikit-learn interface."""

    def __init__(self, n_estimators: int, device: str) -> None:
        from tabdpt import TabDPTClassifier

        self.model = TabDPTClassifier(
            device=device, compile=False, use_flash=True, verbose=False
        )
        self.n_estimators = n_estimators

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabDPT":
        """Fit on the context rows ``X`` with labels ``y``."""
        self.classes_ = np.unique(y)
        self.model.fit(np.asarray(X, np.float32), np.searchsorted(self.classes_, y))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities of the rows ``X``."""
        p: np.ndarray = self.model.ensemble_predict_proba(
            np.asarray(X, np.float32), n_ensembles=self.n_estimators, seed=0
        )
        return p


def _catboost(n_estimators: int, device: str) -> Any:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        random_seed=0, verbose=0, allow_writing_files=False, thread_count=-1
    )


TABPFN = {
    "tabpfn-v3.5": ("V3_5", 1.0, None),
    "tabpfn-v3.5-fast": ("V3_5_FAST", 1.0, 4),
    "tabpfn-v3": ("V3", 0.9, None),
    "tabpfn-v2": ("V2", 0.9, None),
}
OTHERS = {
    "causilo": _causilo,
    "tabicl-v2": _tabicl,
    "kumo-medium": lambda n, dev: Kumo("medium", n, dev),
    "kumo-large": lambda n, dev: Kumo("large", n, dev),
    "tabdpt-1.3": TabDPT,
    "catboost": _catboost,
}


def make_classifier(name: str, n_estimators: int, device: str) -> Any:
    """Build the scorer ``name``: a TabPFN version or one of ``OTHERS``."""
    if name in TABPFN:
        version, temperature, fixed_n = TABPFN[name]
        return _tabpfn(version, temperature, fixed_n or n_estimators, device)
    return SingleClassSafe(PriorBalanced(OTHERS[name](n_estimators, device)))
