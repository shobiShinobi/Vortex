"""
Machine-learning detector: trains a classifier on clean vs stego images.

Default model: SVM with RBF kernel (works well on SPAM features).
Other options: random forest ("rf"), gradient boosting ("gb").
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import FEATURE_NAMES, extract_features

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "detector.joblib"


def build_model(kind: str = "svm"):
    if kind == "svm":
        # Calibration turns SVM scores into probabilities (0..1).
        return make_pipeline(StandardScaler(),
                             CalibratedClassifierCV(SVC(kernel="rbf", C=10.0, gamma="scale"),
                                                    ensemble=False))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=0)
    if kind == "gb":
        return HistGradientBoostingClassifier(max_iter=300, random_state=0)
    raise ValueError(f"Unknown model kind: {kind}")


class StegoDetector:
    def __init__(self, model=None, meta: dict | None = None):
        self.model = model
        self.meta = meta or {}

    # ---------------------------------------------------------------- train
    def fit(self, X: np.ndarray, y: np.ndarray, kind: str = "svm", meta: dict | None = None):
        self.model = build_model(kind)
        self.model.fit(X, y)
        self.meta = {"kind": kind, "n_features": X.shape[1],
                     "feature_names": FEATURE_NAMES, **(meta or {})}
        return self

    # ---------------------------------------------------------------- predict
    def predict_proba_features(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict_image(self, img: np.ndarray) -> float:
        """Probability (0..1) that the image hides data."""
        f = extract_features(img)[None, :]
        return float(self.predict_proba_features(f)[0])

    # ---------------------------------------------------------------- save / load
    def save(self, path: str | Path = DEFAULT_MODEL_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "StegoDetector":
        d = joblib.load(path)
        return cls(d["model"], d["meta"])

    @staticmethod
    def exists(path: str | Path = DEFAULT_MODEL_PATH) -> bool:
        return Path(path).exists()
