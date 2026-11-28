
"""
PlantWhisper - Plant Stress Classifier
Uses a trained machine-learning model.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier


FEATURE_NAMES = [
    "rms",
    "peak_amplitude",
    "low_band_energy",
    "mid_band_energy",
    "ultrasonic_band_energy",
]


class PlantStressDetector:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
        self.is_trained = False

    def train_demo_model(self):
        """
        Train a demonstration model using synthetic features.
        This is only for software testing, not scientific diagnosis.
        """
        rng = np.random.default_rng(42)

        normal = rng.normal(
            [0.03, 0.10, 0.75, 0.20, 0.05],
            [0.01, 0.02, 0.05, 0.05, 0.02],
            size=(100, 5)
        )

        drought = rng.normal(
            [0.08, 0.25, 0.30, 0.25, 0.45],
            [0.02, 0.05, 0.08, 0.08, 0.08],
            size=(100, 5)
        )

        damaged = rng.normal(
            [0.15, 0.45, 0.20, 0.45, 0.35],
            [0.03, 0.08, 0.08, 0.10, 0.08],
            size=(100, 5)
        )

        X = np.vstack([normal, drought, damaged])

        y = np.array(
            ["normal"] * 100
            + ["possible_drought_stress"] * 100
            + ["possible_damage"] * 100
        )

        self.model.fit(X, y)
        self.is_trained = True

    def predict(self, features):
        if not self.is_trained:
            raise RuntimeError("Model has not been trained.")

        values = np.array([
            features[name] for name in FEATURE_NAMES
        ]).reshape(1, -1)

        probabilities = self.model.predict_proba(values)[0]
        index = int(np.argmax(probabilities))

        return {
            "prediction": str(self.model.classes_[index]),
            "confidence": float(probabilities[index]),
            "experimental": True
        }
