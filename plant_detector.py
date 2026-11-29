

"""
PlantWhisper - Plant Stress Classifier
Uses a demonstration machine-learning model.
"""

import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

        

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
        self.accuracy = 0.0
        self.confusion_matrix = None
        self.classification_report = {}

    def train_demo_model(self):

        """
        Train a demonstration model using synthetic features.
        This is for software testing, not scientific diagnosis.
        """

        rng = np.random.default_rng(42)

        # Normal plant demonstration data
        normal = rng.normal(
            [0.03, 0.10, 0.75, 0.20, 0.05],
            [0.01, 0.02, 0.05, 0.05, 0.02],
            size=(100, 5)
        )

        # Possible drought stress demonstration data
        drought = rng.normal(
            [0.08, 0.25, 0.30, 0.25, 0.45],
            [0.02, 0.05, 0.08, 0.08, 0.08],
            size=(100, 5)
        )

        # Possible plant damage demonstration data
        damaged = rng.normal(
            [0.15, 0.45, 0.20, 0.45, 0.35],
            [0.03, 0.08, 0.08, 0.10, 0.08],
            size=(100, 5)
        )

        # Combine all synthetic features
        X = np.vstack([
            normal,
            drought,
            damaged
        ])

        # Create labels
        y = np.array(
            ["normal"] * 100
            + ["possible_drought_stress"] * 100
            + ["possible_damage"] * 100
        )

        # Split training and testing data
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        # Train model
        self.model.fit(X_train, y_train)

        # Test model
        y_pred = self.model.predict(X_test)

        # Calculate accuracy
        self.accuracy = accuracy_score(
            y_test,
            y_pred
        )

        # Generate classification report
        self.classification_report = classification_report(
            y_test,
            y_pred,
            output_dict=True
        )

        self.confusion_matrix = confusion_matrix(
            y_test,
            y_pred,
            labels=self.model.classes_
        )

        self.is_trained = True

    def predict(self, features):

        if not self.is_trained:

            raise RuntimeError(
                "Model has not been trained."
            )

        values = np.array([
            features[name]
            for name in FEATURE_NAMES
        ]).reshape(1, -1)

        probabilities = self.model.predict_proba(values)[0]

        index = int(np.argmax(probabilities))

        return {
            "prediction": str(
                self.model.classes_[index]
            ),

            "confidence": float(
                probabilities[index]
            ),

            "experimental": True
        }
