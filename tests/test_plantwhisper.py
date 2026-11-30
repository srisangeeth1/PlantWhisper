
from audio_processing import extract_features
from plant_detector import PlantStressDetector


def test_audio_feature_extraction():
    import numpy as np

    sample_rate = 48000
    audio = np.zeros(sample_rate, dtype=np.float32)

    features = extract_features(audio, sample_rate)

    assert isinstance(features, dict)
    assert "rms" in features
    assert "peak_amplitude" in features


def test_demo_model_training():
    detector = PlantStressDetector()
    detector.train_demo_model()

    assert detector.model is not None


def test_demo_model_prediction():
    detector = PlantStressDetector()
    detector.train_demo_model()

    features = {
        "rms": 0.01,
        "peak_amplitude": 0.02,
        "low_band_energy": 0.1,
        "mid_band_energy": 0.2,
        "ultrasonic_band_energy": 0.3,
    }

    result = detector.predict(features)

    assert "prediction" in result
    assert "confidence" in result


from agent import PlantWhisperAgent


class FakeDetector:
    def __init__(self, prediction, confidence):
        self.prediction = prediction
        self.confidence = confidence

    def predict(self, features):
        return {
            "prediction": self.prediction,
            "confidence": self.confidence
        }


class FakeAlertSystem:
    def __init__(self):
        self.messages = []

    def send_alert(self, message):
        self.messages.append(message)


def test_agent_monitors_normal_plant():
    detector = FakeDetector("normal", 0.95)
    alerts = FakeAlertSystem()
    agent = PlantWhisperAgent(detector, alerts)

    result = agent.investigate({})

    assert result["action"] == "monitor"
    assert len(alerts.messages) == 1
    assert "MONITOR" in alerts.messages[0]

def test_agent_sends_stress_alert():
    detector = FakeDetector("possible drought stress", 0.95)
    alerts = FakeAlertSystem()
    agent = PlantWhisperAgent(detector, alerts)

    result = agent.investigate({})

    assert result["action"] == "alert"
    assert len(alerts.messages) == 1
    assert "Please inspect the plant" in alerts.messages[0]


def test_agent_handles_low_confidence():
    detector = FakeDetector("possible drought stress", 0.50)
    alerts = FakeAlertSystem()
    agent = PlantWhisperAgent(detector, alerts)

    result = agent.investigate({})

    assert result["action"] == "uncertain"
    assert len(alerts.messages) == 1
    assert "UNCERTAIN" in alerts.messages[0]