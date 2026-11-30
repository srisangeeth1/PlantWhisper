
"""
PlantWhisper - Autonomous Monitoring Agent
"""

from datetime import datetime, timezone


class PlantWhisperAgent:
    def __init__(self, detector, alert_system):
        self.detector = detector
        self.alert_system = alert_system
        self.history = []

    def investigate(self, features):
        prediction = self.detector.predict(features)

        confidence = prediction["confidence"]
        stress = prediction["prediction"]

        if confidence < 0.70:
            action = "uncertain"
            message = "Insufficient confidence. Request another recording."

        elif stress == "normal":
            action = "monitor"
            message = "No stress pattern detected by the demo model."

        else:
            action = "alert"
            message = (
                f"Possible plant stress pattern: {stress}. "
                "Please inspect the plant."
            )

        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prediction": stress,
            "confidence": round(confidence, 3),
            "action": action,
            "message": message,
            "experimental": True
        }

        self.history.append(result)

        notification = (
            "PlantWhisper Monitoring Update\n\n"
            f"Prediction: {stress}\n"
            f"Confidence: {round(confidence * 100, 1)}%\n"
            f"Action: {action.upper()}\n"
            f"Result: {message}\n\n"
            "Note: Experimental demo model. Please verify manually."
        )

        self.alert_system.send_alert(notification)

        return result
