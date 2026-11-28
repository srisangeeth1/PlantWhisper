

"""
PlantWhisper - Farmer Alert System
Safe demonstration notification system.
"""

from datetime import datetime, timezone


class AlertSystem:
    def __init__(self):
        self.alerts = []

    def send_alert(self, message):
        alert = {
            "time": datetime.now(timezone.utc).isoformat(),
            "message": message,
            "status": "DEMO - NOT SENT BY SMS"
        }

        self.alerts.append(alert)

        print("\n🌱 PLANTWHISPER ALERT")
        print(message)
        print("SMS provider not connected. No real SMS sent.\n")

        return alert

    
from alert_system import AlertSystem


def test_alert_is_recorded():
    alert_system = AlertSystem()

    result = alert_system.send_alert("Possible drought stress detected")

    assert len(alert_system.alerts) == 1
    assert result["message"] == "Possible drought stress detected"


def test_alert_is_marked_as_demo():
    alert_system = AlertSystem()

    result = alert_system.send_alert("Please inspect the plant")

    assert result["status"] == "DEMO - NOT SENT BY SMS"
    assert "time" in result

