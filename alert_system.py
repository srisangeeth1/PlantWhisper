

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
