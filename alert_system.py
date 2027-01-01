
"""
PlantWhisper - Farmer Alert System

Telegram notifications with safe demo fallback.
"""

import os
import json
import urllib.request
import urllib.parse
from datetime import datetime, timezone


class AlertSystem:

    def __init__(self):
        self.alerts = []
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")

    def send_alert(self, message):

        alert = {
            "time": datetime.now(timezone.utc).isoformat(),
            "message": message,
            "status": "DEMO - TELEGRAM NOT CONFIGURED"
        }

        if not self.bot_token or not self.chat_id:

            print("\n🌱 PLANTWHISPER ALERT")
            print(message)
            print("Telegram not configured. Demo alert only.\n")

        else:

            try:

                url = (
                    f"https://api.telegram.org/bot"
                    f"{self.bot_token}/sendMessage"
                )

                payload = urllib.parse.urlencode({
                    "chat_id": self.chat_id,
                    "text": f"🌱 PlantWhisper Alert\n\n{message}"
                }).encode("utf-8")

                request = urllib.request.Request(
                    url,
                    data=payload,
                    method="POST"
                )

                with urllib.request.urlopen(
                    request,
                    timeout=10
                ) as response:

                    result = json.loads(
                        response.read().decode("utf-8")
                    )

                if result.get("ok") is True:

                    alert["status"] = "SENT TO TELEGRAM"
                    print("PlantWhisper Telegram notification sent!")

                else:

                    alert["status"] = "TELEGRAM DELIVERY FAILED"
                    print("Telegram API rejected the notification.")

            except Exception as error:

                alert["status"] = "TELEGRAM DELIVERY FAILED"

                print(
                    f"Telegram notification failed: "
                    f"{type(error).__name__}"
                )

        self.alerts.append(alert)

        return alert
