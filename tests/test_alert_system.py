
from alert_system import AlertSystem


def test_alert_is_recorded():
    alert_system = AlertSystem()

    result = alert_system.send_alert("Possible drought stress detected")

    assert len(alert_system.alerts) == 1
    assert result["message"] == "Possible drought stress detected"


def test_alert_is_marked_as_demo_without_credentials(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    alert_system = AlertSystem()

    result = alert_system.send_alert("Please inspect the plant")

    assert result["status"] == "DEMO - NOT SENT BY SMS"
    assert "time" in result
