
"""
PlantWhisper - Autonomous Experiment Runner

Watches an incoming folder, validates WAV recordings,
analyses them and saves reports and audit records.
"""

import json
import time
import shutil

from pathlib import Path
from datetime import datetime, timezone

from audio_processing import load_audio, extract_features
from plant_detector import PlantStressDetector
from alert_system import AlertSystem
from agent import PlantWhisperAgent


# PROJECT DIRECTORIES

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "agent_workspace"

INCOMING = WORKSPACE / "incoming"
PROCESSED = WORKSPACE / "processed"
REJECTED = WORKSPACE / "rejected"
REPORTS = WORKSPACE / "reports"
AUDIT = WORKSPACE / "audit"


# CREATE REQUIRED DIRECTORIES

for folder in [INCOMING, PROCESSED, REJECTED, REPORTS, AUDIT]:
    folder.mkdir(parents=True, exist_ok=True)


# AUTONOMOUS RUNNER

class PlantWhisperRunner:

    def __init__(self):

        self.detector = PlantStressDetector()
        self.detector.train_demo_model()

        self.alert_system = AlertSystem()

        self.agent = PlantWhisperAgent(
            self.detector,
            self.alert_system
        )

        self.running = False

    def log_event(self, event, details):

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "details": details
        }

        log_file = AUDIT / "agent_audit.jsonl"

        with log_file.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    def process_recording(self, audio_path):
        audio_path = Path(audio_path)
        try:
            audio_path = audio_path.resolve()
            incoming_dir = INCOMING.resolve()

            if not audio_path.is_relative_to(incoming_dir):
                raise ValueError("Access denied: file is outside incoming folder")

        except (OSError, ValueError) as error:
            print(f"Rejected unsafe path: {error}")
            return None
        if audio_path.stat().st_size > 100 * 1024 * 1024:
            self.log_event(
                "recording_rejected",
                {
                    "filename": audio_path.name,
                    "reason": "File exceeds 100 MB limit"
                }
            )

            destination = REJECTED / audio_path.name

            if destination.exists():
                timestamp = datetime.now(timezone.utc).strftime(
                    "%Y%m%d_%H%M%S_%f"
                )
                destination = REJECTED / (
                    f"{audio_path.stem}_{timestamp}{audio_path.suffix}"
                )

            shutil.move(str(audio_path), str(destination))
        try:
            # Load and validate audio
            audio, sample_rate = load_audio(audio_path)

            # Extract audio features
            features = extract_features(audio, sample_rate)

            # Make an agent decision
            result = self.agent.investigate(features)

            # Build report
            report = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "filename": audio_path.name,
                "sample_rate": int(sample_rate),
                "duration_seconds": len(audio) / sample_rate,
                "features": features,
                "agent_decision": result,
                "scientific_status": (
                    "Experimental demonstration using synthetic "
                    "training data. Not a validated plant diagnosis."
                )
            }

            # Save report using a unique filename
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            report_name = audio_path.stem + "_" + timestamp + "_report.json"
            report_path = REPORTS / report_name

            with report_path.open("w", encoding="utf-8") as file:
                json.dump(report, file, indent=4)

            with report_path.open("w", encoding="utf-8") as file:
                json.dump(report, file, indent=4)

            # Move completed recording
            # Move completed recording
            destination = PROCESSED / audio_path.name

            if destination.exists():
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
                destination = PROCESSED / f"{audio_path.stem}_{timestamp}{audio_path.suffix}"

            shutil.move(str(audio_path), str(destination))

            self.log_event(
                "recording_processed",
                {
                    "filename": audio_path.name,
                    "report": report_name,
                    "action": result["action"]
                }
            )

            print(f"Processed: {audio_path.name}")
            print(f"Decision: {result['action']}")
            print(f"Report: {report_path}")

            return report

        except Exception as error:

            self.log_event(
                "recording_rejected",
                {
                    "filename": audio_path.name,
                    "reason": str(error)
                }
            )

            if audio_path.exists():
                destination = REJECTED / audio_path.name

                if destination.exists():
                    timestamp = datetime.now(timezone.utc).strftime(
                        "%Y%m%d_%H%M%S_%f"
                    )
                    destination = REJECTED / (
                        f"{audio_path.stem}_{timestamp}{audio_path.suffix}"
                    )

                shutil.move(str(audio_path), str(destination))

            print(f"Rejected: {audio_path.name}")
            print(f"Reason: {error}")

            return None

    def run_forever(self):

        print("\nPlantWhisper Autonomous Agent Started")
        print(f"Watching folder: {INCOMING}")
        print("Press Ctrl + C to stop.")
        print("Create a STOP file in agent_workspace to stop safely.\n")

        self.running = True
        attempted_files = set()
        observed_files = {}

        try:
            while self.running:

                # Kill switch
                if (WORKSPACE / "STOP").exists():
                    print("STOP file detected. Shutting down.")
                    break

                # Find incoming WAV files
                recordings = sorted(
    path for path in INCOMING.iterdir()
    if path.is_file() and path.suffix.lower() == ".wav"
)

                for audio_path in recordings:

                    if audio_path.name in attempted_files:
                        continue

                    try:
                        current_state = (
                            audio_path.stat().st_size,
                            audio_path.stat().st_mtime_ns
                        )
                    except OSError:
                        continue

                    previous_state = observed_files.get(audio_path.name)

                    if previous_state != current_state:
                        observed_files[audio_path.name] = current_state
                        continue

                    if not self.running:
                        break

                    attempted_files.add(audio_path.name)

                    print(f"\nNew recording found: {audio_path.name}")

                    self.process_recording(audio_path)

                time.sleep(2)

                time.sleep(2)

        except KeyboardInterrupt:
            print("\nKeyboard interrupt received.")

        finally:
            self.running = False

            self.log_event(
                "agent_stopped",
                {"reason": "Safe shutdown"}
            )

            print("PlantWhisper Agent stopped safely.")


# PROGRAM ENTRY POINT

if __name__ == "__main__":

    runner = PlantWhisperRunner()
    runner.run_forever()
