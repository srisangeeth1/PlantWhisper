
"""
PlantWhisper - Autonomous Experiment Runner

Watches an incoming folder, validates WAV recordings,
analyses them and saves reports and audit records.
"""

import json
import shutil
import time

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

MAX_FILE_SIZE = 100 * 1024 * 1024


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

    def move_to_folder(self, audio_path, target_folder):
        """Move a recording without overwriting an existing file."""

        destination = target_folder / audio_path.name

        if destination.exists():
            timestamp = datetime.now(timezone.utc).strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            destination = target_folder / (
                f"{audio_path.stem}_{timestamp}{audio_path.suffix}"
            )

        shutil.move(str(audio_path), str(destination))

        return destination

    def process_recording(self, audio_path):

        audio_path = Path(audio_path)

        # Validate the recording path.
        try:
            audio_path = audio_path.resolve()
            incoming_dir = INCOMING.resolve()

            if not audio_path.is_relative_to(incoming_dir):
                raise ValueError(
                    "Access denied: file is outside incoming folder"
                )

        except (OSError, ValueError) as error:
            print(f"Rejected unsafe path: {error}")
            return None

        try:

            # Validate file size.
            file_size = audio_path.stat().st_size

            if file_size > MAX_FILE_SIZE:

                self.log_event(
                    "recording_rejected",
                    {
                        "filename": audio_path.name,
                        "reason": "File exceeds 100 MB limit"
                    }
                )

                self.move_to_folder(audio_path, REJECTED)

                print(f"Rejected: {audio_path.name}")
                print("Reason: File exceeds 100 MB limit")

                return None

            # Load and validate audio.
            audio, sample_rate = load_audio(audio_path)

            # Extract audio features.
            features = extract_features(audio, sample_rate)

            # Make an agent decision.
            result = self.agent.investigate(features)

            # Build report.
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

            # Save report once.
            timestamp = datetime.now(timezone.utc).strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            report_name = (
                audio_path.stem + "_" + timestamp + "_report.json"
            )

            report_path = REPORTS / report_name

            with report_path.open("w", encoding="utf-8") as file:
                json.dump(report, file, indent=4)

            # Move completed recording.
            self.move_to_folder(audio_path, PROCESSED)

            # Record successful processing.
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

            # Record rejection.
            self.log_event(
                "recording_rejected",
                {
                    "filename": audio_path.name,
                    "reason": str(error)
                }
            )

            # Move rejected recording if it still exists.
            if audio_path.exists():
                self.move_to_folder(audio_path, REJECTED)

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

                # Kill switch.
                if (WORKSPACE / "STOP").exists():
                    print("STOP file detected. Shutting down.")
                    break

                # Find incoming WAV files.
                recordings = sorted(
                    path
                    for path in INCOMING.iterdir()
                    if path.is_file() and path.suffix.lower() == ".wav"
                )

                for audio_path in recordings:

                    if audio_path.name in attempted_files:
                        continue

                    # Check whether the file has stopped changing.
                    try:
                        file_stat = audio_path.stat()

                        current_state = (
                            file_stat.st_size,
                            file_stat.st_mtime_ns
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

                    print(
                        f"\nNew recording found: {audio_path.name}"
                    )

                    self.process_recording(audio_path)

                # Check the incoming folder every two seconds.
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
