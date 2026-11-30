
"""
PlantWhisper - Automatic Microphone Monitoring Service
"""

import time
import threading
from pathlib import Path
from datetime import datetime

import sounddevice as sd
import soundfile as sf

from autonomous_runner import (
    PlantWhisperRunner,
    INCOMING,
    WORKSPACE
)

MICROPHONE_DEVICE = 1
SAMPLE_RATE = 44100
CHANNELS = 1
RECORD_SECONDS = 10

# Monitor every 60 minutes
INTERVAL_SECONDS = 60 * 60


def record_plant_audio():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = f"plant_monitor_{timestamp}.wav"
    output_path = INCOMING / filename

    print("\nStarting automatic plant audio recording...")

    recording = sd.rec(
        int(RECORD_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        device=MICROPHONE_DEVICE
    )

    sd.wait()

    sf.write(
        str(output_path),
        recording,
        SAMPLE_RATE,
        subtype="PCM_16"
    )

    print(f"Recording saved: {output_path}")


def main():

    print("\n🌱 PlantWhisper Automatic Monitoring")
    print("Microphone: Realtek Laptop Microphone")
    print("Recording duration: 10 seconds")
    print("Monitoring interval: 1 hour")

    runner = PlantWhisperRunner()

    agent_thread = threading.Thread(
        target=runner.run_forever,
        daemon=True
    )

    agent_thread.start()

    try:
        while not (WORKSPACE / "STOP").exists():

            record_plant_audio()

            print("Next recording scheduled in 1 hour.")

            for _ in range(INTERVAL_SECONDS):
                if (WORKSPACE / "STOP").exists():
                    break
                time.sleep(1)

    except KeyboardInterrupt:
        print("\nMonitoring interrupted.")

    finally:
        (WORKSPACE / "STOP").touch()
        agent_thread.join(timeout=10)
        print("Monitoring service stopped.")


if __name__ == "__main__":
    main()
