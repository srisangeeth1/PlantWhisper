PlantWhisper 🌱🔊
An Experimental Autonomous Plant Audio Monitoring Agent
PlantWhisper is an experimental software project that explores how audio signals can be used to monitor possible plant stress patterns.
It combines audio processing, an experimental machine learning model, and an autonomous monitoring workflow to analyse incoming WAV recordings and generate reports automatically.
🚀 Key Features

Audio recording analysis using Python.
Audio feature extraction, including RMS, peak amplitude, and frequency-band energy.
Experimental machine learning classification.
Autonomous monitoring of an incoming recordings folder.
Optional automatic microphone recording using a laptop microphone.
Automatic validation and rejection of invalid recordings.
Automatic JSON report generation.
Audit logging of agent actions.
Safe shutdown using a STOP file.
Duplicate filename protection.
Streamlit dashboard for visualising project results.

🤖 Autonomous Agent Workflow

Monitors the incoming folder for new WAV recordings.
Waits until a recording has finished being written.
Validates the file and checks its size.
Extracts audio features.
Runs the experimental plant-stress classifier.
Decides whether to monitor, alert, or mark the result uncertain.
Saves a structured JSON report.
Moves processed or rejected recordings into separate folders.
Records actions in an audit log.

🛠️ Technology Stack

Python
Streamlit
NumPy
SciPy
SoundFile
Scikit-learn
Matplotlib
SoundDevice
Pytest

▶️ Run the Dashboard
streamlit run app.py

▶️ Run the Autonomous Agent
python autonomous_runner.py

Place WAV recordings in:
agent_workspace/incoming/

The agent automatically processes eligible recordings.
To stop safely, create an empty file named STOP inside agent_workspace/.
🎙️ Automatic Microphone Monitoring
PlantWhisper also includes an experimental microphone monitoring service.
Run:
python microphone_monitor.py

The service:

Records 10 seconds of audio using the configured laptop microphone.
Saves recordings in the incoming folder.
Runs the autonomous processing agent.
Repeats recording at one-hour intervals.

Keep the laptop microphone close to the plant for meaningful plant-related recordings. The laptop must remain powered on while monitoring.
Press Ctrl + C to stop the monitoring service safely.
🧪 Run Tests
python -m pytest -v

⚠️ Scientific Limitations
PlantWhisper is an experimental demonstration, not a validated agricultural diagnostic system.

The current classifier uses synthetic training data.
Model predictions are not validated plant diagnoses.
Audio features alone cannot confirm plant health or disease.
A standard laptop microphone is not designed to reliably capture ultrasonic plant emissions.
The current system does not use dedicated plant sensors.
Telegram notifications require bot configuration. SMS notifications are not currently implemented.
Results should not be used as a substitute for expert agricultural assessment.

👥 Team HackBuddies

Sri Sangeeth V S — Team Lead, Project Integration & Dashboard Development
Tharun K R — Audio Processing & Testing
Shree Vishnu P — ML Model Testing & Research

📌 Project Status
Experimental software prototype featuring an autonomous audio-processing workflow, optional microphone monitoring, structured reports, audit logging, and automated tests.
