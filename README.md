PlantWhisper 🌱🔊
An Experimental Autonomous Plant Audio Monitoring Agent
PlantWhisper is a software-based project that explores how audio signals can be used to monitor possible plant stress patterns.
It combines audio processing, an experimental machine learning model, and an autonomous monitoring workflow to analyse incoming WAV recordings and generate reports automatically.
🚀 Key Features

Audio recording analysis using Python.
Audio feature extraction, including RMS, peak amplitude, and frequency-band energy.
Experimental machine learning classification.
Autonomous monitoring of an incoming recordings folder.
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
Pytest

▶️ Run the Dashboard
streamlit run app.py

▶️ Run the Autonomous Agent
python autonomous_runner.py

Place WAV recordings in:
agent_workspace/incoming/
The agent automatically processes eligible recordings.
To stop the agent safely, create an empty file named STOP inside agent_workspace/.
🧪 Run Tests
python -m pytest -v

⚠️ Scientific Limitations
PlantWhisper is an experimental demonstration.

The current classifier uses synthetic training data.
Model predictions are not validated plant diagnoses.
Audio features alone cannot confirm plant health or disease.
The system does not currently use physical sensors or send real SMS notifications.
Results should not be used as a substitute for expert agricultural assessment.

👥 Team HackBuddies

Sri Sangeeth V S — Team Lead, Project Integration & Dashboard Development
Tharun K R — Audio Processing & Testing
Shree Vishnu P — ML Model Testing & Research

📌 Project Status
Experimental software prototype with an autonomous audio-processing workflow and automated tests.
