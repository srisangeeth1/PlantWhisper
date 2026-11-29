PlantWhisper Safety Documentation
1. Purpose
PlantWhisper is an experimental software prototype for analysing plant-related audio recordings. It is not a certified agricultural diagnostic system.
2. Input Validation

Only WAV recordings are monitored by the autonomous runner.
Audio files are validated using the audio-processing library.
Invalid or corrupted recordings are rejected.
Files larger than 100 MB are rejected.
Files must be located inside the permitted incoming directory.

3. File Safety

Files outside the incoming directory are not processed.
File stability is checked before processing to reduce the risk of reading incomplete uploads.
Processed and rejected files are stored separately.
Unique filenames are used to reduce accidental overwrites.

4. Autonomous Operation

The agent performs controlled local processing.
It records processing events in a JSON Lines audit log.
It supports a STOP-file kill switch.
It can also be stopped using Ctrl + C.
No external messaging service is connected.

5. Untrusted Input

Filenames and audio contents are treated as untrusted data.
Audio metadata is not interpreted as executable instructions.
The agent does not execute commands supplied through recordings.
The current workflow does not use an LLM to interpret uploaded content.

6. Model Limitations

The current machine learning model uses synthetic demonstration data.
Confidence values are model outputs, not verified probabilities of plant disease.
Predictions must not be presented as confirmed plant diagnoses.
Users should independently inspect plants and seek expert agricultural advice when needed.

7. Human Oversight
The agent produces reports and recommendations for human review. It does not independently apply treatments, operate machinery, or make irreversible decisions.
8. Known Limitations

No physical sensors are connected.
No real SMS or external alerts are sent.
Real-world model accuracy has not been established.
The system is an experimental demonstration and requires further validation.