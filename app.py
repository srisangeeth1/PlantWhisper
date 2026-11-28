import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import os
from datetime import datetime
from plant_detector import PlantStressDetector
from agent import PlantWhisperAgent
from alert_system import AlertSystem
from audio_processing import load_audio, extract_features, analyze_audio_quality
from scipy.signal import spectrogram

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="PlantWhisper",
    page_icon="🌱",
    layout="wide"
)


# ---------------------------------
# PAGE HEADER
# ---------------------------------

st.title("🌱 PlantWhisper")
st.subheader("Hear What Plants Cannot Say")

st.markdown(
    "AI-powered experimental plant monitoring prototype"
)

st.warning(
    "Prototype only: predictions use synthetic demonstration data. "
    "This is not a scientifically validated plant-stress detector. "
    "No real SMS alerts are sent."
)


# ---------------------------------
# INITIALIZE AI AGENT
# ---------------------------------

if "detector" not in st.session_state:
    st.session_state.detector = PlantStressDetector()
    st.session_state.detector.train_demo_model()

if "alerts" not in st.session_state:
    st.session_state.alerts = AlertSystem()

if "agent" not in st.session_state:
    st.session_state.agent = PlantWhisperAgent(
        st.session_state.detector,
        st.session_state.alerts
    )

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ---------------------------------
# SECTION 1: SIMULATED PLANT SCENARIO
# ---------------------------------

st.header("1. Simulate a Plant Monitoring Event")

scenario = st.selectbox(
    "Choose a demonstration scenario",
    [
        "Normal",
        "Possible drought stress",
        "Possible plant damage"
    ]
)

# Synthetic demonstration features
demo_examples = {
    "Normal": {
        "rms": 0.03,
        "peak_amplitude": 0.10,
        "low_band_energy": 0.75,
        "mid_band_energy": 0.20,
        "ultrasonic_band_energy": 0.05
    },

    "Possible drought stress": {
        "rms": 0.08,
        "peak_amplitude": 0.25,
        "low_band_energy": 0.30,
        "mid_band_energy": 0.25,
        "ultrasonic_band_energy": 0.45
    },

    "Possible plant damage": {
        "rms": 0.15,
        "peak_amplitude": 0.45,
        "low_band_energy": 0.20,
        "mid_band_energy": 0.45,
        "ultrasonic_band_energy": 0.35
    }
}

if st.button("Analyze Demo Scenario", type="primary"):

    demo_features = demo_examples[scenario]

    result = st.session_state.agent.investigate(
        demo_features
    )

    st.session_state.last_result = result


# ---------------------------------
# DISPLAY DEMO RESULTS
# ---------------------------------

if st.session_state.last_result is not None:

    result = st.session_state.last_result

    st.subheader("Demo Analysis Result")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Prediction",
        result.get("prediction", "Unknown")
    )

    col2.metric(
        "Confidence",
        f'{result.get("confidence", 0) * 100:.1f}%'
    )

    col3.metric(
        "Agent Action",
        result.get("action", "Unknown").upper()
    )

    st.info(
        result.get("message", "No message available.")
    )

    st.caption(
        "Experimental synthetic-data result. "
        "Not validated for real agricultural use."
    )


# ---------------------------------
# SECTION 2: AUDIO INPUT
# ---------------------------------

st.divider()

st.header("2. Upload a Plant Audio Recording")

uploaded_file = st.file_uploader(
    "Choose your plant recording",
    type=["wav"],
    help="Select a WAV audio file from your device."
)
if uploaded_file is not None:

    try:
        audio, sample_rate = load_audio(uploaded_file)

        features = extract_features(
            audio,
            sample_rate
        )

        quality_results = analyze_audio_quality(
            audio,
            sample_rate
        )

        st.session_state["recording_features"] = features
        st.session_state["recording_filename"] = uploaded_file.name

        duration = len(audio) / sample_rate

        st.session_state["recording_sample_rate"] = sample_rate
        st.session_state["recording_duration"] = duration

        st.success("Audio file loaded successfully!")

        col1, col2 = st.columns(2)

        col1.metric("Sample Rate", f"{sample_rate} Hz")
        col2.metric("Recording Duration", f"{duration:.2f} seconds")

        st.subheader("🎧 Audio Quality Analysis")

        for result in quality_results:
            st.write("•", result)
            st.subheader("📈 Audio Waveform")

            time_axis = np.arange(len(audio)) / sample_rate

            fig, ax = plt.subplots(figsize=(10, 3))

            ax.plot(time_axis, audio)

            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Amplitude")
            ax.set_title("Plant Audio Signal")

            st.pyplot(fig)

            plt.close(fig)
            st.subheader("🎯 Audio Recording Quality Score")

            st.metric(
                "Recording Quality",
                f"{quality_score}/100"
            )

            st.progress(quality_score / 100)

            if quality_score >= 80:
                st.success("Good recording quality")

            elif quality_score >= 50:
                st.warning("Moderate recording quality")

            else:
                st.error("Poor recording quality")
            st.subheader("📡 Audio Signal Metrics")

            dominant_frequency = frequencies[
                np.argmax(spectrum)
            ]

            spectral_centroid = (
                np.sum(frequencies * spectrum)
                / (np.sum(spectrum) + 1e-12)
            )

            maximum_amplitude = np.max(np.abs(audio))
            zero_crossing_rate = np.mean(
                np.abs(np.diff(np.sign(audio)))
            ) / 2
            cumulative_spectrum = np.cumsum(spectrum)

            rolloff_threshold = 0.85 * cumulative_spectrum[-1]

            spectral_rolloff = frequencies[
                np.searchsorted(
                    cumulative_spectrum,
                    rolloff_threshold
                )
            ]
            spectral_flatness = (
                np.exp(np.mean(np.log(spectrum + 1e-12)))
                / (np.mean(spectrum) + 1e-12)
            )
            crest_factor = maximum_amplitude / (rms_value + 1e-12)
                        # Audio Recording Quality Score

            quality_score = 100

            rms_value = np.sqrt(np.mean(audio ** 2))

            if rms_value < 0.001:
                quality_score -= 40
            elif rms_value < 0.01:
                quality_score -= 20

            if duration < 5:
                quality_score -= 20

            if sample_rate < 40000:
                quality_score -= 20

            quality_score = max(0, quality_score)

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Dominant Frequency",
                f"{dominant_frequency:.2f} Hz"
            )

            col2.metric(
                "Spectral Centroid",
                f"{spectral_centroid:.2f} Hz"
            )

            col3.metric(
                "Maximum Amplitude",
                f"{maximum_amplitude:.4f}"
            )
            st.metric(
                "Zero Crossing Rate",
                f"{zero_crossing_rate:.4f}"
            )
            st.metric(
                "Spectral Rolloff (85%)",
                f"{spectral_rolloff:.2f} Hz"
            )
            st.metric(
                "Spectral Flatness",
                f"{spectral_flatness:.6f}"
            )
            st.metric(
                "Crest Factor",
                f"{crest_factor:.2f}"
            )
            advanced_metrics = pd.DataFrame({
                "Metric": [
                    "Dominant Frequency",
                    "Spectral Centroid",
                    "Zero Crossing Rate",
                    "Spectral Rolloff",
                    "Spectral Flatness",
                    "Crest Factor",
                    "Maximum Amplitude",
                    "Audio Quality Score" 
                ],
                "Value": [ 
                    dominant_frequency,
                    spectral_centroid,
                    zero_crossing_rate,
                    spectral_rolloff,
                    spectral_flatness,
                    crest_factor,
                    maximum_amplitude,
                    quality_score
                ]
            })

            st.download_button(
                "📥 Download Advanced Metrics CSV",
                data=advanced_metrics.to_csv(index=False),
                file_name="plantwhisper_advanced_metrics.csv",
                mime="text/csv"
            )
            st.subheader("📡 Frequency Band Energy Analysis")

            band_ranges = {
                "Low (0–1 kHz)": (0, 1000),
                "Mid (1–8 kHz)": (1000, 8000),
                "High (8–20 kHz)": (8000, 20000),
                "Above 20 kHz": (20000, sample_rate / 2)
            }

            band_energy = {}

            for band, (lower, upper) in band_ranges.items():

                mask = (
                    (frequencies >= lower)
                    & (frequencies < upper)
                )

                band_energy[band] = float(
                    np.sum(spectrum[mask] ** 2)
                )

            energy_data = pd.DataFrame(
                {
                    "Frequency Band": list(band_energy.keys()),
                    "Energy": list(band_energy.values())
                }
            ).set_index("Frequency Band")

            st.bar_chart(energy_data)

            st.caption(
                "Frequency measurements are limited by the recording "
                "sample rate and microphone capability. This chart "
                "does not identify plant stress."
            )
            st.subheader("🤖 Automated Audio Analysis Summary")

            st.write("**Recording Summary**")

            st.write(
                f"- Recording duration: {duration:.2f} seconds"
            )

            st.write(
                f"- Dominant frequency: {dominant_frequency:.2f} Hz"
            )

            st.write(
                f"- Spectral centroid: {spectral_centroid:.2f} Hz"
            )

            st.write(
                f"- Maximum amplitude: {maximum_amplitude:.4f}"
            )

            st.info(
                "This summary describes the recorded audio signal only. "
                "It does not diagnose plant health or confirm plant stress."
            )
            report = f"""
            Recording Quality Score: {quality_score}/100
            Zero Crossing Rate: {zero_crossing_rate:.6f}
Spectral Rolloff: {spectral_rolloff:.2f} Hz
Spectral Flatness: {spectral_flatness:.6f}
Crest Factor: {crest_factor:.2f}
PLANTWHISPER - AUDIO ANALYSIS REPORT

Recording Duration: {duration:.2f} seconds
Sample Rate: {sample_rate} Hz

Dominant Frequency: {dominant_frequency:.2f} Hz
Spectral Centroid: {spectral_centroid:.2f} Hz
Maximum Amplitude: {maximum_amplitude:.4f}

Audio RMS: {np.sqrt(np.mean(audio ** 2)):.6f}

NOTE:
This report contains audio measurements only.
It does not confirm plant health or plant stress.
"""

            st.download_button(
                label="📄 Download Audio Analysis Report",
                data=report,
                file_name="plantwhisper_audio_report.txt",
                mime="text/plain"
            )
            st.subheader("🏆 Top 5 Dominant Frequencies")

            top_indices = np.argsort(spectrum)[-5:][::-1]

            peak_data = pd.DataFrame({
                "Rank": range(1, 6),
                "Frequency (Hz)": frequencies[top_indices],
                "Magnitude": spectrum[top_indices]
            })

            st.dataframe(
                peak_data,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                label="📥 Download Frequency Data CSV",
                data=peak_data.to_csv(index=False),
                file_name="plantwhisper_frequency_peaks.csv",
                mime="text/csv"
            )
            st.subheader("🌈 Audio Spectrogram")

            spec_frequencies, times, power = spectrogram(
                audio,
                sample_rate
            )

            fig, ax = plt.subplots(figsize=(10, 4))

            image = ax.pcolormesh(
                times,
                spec_frequencies,
                10 * np.log10(power + 1e-12),
                shading="auto"
            )

            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Frequency (Hz)")
            ax.set_title("Plant Audio Spectrogram")

            fig.colorbar(image, ax=ax, label="Power (dB)")

            st.pyplot(fig)

            plt.close(fig)
            st.subheader("📊 Frequency Spectrum")

            frequencies = np.fft.rfftfreq(
                len(audio),
                d=1 / sample_rate
            )

            spectrum = np.abs(np.fft.rfft(audio))

            fig, ax = plt.subplots(figsize=(10, 3))

            ax.plot(frequencies, spectrum)

            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Magnitude")
            ax.set_title("Audio Frequency Spectrum")

            ax.set_xlim(0, sample_rate / 2)

            st.pyplot(fig)

            plt.close(fig)
        st.subheader("Extracted Audio Features")

        for feature_name, value in features.items():
            st.write(f"**{feature_name}:** {value:.6f}")

        if sample_rate / 2 < 20000:
            st.warning(
                "This recording cannot capture the full ultrasonic "
                "range above 20 kHz because of its sample rate."
            )
        else:
            st.success(
                "The sample rate can represent frequencies above 20 kHz, "
                "subject to microphone capability."
            )

        st.caption(
            "Audio features describe the uploaded recording only. "
            "They do not establish plant health or diagnose plant stress."
        )

    except Exception as error:
        st.error(f"Could not process this audio file: {error}")


# ---------------------------------
# SECTION 3: PROJECT STATUS
# ---------------------------------

st.divider()

st.header("3. Project Status")

col1, col2 = st.columns(2)

with col1:
    st.write("**AI Model:** Synthetic demonstration model")
    st.write("**Audio Processing:** Experimental feature extraction")

with col2:
    st.write("**SMS Notifications:** Mock only")
    st.write("**Real Plant Detection:** Not yet validated")


# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    "PlantWhisper | HackBuddies | AI Agriculture Prototype"
)



# ---------------------------------
# SECTION 4: EXPERIMENT RECORD
# ---------------------------------

st.divider()

st.header("4. Plant Recording Experiment")

st.write("Details of our first plant audio experiment.")

plant_name = st.text_input(
    "Plant Name",
    value="Unknown Plant"
)

plant_condition = st.selectbox(
    "Plant Condition",
    ["Healthy", "Possible stress", "Unknown"]
)

recording_distance = st.text_input(
    "Recording Distance",
    value="5–6 cm"
)

if "recording_sample_rate" in st.session_state:

    st.write("**Sample Rate:**",
             f"{st.session_state['recording_sample_rate']} Hz")

    st.write("**Duration:**",
             f"{st.session_state['recording_duration']:.2f} seconds")

st.write("**Experiment:** First recording")

st.caption(
    "Research data only. This recording does not confirm "
    "plant health or ultrasonic plant activity."
)
if st.button(
    "💾 Save Experiment",
    disabled="recording_features" not in st.session_state
):

    record = {
        "date_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "plant_name": plant_name,
        "condition": plant_condition,
        "distance": recording_distance,
        "filename": st.session_state["recording_filename"],
        "sample_rate": st.session_state["recording_sample_rate"],
        "duration": st.session_state["recording_duration"],
        **st.session_state["recording_features"]
    }

    os.makedirs("data", exist_ok=True)

    csv_path = "data/plant_experiments.csv"

    new_record = pd.DataFrame([record])

    if os.path.exists(csv_path):
        old_records = pd.read_csv(csv_path)
        new_record = pd.concat(
            [old_records, new_record],
            ignore_index=True
        )

    new_record.to_csv(csv_path, index=False)

    st.success("Experiment saved successfully!")

    # ---------------------------------
# SECTION 5: DATASET VIEWER
# ---------------------------------

st.divider()
# ---------------------------------
# EXPERIMENT HISTORY
# ---------------------------------

st.divider()

st.header("📅 Plant Experiment History")

csv_path = "data/plant_experiments.csv"

if os.path.exists(csv_path):

    history = pd.read_csv(csv_path)

    if not history.empty:

        history = history.sort_values(
            by="date_time",
            ascending=False
        )

        st.subheader("Previous Recording Experiments")

        st.dataframe(
            history[
                [
                    "date_time",
                    "plant_name",
                    "condition",
                    "distance",
                    "filename"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.success(
            f"You have completed {len(history)} recording experiments."
        )

    else:
        st.info("No experiment history available.")

else:
    st.info("Save your first experiment to create history.")
st.header("5. Plant Experiment Dataset")

csv_path = "data/plant_experiments.csv"

if os.path.exists(csv_path):

    dataset = pd.read_csv(csv_path)

    st.subheader("Dataset Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Recordings", len(dataset))

    col2.metric(
        "Healthy Recordings",
        len(dataset[dataset["condition"] == "Healthy"])
    )

    col3.metric(
        "Possible Stress Recordings",
        len(dataset[dataset["condition"] == "Possible stress"])
    )

    st.subheader("All Saved Experiments")

    st.dataframe(
        dataset,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Dataset CSV",
        data=dataset.to_csv(index=False),
        file_name="plant_experiments.csv",
        mime="text/csv"
    )

else:

    st.info("No experiments saved yet. Upload audio and save an experiment first.")


    # ---------------------------------
# SECTION 6: DATASET ANALYTICS
# ---------------------------------

st.divider()
# ---------------------------------
# RECORDING COMPARISON
# ---------------------------------

st.divider()

st.header("🔬 Compare Plant Recordings")

if os.path.exists(csv_path):

    comparison_data = pd.read_csv(csv_path)

    if len(comparison_data) >= 2:

        comparison_data["experiment_label"] = (
            comparison_data["date_time"].astype(str)
            + " - "
            + comparison_data["plant_name"].astype(str)
        )

        selected_recordings = st.multiselect(
            "Select recordings to compare",
            comparison_data["experiment_label"].tolist(),
            default=comparison_data["experiment_label"].tail(2).tolist()
        )

        selected_data = comparison_data[
            comparison_data["experiment_label"].isin(selected_recordings)
        ]

        if not selected_data.empty:

            st.subheader("Audio Feature Comparison")

            feature_columns = [
                "rms",
                "peak_amplitude",
                "low_band_energy",
                "mid_band_energy",
                "ultrasonic_band_energy"
            ]

            available_features = [
                feature for feature in feature_columns
                if feature in selected_data.columns
            ]

            st.dataframe(
                selected_data[
                    ["experiment_label"] + available_features
                ],
                use_container_width=True,
                hide_index=True
            )

            st.subheader("📊 Visual Feature Comparison")

            chart_data = selected_data.set_index("experiment_label")[
                available_features
            ]

            st.bar_chart(chart_data)

            st.subheader("📈 RMS Level Comparison")

            if "rms" in available_features:
                st.line_chart(
                    selected_data.set_index("experiment_label")[["rms"]]
                )

            st.caption(
                "These measurements compare recordings only. "
                "They do not confirm plant stress or health."
            )

    else:
        st.info("Save at least two experiments to compare recordings.")

else:
    st.info("No experiment dataset available.")


# ---------------------------------
# SECTION 7: OUR TEAM
# ---------------------------------

st.divider()

st.header("👥 Meet Our Team – Hack Buddies")

st.write(
    "The team behind PlantWhisper, working together "
    "to explore AI-powered plant monitoring."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Sri Sangeeth V S")
    st.write("Team Lead")
    st.caption("Project Integration & Dashboard Development")

with col2:
    st.subheader("Tharun K R")
    st.write("Team Member 1 ")
    st.caption("Audio Processing & Testing")

with col3:
    st.subheader("Shree Vishnu P")
    st.write("Team Member")
    st.caption("ML Model Testing & Research")

st.info("Hack Buddies | PlantWhisper Project")

# ---------------------------------
# SECTION 8: PROJECT OVERVIEW
# ---------------------------------

st.divider()

st.header("🌱 About PlantWhisper")

st.write(
    "PlantWhisper is an experimental AI-powered plant "
    "monitoring project that explores the use of acoustic "
    "signals to study possible plant stress."
)

st.subheader("🎯 Project Objective")

st.write(
    "To explore how audio signal processing and machine "
    "learning can help researchers investigate changes "
    "in plant acoustic emissions."
)

st.subheader("⚙️ How PlantWhisper Works")

st.write("""
1. Record audio near a plant.
2. Upload the audio recording.
3. Extract audio features using signal processing.
4. Analyze the extracted features using a demo ML model.
5. Display experimental results on the dashboard.
""")

st.subheader("💻 Technologies Used")

st.write(
    "Python | Streamlit | NumPy | SciPy | Pandas | "
    "Scikit-learn | SoundFile"
)

st.subheader("🔬 Current Prototype Status")

st.warning(
    "PlantWhisper is currently an experimental software prototype. "
    "Its model uses synthetic demonstration data and has not been "
    "validated for real-world plant stress detection. "
    "Ordinary phone recordings cannot establish ultrasonic "
    "plant activity."
)

st.subheader("🚀 Future Improvements")

st.write("""
- Collect real plant audio datasets.
- Investigate suitable ultrasonic recording hardware.
- Train and validate machine learning models using real data.
- Improve plant monitoring and alert capabilities.
""")