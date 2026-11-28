
import streamlit as st
import pandas as pd
import os
from datetime import datetime
from plant_detector import PlantStressDetector
from agent import PlantWhisperAgent
from alert_system import AlertSystem
from audio_processing import load_audio, extract_features, analyze_audio_quality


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

st.header("6. PlantWhisper Analytics")

if os.path.exists(csv_path):

    dataset = pd.read_csv(csv_path)

    st.subheader("Plant Condition Distribution")

    condition_counts = dataset["condition"].value_counts()

    st.bar_chart(condition_counts)

    st.subheader("Recording Statistics")

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Experiments",
        len(dataset)
    )

    average_duration = pd.to_numeric(
        dataset["duration"],
        errors="coerce"
    ).mean()

    col2.metric(
        "Average Recording Duration",
        f"{average_duration:.2f} seconds"
    )

else:

    st.info("Save an experiment to view analytics.")

    
    float(np.max(np.abs(audio))) if len(audio) else 0
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0
    duration = len(audio) / sample_rate

    quality = []

    if rms < 0.001:
        quality.append("Recording is very quiet.")
    elif rms < 0.01:
        quality.append("Recording has a low audio level.")
    else:
        quality.append("Audio level looks acceptable.")

    if peak >= 0.99:
        quality.append("Warning: Possible audio clipping.")
    else:
        quality.append("No obvious clipping detected.")

    if duration < 5:
        quality.append("Recording is short. Try recording for at least 5 seconds.")
    else:
        st.info(" Save an experiment to view analytics.")
        