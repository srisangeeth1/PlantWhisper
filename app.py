
import streamlit as st

from plant_detector import PlantStressDetector
from alert_system import AlertSystem
from agent import PlantWhisperAgent


st.set_page_config(
    page_title="PlantWhisper",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 PlantWhisper")
st.subheader("Hear What Plants Cannot Say")

st.warning(
    "Prototype mode: predictions use synthetic demonstration data. "
    "They are not real plant diagnoses."
)

if "detector" not in st.session_state:
    detector = PlantStressDetector()
    detector.train_demo_model()
    st.session_state.detector = detector

if "alerts" not in st.session_state:
    st.session_state.alerts = AlertSystem()

if "agent" not in st.session_state:
    st.session_state.agent = PlantWhisperAgent(
        st.session_state.detector,
        st.session_state.alerts
    )

st.markdown("### Simulate a plant monitoring event")

scenario = st.selectbox(
    "Choose a demonstration scenario",
    ["Normal", "Possible drought stress", "Possible plant damage"]
)

if st.button("Run PlantWhisper Agent", type="primary"):

    examples = {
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

    result = st.session_state.agent.investigate(
        examples[scenario]
    )

    st.session_state.last_result = result

if "last_result" in st.session_state:
    result = st.session_state.last_result

    st.markdown("### Agent investigation result")

    col1, col2, col3 = st.columns(3)

    col1.metric("Prediction", result["prediction"])
    col2.metric("Confidence", f'{result["confidence"] * 100:.1f}%')
    col3.metric("Agent action", result["action"].upper())

    st.info(result["message"])

    st.caption(
        "Experimental synthetic-data result. "
        "Not validated for real agricultural use."
    )

st.markdown("---")
st.markdown("### Agent activity history")

for record in reversed(st.session_state.agent.history):
    st.write(record)

st.markdown("---")
st.caption("PlantWhisper | Edge AI Agriculture Prototype")
