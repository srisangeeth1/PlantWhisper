
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import spectrogram

from plant_detector import PlantStressDetector
from agent import PlantWhisperAgent
from alert_system import AlertSystem
from audio_processing import (
    load_audio,
    extract_features,
    analyze_audio_quality
)

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="PlantWhisper",
    page_icon="🌱",
    layout="wide"
)

DATA_FILE = "data/plant_experiments.csv"
REPORTS_DIR = "agent_workspace/reports"

PAGES = [
    "🏠 Dashboard",
    "🌿 Plant Monitoring",
    "🎧 Audio Analysis",
    "📁 Experiment History",
    "📊 Analytics",
    "👥 Our Team",
    "ℹ️ About",
    "🤖 ML Model Performance"
]

# =========================================
# FOREST THEME
# =========================================

st.markdown("""
<style>
.stApp {
    background:
        linear-gradient(
            rgba(5, 20, 12, 0.78),
            rgba(5, 20, 12, 0.88)
        ),
        url("https://images.unsplash.com/photo-1448375240586-882707db888b?w=1920");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    color: #F0FFF4;
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: rgba(5, 25, 15, 0.92);
    border-right: 1px solid #285B3B;
}

[data-testid="stSidebar"] * {
    color: #E8F5E9;
}

[data-testid="stSidebar"] h1 {
    color: #55E879;
    font-size: 28px;
    font-weight: 800;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(25, 75, 42, 0.35);
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 10px;
    margin-bottom: 7px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(45, 130, 70, 0.45);
    border-color: #45C96B;
}

h1, h2, h3 {
    color: #69E58B;
}

div[data-testid="stMetric"] {
    background: rgba(10, 40, 23, 0.82);
    border: 1px solid #34764B;
    padding: 18px;
    border-radius: 14px;
    backdrop-filter: blur(12px);
}

div[data-testid="stMetricLabel"] {
    color: #B8E8C4;
}

div[data-testid="stMetricValue"] {
    color: #63F08A;
    font-weight: 800;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: rgba(10, 35, 20, 0.82);
    border: 1px solid rgba(80, 180, 105, 0.45);
    border-radius: 14px;
    padding: 10px;
}

[data-testid="stAlert"] {
    background: rgba(15, 55, 30, 0.85);
    border: 1px solid #34764B;
    border-radius: 12px;
}

.stButton > button {
    background-color: #188A45;
    color: white;
    border-radius: 9px;
    border: 1px solid #48C774;
}

.stButton > button:hover {
    background-color: #24A653;
    color: white;
}

/* Previous and Next text colour */
.st-key-top_previous button,
.st-key-bottom_next button {
    color: #60A5FA !important;
}

[data-testid="stHeader"] {
    background: transparent;
}
</style>
""", unsafe_allow_html=True)


# =========================================
# HELPER FUNCTIONS
# =========================================

def load_experiments():

    if os.path.exists(DATA_FILE):
        try:
            return pd.read_csv(DATA_FILE)
        except Exception:
            return pd.DataFrame()

    return pd.DataFrame()


def load_autonomous_reports():

    records = []

    if not os.path.exists(REPORTS_DIR):
        return pd.DataFrame()

    report_files = sorted(
        [
            filename
            for filename in os.listdir(REPORTS_DIR)
            if filename.endswith("_report.json")
        ],
        reverse=True
    )

    for filename in report_files:

        report_path = os.path.join(
            REPORTS_DIR,
            filename
        )

        try:
            with open(
                report_path,
                "r",
                encoding="utf-8"
            ) as file:

                report = json.load(file)

            features = report.get("features", {})
            decision = report.get("agent_decision", {})

            records.append({
                "Timestamp": report.get("timestamp"),
                "Recording": report.get("filename"),
                "Prediction": decision.get(
                    "prediction",
                    "Unknown"
                ),
                "Confidence": decision.get("confidence", 0),
                "Action": decision.get("action", "Unknown"),
                "RMS": features.get("rms", 0),
                "Peak Amplitude": features.get(
                    "peak_amplitude",
                    0
                ),
                "Low Band": features.get(
                    "low_band_energy",
                    0
                ),
                "Mid Band": features.get(
                    "mid_band_energy",
                    0
                ),
                "Ultrasonic Band": features.get(
                    "ultrasonic_band_energy",
                    0
                )
            })

        except (
            OSError,
            json.JSONDecodeError,
            TypeError
        ):
            continue

    return pd.DataFrame(records)


# =========================================
# NAVIGATION FUNCTIONS
# =========================================

def show_page_navigation():

    current_index = PAGES.index(selected_page)

    st.markdown(
        """
        <style>
        .st-key-top_previous button,
        .st-key-bottom_next button {
            background-color: transparent !important;
            color: #60A5FA !important;
            border: 1px solid rgba(96, 165, 250, 0.65) !important;
            border-radius: 8px !important;
            box-shadow: none !important;
        }

        .st-key-top_previous button:hover,
        .st-key-bottom_next button:hover {
            background-color: rgba(96, 165, 250, 0.08) !important;
            color: #93C5FD !important;
            border: 1px solid #60A5FA !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns([1, 1, 8])

    with col1:

        if current_index > 0:

            if st.button(
                "← Previous",
                key="top_previous"
            ):

                st.session_state.page_to_select = (
                    PAGES[current_index - 1]
                )

                st.session_state.scroll_to_top = True

                st.rerun()

    with col2:

        st.markdown(
            f"""
            <div style="
                color:#60A5FA;
                font-weight:600;
                padding-top:8px;
                white-space:nowrap;
            ">
                Page {current_index + 1} of {len(PAGES)}
            </div>
            """,
            unsafe_allow_html=True
        )

def show_bottom_navigation():

    current_index = PAGES.index(selected_page)

    col1, col2, col3 = st.columns([8, 1, 1])

    with col2:

        st.markdown(
            f"""
            <div style="
                color:#A78BFA;
                font-weight:600;
                text-align:right;
                padding-top:8px;
                white-space:nowrap;
            ">
                Page {current_index + 1} of {len(PAGES)}
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        if current_index < len(PAGES) - 1:

            if st.button(
                "Next →",
                key="bottom_next"
            ):

                st.session_state.page_to_select = (
                    PAGES[current_index + 1]
                )

                st.session_state.scroll_to_top = True

                st.rerun()


def show_footer():

    st.divider()

    st.markdown("""
    <div style="
        text-align:center;
        padding:20px;
        color:#B8DCC2;
    ">
        <h3 style="color:#65F08B;">🌱 PlantWhisper</h3>
        <p>AI-Powered Experimental Plant Monitoring</p>
        <p>Developed by HackBuddies</p>
        <p style="font-size:12px;">
            © 2026 PlantWhisper | Experimental Prototype
        </p>
    </div>
    """, unsafe_allow_html=True)


# =========================================
# INITIALIZE AI COMPONENTS
# =========================================

if "detector" not in st.session_state:

    st.session_state.detector = PlantStressDetector()

    st.session_state.detector.train_demo_model()


if not hasattr(
    st.session_state.detector,
    "accuracy"
):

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


# =========================================
# SIDEBAR NAVIGATION
# =========================================

st.sidebar.title("🌱 PlantWhisper")

st.sidebar.caption("AI-Powered Plant Monitoring")

st.sidebar.divider()


if "page_to_select" in st.session_state:

    st.session_state.main_navigation = (
        st.session_state.pop("page_to_select")
    )


selected_page = st.sidebar.radio(
    "MAIN MENU",
    PAGES,
    key="main_navigation"
)


st.sidebar.divider()


st.sidebar.metric(
    "🤖 Demo Model Accuracy",
    f"{st.session_state.detector.accuracy * 100:.2f}%"
)


st.sidebar.caption("HackBuddies | PlantWhisper")


# =========================================
# PAGE TOP ANCHOR AND TOP NAVIGATION
# =========================================

st.markdown(
    '<div id="plantwhisper-page-top"></div>',
    unsafe_allow_html=True
)

show_page_navigation()


# =========================================
# PAGE 1: MAIN DASHBOARD
# =========================================

if selected_page == "🏠 Dashboard":

    st.title("🌱 PlantWhisper Dashboard")

    st.write(
        "Welcome to your PlantWhisper monitoring workspace."
    )

    current_time = datetime.now()

    col1, col2 = st.columns(2)

    col1.metric(
        "📅 Current Date",
        current_time.strftime("%d %B %Y")
    )

    col2.metric(
        "🕒 Current Time",
        current_time.strftime("%I:%M:%S %p")
    )

    st.divider()

    st.subheader("🟢 System Status")

    col1, col2, col3 = st.columns(3)

    col1.success("Dashboard: Active")
    col2.success("Audio Analysis: Ready")
    col3.info("ML Model: Demo Mode")

    data = load_experiments()

    st.divider()

    st.subheader("📊 Monitoring Overview")

    total_records = len(data)

    healthy_records = 0
    stress_records = 0
    unknown_records = 0

    if not data.empty and "condition" in data.columns:

        healthy_records = int(
            (data["condition"] == "Healthy").sum()
        )

        stress_records = int(
            (data["condition"] == "Possible stress").sum()
        )

        unknown_records = int(
            (data["condition"] == "Unknown").sum()
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("📁 Total Recordings", total_records)
    col2.metric("🌿 Healthy Labels", healthy_records)
    col3.metric("⚠️ Stress Labels", stress_records)
    col4.metric("❔ Unknown Labels", unknown_records)

    st.caption(
        "These are saved experiment labels, "
        "not validated AI diagnoses."
    )

    st.divider()

    st.subheader("🕒 Recent Plant Recordings")

    if not data.empty:

        if "date_time" in data.columns:

            data["date_time"] = pd.to_datetime(
                data["date_time"],
                errors="coerce"
            )

            recent_data = data.sort_values(
                "date_time",
                ascending=False
            ).head(5)

            display_columns = [
                column
                for column in [
                    "date_time",
                    "plant_name",
                    "condition",
                    "filename"
                ]
                if column in recent_data.columns
            ]

            st.dataframe(
                recent_data[display_columns],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("Recording dates are unavailable.")

    else:

        st.info("No saved recordings available yet.")

    st.divider()

    st.subheader("🤖 Simulate a Plant Monitoring Event")

    st.caption(
        "This demonstration uses synthetic feature values."
    )

    scenario = st.selectbox(
        "Choose a demonstration scenario",
        [
            "Normal",
            "Possible drought stress",
            "Possible plant damage"
        ]
    )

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

    if st.button("🚀 Analyze Demo Scenario"):

        result = st.session_state.agent.investigate(
            demo_examples[scenario]
        )

        st.session_state.last_result = result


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
            f"{result.get('confidence', 0) * 100:.1f}%"
        )

        col3.metric(
            "Agent Action",
            str(result.get("action", "Unknown")).upper()
        )

        st.info(
            result.get("message", "No message available.")
        )

        st.warning(
            "Experimental synthetic-data result. "
            "This does not diagnose actual plant health."
        )

    st.divider()

    st.subheader("🌱 Project Information")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🤖 AI Technology")

        st.write("Machine Learning with Scikit-learn")

        st.markdown("### 🎧 Audio Processing")

        st.write("Signal analysis using NumPy and SciPy")

    with col2:

        st.markdown("### 📊 Dashboard")

        st.write("Interactive interface powered by Streamlit")

        st.markdown("### 👥 Development Team")

        st.write("HackBuddies – 4 Members")

    st.info(
        "PlantWhisper is an experimental software prototype. "
        "Its synthetic demo model is not validated for "
        "real-world plant-stress detection."
    )


# =========================================
# PAGE 2: PLANT MONITORING
# =========================================

elif selected_page == "🌿 Plant Monitoring":

    st.title("🌿 Plant Monitoring")

    st.write(
        "Monitor saved plant recordings and autonomous reports."
    )

    reports = load_autonomous_reports()

    col1, col2 = st.columns(2)

    col1.metric(
        "Autonomous Reports",
        len(reports)
    )

    if not reports.empty and "Prediction" in reports.columns:

        col2.metric(
            "Latest Prediction",
            str(reports.iloc[0]["Prediction"])
        )

    else:

        col2.metric(
            "Latest Prediction",
            "Not available"
        )

    st.divider()

    st.subheader("🤖 Autonomous Monitoring Reports")

    if not reports.empty:

        st.dataframe(
            reports,
            use_container_width=True,
            hide_index=True
        )

        if "Timestamp" in reports.columns:

            st.subheader("📈 Confidence History")

            chart_data = reports.copy()

            chart_data["Confidence"] = pd.to_numeric(
                chart_data["Confidence"],
                errors="coerce"
            )

            chart_data = chart_data.dropna(
                subset=["Confidence"]
            )

            if not chart_data.empty:

                st.line_chart(
                    chart_data.set_index("Timestamp")[
                        ["Confidence"]
                    ]
                )

    else:

        st.info(
            "No autonomous reports found. "
            "Reports will appear here when generated by the agent."
        )

    st.divider()

    st.subheader("📋 Saved Experiment Records")

    experiments = load_experiments()

    if not experiments.empty:

        st.dataframe(
            experiments,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No saved experiment records yet.")

    st.warning(
        "Monitoring results are experimental and should not "
        "be treated as confirmed plant-health diagnoses."
    )


# =========================================
# PAGE 3: AUDIO ANALYSIS
# =========================================

elif selected_page == "🎧 Audio Analysis":

    st.title("🎧 Plant Audio Analysis")

    st.write(
        "Upload a plant audio recording to explore its "
        "audio quality, signal features and experimental prediction."
    )

    uploaded_file = st.file_uploader(
        "Upload an audio file",
        type=["wav"],
        key="plant_audio_upload"
    )

    if uploaded_file is not None:

        st.audio(
            uploaded_file,
            format="audio/wav"
        )

        if st.button(
            "🔍 Analyze Audio",
            key="analyze_audio"
        ):

            try:

                os.makedirs("data", exist_ok=True)

                temporary_path = os.path.join(
                    "data",
                    "temporary_plant_recording.wav"
                )

                with open(
                    temporary_path,
                    "wb"
                ) as file:

                    file.write(
                        uploaded_file.getbuffer()
                    )

                audio, sample_rate = load_audio(
                    temporary_path
                )

                features = extract_features(
                    audio,
                    sample_rate
                )

                quality = analyze_audio_quality(
                    audio,
                    sample_rate
                )

                if not isinstance(features, dict):

                    features = dict(features)

                st.session_state.audio_features = features

                st.session_state.audio_data = audio

                st.session_state.audio_sample_rate = sample_rate

                st.session_state.audio_quality = quality

                st.session_state.audio_filename = uploaded_file.name

                prediction = st.session_state.detector.predict(
                    features
                )

                st.session_state.audio_prediction = prediction

                st.success("Audio analysis completed!")

            except Exception as error:

                st.error(
                    f"Audio analysis failed: {error}"
                )


    # DISPLAY ANALYSIS ONLY AFTER SUCCESSFUL PROCESSING

    if st.session_state.get("audio_features") is not None:

        features = st.session_state.audio_features

        audio = st.session_state.audio_data

        sample_rate = st.session_state.audio_sample_rate

        quality = st.session_state.audio_quality

        prediction = st.session_state.audio_prediction

        st.divider()

        st.subheader("📊 Audio Features")

        feature_columns = st.columns(3)

        feature_names = [
            ("RMS", "rms"),
            ("Peak Amplitude", "peak_amplitude"),
            ("Low Band Energy", "low_band_energy"),
            ("Mid Band Energy", "mid_band_energy"),
            ("Ultrasonic Band Energy", "ultrasonic_band_energy")
        ]

        for index, (label, key) in enumerate(feature_names):

            with feature_columns[index % 3]:

                value = features.get(key, 0)

                st.metric(
                    label,
                    f"{value:.6f}"
                    if isinstance(
                        value,
                        (int, float, np.number)
                    )
                    else str(value)
                )

        st.divider()

        st.subheader("🎙️ Audio Quality")

        st.write(quality)

        st.divider()

        st.subheader("〰️ Audio Waveform")

        if len(audio) > 0:

            waveform = np.asarray(audio)

            if waveform.ndim > 1:

                waveform = waveform.mean(axis=1)

            st.line_chart(
                pd.DataFrame({
                    "Amplitude": waveform
                })
            )

        st.divider()

        st.subheader("🌈 Spectrogram")

        if len(audio) > 0:

            waveform = np.asarray(audio)

            if waveform.ndim > 1:

                waveform = waveform.mean(axis=1)

            frequencies, times, spectrum = spectrogram(
                waveform,
                fs=sample_rate
            )

            fig, ax = plt.subplots(
                figsize=(10, 4)
            )

            image = ax.pcolormesh(
                times,
                frequencies,
                10 * np.log10(spectrum + 1e-10),
                shading="auto"
            )

            ax.set_xlabel("Time (seconds)")

            ax.set_ylabel("Frequency (Hz)")

            ax.set_title("Audio Spectrogram")

            fig.colorbar(
                image,
                ax=ax,
                label="Power (dB)"
            )

            st.pyplot(fig)

            plt.close(fig)

        st.divider()

        st.subheader("🤖 Experimental Model Prediction")

        st.write(prediction)

        st.warning(
            "This prediction is experimental. The current model "
            "has not been validated to diagnose real plant conditions."
        )

        st.divider()

        st.subheader("💾 Save Experiment")

        plant_name = st.text_input(
            "Plant Name",
            placeholder="Example: Tomato Plant"
        )

        condition = st.selectbox(
            "Experiment Label",
            [
                "Healthy",
                "Possible stress",
                "Unknown"
            ]
        )

        if st.button("💾 Save Experiment"):

            try:

                os.makedirs("data", exist_ok=True)

                record = {
                    "date_time": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),

                    "plant_name": plant_name or "Unnamed Plant",

                    "filename": st.session_state.audio_filename,

                    "condition": condition,

                    "rms": features.get("rms", 0),

                    "peak_amplitude": features.get(
                        "peak_amplitude",
                        0
                    ),

                    "low_band_energy": features.get(
                        "low_band_energy",
                        0
                    ),

                    "mid_band_energy": features.get(
                        "mid_band_energy",
                        0
                    ),

                    "ultrasonic_band_energy": features.get(
                        "ultrasonic_band_energy",
                        0
                    )
                }

                new_record = pd.DataFrame([record])

                if os.path.exists(DATA_FILE):

                    old_data = pd.read_csv(DATA_FILE)

                    updated_data = pd.concat(
                        [old_data, new_record],
                        ignore_index=True
                    )

                else:

                    updated_data = new_record

                updated_data.to_csv(
                    DATA_FILE,
                    index=False
                )

                st.success(
                    "Experiment saved successfully!"
                )

            except Exception as error:

                st.error(
                    f"Could not save experiment: {error}"
                )

    else:

        st.info(
            "Upload a WAV recording and click Analyze Audio "
            "to begin."
        )


# =========================================
# PAGE 4: EXPERIMENT HISTORY
# =========================================

elif selected_page == "📁 Experiment History":

    st.title("📁 Experiment History")

    data = load_experiments()

    if not data.empty:

        st.subheader("📋 All Saved Experiments")

        if "date_time" in data.columns:

            data["date_time"] = pd.to_datetime(
                data["date_time"],
                errors="coerce"
            )

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Experiments",
            len(data)
        )

        if "plant_name" in data.columns:

            col2.metric(
                "Unique Plants",
                data["plant_name"].nunique()
            )

        st.divider()

        search = st.text_input(
            "🔎 Search by plant name or filename"
        )

        filtered = data.copy()

        if search:

            searchable_columns = [
                column
                for column in ["plant_name", "filename"]
                if column in filtered.columns
            ]

            if searchable_columns:

                mask = pd.Series(
                    False,
                    index=filtered.index
                )

                for column in searchable_columns:

                    mask |= filtered[column].astype(
                        str
                    ).str.contains(
                        search,
                        case=False,
                        na=False
                    )

                filtered = filtered[mask]

        if "condition" in filtered.columns:

            conditions = ["All"] + sorted(
                filtered["condition"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_condition = st.selectbox(
                "Filter by experiment label",
                conditions
            )

            if selected_condition != "All":

                filtered = filtered[
                    filtered["condition"] == selected_condition
                ]

        st.write(
            f"Showing {len(filtered)} experiment records."
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        csv_data = filtered.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Experiment History",
            data=csv_data,
            file_name="plantwhisper_experiment_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No experiments saved yet. "
            "Visit Audio Analysis to create your first record."
        )


# =========================================
# PAGE 5: ANALYTICS
# =========================================

elif selected_page == "📊 Analytics":

    st.title("📊 PlantWhisper Analytics")

    data = load_experiments()

    if data.empty:

        st.info(
            "Analytics will appear after you save experiment records."
        )

    else:

        st.subheader("📈 Dataset Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            len(data)
        )

        if "plant_name" in data.columns:

            col2.metric(
                "Unique Plants",
                data["plant_name"].nunique()
            )

        else:

            col2.metric(
                "Unique Plants",
                "N/A"
            )

        if "condition" in data.columns:

            col3.metric(
                "Experiment Labels",
                data["condition"].nunique()
            )

        else:

            col3.metric(
                "Experiment Labels",
                "N/A"
            )

        st.divider()

        st.subheader("🌿 Experiment Label Distribution")

        if "condition" in data.columns:

            distribution = data["condition"].value_counts()

            if not distribution.empty:

                fig, ax = plt.subplots(
                    figsize=(7, 4)
                )

                distribution.plot(
                    kind="pie",
                    autopct="%1.1f%%",
                    ax=ax
                )

                ax.set_ylabel("")

                ax.set_title(
                    "Experiment Label Distribution"
                )

                st.pyplot(fig)

                plt.close(fig)

        st.divider()

        st.subheader("📊 Audio Feature Analysis")

        numeric_columns = [
            column
            for column in [
                "rms",
                "peak_amplitude",
                "low_band_energy",
                "mid_band_energy",
                "ultrasonic_band_energy"
            ]
            if column in data.columns
        ]

        for column in numeric_columns:

            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

        if numeric_columns:

            selected_feature = st.selectbox(
                "Select audio feature",
                numeric_columns
            )

            feature_values = data[
                selected_feature
            ].dropna()

            if not feature_values.empty:

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Average",
                    f"{feature_values.mean():.6f}"
                )

                col2.metric(
                    "Minimum",
                    f"{feature_values.min():.6f}"
                )

                col3.metric(
                    "Maximum",
                    f"{feature_values.max():.6f}"
                )

                st.line_chart(
                    feature_values.reset_index(
                        drop=True
                    )
                )

            else:

                st.info(
                    "No numeric values available."
                )

        else:

            st.info(
                "No audio feature columns available."
            )

        st.divider()

        st.subheader("🔬 Feature Correlation")

        if len(numeric_columns) >= 2:

            correlation = data[
                numeric_columns
            ].corr()

            fig, ax = plt.subplots(
                figsize=(8, 5)
            )

            image = ax.imshow(
                correlation,
                interpolation="nearest",
                aspect="auto"
            )

            ax.set_xticks(
                range(len(numeric_columns))
            )

            ax.set_yticks(
                range(len(numeric_columns))
            )

            ax.set_xticklabels(
                numeric_columns,
                rotation=45,
                ha="right"
            )

            ax.set_yticklabels(
                numeric_columns
            )

            ax.set_title(
                "Audio Feature Correlation"
            )

            fig.colorbar(
                image,
                ax=ax
            )

            fig.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

        else:

            st.info(
                "At least two numeric audio features are needed "
                "for correlation analysis."
            )

        st.divider()

        st.subheader("🧪 Dataset Quality")

        missing_values = data.isnull().sum()

        quality_table = pd.DataFrame({
            "Column": missing_values.index,
            "Missing Values": missing_values.values,
            "Missing Percentage": (
                missing_values.values / len(data) * 100
            ).round(2)
        })

        st.dataframe(
            quality_table,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Analytics describe the saved experimental dataset. "
            "They do not establish biological accuracy."
        )

        st.divider()

        st.subheader("📥 Export Analytics Dataset")

        st.download_button(
            "⬇️ Download Analytics CSV",
            data=data.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="plantwhisper_analytics.csv",
            mime="text/csv"
        )


# =========================================
# PAGE 6: OUR TEAM
# =========================================

elif selected_page == "👥 Our Team":

    st.title("👥 Meet Team HackBuddies")

    st.write(
        "The team working together to develop PlantWhisper."
    )

    st.divider()

    team_members = [

        {
            "name": "Sri Sangeeth V S",
            "role": "Team Lead",
            "responsibility": (
                "Project Integration & Dashboard Development"
            )
        },

        {
            "name": "Tharun K R",
            "role": "Team Member",
            "responsibility": (
                "Audio Processing & Signal Analysis"
            )
        },

        {
            "name": "Shree Vishnu P",
            "role": "Team Member",
            "responsibility": (
                "Machine Learning & Classification"
            )
        },

        {
            "name": "Sanjay Y",
            "role": "Team Member",
            "responsibility": (
                "Research & Documentation Lead"
            )
        }
    ]

    for index in range(
        0,
        len(team_members),
        2
    ):

        col1, col2 = st.columns(2)

        for column, member in zip(
            [col1, col2],
            team_members[index:index + 2]
        ):

            with column:

                with st.container(border=True):

                    st.subheader(
                        f"👤 {member['name']}"
                    )

                    st.success(
                        member["role"]
                    )

                    st.write(
                        f"**Responsibility:** "
                        f"{member['responsibility']}"
                    )

    st.divider()

    st.subheader("🤝 Our Mission")

    st.write(
        "We aim to explore how audio signal processing and "
        "machine learning can support innovative plant monitoring."
    )

    st.info(
        "PlantWhisper is currently an experimental prototype "
        "under development."
    )


# =========================================
# PAGE 7: ABOUT
# =========================================

elif selected_page == "ℹ️ About":

    st.title("ℹ️ About PlantWhisper")

    st.subheader(
        "AI-Powered Experimental Plant Audio Monitoring"
    )

    st.write(
        "PlantWhisper is an AgriTech innovation that explores "
        "plant health monitoring through acoustic signal analysis "
        "and machine learning."
    )

    st.divider()

    st.subheader("🎯 Our Objective")

    st.write(
        "To develop an automated monitoring solution that "
        "analyses plant audio recordings and explores possible "
        "changes in plant conditions."
    )

    st.divider()

    st.subheader("⚙️ How PlantWhisper Works")

    steps = [
        "Audio recording collection",
        "Audio preprocessing and validation",
        "Signal feature extraction",
        "Machine learning classification",
        "Result presentation through the dashboard",
        "Experiment storage and reporting"
    ]

    for index, step in enumerate(
        steps,
        start=1
    ):

        st.write(
            f"**{index}.** {step}"
        )

    st.divider()

    st.subheader("💻 Technologies Used")

    technologies = [
        "Python",
        "Streamlit",
        "NumPy",
        "Pandas",
        "Matplotlib",
        "SciPy",
        "Scikit-learn",
        "Audio Signal Processing",
        "Telegram Bot Integration"
    ]

    cols = st.columns(3)

    for index, technology in enumerate(technologies):

        with cols[index % 3]:

            st.markdown(
                f"🌿 **{technology}**"
            )

    st.divider()

    st.subheader("🚀 Future Development")

    future_scope = [
        "Dedicated acoustic monitoring hardware",
        "Automated long-duration audio recording",
        "Improved plant audio datasets",
        "Model validation using real-world recordings",
        "Mobile application development",
        "Remote monitoring and notifications"
    ]

    for item in future_scope:

        st.write(
            f"• {item}"
        )

    st.divider()

    st.subheader("⚠️ Current Prototype Status")

    st.warning(
        "PlantWhisper is an experimental prototype. "
        "Its current machine learning predictions are not "
        "scientifically validated plant-health diagnoses. "
        "Further data collection, testing and validation are required."
    )

    st.caption(
        "Developed by Team HackBuddies | 2026"
    )


# =========================================
# PAGE 8: ML MODEL PERFORMANCE
# =========================================

elif selected_page == "🤖 ML Model Performance":

    st.title("🤖 ML Model Performance")

    detector = st.session_state.detector

    st.subheader("📊 Model Overview")

    accuracy = getattr(
        detector,
        "accuracy",
        None
    )

    if accuracy is not None:

        st.metric(
            "Demo Model Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    else:

        st.info(
            "Model accuracy information is unavailable."
        )

    st.warning(
        "This metric reflects the demo model's evaluation "
        "and does not represent validated real-world plant "
        "stress detection accuracy."
    )

    st.divider()

    st.subheader("📋 Classification Report")

    report = getattr(
        detector,
        "classification_report",
        None
    )

    if isinstance(report, dict):

        try:

            report_df = pd.DataFrame(
                report
            ).transpose()

            st.dataframe(
                report_df,
                use_container_width=True
            )

        except Exception:

            st.json(report)

    elif report is not None:

        st.write(report)

    else:

        st.info(
            "Classification report is not available."
        )

    st.divider()

    st.subheader("🔢 Confusion Matrix")

    confusion = getattr(
        detector,
        "confusion_matrix",
        None
    )

    if confusion is not None:

        try:

            confusion = np.asarray(confusion)

            fig, ax = plt.subplots(
                figsize=(6, 4)
            )

            ax.imshow(confusion)

            ax.set_title("Confusion Matrix")

            ax.set_xlabel("Predicted Label")

            ax.set_ylabel("Actual Label")

            for row in range(confusion.shape[0]):

                for column in range(confusion.shape[1]):

                    ax.text(
                        column,
                        row,
                        str(confusion[row, column]),
                        ha="center",
                        va="center"
                    )

            st.pyplot(fig)

            plt.close(fig)

        except Exception as error:

            st.info(
                f"Confusion matrix could not be displayed: {error}"
            )

    else:

        st.info(
            "Confusion matrix is not available."
        )

    st.divider()

    st.subheader("🧪 Manual Feature Prediction")

    st.write(
        "Enter sample audio features to test the current demo model."
    )

    with st.form("manual_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            rms = st.number_input(
                "RMS",
                min_value=0.0,
                value=0.03,
                format="%.6f"
            )

            peak = st.number_input(
                "Peak Amplitude",
                min_value=0.0,
                value=0.10,
                format="%.6f"
            )

            low = st.number_input(
                "Low Band Energy",
                min_value=0.0,
                value=0.50,
                format="%.6f"
            )

        with col2:

            mid = st.number_input(
                "Mid Band Energy",
                min_value=0.0,
                value=0.30,
                format="%.6f"
            )

            ultrasonic = st.number_input(
                "Ultrasonic Band Energy",
                min_value=0.0,
                value=0.20,
                format="%.6f"
            )

        predict_button = st.form_submit_button(
            "🔍 Predict"
        )

    if predict_button:

        sample_features = {

            "rms": rms,

            "peak_amplitude": peak,

            "low_band_energy": low,

            "mid_band_energy": mid,

            "ultrasonic_band_energy": ultrasonic
        }

        try:

            prediction = detector.predict(
                sample_features
            )

            st.subheader("Prediction Result")

            st.write(prediction)

            st.warning(
                "This is a demo prediction based on the current "
                "experimental model, not a confirmed plant diagnosis."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# =========================================
# BOTTOM NAVIGATION AND FOOTER
# =========================================

show_bottom_navigation()

show_footer()


# =========================================
# PAGE TRANSITION SCROLL CONTROL
# =========================================

if st.session_state.pop("scroll_to_top", False):

    st.components.v1.html(
        """
        <script>

        const parentWindow = window.parent;
        const parentDocument = parentWindow.document;

        function scrollPlantWhisperToTop() {

            const anchor = parentDocument.getElementById(
                "plantwhisper-page-top"
            );

            if (anchor) {

                anchor.scrollIntoView({
                    block: "start",
                    inline: "nearest",
                    behavior: "instant"
                });

                let element = anchor.parentElement;

                while (
                    element &&
                    element !== parentDocument.body
                ) {

                    const style = parentWindow.getComputedStyle(
                        element
                    );

                    const isScrollable =
                        /(auto|scroll)/.test(style.overflowY) &&
                        element.scrollHeight > element.clientHeight;

                    if (isScrollable) {

                        element.scrollTo({
                            top: 0,
                            left: 0,
                            behavior: "instant"
                        });
                    }

                    element = element.parentElement;
                }
            }

            if (parentDocument.scrollingElement) {

                parentDocument.scrollingElement.scrollTo({
                    top: 0,
                    left: 0,
                    behavior: "instant"
                });
            }

            parentWindow.scrollTo({
                top: 0,
                left: 0,
                behavior: "instant"
            });
        }

        let attempts = 0;

        const scrollInterval = setInterval(() => {

            scrollPlantWhisperToTop();

            attempts += 1;

            if (attempts >= 25) {

                clearInterval(scrollInterval);
            }

        }, 100);

        scrollPlantWhisperToTop();

        </script>
        """,
        height=1
    )
