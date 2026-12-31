import json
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
# PLANTWHISPER FOREST THEME
# ---------------------------------

st.markdown("""
<style>

/* Main forest background */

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

/* Sidebar */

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
    transition: 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(45, 130, 70, 0.45);
    border-color: #45C96B;
}

[data-testid="stSidebar"] hr {
    border-color: #34764B;
}

/* Headings */

h1, h2, h3 {
    color: #69E58B;
}

/* Metric cards */

div[data-testid="stMetric"] {
    background: rgba(10, 40, 23, 0.82);
    border: 1px solid #34764B;
    padding: 18px;
    border-radius: 14px;
    backdrop-filter: blur(12px);
    transition: 0.3s ease;
}

div[data-testid="stMetric"]:hover {
    border-color: #54F080;
    transform: translateY(-3px);
}

div[data-testid="stMetricLabel"] {
    color: #B8E8C4;
}

div[data-testid="stMetricValue"] {
    color: #63F08A;
    font-weight: 800;
}

/* Dashboard panels */

[data-testid="stDataFrame"],
[data-testid="stTable"],
[data-testid="stPlotlyChart"] {
    background: rgba(10, 35, 20, 0.82);
    border: 1px solid rgba(80, 180, 105, 0.45);
    border-radius: 14px;
    padding: 10px;
}

/* Alerts */

[data-testid="stAlert"] {
    background: rgba(15, 55, 30, 0.85);
    border: 1px solid #34764B;
    border-radius: 12px;
}

/* Buttons */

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

/* Header */

[data-testid="stHeader"] {
    background: transparent;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------

st.sidebar.title("🌱 PlantWhisper")

st.sidebar.caption("AI-Powered Plant Monitoring")

st.sidebar.divider()

selected_page = st.sidebar.radio(
    "MAIN MENU",
    [
        "🏠 Dashboard",
        "🌿 Plant Monitoring",
        "🎧 Audio Analysis",
        "📁 Experiment History",
        "📊 Analytics",
        "👥 Our Team",
        "ℹ️ About",
        "🤖 ML Model Performance"
    ],
    key="main_navigation"
)
"ℹ️ About",
"🤖 ML Model Performance"

st.sidebar.divider()

st.sidebar.caption("HackBuddies | PlantWhisper")
# ---------------------------------
# PAGE NAVIGATION
# ---------------------------------

if selected_page != "🏠 Dashboard":

    st.title(selected_page)

    if selected_page == "🌿 Plant Monitoring":

        st.subheader("🌿 Plant Monitoring Center")

        monitoring_file = "data/plant_experiments.csv"

        if os.path.exists(monitoring_file):

            monitoring_data = pd.read_csv(monitoring_file)

            st.metric(
                "Total Plant Experiments",
                len(monitoring_data)
            )

            st.dataframe(
                monitoring_data,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No plant experiments saved yet.")

    elif selected_page == "🎧 Audio Analysis":

        st.subheader("🎧 Plant Audio Analysis")

        analysis_file = "data/plant_experiments.csv"

        if os.path.exists(analysis_file):

            analysis_data = pd.read_csv(analysis_file)

            if not analysis_data.empty:

                st.write("Extracted Audio Features")

                st.dataframe(
                    analysis_data,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No audio recordings available.")

        else:
            st.info("Upload and save an audio recording first.")


    elif selected_page == "📊 Analytics":

        st.subheader("📊 PlantWhisper Analytics")

        analytics_file = "data/plant_experiments.csv"

        if os.path.exists(analytics_file):

            analytics_data = pd.read_csv(analytics_file)

            if not analytics_data.empty:

                col1, col2 = st.columns(2)

                col1.metric(
                    "Total Experiments",
                    len(analytics_data)
                )

                average_duration = pd.to_numeric(
                    analytics_data["duration"],
                    errors="coerce"
                ).mean()

                col2.metric(
                    "Average Recording Duration",
                    f"{average_duration:.2f} sec"
                )

                st.subheader("🌿 Plant Condition Distribution")

                if "condition" in analytics_data.columns:
                    st.bar_chart(
                        analytics_data["condition"].value_counts()
                    )

                st.subheader("🎧 Audio Feature Analysis")

                feature_columns = [
                    "rms",
                    "peak_amplitude",
                    "low_band_energy",
                    "mid_band_energy",
                    "ultrasonic_band_energy"
                ]

                available_features = [
                    feature for feature in feature_columns
                    if feature in analytics_data.columns
                ]

                if available_features:
                    st.dataframe(
                        analytics_data[available_features],
                        use_container_width=True,
                        hide_index=True
                    )

            else:
                st.info("No analytics data available yet.")

        else:
            st.info("Save an experiment to view analytics.")


    elif selected_page == "👥 Our Team":

        st.subheader("👥 Meet Team HackBuddies")

        st.write(
            "The team behind PlantWhisper, exploring "
            "AI-powered experimental plant monitoring."
        )

        col1, col2, col3, col4 = st.columns([1.3, 1, 1, 1])

        with col1:
            st.markdown("#### 👨‍💻 Sri Sangeeth V S")
            st.success("Team Lead")
            st.caption("Project Integration & Dashboard Development")

        with col2:
            st.markdown("#### 👨‍💻 Tharun K R")
            st.info("Team Member")
            st.caption("Audio Processing & Signal Analysis")

        with col3:
            st.markdown("#### 👨‍💻 Shree Vishnu P")
            st.info("Team Member")
            st.caption("Machine Learning & Classification")

        with col4:
            st.markdown("#### 👨‍💻 Sanjay Y")
            st.info("Team Member")
            st.caption("Research & Documentation")
         

        st.divider()

        st.markdown("### 🚀 Our Mission")

        st.write(
            "To explore how audio signal processing and "
            "machine learning can support experimental "
            "plant monitoring."
        )


    elif selected_page == "ℹ️ About":

        st.subheader("🌱 About PlantWhisper")

        st.write(
            "PlantWhisper is an experimental AI-powered "
            "plant audio monitoring software project."
        )

        st.divider()

        st.markdown("### 🎯 Project Objective")

        st.write(
            "To explore audio signal processing and machine "
            "learning techniques for studying possible changes "
            "in plant audio recordings."
        )

        st.markdown("### ⚙️ Technologies Used")

        st.write(
            "Python | Streamlit | NumPy | SciPy | "
            "Pandas | Scikit-learn | Matplotlib"
        )

        st.markdown("### 🤖 AI Model")

        st.write(
            "The current prototype uses a machine learning "
            "demo model trained with synthetic data."
        )

        st.markdown("### 🚀 Future Improvements")

        st.write("""
        - Improve audio feature analysis.
        - Develop better machine learning models.
        - Collect and evaluate real-world datasets.
        - Improve dashboard visualizations.
        """)

        st.warning(
            "PlantWhisper is an experimental prototype. "
            "It has not been validated for real-world plant "
            "stress detection."
        )

    elif selected_page == "🤖 ML Model Performance":

        st.subheader("🤖 Machine Learning Performance")

        detector = st.session_state.detector

        st.metric(
            "Demo Model Accuracy",
            f"{detector.accuracy * 100:.2f}%"
        )

        st.caption(
            "Measured on a synthetic demonstration test dataset. "
            "This is not real-world plant detection accuracy."
        )
        report = detector.classification_report
        macro = report["macro avg"]

        st.subheader("📊 Model Evaluation Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Precision",
            f"{macro['precision'] * 100:.2f}%"
        )

        col2.metric(
            "Recall",
            f"{macro['recall'] * 100:.2f}%"
        )

        col3.metric(
            "F1-Score",
            f"{macro['f1-score'] * 100:.2f}%"
        )
        st.subheader("📋 Classification Report")

        class_report = pd.DataFrame(
            detector.classification_report
        ).transpose()

        st.dataframe(
            class_report.round(3),
            use_container_width=True
        )
        st.subheader("🎯 Confusion Matrix")

        matrix = detector.confusion_matrix
        class_names = [
            name.replace("_", " ").title()
            for name in detector.model.classes_
]

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.imshow(matrix, cmap="Greens")

        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))

        ax.set_xticklabels(class_names, rotation=20)
        ax.set_yticklabels(class_names)

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_title("Demo Model Confusion Matrix")

        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, matrix[i, j],
                        ha="center", va="center")

        st.pyplot(fig)

        plt.close(fig)
        confusion_df = pd.DataFrame(
            matrix,
            index=class_names,
            columns=class_names
        )

        st.download_button(
            "📥 Download Confusion Matrix CSV",
            data=confusion_df.to_csv(),
            file_name="plantwhisper_confusion_matrix.csv",
            mime="text/csv"
        )
        st.divider()

        st.subheader("🧪 Interactive ML Prediction Testing")

        st.write("Enter audio feature values to test the demo model.")

        test_rms = st.number_input(
            "RMS",
            min_value=0.0,
            value=0.03,
            format="%.5f"
        )

        test_peak = st.number_input(
            "Peak Amplitude",
            min_value=0.0,
            value=0.10,
            format="%.5f"
        )

        test_low = st.number_input(
            "Low Band Energy",
            min_value=0.0,
            value=0.75,
            format="%.5f"
        )

        test_mid = st.number_input(
            "Mid Band Energy",
            min_value=0.0,
            value=0.20,
            format="%.5f"
        )

        test_ultrasonic = st.number_input(
            "Ultrasonic Band Energy",
            min_value=0.0,
            value=0.05,
            format="%.5f"
        )

        if st.button("🚀 Run ML Prediction"):

            test_features = {
                "rms": test_rms,
                "peak_amplitude": test_peak,
                "low_band_energy": test_low,
                "mid_band_energy": test_mid,
                "ultrasonic_band_energy": test_ultrasonic
            }

            prediction_result = detector.predict(test_features)

            st.session_state["manual_prediction"] = prediction_result


        if "manual_prediction" in st.session_state:

            result = st.session_state["manual_prediction"]

            st.subheader("🔍 Prediction Result")

            st.metric(
                "Predicted Class",
                result["prediction"].replace("_", " ").title()
            )

            st.metric(
                "Prediction Confidence",
                f"{result['confidence'] * 100:.2f}%"
            )

            st.warning(
                "Experimental prediction using synthetic demo training data. "
                "This result does not diagnose actual plant health."
            )

            prediction_report = f"""
PLANTWHISPER - ML PREDICTION REPORT

Predicted Class: {result['prediction']}
Confidence: {result['confidence'] * 100:.2f}%

INPUT AUDIO FEATURES

RMS: {test_rms}
Peak Amplitude: {test_peak}
Low Band Energy: {test_low}
Mid Band Energy: {test_mid}
Ultrasonic Band Energy: {test_ultrasonic}

NOTE:
This is an experimental prediction from a model
trained on synthetic demonstration data.
It does not diagnose actual plant health.
"""

            st.download_button(
                "📥 Download Prediction Report",
                data=prediction_report,
                file_name="plantwhisper_prediction_report.txt",
                mime="text/plain"
            )
    # ---------------------------------
# DASHBOARD OVERVIEW
# ---------------------------------

st.title("🌱 PlantWhisper Dashboard")

# Live Dashboard Clock

current_time = datetime.now()

clock_col1, clock_col2 = st.columns(2)

clock_col1.metric(
    "📅 Current Date",
    current_time.strftime("%d %B %Y")
)

clock_col2.metric(
    "🕒 Current Time",
    current_time.strftime("%I:%M:%S %p")
)

# System Status Panel

st.subheader("🟢 System Status")

status_col1, status_col2, status_col3 = st.columns(3)

status_col1.success("Dashboard: Active")

status_col2.success("Audio Analysis: Ready")

status_col3.info("ML Model: Demo Mode")


# ---------------------------------
# AUTONOMOUS MONITORING - LIVE DATA
# ---------------------------------

st.divider()
st.subheader("🌱 Autonomous Monitoring - Live Data")


reports_dir = "agent_workspace/reports"
report_files = sorted(
    [
        f for f in os.listdir(reports_dir)
        if f.endswith("_report.json")
    ],
    reverse=True
) if os.path.exists(reports_dir) else []

monitoring_records = []

for report_file in report_files:

    report_path = os.path.join(reports_dir, report_file)

    try:
        with open(report_path, "r", encoding="utf-8") as file:
            report = json.load(file)

        features = report.get("features", {})
        decision = report.get("agent_decision", {})

        monitoring_records.append({
            "Timestamp": report.get("timestamp"),
            "Recording": report.get("filename"),
            "Prediction": decision.get("prediction", "Unknown"),
            "Confidence": decision.get("confidence", 0),
            "Action": decision.get("action", "Unknown"),
            "RMS": features.get("rms", 0),
            "Peak Amplitude": features.get("peak_amplitude", 0),
            "Low Band": features.get("low_band_energy", 0),
            "Mid Band": features.get("mid_band_energy", 0),
            "Ultrasonic Band": features.get(
                "ultrasonic_band_energy", 0
            )
        })

    except (OSError, json.JSONDecodeError, TypeError):
        continue

if monitoring_records:

    live_data = pd.DataFrame(monitoring_records)

    live_data["Timestamp"] = pd.to_datetime(
        live_data["Timestamp"], utc=True
    ).dt.tz_convert("Asia/Kolkata")

    live_data = live_data.sort_values("Timestamp")

    latest = live_data.iloc[-1]

    st.success("Autonomous monitoring reports loaded")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Auto Recordings",
        len(live_data)
    )

    col2.metric(
        "Latest Prediction",
        str(latest["Prediction"]).title()
    )

    col3.metric(
        "Model Confidence",
        f"{latest['Confidence'] * 100:.2f}%"
    )

    col4.metric(
        "Latest RMS",
        f"{latest['RMS']:.6f}"
    )

    st.markdown("### 🎧 Latest Recording Details")

    st.write("**File:**", latest["Recording"])
    st.write("**Time:**", latest["Timestamp"].strftime(
        "%d %b %Y, %I:%M:%S %p"
    ))
    st.write("**Action:**", str(latest["Action"]).upper())

    st.markdown("### 📊 Hourly Audio Feature Trends")

    chart_data = live_data.set_index("Timestamp")

    st.line_chart(
        chart_data[["RMS", "Peak Amplitude"]]
    )

    st.markdown("### 🔬 Frequency Band Analysis")

    st.line_chart(
        chart_data[
            ["Low Band", "Mid Band", "Ultrasonic Band"]
        ]
    )

    st.markdown("### 📋 Monitoring History")

    st.dataframe(
        live_data.sort_values(
            "Timestamp", ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Experimental monitoring using a model trained on "
        "synthetic data. Not a validated plant diagnosis."
    )

    if st.button("🔄 Refresh Monitoring Data"):
        st.rerun()

else:
    st.info("No autonomous monitoring reports available yet.")

# Quick Project Statistics

st.subheader("📌 Quick Project Statistics")

stats_file = "data/plant_experiments.csv"

if os.path.exists(stats_file):

    stats_data = pd.read_csv(stats_file)

    stat1, stat2, stat3 = st.columns(3)

    stat1.metric(
        "Total Recordings",
        len(stats_data)
    )

    stat2.metric(
        "Unique Plants",
        stats_data["plant_name"].nunique()
    )

    stat3.metric(
        "Recorded Conditions",
        stats_data["condition"].nunique()
    )

else:
    st.info("No experiment data available yet.")


# Recent Activity

st.subheader("🕒 Recent Activity")

activity_file = "data/plant_experiments.csv"

if os.path.exists(activity_file):

    activity_data = pd.read_csv(activity_file)

    if not activity_data.empty:

        latest_activity = activity_data.iloc[-1]

        st.info(
            f"Latest recording: {latest_activity['plant_name']} "
            f"| Condition: {latest_activity['condition']} "
            f"| Date: {latest_activity['date_time']}"
        )

    else:
        st.caption("No recent activity.")

else:
    st.caption("No recordings have been saved yet.")


# Plant Condition Overview

st.subheader("🌿 Plant Condition Overview")

condition_file = "data/plant_experiments.csv"

if os.path.exists(condition_file):

    condition_data = pd.read_csv(condition_file)

    if not condition_data.empty and "condition" in condition_data.columns:

        condition_counts = condition_data["condition"].value_counts()

        fig, ax = plt.subplots(figsize=(5, 4))

        ax.pie(
            condition_counts,
            labels=condition_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("Recorded Plant Conditions")

        st.pyplot(fig)

        plt.close(fig)

    else:
        st.info("No condition data available.")

else:
    st.info("Save an experiment to view condition distribution.")


# Recording Duration Analysis

st.subheader("⏱️ Recording Duration Analysis")

duration_file = "data/plant_experiments.csv"

if os.path.exists(duration_file):

    duration_data = pd.read_csv(duration_file)

    if not duration_data.empty and "duration" in duration_data.columns:

        duration_data["duration"] = pd.to_numeric(
            duration_data["duration"],
            errors="coerce"
        )

        duration_data = duration_data.dropna(subset=["duration"])

        if not duration_data.empty:

            chart_data = duration_data[
                ["plant_name", "duration"]
            ].set_index("plant_name")

            st.bar_chart(chart_data)

        else:
            st.info("No valid duration measurements found.")

    else:
        st.info("No recording duration data available.")

else:
    st.info("Experiment dataset not found.")

# Audio Feature Overview

st.subheader("🎧 Audio Feature Overview")

feature_file = "data/plant_experiments.csv"

if os.path.exists(feature_file):

    feature_data = pd.read_csv(feature_file)

    feature_columns = [
        "rms",
        "peak_amplitude",
        "low_band_energy",
        "mid_band_energy",
        "ultrasonic_band_energy"
    ]

    available_features = [
        col for col in feature_columns
        if col in feature_data.columns
    ]

    if not feature_data.empty and available_features:

        feature_summary = feature_data[
            available_features
        ].apply(pd.to_numeric, errors="coerce")

        st.bar_chart(feature_summary)

    else:
        st.info("No audio feature data available.")

else:
    st.info("Save an audio experiment to view its features.")


# Download Dashboard Data

st.subheader("📥 Export PlantWhisper Data")

export_file = "data/plant_experiments.csv"

if os.path.exists(export_file):

    export_data = pd.read_csv(export_file)

    if not export_data.empty:

        st.download_button(
            label="📥 Download All Experiment Records",
            data=export_data.to_csv(index=False),
            file_name="plantwhisper_experiments.csv",
            mime="text/csv"
        )

    else:
        st.info("No records available to download.")

else:
    st.info("No experiment dataset found.")


# Dashboard Refresh

st.subheader("🔄 Dashboard Controls")

if st.button("🔄 Refresh Dashboard"):

    st.rerun()


# Project Information Card

st.subheader("🌱 Project Information")

info_col1, info_col2 = st.columns(2)

with info_col1:
    st.markdown("### 🤖 AI Technology")
    st.write("Machine Learning with Scikit-learn")

    st.markdown("### 🎧 Audio Processing")
    st.write("Signal analysis using NumPy and SciPy")

with info_col2:
    st.markdown("### 📊 Dashboard")
    st.write("Interactive interface powered by Streamlit")

    st.markdown("### 👥 Development Team")
    st.write("HackBuddies – 3 Members")


# System Configuration

st.subheader("⚙️ System Configuration")

config_col1, config_col2, config_col3 = st.columns(3)

config_col1.metric("Language", "Python")

config_col2.metric("ML Library", "Scikit-learn")

config_col3.metric("Interface", "Streamlit")

st.caption("PlantWhisper | Software Prototype | HackBuddies")


# Search Saved Experiments

st.subheader("🔎 Search Plant Experiments")

search_file = "data/plant_experiments.csv"

if os.path.exists(search_file):

    search_data = pd.read_csv(search_file)

    if not search_data.empty:

        search_term = st.text_input(
            "Search by plant name",
            key="dashboard_plant_search"
        )

        if search_term:

            results = search_data[
                search_data["plant_name"].astype(str).str.contains(
                    search_term,
                    case=False,
                    na=False
                )
            ]

            st.write(f"Matching experiments: {len(results)}")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.caption("Enter a plant name to search.")

    else:
        st.info("No experiments available yet.")

else:
    st.info("Experiment dataset not found.")


# Filter Experiments by Condition

st.subheader("🎛️ Filter Experiments")

filter_file = "data/plant_experiments.csv"

if os.path.exists(filter_file):

    filter_data = pd.read_csv(filter_file)

    if not filter_data.empty and "condition" in filter_data.columns:

        conditions = ["All"] + sorted(
            filter_data["condition"].dropna().unique().tolist()
        )

        selected_condition = st.selectbox(
            "Choose plant condition",
            conditions,
            key="dashboard_condition_filter"
        )

        if selected_condition == "All":
            filtered_results = filter_data
        else:
            filtered_results = filter_data[
                filter_data["condition"] == selected_condition
            ]

        st.write(f"Experiments found: {len(filtered_results)}")

        st.dataframe(
            filtered_results,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No condition records available.")

else:
    st.info("Experiment dataset not found.")


# Date Range Filter

st.subheader("📅 Filter by Recording Date")

date_file = "data/plant_experiments.csv"

if os.path.exists(date_file):

    date_data = pd.read_csv(date_file)

    if not date_data.empty and "date_time" in date_data.columns:

        date_data["date_time"] = pd.to_datetime(
            date_data["date_time"],
            errors="coerce"
        )

        valid_dates = date_data["date_time"].dropna()

        if not valid_dates.empty:

            start_date = st.date_input(
                "Start Date",
                value=valid_dates.min().date(),
                key="dashboard_start_date"
            )

            end_date = st.date_input(
                "End Date",
                value=valid_dates.max().date(),
                key="dashboard_end_date"
            )

            if start_date <= end_date:

                date_results = date_data[
                    (date_data["date_time"].dt.date >= start_date)
                    & (date_data["date_time"].dt.date <= end_date)
                ]

                st.write(f"Experiments found: {len(date_results)}")

                st.dataframe(
                    date_results,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.warning("Start date must be before end date.")

        else:
            st.info("No valid recording dates found.")

    else:
        st.info("No recording history available.")

else:
    st.info("Experiment dataset not found.")


# Download Filtered Experiments

st.subheader("📤 Export Filtered Experiments")

if "date_results" in locals() and not date_results.empty:

    st.download_button(
        label="📥 Download Filtered CSV",
        data=date_results.to_csv(index=False),
        file_name="plantwhisper_filtered_experiments.csv",
        mime="text/csv"
    )

else:
    st.caption("No filtered experiments available to export.")


# Recording Summary Report

st.subheader("📋 Recording Summary Report")

summary_file = "data/plant_experiments.csv"

if os.path.exists(summary_file):

    summary_data = pd.read_csv(summary_file)

    if not summary_data.empty:

        total_recordings = len(summary_data)

        average_duration = pd.to_numeric(
            summary_data["duration"],
            errors="coerce"
        ).mean()

        average_rms = pd.to_numeric(
            summary_data["rms"],
            errors="coerce"
        ).mean()

        report_col1, report_col2, report_col3 = st.columns(3)

        report_col1.metric("Total Recordings", total_recordings)

        report_col2.metric(
            "Average Duration",
            f"{average_duration:.2f} sec"
        )

        report_col3.metric(
            "Average RMS",
            f"{average_rms:.5f}"
        )

        st.caption(
            "Statistics describe saved audio recordings, "
            "not confirmed plant health."
        )

    else:
        st.info("No recordings available.")

else:
    st.info("Experiment dataset not found.")


# Audio Feature Trend

st.subheader("📈 Audio RMS Trend")

trend_file = "data/plant_experiments.csv"

if os.path.exists(trend_file):

    trend_data = pd.read_csv(trend_file)

    if not trend_data.empty and "rms" in trend_data.columns:

        trend_data["rms"] = pd.to_numeric(
            trend_data["rms"],
            errors="coerce"
        )

        trend_data = trend_data.dropna(subset=["rms"])

        if not trend_data.empty:

            trend_data["Recording"] = range(
                1, len(trend_data) + 1
            )

            trend_chart = trend_data.set_index("Recording")[["rms"]]

            st.line_chart(trend_chart)

        else:
            st.info("No valid RMS measurements found.")

    else:
        st.info("RMS data is not available.")

else:
    st.info("Experiment dataset not found.")


# Peak Amplitude Trend

st.subheader("📊 Peak Amplitude Trend")

peak_file = "data/plant_experiments.csv"

if os.path.exists(peak_file):

    peak_data = pd.read_csv(peak_file)

    if not peak_data.empty and "peak_amplitude" in peak_data.columns:

        peak_data["peak_amplitude"] = pd.to_numeric(
            peak_data["peak_amplitude"],
            errors="coerce"
        )

        peak_data = peak_data.dropna(
            subset=["peak_amplitude"]
        )

        if not peak_data.empty:

            peak_data["Recording"] = range(
                1, len(peak_data) + 1
            )

            peak_chart = peak_data.set_index("Recording")[
                ["peak_amplitude"]
            ]

            st.line_chart(peak_chart)

        else:
            st.info("No valid peak amplitude data found.")

    else:
        st.info("Peak amplitude data is unavailable.")

else:
    st.info("Experiment dataset not found.")


# Frequency Band Comparison

st.subheader("🎵 Frequency Band Comparison")

band_file = "data/plant_experiments.csv"

if os.path.exists(band_file):

    band_data = pd.read_csv(band_file)

    band_columns = [
        "low_band_energy",
        "mid_band_energy",
        "ultrasonic_band_energy"
    ]

    available_bands = [
        col for col in band_columns
        if col in band_data.columns
    ]

    if not band_data.empty and available_bands:

        band_summary = band_data[
            available_bands
        ].apply(pd.to_numeric, errors="coerce").mean()

        st.bar_chart(band_summary)

    else:
        st.info("Frequency band data is unavailable.")

else:
    st.info("Experiment dataset not found.")


# Dataset Quality Check

st.subheader("🧹 Dataset Quality Check")

quality_file = "data/plant_experiments.csv"

if os.path.exists(quality_file):

    quality_data = pd.read_csv(quality_file)

    if not quality_data.empty:

        total_rows = len(quality_data)
        missing_values = int(quality_data.isnull().sum().sum())
        duplicate_rows = int(quality_data.duplicated().sum())

        quality_col1, quality_col2, quality_col3 = st.columns(3)

        quality_col1.metric("Total Records", total_rows)

        quality_col2.metric("Missing Values", missing_values)

        quality_col3.metric("Duplicate Rows", duplicate_rows)

        if missing_values == 0 and duplicate_rows == 0:
            st.success("Dataset check completed. No missing values or duplicate rows found.")
        else:
            st.warning("Dataset contains missing values or duplicate rows.")

    else:
        st.info("Dataset is empty.")

else:
    st.info("Experiment dataset not found.")


# Dataset Structure Explorer

st.subheader("🗂️ Dataset Structure Explorer")

structure_file = "data/plant_experiments.csv"

if os.path.exists(structure_file):

    structure_data = pd.read_csv(structure_file)

    if not structure_data.empty:

        col1, col2 = st.columns(2)

        col1.metric("Total Columns", len(structure_data.columns))

        col2.metric("Dataset Size", f"{structure_data.memory_usage(deep=True).sum() / 1024:.2f} KB")

        column_info = pd.DataFrame({
            "Column Name": structure_data.columns,
            "Data Type": structure_data.dtypes.astype(str).values,
            "Non-Null Values": structure_data.notna().sum().values
        })

        st.dataframe(
            column_info,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Dataset is empty.")

else:
    st.info("Experiment dataset not found.")



st.markdown("""
<div style="
    display: inline-block;
    background: rgba(25, 110, 55, 0.30);
    border: 1px solid #48D878;
    border-radius: 20px;
    padding: 8px 16px;
    color: #70F59A;
    font-size: 13px;
    font-weight: 600;
">
    ● SYSTEM ONLINE &nbsp; | &nbsp; EXPERIMENTAL MODE
</div>
""", unsafe_allow_html=True)

st.write("Welcome to your PlantWhisper monitoring workspace.")

st.divider()

dashboard_file = "data/plant_experiments.csv"

total_records = 0
healthy_records = 0
stress_records = 0

if os.path.exists(dashboard_file):

    dashboard_data = pd.read_csv(dashboard_file)

    total_records = len(dashboard_data)

    if "condition" in dashboard_data.columns:

        healthy_records = len(
            dashboard_data[
                dashboard_data["condition"] == "Healthy"
            ]
        )

        stress_records = len(
            dashboard_data[
                dashboard_data["condition"] == "Possible stress"
            ]
        )
st.markdown("""
<div style="margin-top: 25px; margin-bottom: 15px;">
    <h3 style="color: #65F08B; font-size: 23px;">
        📊 Monitoring Overview
    </h3>
    <p style="color: #B8DCC2; font-size: 14px;">
        A quick summary of your saved plant audio experiments.
    </p>
</div>
""", unsafe_allow_html=True)
col1, col2, col3, col4 = st.columns(4)

col1.metric("📁 Total Recordings", total_records)

col2.metric("🌿 Healthy Labels", healthy_records)

col3.metric("⚠️ Stress Labels", stress_records)

col4.metric(
    "🤖 AI Model",
    "Demo Model",
    delta="Experimental"
)

st.divider()
# ---------------------------------
# RECENT PLANT RECORDINGS
# ---------------------------------
# ---------------------------------
# AI INSIGHTS PANEL
# ---------------------------------

st.markdown("""
<div style="
    background: linear-gradient(
        135deg,
        rgba(15, 75, 40, 0.92),
        rgba(8, 35, 22, 0.95)
    );
    border: 1px solid #45C875;
    border-radius: 16px;
    padding: 22px;
    margin-top: 25px;
    box-shadow: 0 0 20px rgba(50, 200, 100, 0.12);
">
    <h3 style="color: #72F59A;">
        🤖 PlantWhisper AI Insights
    </h3>
    <p style="color: #D5F5DD;">
        Your experimental monitoring workspace is ready.
    </p>
    <p style="color: #A9DDB8;">
        Upload a plant audio recording to explore its
        signal characteristics and generate experimental observations.
    </p>
    <span style="
        color: #71EF98;
        font-weight: bold;
    ">
        ● DEMO AI MODE
    </span>
</div>
""", unsafe_allow_html=True)
st.subheader("🕒 Recent Plant Recordings")

if os.path.exists(dashboard_file):

    recent_data = pd.read_csv(dashboard_file)

    if not recent_data.empty:

        recent_data["date_time"] = pd.to_datetime(
            recent_data["date_time"],
            errors="coerce"
        )

        recent_data = recent_data.sort_values(
            "date_time",
            ascending=False
        ).head(5)

        st.dataframe(
            recent_data[
                ["date_time", "plant_name", "condition", "filename"]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No recordings available yet.")

else:
    st.info("Upload and save your first plant recording.")

# ---------------------------------
# PAGE HEADER
# ---------------------------------

st.markdown("""
<div style="
    padding: 20px 0;
">
    <h1 style="
        color: #65F08B;
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 5px;
        text-shadow: 0 0 15px rgba(80,255,120,0.35);
    ">
        🌱 PlantWhisper
    </h1>
    <p style="
        color: #C3E8CC;
        font-size: 16px;
        letter-spacing: 1px;
    ">
        AI-POWERED EXPERIMENTAL PLANT MONITORING
    </p>
</div>
""", unsafe_allow_html=True)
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


# ML MODEL PERFORMANCE

if not hasattr(st.session_state.detector, "accuracy"):

    st.session_state.detector.train_demo_model()

model_accuracy = st.session_state.detector.accuracy

st.sidebar.metric(
    "🤖 Demo Model Accuracy",
    f"{model_accuracy * 100:.2f}%"
)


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
# ---------------------------------
# PLANT MONITORING DISTRIBUTION
# ---------------------------------

st.subheader("🌿 Plant Monitoring Distribution")

if os.path.exists(dashboard_file):

    chart_data = pd.read_csv(dashboard_file)

    if not chart_data.empty and "condition" in chart_data.columns:

        condition_counts = chart_data["condition"].value_counts()

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Plant Condition Overview**")
            st.bar_chart(condition_counts)

        with col2:
            st.markdown("**Condition Summary**")
            st.dataframe(
                condition_counts.rename("Recordings"),
                use_container_width=True
            )

    else:
        st.info("No plant monitoring data available yet.")

else:
    st.info("Save a recording to view monitoring distribution.")
    # ---------------------------------
# AUDIO TREND ANALYSIS
# ---------------------------------

st.divider()

st.subheader("📈 Plant Audio Trend Analysis")

if os.path.exists(dashboard_file):

    trend_data = pd.read_csv(dashboard_file)

    if len(trend_data) > 0 and "rms" in trend_data.columns:

        trend_data["rms"] = pd.to_numeric(
            trend_data["rms"],
            errors="coerce"
        )

        trend_data = trend_data.dropna(subset=["rms"])

        if not trend_data.empty:

            trend_data["Recording"] = [
                f"Recording {i + 1}"
                for i in range(len(trend_data))
            ]

            trend_chart = trend_data.set_index("Recording")[["rms"]]

            st.line_chart(trend_chart)

        else:
            st.info("No valid RMS measurements available.")

    else:
        st.info("Save recordings to generate audio trends.")

else:
    st.info("No experiment dataset found.")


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

        # AUDIO WAVEFORM
        st.subheader("📈 Audio Waveform")

        time_axis = np.arange(len(audio)) / sample_rate

        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(time_axis, audio)

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.set_title("Plant Audio Signal")

        st.pyplot(fig)
        plt.close(fig)

        # AUDIO RECORDING QUALITY SCORE
        rms_value = np.sqrt(np.mean(audio ** 2))
        quality_score = 100

        if rms_value < 0.001:
            quality_score -= 40
        elif rms_value < 0.01:
            quality_score -= 20

        if duration < 5:
            quality_score -= 20

        if sample_rate < 40000:
            quality_score -= 20

        quality_score = max(0, quality_score)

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
        # AUTOMATIC PLANT AUDIO PREDICTION
        st.divider()
        st.subheader("🌱 Automatic Plant Health Analysis")

        if sample_rate < 40000 or duration < 5 or quality_score < 50:

            st.warning(
                "Uncertain: Recording quality is insufficient "
                "for experimental classification. Please record again."
            )

        else:
            prediction_result = st.session_state.detector.predict(features)

            prediction = prediction_result["prediction"]
            confidence = prediction_result["confidence"]

            if confidence < 0.70:
                st.warning("Plant condition: Uncertain")
                st.write(
                    "The model could not confidently identify an audio pattern."
                )

            elif prediction == "normal":
                st.success("🌿 Normal-like plant audio pattern detected")
                st.write(
                    "The demo model detected a pattern associated with "
                    "its normal-plant training examples."
                )

            elif prediction == "possible_drought_stress":
                st.warning("Possible drought-stress audio pattern")
                st.write(
                    "The demo model detected a pattern associated with "
                    "its drought-stress training examples."
                )

            elif prediction == "possible_damage":
                st.error("Possible plant-damage audio pattern")
                st.write(
                    "The demo model detected a pattern associated with "
                    "its plant-damage training examples."
                )

            st.metric(
                "Experimental Model Confidence",
                f"{confidence * 100:.2f}%"
            )

        st.caption(
            "Experimental demonstration only. The model uses synthetic "
            "training data and cannot scientifically confirm plant health."
        )

        st.divider()

        # AUDIO SIGNAL METRICS
        frequencies = np.fft.rfftfreq(
            len(audio),
            d=1 / sample_rate
        )

        spectrum = np.abs(np.fft.rfft(audio))
                # AUDIO SPECTROGRAM
        st.subheader("🌈 Audio Spectrogram")

        from scipy.signal import spectrogram

        spec_frequencies, times, power = spectrogram(
            audio,
            fs=sample_rate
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

        # FREQUENCY SPECTRUM
        st.subheader("📈 Frequency Spectrum")

        fig, ax = plt.subplots(figsize=(10, 3))

        ax.plot(frequencies, spectrum)

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude")
        ax.set_title("Audio Frequency Spectrum")
        ax.set_xlim(0, sample_rate / 2)

        st.pyplot(fig)
        plt.close(fig)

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

        # ADVANCED METRICS CSV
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
            mime="text/csv",
            key="advanced_metrics_download"
        )

        # FREQUENCY BAND ENERGY ANALYSIS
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

        energy_data = pd.DataFrame({
            "Frequency Band": list(band_energy.keys()),
            "Energy": list(band_energy.values())
        }).set_index("Frequency Band")

        st.bar_chart(energy_data)

        st.caption(
            "Frequency measurements are limited by the recording "
            "sample rate and microphone capability. This chart "
            "does not identify plant stress."
        )

        # AUTOMATED AUDIO ANALYSIS SUMMARY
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

        # AUDIO ANALYSIS REPORT
        report = f"""
PLANTWHISPER - AUDIO ANALYSIS REPORT

Recording Quality Score: {quality_score}/100
Zero Crossing Rate: {zero_crossing_rate:.6f}
Spectral Rolloff: {spectral_rolloff:.2f} Hz
Spectral Flatness: {spectral_flatness:.6f}
Crest Factor: {crest_factor:.2f}

Recording Duration: {duration:.2f} seconds
Sample Rate: {sample_rate} Hz

Dominant Frequency: {dominant_frequency:.2f} Hz
Spectral Centroid: {spectral_centroid:.2f} Hz
Maximum Amplitude: {maximum_amplitude:.4f}

Audio RMS: {rms_value:.6f}
"""

    except Exception as error:
        st.error(f"Could not process this audio file: {error}")



# ---------------------------------
# SECTION 3: PROJECT STATUS
# ---------------------------------


# ---------------------------------
# PLANTWHISPER DASHBOARD SUMMARY
# ---------------------------------

st.divider()

st.header("PlantWhisper Monitoring Dashboard")

csv_path = "data/plant_experiments.csv"

if os.path.exists(csv_path):

    dashboard_summary = pd.read_csv(csv_path)

    if not dashboard_summary.empty:

        total_recordings = len(dashboard_summary)

        healthy_count = (
            dashboard_summary["condition"]
            .eq("Healthy")
            .sum()
        )

        possible_stress_count = (
            dashboard_summary["condition"]
            .eq("Possible stress")
            .sum()
        )

        unknown_count = (
            dashboard_summary["condition"]
            .eq("Unknown")
            .sum()
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Recordings",
            total_recordings
        )

        col2.metric(
            "Healthy Labels",
            int(healthy_count)
        )

        col3.metric(
            "Possible Stress Labels",
            int(possible_stress_count)
        )

        col4.metric(
            "Unknown Labels",
            int(unknown_count)
        )

        st.caption(
            "These are manually recorded experiment labels, "
            "not validated AI plant-health diagnoses."
        )

    else:
        st.info("No monitoring records available yet.")

else:
    st.info("Upload and save a recording to view dashboard statistics.")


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
        mime="text/csv",
        key="experiment_dataset_download"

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
# ---------------------------------
# LATEST RECORDING SUMMARY
# ---------------------------------

st.divider()

st.subheader("🕒 Latest Recording")

if os.path.exists(dashboard_file):

    latest_data = pd.read_csv(dashboard_file)

    if not latest_data.empty:

        latest = latest_data.iloc[-1]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Plant",
            str(latest.get("plant_name", "Unknown"))
        )

        col2.metric(
            "Recorded Condition Label",
            str(latest.get("condition", "Unknown"))
        )

        col3.metric(
            "Recording Duration",
            f"{latest.get('duration', 0):.2f} sec"
        )

        st.caption(
            f"File: {latest.get('filename', 'Unknown')}"
        )

    else:
        st.info("No recordings saved yet.")

else:
    st.info("No experiment dataset found.")
    # ---------------------------------
# PLANT-WISE MONITORING FILTER
# ---------------------------------

st.divider()

st.subheader("🌿 Plant-wise Monitoring")

if os.path.exists(dashboard_file):

    plant_data = pd.read_csv(dashboard_file)

    if not plant_data.empty and "plant_name" in plant_data.columns:

        plant_names = plant_data["plant_name"].dropna().unique().tolist()

        selected_plant = st.selectbox(
            "Select a plant",
            plant_names,
            key="plant_monitoring_filter"
        )

        filtered_data = plant_data[
            plant_data["plant_name"] == selected_plant
        ]

        st.write(f"**Monitoring records for {selected_plant}**")

        st.dataframe(
            filtered_data,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No plant records available.")

else:
    st.info("Save an experiment to start plant-wise monitoring.")


# ---------------------------------
# PLANTWHISPER FOOTER
# ---------------------------------

st.divider()

st.markdown("""
<div style="
    text-align: center;
    padding: 20px;
    color: #B8DCC2;
">
    <h3 style="color: #65F08B;">🌱 PlantWhisper</h3>
    <p>AI-Powered Experimental Plant Monitoring</p>
    <p>Developed by HackBuddies</p>
    <p style="font-size: 12px;">
        © 2026 PlantWhisper | Experimental Prototype
    </p>
</div>
""", unsafe_allow_html=True)
