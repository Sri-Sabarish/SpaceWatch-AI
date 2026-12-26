# 🛰️ SpaceWatch AI

**Spacecraft Telemetry Anomaly Detection and Analysis**

SpaceWatch AI is an initial-development research application that explores anomaly detection in spacecraft telemetry using the NASA SMAP/MSL dataset.

The project focuses on analysing historical telemetry data, identifying unusual patterns, and presenting anomaly detection results through an interactive dashboard.

## 🎯 Project Objective

Spacecraft generate large amounts of telemetry data. Analysing this data can help identify unusual behaviour and potential anomalies.

The objective of SpaceWatch AI is to explore how data analysis and machine learning techniques can be used to detect such patterns and make the results easier to understand through visualisation.

## 📊 Dataset

This project uses the **NASA SMAP/MSL Telemetry Anomaly Detection Dataset**, associated with the Telemanom project.

- **SMAP:** Soil Moisture Active Passive satellite.
- **MSL:** Mars Science Laboratory rover.
- **Dataset source:** [Telemanom GitHub Repository](https://github.com/khundman/telemanom)

The dataset contains historical spacecraft telemetry and labelled anomaly intervals.

## ⚙️ What We Have Built

The current application includes:

- **Mission Overview:** Displays an overview of the available telemetry analysis results.
- **Channel Analysis:** Allows users to select available telemetry channels and explore their signal patterns.
- **Anomaly Visualisation:** Displays telemetry values and available actual/predicted anomaly markers.
- **Anomaly Score Analysis:** Visualises anomaly scores over time when available.
- **Model Performance:** Presents precision, recall, and F1-score comparisons.
- **Data Export:** Allows users to download channel data and performance summaries.

The dashboard displays previously generated prediction and evaluation results.

## 🧠 Development Approach

The project involves exploring statistical anomaly detection approaches and machine learning experiments, including LSTM-based experiments.

The generated results are stored in CSV files and used by the dashboard for visualisation and performance analysis.

## 🛠️ Technology Stack

- **Programming Language:** Python
- **Dashboard:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Visualisation:** Plotly
- **Machine Learning Experiments:** PyTorch

## 🚀 Running the Application

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd SpaceWatch-AI
```

### 2. Install dependencies

```bash
pip install streamlit pandas numpy plotly
```

Install PyTorch separately if you plan to run the model experiments.

### 3. Add the required data files

Place the following CSV files in the same directory as `app.py`:

- `spacewatch_unified_predictions.csv`
- `spacewatch_unified_summary.csv`

These files contain the previously generated prediction and performance results used by the dashboard.

### 4. Launch the application

```bash
python -m streamlit run app.py
```

## 📌 Current Development Status

**Initial Development Application**

SpaceWatch AI is currently a research prototype focused on historical telemetry analysis and visualisation.

The present dashboard works with the channels and results available in the prepared CSV files. It is not connected to live spacecraft telemetry.

## 🔭 Future Improvements

- Expand analysis across the complete dataset.
- Improve anomaly detection techniques.
- Evaluate and compare additional machine learning models.
- Improve detection performance and reduce false alarms.
- Develop more detailed channel-level analysis.
- Enhance the dashboard and user experience.

## 📄 Acknowledgements

Dataset and benchmark reference: [Telemanom – NASA SMAP/MSL Anomaly Detection](https://github.com/khundman/telemanom).

---

*SpaceWatch AI — Exploring anomaly detection in spacecraft telemetry.*