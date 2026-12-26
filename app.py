
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SpaceWatch AI",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PREDICTIONS_FILE = "spacewatch_unified_predictions.csv"
SUMMARY_FILE = "spacewatch_unified_summary.csv"


# --------------------------------------------------
# HIGH-CONTRAST AEROSPACE THEME
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp {
    background: #080D18;
    color: #F5F8FF;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #0D1728;
    border-right: 1px solid #30445F;
}

[data-testid="stSidebar"] * {
    color: #F0F5FF !important;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

p, li, label {
    color: #E2EAF6;
}

.hero {
    background: linear-gradient(115deg, #10223B, #153653, #102238);
    border: 1px solid #3C6485;
    border-radius: 15px;
    padding: 28px 30px;
    margin-bottom: 25px;
}

.hero-label {
    color: #65D9FF;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: #FFFFFF;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 30px;
    font-weight: 700;
    margin-top: 8px;
}

.hero-subtitle {
    color: #D0E0F3;
    font-size: 14px;
    margin-top: 7px;
}

.section-label {
    color: #65D9FF;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 10px;
}

.info-card {
    background: #111F33;
    border: 1px solid #344B67;
    border-radius: 12px;
    padding: 17px;
    min-height: 110px;
}

.info-title {
    color: #C4D4E8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .8px;
    text-transform: uppercase;
}

.info-value {
    color: #FFFFFF;
    font-size: 28px;
    font-weight: 700;
    margin-top: 9px;
    font-family: 'Space Grotesk', sans-serif;
}

.info-caption {
    color: #B4C5DA;
    font-size: 12px;
    margin-top: 5px;
}

div[data-testid="stMetric"] {
    background: #111F33;
    border: 1px solid #344B67;
    border-radius: 11px;
    padding: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #D1DDF0 !important;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-family: 'Space Grotesk', sans-serif;
}

div[data-testid="stMetricDelta"] {
    color: #65D9FF !important;
}

.stSelectbox label,
.stCheckbox label,
.stRadio label,
.stSlider label {
    color: #F0F5FF !important;
    font-weight: 600;
}

.stButton > button {
    background: #087FA8;
    color: #FFFFFF;
    border: 1px solid #48C9F0;
    border-radius: 8px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #119CCB;
    color: #FFFFFF;
    border-color: #7BE2FF;
}

[data-testid="stDataFrame"] {
    border: 1px solid #344B67;
    border-radius: 10px;
}

[data-testid="stAlert"] {
    border: 1px solid #3A5878;
}

[data-testid="stCaptionContainer"] {
    color: #C0D0E4 !important;
}

.stTabs [data-baseweb="tab"] {
    color: #D5E3F5;
}

.stTabs [aria-selected="true"] {
    color: #65D9FF !important;
}

hr {
    border-color: #344B67;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data():
    predictions = pd.read_csv(PREDICTIONS_FILE)
    summary = pd.read_csv(SUMMARY_FILE)
    return predictions, summary


def find_column(df, possible_names):
    """Find a column using common naming variations."""
    lookup = {str(c).lower().strip(): c for c in df.columns}

    for name in possible_names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


if not Path(PREDICTIONS_FILE).exists():
    st.error(f"Missing file: {PREDICTIONS_FILE}")
    st.info("Place the predictions CSV in the same folder as app.py.")
    st.stop()

if not Path(SUMMARY_FILE).exists():
    st.error(f"Missing file: {SUMMARY_FILE}")
    st.info("Place the summary CSV in the same folder as app.py.")
    st.stop()

try:
    predictions_df, summary_df = load_data()
except Exception as error:
    st.error(f"Could not load the project data: {error}")
    st.stop()


# --------------------------------------------------
# COLUMN DETECTION
# --------------------------------------------------

channel_col = find_column(
    predictions_df,
    ["chan_id", "channel", "channel_id"]
)

summary_channel_col = find_column(
    summary_df,
    ["Channel", "chan_id", "channel_id", "channel"]
)

time_col = find_column(
    predictions_df,
    ["timestamp", "time", "index", "point", "t"]
)

value_col = find_column(
    predictions_df,
    ["value", "telemetry_value", "actual_value", "reading"]
)

score_col = find_column(
    predictions_df,
    ["anomaly_score", "score", "anomaly_scores"]
)

predicted_col = find_column(
    predictions_df,
    ["predicted_anomaly", "is_anomaly", "prediction", "predicted_label"]
)

actual_col = find_column(
    predictions_df,
    ["true_label", "actual_label", "ground_truth", "label", "is_actual_anomaly"]
)


required_summary = ["Precision", "Recall", "F1"]

missing_summary = [
    col for col in required_summary
    if col not in summary_df.columns
]

if missing_summary:
    st.error(
        "The summary CSV is missing required columns: "
        + ", ".join(missing_summary)
    )
    st.write("Available columns:", list(summary_df.columns))
    st.stop()

if channel_col is None or summary_channel_col is None:
    st.error("Could not identify the channel column in your CSV files.")
    st.write("Prediction columns:", list(predictions_df.columns))
    st.write("Summary columns:", list(summary_df.columns))
    st.stop()


# --------------------------------------------------
# NORMALISE DATA
# --------------------------------------------------

predictions_df[channel_col] = predictions_df[channel_col].astype(str)
summary_df[summary_channel_col] = summary_df[summary_channel_col].astype(str)

for metric in ["Precision", "Recall", "F1"]:
    summary_df[metric] = pd.to_numeric(
        summary_df[metric], errors="coerce"
    )

if value_col:
    predictions_df[value_col] = pd.to_numeric(
        predictions_df[value_col], errors="coerce"
    )

if score_col:
    predictions_df[score_col] = pd.to_numeric(
        predictions_df[score_col], errors="coerce"
    )

if time_col:
    numeric_time = pd.to_numeric(
        predictions_df[time_col], errors="coerce"
    )
    if numeric_time.notna().any():
        predictions_df["_plot_time"] = numeric_time
    else:
        predictions_df["_plot_time"] = predictions_df[time_col].astype(str)
else:
    predictions_df["_plot_time"] = predictions_df.groupby(
        channel_col
    ).cumcount()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def format_metric(value):
    if pd.isna(value):
        return "N/A"

    if value <= 1:
        return f"{value:.3f}"

    return f"{value:.2f}"


def style_chart(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#111F33",
        plot_bgcolor="#111F33",
        font=dict(
            family="DM Sans",
            color="#EAF2FF",
            size=13
        ),
        title_font=dict(
            family="Space Grotesk",
            color="#FFFFFF",
            size=18
        ),
        margin=dict(l=20, r=20, t=55, b=25),
        legend=dict(
            font=dict(color="#EAF2FF", size=12)
        ),
        hoverlabel=dict(
            bgcolor="#172B45",
            font=dict(color="#FFFFFF", size=12)
        ),
        xaxis=dict(
            title_font=dict(color="#EAF2FF"),
            tickfont=dict(color="#DCE8F8"),
            gridcolor="#293B52",
            zerolinecolor="#526780"
        ),
        yaxis=dict(
            title_font=dict(color="#EAF2FF"),
            tickfont=dict(color="#DCE8F8"),
            gridcolor="#293B52",
            zerolinecolor="#526780"
        )
    )

    return fig


def show_hero(label, title, subtitle):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-label">{label}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-subtitle">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def show_info_card(title, value, caption):
    st.markdown(f"""
    <div class="info-card">
        <div class="info-title">{title}</div>
        <div class="info-value">{value}</div>
        <div class="info-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown("## 🛰️ SpaceWatch AI")

st.sidebar.markdown("""
<div style="
    background: #172B45;
    border: 1px solid #3C6485;
    border-radius: 7px;
    padding: 9px 8px;
    margin: 8px 0 12px 0;
    text-align: center;
">
    <span style="
        color: #65D9FF;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.2px;
    ">
        INITIAL DEVELOPMENT APPLICATION
    </span>
</div>
""", unsafe_allow_html=True)

st.sidebar.caption("NASA Spacecraft Telemetry Analysis")

st.sidebar.markdown("---")

# Navigation
page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Mission Overview",
        "Channel Analysis",
        "Model Performance"
    ]
)

st.sidebar.markdown("---")

# Dataset attribution
st.sidebar.markdown("**DATASET SOURCE**")

st.sidebar.markdown(
    "[NASA SMAP/MSL – Telemanom Repository]"
    "(https://github.com/khundman/telemanom)"
)

st.sidebar.caption("Historical spacecraft telemetry benchmark")

st.sidebar.markdown("---")

# Application status
st.sidebar.caption("Research Prototype")



# --------------------------------------------------
# PAGE 1: MISSION OVERVIEW
# --------------------------------------------------

if page == "Mission Overview":

    show_hero(
        "NASA TELEMETRY INTELLIGENCE",
        "SpaceWatch AI",
        "Anomaly detection and performance analysis of spacecraft telemetry."
    )

    total_channels = predictions_df[channel_col].nunique()
    total_records = len(predictions_df)
    total_models = (
        summary_df["Detector"].nunique()
        if "Detector" in summary_df.columns
        else 1
    )

    avg_f1 = summary_df["F1"].mean()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_info_card(
            "Analysed Channels",
            str(total_channels),
            "Channels represented in saved predictions"
        )

    with c2:
        show_info_card(
            "Telemetry Records",
            f"{total_records:,}",
            "Records in the prediction dataset"
        )

    with c3:
        show_info_card(
            "Detectors",
            str(total_models),
            "Detector entries in the summary"
        )

    with c4:
        show_info_card(
            "Average F1 Score",
            format_metric(avg_f1),
            "Mean across available summary entries"
        )

    st.markdown("---")
    st.markdown("### Mission Summary")

    left, right = st.columns([1.2, 1])

    with left:
        st.markdown("#### About the Project")

        st.write(
            "SpaceWatch AI is a research prototype that analyses "
            "historical spacecraft telemetry and identifies unusual "
            "patterns that may indicate anomalies."
        )

        st.write(
            "The dashboard presents saved prediction results, "
            "channel-level telemetry visualisations, and detector "
            "performance metrics."
        )

        st.info(
            "This project analyses historical dataset records. "
            "It is not connected to live spacecraft telemetry."
        )

    with right:
        st.markdown("#### Available Channels")

        channel_list = sorted(
            predictions_df[channel_col].unique()
        )

        st.write(", ".join(channel_list))

        st.caption(
            "Only channels available in the loaded prediction file "
            "are displayed."
        )

    st.markdown("---")
    st.markdown("### Channel Performance Snapshot")

    overview = summary_df.copy()

    if "Detector" in overview.columns:
        overview = overview[
            [
                summary_channel_col,
                "Detector",
                "Precision",
                "Recall",
                "F1"
            ]
        ]
    else:
        overview = overview[
            [
                summary_channel_col,
                "Precision",
                "Recall",
                "F1"
            ]
        ]

    overview = overview.rename(
        columns={summary_channel_col: "Channel"}
    )

    st.dataframe(
        overview,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# PAGE 2: CHANNEL ANALYSIS
# --------------------------------------------------

elif page == "Channel Analysis":

    show_hero(
        "TELEMETRY EXPLORER",
        "Channel Analysis",
        "Explore individual spacecraft channels and their anomaly patterns."
    )

    channels = sorted(
        predictions_df[channel_col].unique()
    )

    selected_channel = st.selectbox(
        "Select telemetry channel",
        channels
    )

    channel_data = predictions_df[
        predictions_df[channel_col] == selected_channel
    ].copy()

    channel_summary = summary_df[
        summary_df[summary_channel_col] == selected_channel
    ].copy()

    st.markdown("---")
    st.markdown(f"### Channel {selected_channel}")

    if not channel_summary.empty:

        metric_row = channel_summary.iloc[0]

        m1, m2, m3 = st.columns(3)

        with m1:
            st.metric(
                "Precision",
                format_metric(metric_row["Precision"])
            )

        with m2:
            st.metric(
                "Recall",
                format_metric(metric_row["Recall"])
            )

        with m3:
            st.metric(
                "F1 Score",
                format_metric(metric_row["F1"])
            )

        if "Detector" in channel_summary.columns:
            st.caption(
                f"Detector: {metric_row['Detector']}"
            )

    else:
        st.warning(
            "No performance summary is available for this channel."
        )

    st.markdown("---")
    st.markdown("### Telemetry Signal")

    if value_col:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=channel_data["_plot_time"],
                y=channel_data[value_col],
                mode="lines",
                name="Telemetry",
                line=dict(color="#54C8F0", width=1.5)
            )
        )

        if actual_col:

            actual_mask = pd.to_numeric(
                channel_data[actual_col], errors="coerce"
            ).fillna(0).astype(bool)

            if actual_mask.any():
                fig.add_trace(
                    go.Scatter(
                        x=channel_data.loc[
                            actual_mask, "_plot_time"
                        ],
                        y=channel_data.loc[
                            actual_mask, value_col
                        ],
                        mode="markers",
                        name="Actual Anomaly",
                        marker=dict(
                            color="#FF6B6B",
                            size=7,
                            symbol="circle"
                        )
                    )
                )

        if predicted_col:

            predicted_mask = pd.to_numeric(
                channel_data[predicted_col], errors="coerce"
            ).fillna(0).astype(bool)

            if predicted_mask.any():
                fig.add_trace(
                    go.Scatter(
                        x=channel_data.loc[
                            predicted_mask, "_plot_time"
                        ],
                        y=channel_data.loc[
                            predicted_mask, value_col
                        ],
                        mode="markers",
                        name="Predicted Anomaly",
                        marker=dict(
                            color="#FFD166",
                            size=7,
                            symbol="x"
                        )
                    )
                )

        fig.update_layout(
            title="Telemetry Values and Anomaly Markers",
            xaxis_title="Time / Data Point",
            yaxis_title="Telemetry Value"
        )

        st.plotly_chart(
            style_chart(fig, 430),
            use_container_width=True
        )

    else:
        st.warning(
            "A telemetry value column could not be identified "
            "in the predictions CSV."
        )

    if score_col:

        st.markdown("### Anomaly Score")

        score_fig = px.line(
            channel_data,
            x="_plot_time",
            y=score_col,
            title="Anomaly Score Over Time"
        )

        score_fig.update_traces(
            line=dict(color="#B69CFF", width=1.7)
        )

        score_fig.update_layout(
            xaxis_title="Time / Data Point",
            yaxis_title="Anomaly Score"
        )

        st.plotly_chart(
            style_chart(score_fig, 350),
            use_container_width=True
        )

    st.markdown("---")
    st.markdown("### Channel Data")

    with st.expander("View raw channel records"):

        st.dataframe(
            channel_data.drop(columns=["_plot_time"], errors="ignore"),
            use_container_width=True,
            hide_index=True
        )

        csv_data = channel_data.drop(
            columns=["_plot_time"], errors="ignore"
        ).to_csv(index=False)

        st.download_button(
            "Download Channel Data",
            data=csv_data,
            file_name=f"spacewatch_{selected_channel}.csv",
            mime="text/csv"
        )


# --------------------------------------------------
# PAGE 3: MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    show_hero(
        "DETECTOR EVALUATION",
        "Model Performance",
        "Compare anomaly detection performance across available channels."
    )

    st.markdown("### Performance Metrics")

    metric_choice = st.selectbox(
        "Choose evaluation metric",
        ["F1", "Precision", "Recall"]
    )

    if "Detector" in summary_df.columns:

        performance_data = summary_df.copy()

        fig = px.bar(
            performance_data,
            x=summary_channel_col,
            y=metric_choice,
            color="Detector",
            barmode="group",
            title=f"{metric_choice} Score by Channel",
            hover_data=["Precision", "Recall", "F1"]
        )

    else:

        performance_data = summary_df.copy()

        fig = px.bar(
            performance_data,
            x=summary_channel_col,
            y=metric_choice,
            title=f"{metric_choice} Score by Channel"
        )

    fig.update_yaxes(
        range=[0, 1],
        title="Score"
    )

    fig.update_xaxes(title="Channel")

    st.plotly_chart(
        style_chart(fig, 430),
        use_container_width=True
    )

    st.markdown("---")
    st.markdown("### Precision vs Recall")

    scatter_fig = px.scatter(
        summary_df,
        x="Recall",
        y="Precision",
        color="Detector" if "Detector" in summary_df.columns else None,
        hover_name=summary_channel_col,
        size="F1",
        title="Precision and Recall Comparison"
    )

    scatter_fig.update_xaxes(range=[0, 1])
    scatter_fig.update_yaxes(range=[0, 1])

    st.plotly_chart(
        style_chart(scatter_fig, 400),
        use_container_width=True
    )

    st.markdown("---")
    st.markdown("### Detailed Evaluation Results")

    display_columns = [
        summary_channel_col
    ]

    if "Detector" in summary_df.columns:
        display_columns.append("Detector")

    display_columns.extend(
        ["Precision", "Recall", "F1"]
    )

    optional_columns = [
        "Threshold", "TP", "TN", "FP", "FN"
    ]

    for col in optional_columns:
        if col in summary_df.columns:
            display_columns.append(col)

    st.dataframe(
        summary_df[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Performance Summary",
        data=summary_df.to_csv(index=False),
        file_name="spacewatch_performance_summary.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#AFC1D8;
        font-size:12px;
        padding:10px;
    ">
        SPACEWATCH AI · NASA TELEMETRY ANOMALY ANALYSIS
        <br>
        Research Prototype
    </div>
    """,
    unsafe_allow_html=True
)
