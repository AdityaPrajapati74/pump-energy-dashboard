import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Pump  — Energy & Efficiency",
    page_icon="⚡",
    layout="wide",
)

IQR_MULT = 1.5
ROLL_WIN = 14
DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; }
        div[data-testid="stMetric"] {
            background-color: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.2);
            padding: 12px 16px;
            border-radius: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

STATUS_COLORS = {
    "Normal": "#3b82f6",
    "High kWh/h Rate": "#ef4444",
    "High Total kWh": "#f59e0b",
    "Planned Shutdown": "#64748b",
    "Missing Sensor Log": "#a855f7",
}


st.title("SIP Pump A — Energy & Efficiency Dashboard")
st.caption("Operational monitoring, outlier detection, and load linearity analysis")

with st.sidebar:
    st.header("Data Source")
    uploaded = st.file_uploader("Upload CSV File", type=["csv"])
    source = uploaded if uploaded is not None else "Pump.csv"



try:
    raw_df = pd.read_csv(source)
except FileNotFoundError:
    st.error("Could not find `Pump.csv`. Upload a CSV file in the sidebar.")
    st.stop()
except Exception as e:
    st.error(f"Error reading CSV file: {e}")
    st.stop()

df = raw_df.copy()
df["dt"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
if df["dt"].isna().all():
    df["dt"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")

df = df.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)
df["day_name"] = df["dt"].dt.day_name()

if df.empty:
    st.warning("No valid dates found in the dataset.")
    st.stop()

with st.sidebar:
    st.divider()
    st.header("Chart Overlays")
    show_rolling = st.checkbox("Show hourly rate baseline (kWh/h)", value=True)
    show_iqr_band = st.checkbox("Show Q1–Q3 normal band", value=True)


min_dt, max_dt = df["dt"].min().date(), df["dt"].max().date()
available_days = [d for d in DAY_ORDER if d in df["day_name"].unique()]

with st.sidebar:
    st.divider()
    st.header("Filters")
    date_range = st.date_input(
        "Date Range",
        value=(min_dt, max_dt),
        min_value=min_dt,
        max_value=max_dt,
    )
    selected_days = st.multiselect(
        "Days of Week",
        options=available_days,
        default=available_days,
    )

if isinstance(date_range, tuple) and len(date_range) == 2:
    df = df[
        (df["dt"].dt.date >= date_range[0]) & (df["dt"].dt.date <= date_range[1])
    ].copy()

if selected_days:
    df = df[df["day_name"].isin(selected_days)].copy()
else:
    st.warning("Select at least one day of the week in the sidebar.")
    st.stop()

if df.empty:
    st.warning("No records fall within the selected filters.")
    st.stop()


if "energy_unit" in df.columns:
    df["kwh"] = np.where(
        df["energy_unit"].astype(str).str.strip().str.lower() == "wh",
        df["energy_reading"] / 1000.0,
        df["energy_reading"],
    )
else:
    df["kwh"] = df["energy_reading"]

df["op_hours"] = pd.to_numeric(df["operating_hours"], errors="coerce")

if "energy_KWH_per_hour" in df.columns:
    df["kwh_per_h"] = pd.to_numeric(df["energy_KWH_per_hour"], errors="coerce")
else:
    df["kwh_per_h"] = np.where(df["op_hours"] > 0, df["kwh"] / df["op_hours"], np.nan)

if "operator_note" in df.columns:
    notes = df["operator_note"].astype(str).str.strip()
    is_numeric_artifact = notes.str.fullmatch(r"\d+(\.\d+)?", na=False)
    df["note_clean"] = np.where(
        df["operator_note"].isna() | is_numeric_artifact,
        "None",
        notes,
    )
else:
    df["note_clean"] = "None"



valid_rate = df["kwh_per_h"].dropna()
q1, q3 = valid_rate.quantile(0.25), valid_rate.quantile(0.75)
iqr_rate = q3 - q1
upper_iqr = q3 + IQR_MULT * iqr_rate

df["rolling_med"] = df["kwh_per_h"].rolling(ROLL_WIN, min_periods=3).median()
df["high_kwh_per_h"] = (df["kwh_per_h"] > upper_iqr) | (
    df["kwh_per_h"] > df["rolling_med"] * 1.25
)

valid_kwh = df["kwh"].dropna()
kq1, kq3 = valid_kwh.quantile(0.25), valid_kwh.quantile(0.75)
k_upper = kq3 + IQR_MULT * (kq3 - kq1)
df["high_total_kwh"] = df["kwh"] > k_upper

is_shutdown = df["note_clean"].str.contains(
    "planned shutdown", case=False, na=False
) | (df["op_hours"] == 0)

df["status"] = np.select(
    [
        df["high_kwh_per_h"],
        df["high_total_kwh"],
        is_shutdown,
        df["kwh_per_h"].isna(),
    ],
    [
        "High kWh/h Rate",
        "High Total kWh",
        "Planned Shutdown",
        "Missing Sensor Log",
    ],
    default="Normal",
)



c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "Median Rate",
    f"{valid_rate.median():.2f} kWh/h",
    f"IQR: {q1:.2f}–{q3:.2f}",
)
c2.metric(
    "IQR Rate Cutoff",
    f"{upper_iqr:.2f} kWh/h",
    f"Q3 + {IQR_MULT}×IQR",
)
c3.metric(
    "High Rate Days",
    int(df["high_kwh_per_h"].sum()),
    f"{(df['high_kwh_per_h'].mean() * 100):.1f}% of days",
    delta_color="inverse",
)
c4.metric(
    "High Total kWh Days",
    int(df["high_total_kwh"].sum()),
    f"Cutoff: {k_upper:.1f} kWh",
    delta_color="inverse",
)
c5.metric(
    "Total Energy",
    f"{valid_kwh.sum():,.1f} kWh",
    f"{df['op_hours'].sum():,.1f} op hrs",
)

st.write("")



tab_trends, tab_daywise, tab_analysis, tab_logs = st.tabs(
    [
        "Efficiency Trends",
        "Day-Wise Profile",
        "Linearity & Distribution",
        "Flagged Logs & Data",
    ]
)

with tab_trends:
    fig_rate = go.Figure()

    if show_iqr_band and not np.isnan(q1) and not np.isnan(q3):
        fig_rate.add_hrect(
            y0=q1,
            y1=q3,
            fillcolor="rgba(59, 130, 246, 0.08)",
            line_width=0,
            annotation_text="Normal IQR (Q1–Q3)",
            annotation_position="top left",
        )

    fig_rate.add_trace(
        go.Scatter(
            x=df["dt"],
            y=df["kwh_per_h"],
            mode="lines+markers",
            name="Hourly Rate (kWh/h)",
            line=dict(color="#2563eb", width=2),
            marker=dict(size=5),
            customdata=np.stack(
                (df["op_hours"], df["kwh"], df["status"], df["note_clean"]), axis=-1
            ),
            hovertemplate=(
                "<b>%{x|%d %b %Y}</b><br>"
                "Rate: <b>%{y:.2f} kWh/h</b><br>"
                "Runtime: %{customdata[0]:.1f} h | Total: %{customdata[1]:.1f} kWh<br>"
                "Status: %{customdata[2]}<br>"
                "Note: %{customdata[3]}<extra></extra>"
            ),
        )
    )

    if show_rolling:
        fig_rate.add_trace(
            go.Scatter(
                x=df["dt"],
                y=df["rolling_med"],
                mode="lines",
                name=f"{ROLL_WIN}-Day Rolling Median",
                line=dict(color="#10b981", width=2, dash="dot"),
            )
        )

    fig_rate.add_hline(
        y=upper_iqr,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Upper Cutoff ({upper_iqr:.2f})",
        annotation_position="bottom right",
    )

    high_r = df[df["high_kwh_per_h"]]
    if not high_r.empty:
        fig_rate.add_trace(
            go.Scatter(
                x=high_r["dt"],
                y=high_r["kwh_per_h"],
                mode="markers",
                name="Flagged Rate Spike",
                marker=dict(color="#ef4444", size=10, symbol="diamond"),
                hoverinfo="skip",
            )
        )

    fig_rate.update_layout(
        title="Energy Consumption Rate per Operating Hour (kWh/h)",
        xaxis_title="Date",
        yaxis_title="kWh / h",
        hovermode="closest",
        height=420,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_rate, use_container_width=True)

with tab_daywise:
    ordered_present = [d for d in DAY_ORDER if d in df["day_name"].unique()]
    day_prof = (
        df.groupby("day_name", observed=False)
        .agg(
            days_count=("date", "count"),
            avg_kwh=("kwh", "mean"),
            avg_hours=("op_hours", "mean"),
            avg_rate=("kwh_per_h", "mean"),
        )
        .reindex(ordered_present)
        .reset_index()
    )

    fig_dow = go.Figure()
    fig_dow.add_trace(
        go.Bar(
            x=day_prof["day_name"],
            y=day_prof["avg_kwh"],
            name="Avg Daily Energy (kWh)",
            marker_color="#3b82f6",
        )
    )
    fig_dow.add_trace(
        go.Scatter(
            x=day_prof["day_name"],
            y=day_prof["avg_hours"],
            name="Avg Operating Hours (h)",
            mode="lines+markers",
            yaxis="y2",
            line=dict(color="#10b981", width=2.5),
            marker=dict(size=7),
        )
    )
    fig_dow.update_layout(
        title="Day-Wise Average Energy & Operating Hours",
        xaxis_title="Day of Week",
        yaxis=dict(title="Avg Energy (kWh)"),
        yaxis2=dict(
            title="Avg Operating Hours (h)",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        hovermode="x unified",
        height=400,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_dow, use_container_width=True)

    st.dataframe(
        day_prof.rename(
            columns={
                "day_name": "Day",
                "days_count": "Days",
                "avg_kwh": "Avg Energy (kWh)",
                "avg_hours": "Avg Hours (h)",
                "avg_rate": "Avg Rate (kWh/h)",
            }
        ).style.format(
            {
                "Avg Energy (kWh)": "{:.2f}",
                "Avg Hours (h)": "{:.2f}",
                "Avg Rate (kWh/h)": "{:.2f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )

with tab_analysis:
    col_left, col_right = st.columns([1.4, 1])

    with col_left:
        active = df[df["kwh_per_h"].notna()].copy()
        fig_scat = px.scatter(
            active,
            x="op_hours",
            y="kwh",
            color="status",
            color_discrete_map=STATUS_COLORS,
            hover_data=["date", "day_name", "kwh_per_h", "note_clean"],
            title="Operating Hours vs. Total Energy (Load Linearity)",
            labels={
                "op_hours": "Operating Hours (h)",
                "kwh": "Daily Energy (kWh)",
                "status": "Status",
                "day_name": "Day",
            },
        )
        if not active.empty:
            x_vals = np.linspace(
                active["op_hours"].min(), active["op_hours"].max(), 50
            )
            fig_scat.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=valid_rate.median() * x_vals,
                    mode="lines",
                    name=f"Median Slope ({valid_rate.median():.2f} kWh/h)",
                    line=dict(color="#10b981", dash="dash"),
                )
            )
        fig_scat.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    with col_right:
        fig_box = go.Figure()
        fig_box.add_trace(
            go.Box(
                y=valid_rate,
                name="kWh/h Distribution",
                boxpoints="outliers",
                marker_color="#3b82f6",
                line_color="#2563eb",
            )
        )
        fig_box.add_hline(
            y=upper_iqr,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"Cutoff ({upper_iqr:.2f})",
        )
        fig_box.update_layout(
            title="Hourly Rate Spread & Outliers (IQR Boxplot)",
            yaxis_title="kWh / h",
            height=380,
            margin=dict(l=20, r=20, t=45, b=20),
            showlegend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)

with tab_logs:
    all_statuses = df["status"].unique().tolist()
    default_statuses = [s for s in all_statuses if s != "Normal"] or all_statuses

    status_filter = st.multiselect(
        "Filter Records by Status",
        options=all_statuses,
        default=default_statuses,
    )

    display_cols = [
        "date",
        "day_name",
        "op_hours",
        "kwh",
        "kwh_per_h",
        "status",
        "note_clean",
    ]
    filtered_tbl = df[df["status"].isin(status_filter)][display_cols].rename(
        columns={
            "date": "Date",
            "day_name": "Day",
            "op_hours": "Hours (h)",
            "kwh": "Energy (kWh)",
            "kwh_per_h": "Rate (kWh/h)",
            "status": "Status",
            "note_clean": "Operator Note",
        }
    )

    st.dataframe(
        filtered_tbl.style.format(
            {"Hours (h)": "{:.1f}", "Energy (kWh)": "{:.2f}", "Rate (kWh/h)": "{:.2f}"},
            na_rep="—",
        ),
        use_container_width=True,
        height=380,
    )