from __future__ import annotations

from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency


# -----------------------------------------------------------------------------
# Page setup and constants
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Weather Impact on Flight Delays",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "flights_weather_merged.csv"

WEATHER_CODE_GROUPS = {
    0: "Clear Sky",
    1: "Mainly Clear / Partly Cloudy",
    2: "Mainly Clear / Partly Cloudy",
    3: "Overcast",
    51: "Drizzle",
    53: "Drizzle",
    55: "Drizzle",
    61: "Rain",
    63: "Rain",
    65: "Rain",
    71: "Snow",
    73: "Snow",
    75: "Snow",
}

WEATHER_LABELS = {
    "temperature_2m": "Air temperature (°C)",
    "relative_humidity_2m": "Relative humidity (%)",
    "wind_speed_10m": "Wind speed (knots)",
    "wind_gusts_10m": "Wind gusts (knots)",
    "cloud_cover": "Cloud cover (%)",
    "pressure_msl": "Sea-level pressure (hPa)",
}

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

PLOT_TEMPLATE = "plotly_white"


# -----------------------------------------------------------------------------
# Data loading and preparation
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading the integrated flight and weather data...")
def load_csv(file_bytes: bytes | None, file_path: str) -> pd.DataFrame:
    """Load the CSV from an uploaded file or the project's processed folder."""
    if file_bytes is not None:
        return pd.read_csv(BytesIO(file_bytes))

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    return pd.read_csv(path)


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Normalize columns needed by the dashboard without changing the source CSV."""
    df = raw.copy()
    df.columns = [str(column).strip() for column in df.columns]

    required = ["Origin", "DepDel15"]
    missing_required = [column for column in required if column not in df.columns]
    if missing_required:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing_required)
        )

    df["Origin"] = df["Origin"].astype("string").str.strip().str.upper()
    df["DepDel15"] = pd.to_numeric(df["DepDel15"], errors="coerce")

    # The analysis uses operated flights with a defined 15-minute delay flag.
    initial_rows = len(df)
    df = df[df["DepDel15"].isin([0, 1])].copy()
    excluded_target_rows = initial_rows - len(df)
    df["DepDel15"] = df["DepDel15"].astype(int)
    df["delay_status"] = np.where(
        df["DepDel15"].eq(1), "Delayed (15+ min)", "Not Delayed"
    )

    if "FlightDate" in df.columns:
        flight_dates = pd.to_datetime(df["FlightDate"], errors="coerce")
    elif "ScheduledDepartureLocal" in df.columns:
        flight_dates = pd.to_datetime(
            df["ScheduledDepartureLocal"], errors="coerce"
        )
    else:
        flight_dates = pd.Series(pd.NaT, index=df.index)

    df["_month_name"] = flight_dates.dt.month.map(
        {number: name for number, name in enumerate(MONTH_ORDER, start=1)}
    ).fillna("Unknown")

    if "departure_hour" in df.columns:
        hour = pd.to_numeric(df["departure_hour"], errors="coerce")
    elif "ScheduledDepartureLocal" in df.columns:
        local_time = pd.to_datetime(
            df["ScheduledDepartureLocal"], errors="coerce"
        )
        hour = local_time.dt.hour
    else:
        hour = pd.Series(np.nan, index=df.index)

    df["_departure_hour"] = hour

    if "weather_condition" not in df.columns:
        if "weather_code" not in df.columns:
            df["weather_condition"] = "Unknown"
        else:
            weather_codes = pd.to_numeric(df["weather_code"], errors="coerce")
            df["weather_condition"] = weather_codes.map(WEATHER_CODE_GROUPS)
            df["weather_condition"] = df["weather_condition"].fillna(
                "Other / Unmapped"
            )
    else:
        df["weather_condition"] = (
            df["weather_condition"].astype("string").fillna("Unknown")
        )

    numeric_columns = [
        "DepDelayMinutes",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "wind_gusts_10m",
        "cloud_cover",
        "pressure_msl",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    return df, excluded_target_rows


def delay_summary(data: pd.DataFrame) -> pd.DataFrame:
    summary = (
        data.groupby("delay_status", observed=False)
        .size()
        .reindex(["Not Delayed", "Delayed (15+ min)"], fill_value=0)
        .rename("Flights")
        .to_frame()
    )
    summary["Percentage"] = summary["Flights"] / max(len(data), 1) * 100
    return summary.reset_index()


def grouped_delay_rate(data: pd.DataFrame, group_column: str) -> pd.DataFrame:
    summary = data.groupby(group_column, dropna=False).agg(
        total_flights=("DepDel15", "size"),
        delayed_flights=("DepDel15", "sum"),
        delay_rate=("DepDel15", "mean"),
    )
    summary["delay_rate"] *= 100
    return summary.reset_index()


def box_summary(values: pd.Series) -> tuple[float, float, float, float, float] | None:
    """Return q1, median, q3 and Tukey whiskers for a compact Plotly box plot."""
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return None
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75]).tolist()
    iqr = q3 - q1
    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr
    lower_whisker = float(values[values >= lower_limit].min())
    upper_whisker = float(values[values <= upper_limit].max())
    return float(q1), float(median), float(q3), lower_whisker, upper_whisker


# -----------------------------------------------------------------------------
# Header and sidebar
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .main-title {font-size: 2rem; font-weight: 750; margin-bottom: 0.15rem;}
      .sub-title {color: #64748b; font-size: 0.98rem; margin-bottom: 1rem;}
      .section-note {color: #64748b; font-size: 0.88rem;}
      div[data-testid="stMetric"] {background: #f7f9fc; padding: 0.8rem 1rem; border-radius: 0.8rem; border: 1px solid #e6eaf0;}
    </style>
    <div class="main-title">✈️ Weather Impact on Flight Delays</div>
    <div class="sub-title">Interactive analysis of 15-minute departure delays across seven US airports · January–February 2024</div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Dashboard controls")
    uploaded_file = st.file_uploader(
        "Upload the integrated CSV (optional)",
        type=["csv"],
        help=(
            "By default, the dashboard reads data/processed/"
            "flights_weather_merged.csv from the project folder."
        ),
    )

try:
    csv_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    raw_data = load_csv(csv_bytes, str(DEFAULT_DATA_PATH))
    data, excluded_target_rows = prepare_data(raw_data)
except FileNotFoundError:
    st.warning("The integrated dataset has not been found yet.")
    st.markdown(
        "Save the `merged_flights` DataFrame from the notebook to the expected path, "
        "or upload the CSV using the sidebar."
    )
    st.code(
        'PROCESSED_DIR.mkdir(parents=True, exist_ok=True)\n'
        'merged_flights.to_csv(\n'
        '    PROCESSED_DIR / "flights_weather_merged.csv",\n'
        '    index=False\n'
        ')',
        language="python",
    )
    st.caption(f"Expected location: `{DEFAULT_DATA_PATH}`")
    st.stop()
except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Could not read the dataset: {error}")
    st.stop()

if data.empty:
    st.error("No rows with a valid DepDel15 value (0 or 1) were found.")
    st.stop()

with st.sidebar:
    airports = sorted(data["Origin"].dropna().astype(str).unique().tolist())
    selected_airports = st.multiselect(
        "Departure airport",
        options=airports,
        default=airports,
    )

    available_months = [
        month for month in MONTH_ORDER if month in set(data["_month_name"])
    ]
    if "Unknown" in set(data["_month_name"]):
        available_months.append("Unknown")
    selected_months = st.multiselect(
        "Month",
        options=available_months,
        default=available_months,
    )

    weather_options = sorted(
        data["weather_condition"].dropna().astype(str).unique().tolist()
    )
    selected_weather = st.multiselect(
        "Weather condition",
        options=weather_options,
        default=weather_options,
    )

    valid_hours = data["_departure_hour"].dropna()
    if not valid_hours.empty:
        hour_min = max(0, int(np.floor(valid_hours.min())))
        hour_max = min(23, int(np.ceil(valid_hours.max())))
    else:
        hour_min, hour_max = 0, 23
    selected_hour_range = st.slider(
        "Local departure hour",
        min_value=0,
        max_value=23,
        value=(hour_min, hour_max),
        step=1,
    )

    st.divider()
    st.caption("Filters update all KPIs, tables, and charts.")

filtered = data[
    data["Origin"].isin(selected_airports)
    & data["_month_name"].isin(selected_months)
    & data["weather_condition"].isin(selected_weather)
    & data["_departure_hour"].between(
        selected_hour_range[0], selected_hour_range[1], inclusive="both"
    )
].copy()

if filtered.empty:
    st.warning("No flights match the current filters. Expand one or more filters.")
    st.stop()

# -----------------------------------------------------------------------------
# KPI row
# -----------------------------------------------------------------------------
flight_count = len(filtered)
delayed_count = int(filtered["DepDel15"].sum())
delay_rate = float(filtered["DepDel15"].mean() * 100)
mean_delay_minutes = (
    float(filtered["DepDelayMinutes"].mean())
    if "DepDelayMinutes" in filtered.columns
    else np.nan
)
st.caption(
    f"Showing {flight_count:,} operated flights · "
    f"{len(selected_airports)} airport(s) selected · "
    f"{len(selected_months)} month(s) selected"
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Operated flights", f"{flight_count:,}")
k2.metric("Delayed flights (15+ min)", f"{delayed_count:,}")
k3.metric("Delay rate", f"{delay_rate:.1f}%")
k4.metric(
    "Average delay minutes",
    f"{mean_delay_minutes:.1f} min" if np.isfinite(mean_delay_minutes) else "N/A",
)

if excluded_target_rows:
    st.caption(
        f"Data note: {excluded_target_rows:,} rows without a valid delay flag were "
        "excluded from the dashboard analysis."
    )

# -----------------------------------------------------------------------------
# Dashboard tabs
# -----------------------------------------------------------------------------
overview_tab, airport_tab, weather_tab, data_tab = st.tabs(
    ["Overview", "Airports & Time", "Weather", "Data"]
)

with overview_tab:
    left, right = st.columns([0.95, 1.35])

    with left:
        st.subheader("Delay distribution")
        outcome = delay_summary(filtered)
        fig = px.pie(
            outcome,
            names="delay_status",
            values="Flights",
            hole=0.62,
            category_orders={
                "delay_status": ["Not Delayed", "Delayed (15+ min)"]
            },
            color="delay_status",
            color_discrete_map={
                "Not Delayed": "#94a3b8",
                "Delayed (15+ min)": "#e07a5f",
            },
        )
        fig.update_traces(
            textposition="inside",
            textinfo="percent+label",
            hovertemplate="%{label}<br>Flights: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
        fig.update_layout(template=PLOT_TEMPLATE, margin=dict(t=15, b=10, l=10, r=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Departure delay rate by airport")
        airport_summary = grouped_delay_rate(filtered, "Origin").sort_values(
            "delay_rate", ascending=True
        )
        airport_fig = px.bar(
            airport_summary,
            x="delay_rate",
            y="Origin",
            orientation="h",
            text=airport_summary["delay_rate"].map(lambda value: f"{value:.1f}%"),
            hover_data={
                "total_flights": ":,.0f",
                "delayed_flights": ":,.0f",
                "delay_rate": ":.2f",
            },
            labels={
                "delay_rate": "Delayed flights (%)",
                "Origin": "Departure airport",
                "total_flights": "Total flights",
                "delayed_flights": "Delayed flights",
            },
        )
        airport_fig.update_traces(textposition="outside", cliponaxis=False)
        airport_fig.update_layout(
            template=PLOT_TEMPLATE,
            margin=dict(t=15, b=10, l=10, r=45),
            xaxis_ticksuffix="%",
            yaxis_title="",
        )
        st.plotly_chart(airport_fig, use_container_width=True)

    st.subheader("What the current selection shows")
    if delay_rate > 0:
        st.info(
            f"Within the selected flights, {delay_rate:.1f}% had a departure delay "
            "of at least 15 minutes. This is a descriptive rate, not a causal estimate."
        )

with airport_tab:
    st.subheader("Compare airports")
    airport_summary = grouped_delay_rate(filtered, "Origin").sort_values(
        "delay_rate", ascending=False
    )
    st.dataframe(
        airport_summary.rename(
            columns={
                "Origin": "Airport",
                "total_flights": "Total flights",
                "delayed_flights": "Delayed flights",
                "delay_rate": "Delay rate (%)",
            }
        ).style.format(
            {
                "Total flights": "{:,.0f}",
                "Delayed flights": "{:,.0f}",
                "Delay rate (%)": "{:.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Departure delay rate by local hour")
    if filtered["_departure_hour"].notna().any():
        hourly = grouped_delay_rate(
            filtered.dropna(subset=["_departure_hour"]).assign(
                _hour=filtered.dropna(subset=["_departure_hour"])["_departure_hour"].astype(int)
            ),
            "_hour",
        ).set_index("_hour").reindex(range(24))
        hourly = hourly.reset_index(names="Local hour")
        hour_fig = px.line(
            hourly,
            x="Local hour",
            y="delay_rate",
            markers=True,
            custom_data=["total_flights", "delayed_flights"],
            labels={"delay_rate": "Delay rate (%)"},
        )
        hour_fig.update_traces(
            connectgaps=False,
            hovertemplate=(
                "Local hour: %{x}:00<br>Delay rate: %{y:.2f}%<br>"
                "Flights: %{customdata[0]:,.0f}<br>"
                "Delayed: %{customdata[1]:,.0f}<extra></extra>"
            ),
        )
        hour_fig.update_layout(
            template=PLOT_TEMPLATE,
            xaxis=dict(tickmode="linear", dtick=1, title="Local departure hour"),
            yaxis_title="Delayed flights (%)",
            margin=dict(t=15, b=10, l=10, r=10),
        )
        st.plotly_chart(hour_fig, use_container_width=True)
    else:
        st.info("The selected CSV does not contain usable local departure times.")

with weather_tab:
    st.subheader("Delay rate by weather condition")
    weather_summary = grouped_delay_rate(filtered, "weather_condition").sort_values(
        "delay_rate", ascending=True
    )
    weather_fig = px.bar(
        weather_summary,
        x="delay_rate",
        y="weather_condition",
        orientation="h",
        text=weather_summary["delay_rate"].map(lambda value: f"{value:.1f}%"),
        hover_data={
            "total_flights": ":,",
            "delayed_flights": ":,",
            "delay_rate": ":.2f",
        },
        labels={
            "delay_rate": "Delayed flights (%)",
            "weather_condition": "Weather condition",
            "total_flights": "Total flights",
            "delayed_flights": "Delayed flights",
        },
    )
    weather_fig.update_traces(textposition="outside", cliponaxis=False)
    weather_fig.update_layout(
        template=PLOT_TEMPLATE,
        margin=dict(t=15, b=10, l=10, r=45),
        xaxis_ticksuffix="%",
        yaxis_title="",
    )
    st.plotly_chart(weather_fig, use_container_width=True)

    wleft, wright = st.columns(2)
    with wleft:
        st.subheader("Weather variable distribution")
        available_variables = [
            column for column in WEATHER_LABELS if column in filtered.columns
        ]
        if available_variables:
            selected_variable = st.selectbox(
                "Choose a weather variable",
                options=available_variables,
                format_func=lambda column: WEATHER_LABELS[column],
            )
            box_traces: list[go.Box] = []
            for status in ["Not Delayed", "Delayed (15+ min)"]:
                values = filtered.loc[
                    filtered["delay_status"].eq(status), selected_variable
                ]
                summary = box_summary(values)
                if summary is not None:
                    q1, median, q3, lower, upper = summary
                    box_traces.append(
                        go.Box(
                            name=status,
                            q1=[q1],
                            median=[median],
                            q3=[q3],
                            lowerfence=[lower],
                            upperfence=[upper],
                            boxpoints=False,
                            showlegend=False,
                        )
                    )
            box_fig = go.Figure(data=box_traces)
            box_fig.update_layout(
                template=PLOT_TEMPLATE,
                title=WEATHER_LABELS[selected_variable],
                yaxis_title=WEATHER_LABELS[selected_variable],
                margin=dict(t=45, b=10, l=10, r=10),
            )
            st.plotly_chart(box_fig, use_container_width=True)
        else:
            st.info("No supported numerical weather columns were found in the CSV.")

    with wright:
        st.subheader("Rain occurrence by delay status")
        if "precipitation" in filtered.columns:
            rain_data = filtered.dropna(subset=["precipitation"]).copy()
            rain_data["has_precipitation"] = rain_data["precipitation"].gt(0)
            rain_summary = (
                rain_data.groupby("delay_status")["has_precipitation"]
                .mean()
                .mul(100)
                .reindex(["Not Delayed", "Delayed (15+ min)"])
                .rename("Flights with precipitation (%)")
                .reset_index()
            )
            rain_fig = px.bar(
                rain_summary,
                x="delay_status",
                y="Flights with precipitation (%)",
                text=rain_summary["Flights with precipitation (%)"].map(
                    lambda value: f"{value:.1f}%"
                ),
                labels={"delay_status": "Flight status"},
            )
            rain_fig.update_traces(textposition="outside", cliponaxis=False)
            rain_fig.update_layout(
                template=PLOT_TEMPLATE,
                yaxis_ticksuffix="%",
                yaxis_title="Flights with precipitation (%)",
                xaxis_title="",
                margin=dict(t=20, b=10, l=10, r=10),
            )
            st.plotly_chart(rain_fig, use_container_width=True)
        else:
            st.info("The precipitation column was not found in the CSV.")

    # Recalculate the Chi-Square test for the active filters, not from a fixed full-data result.
    if filtered["weather_condition"].nunique() >= 2:
        contingency = pd.crosstab(
            filtered["weather_condition"], filtered["DepDel15"]
        ).reindex(columns=[0, 1], fill_value=0)
        if contingency.shape[0] >= 2 and contingency.shape[1] == 2:
            chi2, p_value, dof, expected = chi2_contingency(contingency)
            total = int(contingency.to_numpy().sum())
            denominator = total * (min(contingency.shape) - 1)
            cramers_v = float(np.sqrt(chi2 / denominator)) if denominator > 0 else np.nan
            st.subheader("Chi-Square test for the current selection")
            c1, c2, c3 = st.columns(3)
            c1.metric("Chi-Square", f"{chi2:,.1f}")
            c2.metric("P-value", "< 1e-300" if p_value == 0 else f"{p_value:.2e}")
            c3.metric("Cramer's V", f"{cramers_v:.4f}")
            st.caption(
                f"Degrees of freedom: {dof}. Minimum expected cell count: "
                f"{expected.min():.1f}. This is an exploratory association test; "
                "it does not establish causation and does not adjust for airport/time clustering."
            )

    st.info(
        "Weather values are matched at hourly resolution to the scheduled departure hour. "
        "Open-Meteo precipitation is the accumulated total for the preceding hour, "
        "so it is not an instantaneous measurement at the exact departure minute."
    )

with data_tab:
    st.subheader("Filtered data preview")
    st.write(f"Rows shown: {len(filtered):,}")
    preview_columns = [
        column for column in [
            "FlightDate", "Origin", "Dest", "ScheduledDepartureLocal",
            "DepDelayMinutes", "DepDel15", "weather_condition",
            "temperature_2m", "precipitation", "wind_speed_10m",
            "wind_gusts_10m", "cloud_cover", "pressure_msl",
        ]
        if column in filtered.columns
    ]
    st.dataframe(filtered[preview_columns].head(500), use_container_width=True)

    csv_output = filtered.drop(columns=["_month_name", "_departure_hour"], errors="ignore").to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered rows as CSV",
        data=csv_output,
        file_name="filtered_flight_weather_data.csv",
        mime="text/csv",
        use_container_width=False,
    )

    st.caption(
        "The preview is limited to the first 500 matching rows for responsiveness. "
        "The download contains all rows matching the active filters."
    )

st.divider()
st.caption(
    "Data sources: US Bureau of Transportation Statistics (BTS) On-Time Performance "
    "and Open-Meteo Historical Weather API. Weather data by Open-Meteo.com. "
    "Results describe associations and should not be interpreted as proof that weather caused a delay."
)
