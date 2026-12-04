import numpy as np
import pandas as pd
import streamlit as st


@st.cache_data
def build_2026_passenger_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ]
    quarters = [
        "Q1", "Q1", "Q1",
        "Q2", "Q2", "Q2",
        "Q3", "Q3", "Q3",
        "Q4", "Q4", "Q4",
    ]
    dxb_total_m = [7.4, 7.1, 4.1, 3.5, 4.5, 5.0, 6.3, 6.6, 5.9, 6.8, 7.2, 8.1]
    dwc_total_m = [0.12, 0.11, 0.06, 0.05, 0.07, 0.08, 0.10, 0.11, 0.10, 0.12, 0.13, 0.15]

    arr_share = [0.495, 0.490, 0.485, 0.480, 0.490, 0.515, 0.520, 0.485, 0.490, 0.505, 0.510, 0.515]
    direct_share = [0.51, 0.50, 0.48, 0.47, 0.48, 0.49, 0.49, 0.48, 0.49, 0.50, 0.52, 0.53]

    rows = []
    for idx, m in enumerate(months):
        for airport, base_m in [("DXB", dxb_total_m[idx]), ("DWC", dwc_total_m[idx])]:
            arr_m = round(base_m * arr_share[idx], 3)
            dep_m = round(base_m - arr_m, 3)
            direct_m = round(base_m * direct_share[idx], 3)
            connecting_m = round(base_m - direct_m, 3)
            rows.append({
                "month_num": idx + 1,
                "month": m,
                "quarter": quarters[idx],
                "airport": airport,
                "total_pax_m": round(base_m, 3),
                "arrivals_m": arr_m,
                "departures_m": dep_m,
                "direct_pax_m": direct_m,
                "connecting_pax_m": connecting_m,
            })

    monthly_df = pd.DataFrame(rows)

    corridors_df = pd.DataFrame([
        {"country": "India", "city": "Mumbai", "q3_pax_m": 0.528, "arr_share": 0.50},
        {"country": "India", "city": "New Delhi", "q3_pax_m": 0.525, "arr_share": 0.49},
        {"country": "United Kingdom", "city": "London", "q3_pax_m": 0.784, "arr_share": 0.51},
        {"country": "Saudi Arabia", "city": "Riyadh", "q3_pax_m": 0.500, "arr_share": 0.50},
        {"country": "Saudi Arabia", "city": "Jeddah", "q3_pax_m": 0.490, "arr_share": 0.49},
        {"country": "Pakistan", "city": "Karachi / Lahore", "q3_pax_m": 0.800, "arr_share": 0.50},
        {"country": "United States", "city": "New York / hubs", "q3_pax_m": 0.640, "arr_share": 0.50},
        {"country": "Germany", "city": "Frankfurt / Munich", "q3_pax_m": 0.480, "arr_share": 0.51},
    ])
    corridors_df["arrivals_m"] = (corridors_df["q3_pax_m"] * corridors_df["arr_share"]).round(3)
    corridors_df["departures_m"] = (corridors_df["q3_pax_m"] - corridors_df["arrivals_m"]).round(3)

    return monthly_df, corridors_df


@st.cache_data
def build_sample_flight_log(seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    routes = [
        ("DXB", "EK202", "Emirates", "London (LHR)", "Arrival", "T3 Concourse A"),
        ("DXB", "EK501", "Emirates", "Mumbai (BOM)", "Departure", "T3 Concourse B"),
        ("DXB", "FZ715", "flydubai", "Riyadh (RUH)", "Arrival", "T2"),
        ("DXB", "EK605", "Emirates", "New Delhi (DEL)", "Departure", "T3 Concourse C"),
        ("DXB", "BA107", "British Airways", "London (LHR)", "Arrival", "T1 Concourse D"),
        ("DXB", "EK004", "Emirates", "London (LHR)", "Departure", "T3 Concourse A"),
        ("DXB", "PK203", "Pakistan Int'l", "Karachi (KHI)", "Arrival", "T1 Concourse D"),
        ("DXB", "EK050", "Emirates", "Munich (MUC)", "Departure", "T3 Concourse B"),
        ("DWC", "FZ911", "flydubai", "Jeddah (JED)", "Arrival", "DWC Main Terminal"),
        ("DWC", "FZ912", "flydubai", "Jeddah (JED)", "Departure", "DWC Main Terminal"),
    ]
    statuses = ["On Time", "On Time", "On Time", "Boarding / Gate", "Delayed (+15m)"]
    records = []
    for idx, (ap, flight, airline, city, direction, terminal) in enumerate(routes):
        pax = int(rng.integers(145, 420)) if ap == "DXB" else int(rng.integers(110, 189))
        load_pct = round(float(rng.uniform(72.0, 91.5)), 1)
        records.append({
            "flight_no": flight,
            "airport": ap,
            "direction": direction,
            "airline": airline,
            "origin_or_dest": city,
            "terminal": terminal,
            "pax_count": pax,
            "load_factor_pct": load_pct,
            "status": statuses[idx % len(statuses)],
        })
    return pd.DataFrame(records)


monthly_df, corridors_df = build_2026_passenger_data()
flights_df = build_sample_flight_log()

st.sidebar.header("2026 Traffic Filters")
selected_airports = st.sidebar.multiselect("Airport", options=["DXB", "DWC"], default=["DXB", "DWC"])
selected_quarters = st.sidebar.multiselect("Quarter (2026)", options=["Q1", "Q2", "Q3", "Q4"], default=["Q1", "Q2", "Q3", "Q4"])
flow_view = st.sidebar.radio("Passenger Flow Focus", options=["Both (Arrivals & Departures)", "Arrivals Only", "Departures Only"], index=0)
journey_split_view = st.sidebar.selectbox("Journey Type Breakdown", options=["Total Flow", "Direct (Origin/Destination)", "Connecting (Transfer)"], index=0)

filtered_df = monthly_df[
    monthly_df["airport"].isin(selected_airports)
    & monthly_df["quarter"].isin(selected_quarters)
].copy()

if filtered_df.empty:
    st.warning("Select at least one airport and one quarter from the sidebar.")
    st.stop()

scale_factor = np.ones(len(filtered_df))
if journey_split_view == "Direct (Origin/Destination)":
    scale_factor = filtered_df["direct_pax_m"] / filtered_df["total_pax_m"].replace(0, np.nan)
elif journey_split_view == "Connecting (Transfer)":
    scale_factor = filtered_df["connecting_pax_m"] / filtered_df["total_pax_m"].replace(0, np.nan)
scale_factor = scale_factor.fillna(0.0)

filtered_df["display_arr_m"] = (filtered_df["arrivals_m"] * scale_factor).round(3)
filtered_df["display_dep_m"] = (filtered_df["departures_m"] * scale_factor).round(3)
filtered_df["display_total_m"] = (filtered_df["display_arr_m"] + filtered_df["display_dep_m"]).round(3)

total_arr = filtered_df["display_arr_m"].sum()
total_dep = filtered_df["display_dep_m"].sum()
total_pax = filtered_df["display_total_m"].sum()

month_totals = filtered_df.groupby(["month_num", "month"], as_index=False)["display_total_m"].sum()
peak_row = month_totals.loc[month_totals["display_total_m"].idxmax()] if not month_totals.empty else None

st.title("🛫 Dubai Airports 2026 | Passenger Arrivals & Departures")
st.caption(
    "2026 passenger traffic tracker across DXB and DWC — capturing early-year airspace disruption, "
    "Q3 recovery (18.8M at DXB; 50.4M across 9M), and Q4 winter rebound."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Passengers (Selected)", f"{total_pax:.2f}M")
k2.metric("Arrivals", f"{total_arr:.2f}M")
k3.metric("Departures", f"{total_dep:.2f}M")
k4.metric("Peak Month in Selection", f"{peak_row['month']} ({peak_row['display_total_m']:.2f}M)" if peak_row is not None else "—")

st.divider()

left_col, right_col = st.columns([1.5, 1])

with left_col:
    st.subheader("Monthly Arrivals vs. Departures (Millions)")
    monthly_pivot = (
        filtered_df.groupby(["month_num", "month"], as_index=False)[["display_arr_m", "display_dep_m"]]
        .sum()
        .sort_values("month_num")
        .set_index("month")
    )
    if flow_view == "Arrivals Only":
        st.bar_chart(monthly_pivot[["display_arr_m"]], height=300)
    elif flow_view == "Departures Only":
        st.bar_chart(monthly_pivot[["display_dep_m"]], height=300)
    else:
        st.bar_chart(
            monthly_pivot.rename(columns={"display_arr_m": "Arrivals (M)", "display_dep_m": "Departures (M)"}),
            height=300,
        )

with right_col:
    st.subheader("Quarterly Breakdown by Airport (Millions)")
    q_airport = (
        filtered_df.groupby(["quarter", "airport"], as_index=False)["display_total_m"]
        .sum()
        .pivot(index="quarter", columns="airport", values="display_total_m")
        .reindex(["Q1", "Q2", "Q3", "Q4"])
        .dropna(how="all")
    )
    st.bar_chart(q_airport, height=300)

st.divider()

corr_col, log_col = st.columns([1.1, 1.4])

with corr_col:
    st.subheader("Key City Corridors (Q3 2026, Millions)")
    corr_display = corridors_df[["city", "country", "arrivals_m", "departures_m", "q3_pax_m"]].copy()
    corr_display.columns = ["City", "Country", "Arrivals (M)", "Departures (M)", "Total (M)"]
    st.dataframe(corr_display, use_container_width=True, hide_index=True)

with log_col:
    st.subheader("Sample Arrival & Departure Flight Log")
    dir_filter = st.selectbox("Filter Flight Log by Direction", options=["All", "Arrival", "Departure"], index=0)
    flight_filtered = flights_df[flights_df["airport"].isin(selected_airports)]
    if dir_filter != "All":
        flight_filtered = flight_filtered[flight_filtered["direction"] == dir_filter]

    st.dataframe(
        flight_filtered.rename(columns={
            "flight_no": "Flight",
            "airport": "Hub",
            "direction": "Type",
            "airline": "Airline",
            "origin_or_dest": "Origin / Destination",
            "terminal": "Terminal",
            "pax_count": "Pax",
            "load_factor_pct": "Load %",
            "status": "Status",
        }),
        use_container_width=True,
        hide_index=True,
    )