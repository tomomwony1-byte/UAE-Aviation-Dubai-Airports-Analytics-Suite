import math
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

uae-airspace = {
    "DXB": {"name": "Dubai International", "icao": "OMDB", "emirate": "Dubai", "lat": 25.2528, "lon": 55.3644},
    "AUH": {"name": "Zayed International", "icao": "OMAA", "emirate": "Abu Dhabi", "lat": 24.4331, "lon": 54.6511},
    "SHJ": {"name": "Sharjah International", "icao": "OMSJ", "emirate": "Sharjah", "lat": 25.3286, "lon": 55.5172},
    "DWC": {"name": "Al Maktoum International", "icao": "OMDW", "emirate": "Dubai", "lat": 24.9183, "lon": 55.1756},
    "RKT": {"name": "Ras Al Khaimah Intl", "icao": "OMRK", "emirate": "Ras Al Khaimah", "lat": 25.6133, "lon": 55.9389},
    "AAN": {"name": "Al Ain International", "icao": "OMAL", "emirate": "Abu Dhabi", "lat": 24.2617, "lon": 55.6092},
    "FJR": {"name": "Fujairah International", "icao": "OMFJ", "emirate": "Fujairah", "lat": 25.1122, "lon": 56.3242},
}

AIRLINE_PREFIXES = {
    "UAE": "Emirates",
    "ETD": "Etihad Airways",
    "FDB": "flydubai",
    "ABY": "Air Arabia",
    "ADY": "Air Arabia Abu Dhabi",
    "QTR": "Qatar Airways",
    "SVA": "Saudia",
    "BAW": "British Airways",
    "DLH": "Lufthansa",
    "AIC": "Air India",
}

UAE_BBOX = {"lamin": 22.5, "lomin": 51.5, "lamax": 26.5, "lomax": 56.6}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def assign_nearest_airport(lat: float, lon: float) -> tuple[str, float]:
    nearest_code = "DXB"
    min_dist = float("inf")
    for code, info in UAE_AIRPORTS.items():
        d = haversine_km(lat, lon, info["lat"], info["lon"])
        if d < min_dist:
            min_dist = d
            nearest_code = code
    return nearest_code, round(min_dist, 1)


def decode_airline(callsign: str) -> str:
    if not callsign or len(callsign) < 3:
        return "Private / Other"
    prefix = callsign[:3].upper()
    return AIRLINE_PREFIXES.get(prefix, f"Other ({prefix})")


def classify_flight_phase(on_ground: bool, alt_ft: float, v_rate: float) -> str:
    if on_ground or alt_ft < 100:
        return "On Ground / Taxi"
    if alt_ft < 12000 and v_rate > 1.5:
        return "Departure / Climb"
    if alt_ft < 12000 and v_rate < -1.5:
        return "Arrival / Approach"
    return "En-Route / Overflight"


def generate_simulated_uae_flights(n_flights: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng()
    weights = [0.38, 0.22, 0.16, 0.10, 0.05, 0.05, 0.04]
    codes = list(UAE_AIRPORTS.keys())
    assigned = rng.choice(codes, size=n_flights, p=weights)

    records = []
    prefixes = list(AIRLINE_PREFIXES.keys())
    for i, code in enumerate(assigned):
        ap = UAE_AIRPORTS[code]
        lat = ap["lat"] + rng.normal(0, 0.28)
        lon = ap["lon"] + rng.normal(0, 0.28)
        on_ground = bool(rng.choice([True, False], p=[0.18, 0.82]))
        alt_ft = 0.0 if on_ground else float(rng.integers(1500, 39000))
        speed_kts = float(rng.integers(5, 35)) if on_ground else float(rng.integers(190, 510))
        v_rate = 0.0 if on_ground else float(rng.choice([-8.5, -4.0, 0.0, 5.5, 9.0]))
        prefix = rng.choice(prefixes, p=[0.32, 0.18, 0.16, 0.14, 0.05, 0.03, 0.03, 0.03, 0.03, 0.03])
        callsign = f"{prefix}{rng.integers(10, 999)}"
        nearest_ap, dist_km = assign_nearest_airport(lat, lon)

        records.append({
            "icao24": f"896{i:03x}",
            "callsign": callsign,
            "airline": decode_airline(callsign),
            "origin_country": "United Arab Emirates" if prefix in ["UAE", "ETD", "FDB", "ABY", "ADY"] else "International",
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "altitude_ft": round(alt_ft),
            "speed_kts": round(speed_kts),
            "heading": round(float(rng.uniform(0, 360)), 1),
            "vertical_rate": v_rate,
            "on_ground": on_ground,
            "nearest_airport": nearest_ap,
            "distance_km": dist_km,
            "phase": classify_flight_phase(on_ground, alt_ft, v_rate),
        })
    return pd.DataFrame(records)


@st.cache_data(ttl=45, show_spinner=False)
def fetch_uae_flight_data(use_live_api: bool = True) -> tuple[pd.DataFrame, str]:
    if not use_live_api:
        return generate_simulated_uae_flights(), "Simulated Mode (User Selected)"

    url = "https://opensky-network.org/api/states/all"
    try:
        resp = requests.get(url, params=UAE_BBOX, timeout=8)
        resp.raise_for_status()
        payload = resp.json()
        states = payload.get("states") or []
        if not states:
            return generate_simulated_uae_flights(), "Simulated Fallback (No Live Vectors Returned)"

        rows = []
        for s in states:
            lon, lat = s[5], s[6]
            if lat is None or lon is None:
                continue
            callsign = (s[1] or "").strip() or "N/A"
            on_ground = bool(s[8])
            alt_m = s[7] if s[7] is not None else (s[13] or 0.0)
            alt_ft = 0.0 if on_ground else round(alt_m * 3.28084)
            speed_kts = round((s[9] or 0.0) * 1.94384)
            heading = round(s[10] or 0.0, 1)
            v_rate = round(s[11] or 0.0, 2)
            nearest_ap, dist_km = assign_nearest_airport(lat, lon)

            rows.append({
                "icao24": s[0],
                "callsign": callsign,
                "airline": decode_airline(callsign),
                "origin_country": s[2] or "Unknown",
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "altitude_ft": alt_ft,
                "speed_kts": speed_kts,
                "heading": heading,
                "vertical_rate": v_rate,
                "on_ground": on_ground,
                "nearest_airport": nearest_ap,
                "distance_km": dist_km,
                "phase": classify_flight_phase(on_ground, alt_ft, v_rate),
            })

        if not rows:
            return generate_simulated_uae_flights(), "Simulated Fallback (Empty Coordinate Set)"
        return pd.DataFrame(rows), "Live OpenSky ADS-B Feed"
    except Exception:
        return generate_simulated_uae_flights(), "Simulated Fallback (API Rate Limit / Offline)"


st.sidebar.header("Airspace Control Panel")
data_mode = st.sidebar.radio(
    "Telemetry Source",
    options=["Live ADS-B (with Auto-Fallback)", "Simulated UAE Traffic"],
    index=0,
)
if st.sidebar.button("Refresh Telemetry Now", use_container_width=True):
    st.cache_data.clear()

selected_airports = st.sidebar.multiselect(
    "Filter by Nearest UAE Airport",
    options=list(UAE_AIRPORTS.keys()),
    default=list(UAE_AIRPORTS.keys()),
    format_func=lambda x: f"{x} — {UAE_AIRPORTS[x]['name']}",
)

radius_km = st.sidebar.slider(
    "Terminal Proximity Radius (km)",
    min_value=15,
    max_value=250,
    value=150,
    step=15,
)

selected_phases = st.sidebar.multiselect(
    "Flight Phase",
    options=["On Ground / Taxi", "Departure / Climb", "Arrival / Approach", "En-Route / Overflight"],
    default=["On Ground / Taxi", "Departure / Climb", "Arrival / Approach", "En-Route / Overflight"],
)

raw_df, feed_status = fetch_uae_flight_data(use_live_api=(data_mode == "Live ADS-B (with Auto-Fallback)"))

filtered_df = raw_df[
    (raw_df["nearest_airport"].isin(selected_airports))
    & (raw_df["distance_km"] <= radius_km)
    & (raw_df["phase"].isin(selected_phases))
].copy()

st.title("UAE Airports | Live Flight & Airspace Monitor")
st.caption(
    f"Real-time operational telemetry across DXB, AUH, SHJ, DWC, RKT, AAN & FJR  |  "
    f"**Source:** {feed_status}  |  **Updated (UTC):** {datetime.now(timezone.utc).strftime('%H:%M:%S')}"
)

col1, col2, col3, col4, col5 = st.columns(5)
total_tracked = len(filtered_df)
airborne_count = int((~filtered_df["on_ground"]).sum()) if total_tracked else 0
ground_count = int(filtered_df["on_ground"].sum()) if total_tracked else 0
terminal_ops = int(filtered_df["phase"].isin(["Departure / Climb", "Arrival / Approach"]).sum()) if total_tracked else 0
busiest_hub = filtered_df["nearest_airport"].mode()[0] if total_tracked else "—"

col1.metric("Tracked Aircraft", f"{total_tracked:,}")
col2.metric("Airborne in Sector", f"{airborne_count:,}")
col3.metric("On Ground / Apron", f"{ground_count:,}")
col4.metric("Arrivals & Departures", f"{terminal_ops:,}")
col5.metric("Busiest UAE Hub", busiest_hub)

st.divider()

map_col, chart_col = st.columns([1.45, 1])

with map_col:
    st.subheader("UAE Airspace Radar Map")
    airport_df = pd.DataFrame([
        {"code": k, "name": v["name"], "lat": v["lat"], "lon": v["lon"], "label": f"{k} ({v['name']})"}
        for k, v in UAE_AIRPORTS.items()
        if k in selected_airports
    ])

    layers = [
        pdk.Layer(
            "ScatterplotLayer",
            data=airport_df,
            get_position=["lon", "lat"],
            get_color=[255, 75, 75, 220],
            get_radius=4500,
            pickable=True,
        ),
        pdk.Layer(
            "TextLayer",
            data=airport_df,
            get_position=["lon", "lat"],
            get_text="code",
            get_size=15,
            get_color=[255, 255, 255, 255],
            get_alignment_baseline="'bottom'",
        ),
    ]

    if not filtered_df.empty:
        filtered_df["color"] = filtered_df["on_ground"].apply(
            lambda g: [255, 193, 7, 210] if g else [0, 212, 255, 220]
        )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=filtered_df,
                get_position=["longitude", "latitude"],
                get_color="color",
                get_radius=2600,
                pickable=True,
            )
        )

    deck = pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        initial_view_state=pdk.ViewState(latitude=24.85, longitude=55.15, zoom=6.8, pitch=0),
        layers=layers,
        tooltip={"text": "Callsign: {callsign}\nAirline: {airline}\nNearest Hub: {nearest_airport} ({distance_km} km)\nAlt: {altitude_ft} ft | Speed: {speed_kts} kts\nPhase: {phase}"},
    )
    st.pydeck_chart(deck, use_container_width=True)
    st.caption("🔴 UAE International Airports   |   🔵 Airborne Aircraft   |   🟡 On Ground / Taxiing")

with chart_col:
    st.subheader("Traffic Volume by UAE Airport")
    if not filtered_df.empty:
        hub_counts = (
            filtered_df.groupby(["nearest_airport", "phase"])
            .size()
            .unstack(fill_value=0)
            .reindex(selected_airports, fill_value=0)
        )
        st.bar_chart(hub_counts, height=250)

        st.subheader("Top Active Airlines in Sector")
        top_airlines = filtered_df["airline"].value_counts().head(6)
        st.bar_chart(top_airlines, horizontal=True, height=220)
    else:
        st.info("No aircraft match the current sidebar filter settings.")

st.divider()

st.subheader("Live Aircraft Telemetry Log")
search_query = st.text_input("Search by Callsign, Airline, or Origin Country", placeholder="e.g. UAE, ETD, FDB, Emirates...")

display_df = filtered_df.copy()
if search_query:
    q = search_query.strip().lower()
    display_df = display_df[
        display_df["callsign"].str.lower().str.contains(q)
        | display_df["airline"].str.lower().str.contains(q)
        | display_df["origin_country"].str.lower().str.contains(q)
    ]

if not display_df.empty:
    display_cols = [
        "callsign",
        "airline",
        "nearest_airport",
        "distance_km",
        "phase",
        "altitude_ft",
        "speed_kts",
        "heading",
        "origin_country",
    ]
    st.dataframe(
        display_df[display_cols].sort_values(by=["nearest_airport", "distance_km"]),
        use_container_width=True,
        hide_index=True,
        column_config={
            "callsign": "Callsign",
            "airline": "Carrier",
            "nearest_airport": "Nearest Hub",
            "distance_km": st.column_config.NumberColumn("Dist (km)", format="%.1f"),
            "phase": "Flight Phase",
            "altitude_ft": st.column_config.NumberColumn("Altitude (ft)", format="%d"),
            "speed_kts": st.column_config.NumberColumn("Ground Speed (kts)", format="%d"),
            "heading": st.column_config.NumberColumn("Heading (°)", format="%.0f"),
            "origin_country": "Registry Country",
        },
    )
else:
    st.warning("No flights found matching your search filter.")
