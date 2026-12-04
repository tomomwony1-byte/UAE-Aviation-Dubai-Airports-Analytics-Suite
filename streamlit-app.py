import streamlit as st

st.set_page_config(
    page_title="UAE Aviation & Dubai Airports Analytics Suite",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

page_airspace = st.Page(
    "pages/1_uae_airspace.py",
    title="UAE Airspace Flight Monitor",
    icon="📡",
    default=True,
)
page_pax_2026 = st.Page(
    "pages/2_dubai_pax_2026.py",
    title="Dubai 2026 Pax Arrivals & Departures",
    icon="🛫",
)
page_live_radar = st.Page(
    "pages/3_live_radar.py",
    title="DXB/DWC Sky, Ground & Delay Radar",
    icon="🛰️",
)

pg = st.navigation({
    "UAE Aviation Operations": [page_airspace, page_pax_2026, page_live_radar]
})

st.sidebar.caption("UAE Aviation Analytics Suite • DXB • DWC • AUH • SHJ")
pg.run()