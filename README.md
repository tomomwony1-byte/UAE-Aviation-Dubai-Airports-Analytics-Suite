# UAE Aviation & Dubai Airports Analytics Suite

Interactive multi-page Python & Streamlit dashboard monitoring live UAE airspace traffic, 2026 passenger flows at DXB & DWC, and real-time sky/ground radar operations.

## Overview
- **Live UAE Airspace Monitor (`pages/1_uae_airspace.py`):** Real-time ADS-B flight tracking across 7 UAE international airports (`DXB`, `AUH`, `SHJ`, `DWC`, `RKT`, `AAN`, `FJR`) with radius filtering, flight phase classification, and carrier analytics.
- **Dubai 2026 Passenger Analytics (`pages/2_dubai_pax_2026.py`):** Monthly and quarterly 2026 passenger arrival/departure trends across `DXB` and `DWC`, direct vs. connecting flow segmentation, and top international city corridors.
- **Live Sky, Ground & Delay Radar (`pages/3_live_radar.py`):** Auto-updating 2-second GST (`UTC+4`) radar tracking landing/departing aircraft trails, runway/taxiway/apron movements, and 2026 delay share metrics.

## Tech Stack
`Python` • `Streamlit` • `Pandas` • `NumPy` • `PyDeck` • `Matplotlib` • `Requests`

## Project Structure
```text
uae-aviation-analytics-suite/
├── README.md
├── streamlit_app.py
├── requirements.txt
└── pages/
    ├── 1_uae_airspace.py
    ├── 2_dubai_pax_2026.py
    └── 3_live_radar.py
