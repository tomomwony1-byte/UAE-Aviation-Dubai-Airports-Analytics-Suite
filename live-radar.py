import math
from datetime import datetime, timedelta, timezone
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd
import streamlit as st

AIRPORTS = {
    "DXB": {"name": "Dubai International (DXB)", "lat": 25.2532, "lon": 55.3657, "rw_hdg": 120},
    "DWC": {"name": "Al Maktoum International (DWC)", "lat": 24.8967, "lon": 55.1614, "rw_hdg": 122},
}

SKY_SEED = [
    {"callsign": "UAE201", "airport": "DXB", "phase": "Landing", "lat": 25.3100, "lon": 55.2200, "hdg": 118.0, "spd": 0.0022},
    {"callsign": "FDB412", "airport": "DXB", "phase": "Landing", "lat": 25.3600, "lon": 55.1400, "hdg": 121.0, "spd": 0.0024},
    {"callsign": "DLH631", "airport": "DXB", "phase": "Landing", "lat": 25.3900, "lon": 55.0900, "hdg": 123.0, "spd": 0.0021},
    {"callsign": "BAW107", "airport": "DXB", "phase": "Landing", "lat": 25.4100, "lon": 55.0500, "hdg": 124.0, "spd": 0.0020},
    {"callsign": "FDB809", "airport": "DWC", "phase": "Landing", "lat": 24.9800, "lon": 55.0600, "hdg": 122.0, "spd": 0.0021},
    {"callsign": "UAE506", "airport": "DXB", "phase": "Leaving", "lat": 25.1900, "lon": 55.4900, "hdg": 116.0, "spd": 0.0025},
    {"callsign": "UAE015", "airport": "DXB", "phase": "Leaving", "lat": 25.2900, "lon": 55.2500, "hdg": 302.0, "spd": 0.0023},
    {"callsign": "AIC983", "airport": "DXB", "phase": "Leaving", "lat": 25.1600, "lon": 55.5600, "hdg": 112.0, "spd": 0.0024},
    {"callsign": "SVA553", "airport": "DXB", "phase": "Leaving", "lat": 25.1400, "lon": 55.4200, "hdg": 215.0, "spd": 0.0020},
    {"callsign": "UAE9912", "airport": "DWC", "phase": "Leaving", "lat": 24.8200, "lon": 55.2700, "hdg": 119.0, "spd": 0.0022},
]


def make_plane_marker(heading_deg: float) -> MarkerStyle:
    verts = np.array([
        [0.0, 1.0],
        [0.18, 0.28],
        [0.95, -0.15],
        [0.95, -0.35],
        [0.18, -0.12],
        [0.14, -0.68],
        [0.45, -0.92],
        [0.45, -1.05],
        [0.0, -0.82],
        [-0.45, -1.05],
        [-0.45, -0.92],
        [-0.14, -0.68],
        [-0.18, -0.12],
        [-0.95, -0.35],
        [-0.95, -0.15],
        [-0.18, 0.28],
        [0.0, 1.0],
    ])
    return MarkerStyle(verts, transform=Affine2D().rotate_deg(-heading_deg))


def compute_live_state(tick: int, phase_filter: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[float]]:
    rng = np.random.default_rng(1000 + tick)

    sky_rows = []
    for item in SKY_SEED:
        if item["phase"] not in phase_filter:
            continue
        ang = math.radians(90.0 - item["hdg"])
        raw_lon = item["lon"] + tick * item["spd"] * math.cos(ang) + float(rng.normal(0, 0.0008))
        raw_lat = item["lat"] + tick * item["spd"] * math.sin(ang) + float(rng.normal(0, 0.0008))
        lon = 54.96 + ((raw_lon - 54.96) % 0.68)
        lat = 24.76 + ((raw_lat - 24.76) % 0.72)

        trail_lon = [lon - step * 0.013 * math.cos(ang) for step in (3, 2, 1, 0)]
        trail_lat = [lat - step * 0.013 * math.sin(ang) for step in (3, 2, 1, 0)]

        sky_rows.append({
            "callsign": item["callsign"],
            "airport": item["airport"],
            "phase": item["phase"],
            "lat": round(lat, 4),
            "lon": round(lon, 4),
            "heading_deg": int(item["hdg"]),
            "trail_lon": trail_lon,
            "trail_lat": trail_lat,
        })

    rwy_x = 0.16 + ((0.62 - 0.16 + tick * 0.014) % 0.68)
    taxi_x = 0.82 - ((0.82 - 0.18 + tick * 0.011) % 0.64)
    apron_x = 0.22 + 0.015 * math.sin(tick * 0.45)

    gnd_df = pd.DataFrame([
        {"callsign": "UAE384", "x": round(rwy_x, 3), "y": 0.76, "zone": "Runway Active", "hdg": 90},
        {"callsign": "QTR1014", "x": round(taxi_x, 3), "y": 0.42, "zone": "Taxiway Movement", "hdg": 270},
        {"callsign": "UAE721", "x": round(apron_x, 3), "y": 0.21, "zone": "Apron / Stand", "hdg": 90},
    ])

    w_on_time = 74.5 + 1.2 * math.sin(tick * 0.25)
    w_minor = 13.8 + 0.7 * math.cos(tick * 0.30)
    w_mod = 7.6 + 0.4 * math.sin(tick * 0.40)
    w_major = max(2.0, 100.0 - (w_on_time + w_minor + w_mod))
    total_w = w_on_time + w_minor + w_mod + w_major
    pie_sizes = [round(100.0 * v / total_w, 1) for v in (w_on_time, w_minor, w_mod, w_major)]

    return pd.DataFrame(sky_rows), gnd_df, pie_sizes


def build_wide_figure(
    now_dubai: datetime,
    sky_df: pd.DataFrame,
    gnd_df: pd.DataFrame,
    pie_sizes: list[float],
    show_trails: bool,
    show_rings: bool,
) -> plt.Figure:
    pie_labels = [
        "On-Time (<15m)",
        "Minor Delay (15–30m)",
        "Moderate Delay (30–60m)",
        "Major Delay (60m+)",
    ]
    pie_colors = ["#0F766E", "#F59E0B", "#EA580C", "#DC2626"]

    fig = plt.figure(figsize=(21.0, 9.6), facecolor="#0B132B")
    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[1.42, 1.12, 0.92],
        height_ratios=[0.11, 1.0],
        hspace=0.18,
        wspace=0.22,
    )

    ax_top = fig.add_subplot(gs[0, :])
    ax_top.set_facecolor("#0B132B")
    ax_top.axis("off")
    ax_top.text(
        0.0, 0.65,
        "DUBAI AIRPORTS (DXB / DWC) — LIVE SKY, GROUND RADAR & DELAY SHARE",
        fontsize=17, fontweight="bold", color="#F8FAFC",
    )
    ax_top.text(
        0.0, 0.06,
        f"Snapshot: {now_dubai.strftime('%d %b %Y — %H:%M:%S GST')}  |  Live Telemetry Stream  |  Sky Flight Names & Trails  |  Ground Surface  |  2026 Delay Share Pie",
        fontsize=10.5, color="#94A3B8",
    )

    ax_sky = fig.add_subplot(gs[1, 0])
    ax_sky.set_facecolor("#0F1E36")
    for apt_code, info in AIRPORTS.items():
        if show_rings:
            for rad_deg, alpha_v in [(0.08, 0.35), (0.18, 0.22), (0.30, 0.14)]:
                ax_sky.add_patch(
                    mpatches.Circle(
                        (info["lon"], info["lat"]), rad_deg,
                        fill=False, edgecolor="#38BDF8", linestyle="--", lw=1.0, alpha=alpha_v,
                    )
                )
        dx = 0.22 * math.cos(math.radians(90 - info["rw_hdg"]))
        dy = 0.22 * math.sin(math.radians(90 - info["rw_hdg"]))
        ax_sky.plot(
            [info["lon"] - dx, info["lon"] + dx],
            [info["lat"] - dy, info["lat"] + dy],
            color="#F59E0B", linestyle=":", lw=1.6, alpha=0.85,
        )
        ax_sky.scatter(info["lon"], info["lat"], marker="^", s=230, color="#EF4444", edgecolors="white", lw=1.2, zorder=6)
        ax_sky.text(info["lon"] + 0.015, info["lat"] - 0.022, apt_code, color="#FCA5A5", fontsize=10.5, fontweight="bold", zorder=7)

    label_offsets = {
        "BAW107": (-0.01, 0.024),
        "DLH631": (-0.06, 0.022),
        "FDB412": (-0.05, -0.032),
        "UAE201": (-0.07, 0.018),
        "FDB809": (-0.04, 0.024),
        "UAE015": (0.015, 0.016),
        "UAE506": (0.015, 0.018),
        "AIC983": (0.015, 0.014),
        "SVA553": (-0.06, -0.032),
        "UAE9912": (0.015, -0.024),
    }

    for _, r in sky_df.iterrows():
        col = "#34D399" if r["phase"] == "Landing" else "#60A5FA"
        if show_trails:
            t_lons, t_lats = r["trail_lon"], r["trail_lat"]
            alphas = [0.18, 0.38, 0.62]
            widths = [1.0, 1.6, 2.2]
            for i in range(3):
                ax_sky.plot(
                    t_lons[i:i + 2], t_lats[i:i + 2],
                    color=col, alpha=alphas[i], linewidth=widths[i], solid_capstyle="round", zorder=3,
                )
        ax_sky.scatter(
            [r["lon"]], [r["lat"]],
            marker=make_plane_marker(r["heading_deg"]),
            s=280, color=col, edgecolors="#0B132B", linewidth=0.9, zorder=5,
        )
        ox, oy = label_offsets.get(r["callsign"], (0.012, 0.012))
        ax_sky.text(
            r["lon"] + ox, r["lat"] + oy, r["callsign"],
            color="#F8FAFC", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#1E293B", edgecolor=col, alpha=0.92, lw=0.8),
            zorder=7,
        )

    ax_sky.set_xlim(54.92, 55.68)
    ax_sky.set_ylim(24.72, 25.52)
    ax_sky.set_title("SKY — Flights, Trails & Symbols", fontsize=12, fontweight="bold", color="#E2E8F0", pad=10)
    ax_sky.set_xlabel("Longitude (°E)", color="#94A3B8", fontsize=9.5)
    ax_sky.set_ylabel("Latitude (°N)", color="#94A3B8", fontsize=9.5)
    ax_sky.tick_params(colors="#94A3B8", labelsize=8.5)
    ax_sky.grid(True, color="#1E3A5F", lw=0.6, alpha=0.6)
    ax_sky.legend(
        handles=[
            Line2D([0], [0], marker=make_plane_marker(120), color="w", label="Landing Plane", markerfacecolor="#34D399", markeredgecolor="#0B132B", markersize=11),
            Line2D([0], [0], marker=make_plane_marker(115), color="w", label="Leaving Plane", markerfacecolor="#60A5FA", markeredgecolor="#0B132B", markersize=11),
            Line2D([0], [0], marker="^", color="w", label="DXB / DWC Hub", markerfacecolor="#EF4444", markersize=10),
            Line2D([0], [0], color="#F59E0B", linestyle=":", lw=1.8, label="Runway Line"),
        ],
        loc="lower left", facecolor="#1E293B", edgecolor="#475569", labelcolor="#F8FAFC", fontsize=8.5,
    )

    ax_gnd = fig.add_subplot(gs[1, 1])
    ax_gnd.set_facecolor("#161B22")
    ax_gnd.plot([0.10, 0.90], [0.76, 0.76], color="#94A3B8", lw=8, zorder=1)
    ax_gnd.plot([0.10, 0.90], [0.76, 0.76], color="#F8FAFC", linestyle=(0, (6, 6)), lw=1.2, zorder=2)
    ax_gnd.text(0.11, 0.805, "RUNWAY 12L / 30R", color="#CBD5E1", fontsize=8.5, fontweight="bold")

    ax_gnd.plot([0.10, 0.90], [0.58, 0.58], color="#94A3B8", lw=8, zorder=1)
    ax_gnd.plot([0.10, 0.90], [0.58, 0.58], color="#F8FAFC", linestyle=(0, (6, 6)), lw=1.2, zorder=2)
    ax_gnd.text(0.11, 0.625, "RUNWAY 12R / 30L", color="#CBD5E1", fontsize=8.5, fontweight="bold")

    ax_gnd.plot([0.14, 0.86], [0.42, 0.42], color="#F59E0B", lw=4.5, zorder=2)
    ax_gnd.text(0.14, 0.458, "TAXIWAY ALPHA / BRAVO", color="#FBBF24", fontsize=8.5, fontweight="bold")

    ax_gnd.add_patch(
        mpatches.FancyBboxPatch(
            (0.12, 0.14), 0.76, 0.20,
            boxstyle="round,pad=0.01", facecolor="#1F2937", edgecolor="#475569", lw=1.2, zorder=1,
        )
    )
    ax_gnd.text(0.14, 0.308, "APRON STANDS & GATES", color="#9CA3AF", fontsize=8.5, fontweight="bold")
    for gx in [0.22, 0.38, 0.54, 0.70]:
        ax_gnd.plot([gx, gx], [0.34, 0.42], color="#F59E0B", lw=2, zorder=2)
        ax_gnd.scatter(gx, 0.21, marker="s", s=75, color="#374151", edgecolors="#6B7280", zorder=2)

    gnd_colors = {"Runway Active": "#34D399", "Taxiway Movement": "#FBBF24", "Apron / Stand": "#60A5FA"}
    for _, rg in gnd_df.iterrows():
        col_g = gnd_colors.get(rg["zone"], "#38BDF8")
        ax_gnd.scatter(
            [rg["x"]], [rg["y"]],
            marker=make_plane_marker(rg["hdg"]),
            s=280, color=col_g, edgecolors="#0B132B", linewidth=1.0, zorder=5,
        )
        ax_gnd.text(
            rg["x"], rg["y"] + 0.045, rg["callsign"],
            ha="center", va="bottom", color="#F8FAFC", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#0F172A", edgecolor=col_g, alpha=0.92, lw=0.9),
            zorder=7,
        )

    ax_gnd.set_xlim(0.05, 0.95)
    ax_gnd.set_ylim(0.05, 0.92)
    ax_gnd.set_xticks([])
    ax_gnd.set_yticks([])
    ax_gnd.set_title("GROUND — Surface Flights", fontsize=12, fontweight="bold", color="#E2E8F0", pad=10)
    ax_gnd.legend(
        handles=[
            Line2D([0], [0], marker=make_plane_marker(90), color="w", label="Runway", markerfacecolor="#34D399", markeredgecolor="#0B132B", markersize=10),
            Line2D([0], [0], marker=make_plane_marker(270), color="w", label="Taxiway", markerfacecolor="#FBBF24", markeredgecolor="#0B132B", markersize=10),
            Line2D([0], [0], marker=make_plane_marker(90), color="w", label="Apron", markerfacecolor="#60A5FA", markeredgecolor="#0B132B", markersize=10),
        ],
        loc="lower right", facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC", fontsize=8.5,
    )

    ax_pie = fig.add_subplot(gs[1, 2])
    ax_pie.set_facecolor("#0F1E36")
    wedges, _, _ = ax_pie.pie(
        pie_sizes,
        labels=None,
        autopct="%1.1f%%",
        startangle=140,
        colors=pie_colors,
        pctdistance=0.72,
        wedgeprops=dict(width=0.65, edgecolor="#0B132B", linewidth=1.8),
        textprops=dict(color="#F8FAFC", fontsize=8.8, fontweight="bold"),
    )
    ax_pie.set_title("2026 FLIGHT DELAY SHARE", fontsize=12, fontweight="bold", color="#E2E8F0", pad=10)
    ax_pie.legend(
        wedges,
        [f"{lbl} ({pct:.1f}%)" for lbl, pct in zip(pie_labels, pie_sizes)],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=1,
        facecolor="#1E293B",
        edgecolor="#475569",
        labelcolor="#F8FAFC",
        fontsize=8.8,
    )

    return fig


st.sidebar.header("Live Radar Controls")
live_stream = st.sidebar.toggle("Live Auto-Updating Stream (2s)", value=True)
phase_filter = st.sidebar.multiselect("Sky Flight Phase", options=["Landing", "Leaving"], default=["Landing", "Leaving"])
show_trails = st.sidebar.checkbox("Show Aircraft Trails", value=True)
show_rings = st.sidebar.checkbox("Show Range Rings", value=True)

if "sim_tick" not in st.session_state:
    st.session_state.sim_tick = 0


@st.fragment(run_every=2)
def render_live_radar_fragment():
    if live_stream:
        st.session_state.sim_tick += 1

    dubai_tz = timezone(timedelta(hours=4))
    now_dubai = datetime.now(dubai_tz)
    tick = st.session_state.sim_tick

    sky_df, gnd_df, pie_sizes = compute_live_state(
        tick=tick,
        phase_filter=phase_filter or ["Landing", "Leaving"],
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Dubai Time (GST)", now_dubai.strftime("%H:%M:%S"))
    k2.metric("Active Sky Flights", f"{len(sky_df)}")
    k3.metric("Ground Surface Units", f"{len(gnd_df)}")
    k4.metric("On-Time Share (<15m)", f"{pie_sizes[0]:.1f}%")
    k5.metric("Stream Cycle", f"#{tick}")

    fig = build_wide_figure(
        now_dubai=now_dubai,
        sky_df=sky_df,
        gnd_df=gnd_df,
        pie_sizes=pie_sizes,
        show_trails=show_trails,
        show_rings=show_rings,
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with st.expander("Live Telemetry Snapshot (Sky Coordinates & Ground Units)", expanded=False):
        c_sky, c_gnd = st.columns([1.4, 1])
        with c_sky:
            st.dataframe(sky_df[["callsign", "airport", "phase", "lat", "lon", "heading_deg"]], use_container_width=True, hide_index=True)
        with c_gnd:
            st.dataframe(gnd_df[["callsign", "zone", "x", "y", "hdg"]], use_container_width=True, hide_index=True)


render_live_radar_fragment()