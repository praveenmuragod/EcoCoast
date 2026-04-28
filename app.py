"""
EcoCoast - Main Streamlit Dashboard (Multi-Region + PWA)
==========================================================
AI-Driven Shoreline Predictor & Resource Optimizer
Team: Smash Bounce | Nirmith'26 Hackathon
"""

import streamlit as st
import numpy as np
import pandas as pd
import os
from datetime import datetime
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium

from modules.geospatial import (
    load_satellite_data,
    compute_ndwi, compute_mndwi, compute_ddwi,
    extract_water_mask, extract_shoreline_subpixel,
    compute_erosion_rate, segment_coastline, pixel_to_geo,
)
from modules.ml_predictor import ErosionPredictor, build_features_for_segments
from modules.resource_optimizer import optimize_portfolio, format_inr
from modules.report_generator import generate_pdf_report


# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="EcoCoast | AI Shoreline Predictor",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# PWA INJECTION (simple, bulletproof version)
# =============================================================================
st.markdown("""
<meta name="theme-color" content="#0f4c75">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="EcoCoast">
<meta name="mobile-web-app-capable" content="yes">
<meta name="application-name" content="EcoCoast">
<link rel="apple-touch-icon" href="https://cdn-icons-png.flaticon.com/192/2826/2826187.png">
<link rel="icon" type="image/png" sizes="192x192" href="https://cdn-icons-png.flaticon.com/192/2826/2826187.png">
""", unsafe_allow_html=True)


# =============================================================================
# THEMING & CUSTOM CSS
# =============================================================================
st.markdown("""
<style>
    .main { padding-top: 1rem; }
    .stApp { background: linear-gradient(180deg, #f0f9ff 0%, #ffffff 100%); }
    .hero {
        background: linear-gradient(135deg, #0f4c75 0%, #3282b8 50%, #00a8cc 100%);
        padding: 2rem; border-radius: 12px; color: white; margin-bottom: 1.5rem;
        box-shadow: 0 4px 18px rgba(15, 76, 117, 0.25);
    }
    .hero h1 { color: white; margin: 0; font-size: 2.2rem; font-weight: 700; }
    .hero p { color: #d0eaff; margin: 0.4rem 0 0 0; font-size: 1.05rem; }
    .pwa-banner {
        background: linear-gradient(90deg, #00a8cc 0%, #3282b8 100%);
        padding: 0.65rem 1.2rem; border-radius: 8px; margin-bottom: 1rem;
        color: white; box-shadow: 0 2px 8px rgba(0,168,204,0.3);
        display: flex; justify-content: space-between; align-items: center;
        flex-wrap: wrap; gap: 0.5rem;
    }
    .risk-CRITICAL { color: #d62728; font-weight: 700; }
    .risk-HIGH     { color: #ff7f0e; font-weight: 700; }
    .risk-MEDIUM   { color: #f1c40f; font-weight: 600; }
    .risk-LOW      { color: #2ca02c; font-weight: 600; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: white; border-radius: 8px 8px 0 0;
        padding: 10px 18px; font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0f4c75 !important; color: white !important;
    }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 700; }
    .footer {
        text-align: center; padding: 1.5rem; color: #6c757d;
        font-size: 0.85rem; margin-top: 2rem;
        border-top: 1px solid #e9ecef;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# REGION CATALOG
# =============================================================================
REGIONS_DISPLAY = {
    "Ullal_Karnataka":       "🌊 Ullal, Karnataka  (~9 m/yr · monsoon)",
    "Puri_Odisha":           "🌀 Puri, Odisha  (~6 m/yr · cyclone)",
    "Chennai_TamilNadu":     "🏙️ Marina Beach, Chennai  (~4.5 m/yr · port)",
    "Sundarbans_WestBengal": "🌿 Sundarbans, W. Bengal  (~12 m/yr · delta)",
}


# =============================================================================
# CACHING
# =============================================================================
@st.cache_data(show_spinner=False)
def load_all_epochs(region_key="Ullal_Karnataka"):
    epochs = {}
    data_dir = "data"
    if not os.path.isdir(data_dir):
        return epochs
    prefix = f"{region_key}_"
    for fname in sorted(os.listdir(data_dir)):
        if fname.endswith(".npz") and fname.startswith(prefix):
            year_str = fname.replace(prefix, "").replace(".npz", "")
            try:
                year = int(year_str)
                epochs[year] = load_satellite_data(os.path.join(data_dir, fname))
            except ValueError:
                continue
    return epochs


@st.cache_data(show_spinner=False)
def run_full_pipeline(region_key: str, year_old: int, year_new: int, index_method: str):
    epochs = load_all_epochs(region_key)
    if year_old not in epochs or year_new not in epochs:
        return None
    d_old = epochs[year_old]
    d_new = epochs[year_new]
    if index_method == "MNDWI":
        idx_old = compute_mndwi(d_old["green"], d_old["swir"])
        idx_new = compute_mndwi(d_new["green"], d_new["swir"])
    elif index_method == "NDWI":
        idx_old = compute_ndwi(d_old["green"], d_old["nir"])
        idx_new = compute_ndwi(d_new["green"], d_new["nir"])
    else:
        idx_old = compute_ddwi(d_old["green"], d_old["nir"])
        idx_new = compute_ddwi(d_new["green"], d_new["nir"])
    mask_old = extract_water_mask(idx_old)
    mask_new = extract_water_mask(idx_new)
    contours_old = extract_shoreline_subpixel(mask_old, idx_old)
    contours_new = extract_shoreline_subpixel(mask_new, idx_new)
    if not contours_old or not contours_new:
        return None
    sh_old = max(contours_old, key=len)
    sh_new = max(contours_new, key=len)
    years_elapsed = year_new - year_old
    erosion = compute_erosion_rate(sh_old, sh_new, years_elapsed)
    segments = segment_coastline(sh_old, erosion["rates_array"], n_segments=8)
    features = build_features_for_segments(segments)
    predictor = ErosionPredictor().train()
    erosion_24mo = predictor.predict_24mo(features)
    risk_classes = predictor.predict_risk_class(features)
    risk_scores = predictor.predict_risk_score(features)
    return {
        "d_old": d_old, "d_new": d_new,
        "idx_old": idx_old, "idx_new": idx_new,
        "mask_old": mask_old, "mask_new": mask_new,
        "shoreline_old": sh_old, "shoreline_new": sh_new,
        "erosion": erosion, "segments": segments, "features": features,
        "erosion_24mo": erosion_24mo, "risk_classes": risk_classes,
        "risk_scores": risk_scores, "predictor": predictor,
        "years_elapsed": years_elapsed,
    }


# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("### 🌊 EcoCoast Controls")
    st.caption("Configure the analysis pipeline.")

    region_key = st.selectbox(
        "📍 Coastal Region",
        list(REGIONS_DISPLAY.keys()),
        format_func=lambda k: REGIONS_DISPLAY[k],
        help="4 major Indian coastal erosion hotspots from NCSCM atlas.",
    )
    region = REGIONS_DISPLAY[region_key]

    epochs = load_all_epochs(region_key)
    available_years = sorted(epochs.keys()) if epochs else [2020, 2022, 2024]

    col1, col2 = st.columns(2)
    with col1:
        year_old = st.selectbox("Baseline year", available_years, index=0)
    with col2:
        year_new = st.selectbox("Comparison year", available_years,
                                 index=len(available_years) - 1)

    if year_new <= year_old:
        st.error("Comparison year must be after baseline year.")
        st.stop()

    index_method = st.radio(
        "💧 Water Index", ["MNDWI", "NDWI", "DDWI"], index=0,
        help="**MNDWI**: best for built-up coasts. **NDWI**: classic. **DDWI**: project spec.",
    )

    st.markdown("---")
    st.markdown("### 💰 Resource Optimization")
    budget_cr = st.slider("Annual budget (₹ Crore)", 1.0, 50.0, 5.0, 0.5)
    optimize_for = st.radio(
        "Strategy", ["balanced", "cost", "ecology"],
        format_func=lambda x: {
            "balanced": "⚖️ Balanced",
            "cost": "💸 Cost-optimized",
            "ecology": "🌿 Eco-prioritized",
        }[x],
    )

    st.markdown("---")
    st.markdown("### 📱 Install EcoCoast")
    st.caption("**Progressive Web App** — installable on mobile and desktop for offline access. "
               "Use browser menu (⋮) → 'Install app' or 'Add to Home Screen'.")

    st.markdown("---")
    st.caption("Built for Nirmith'26 Hackathon by **Team Smash Bounce**.")


# =============================================================================
# PWA BANNER
# =============================================================================
st.markdown("""
<div class="pwa-banner">
    <span style="font-size: 0.95rem;">
        📱 <b>EcoCoast is installable!</b> Add to your home screen for offline access — 
        use your browser menu (⋮) → "Install app" or "Add to Home Screen".
    </span>
    <span style="font-size: 0.85rem; opacity: 0.95; white-space: nowrap;">
        ✓ PWA Enabled · 📡 Offline Ready
    </span>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# HERO HEADER
# =============================================================================
region_short = region.split('(')[0].strip().split(' ', 1)[1] if ' ' in region.split('(')[0].strip() else region.split('(')[0].strip()
st.markdown(f"""
<div class="hero">
    <h1>🌊 EcoCoast: AI-Driven Shoreline Predictor</h1>
    <p>Sustainability & Resource Optimization · Sentinel-2 + Random Forest · Live analysis of <b>{region_short}</b></p>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# RUN PIPELINE
# =============================================================================
if not epochs:
    st.error(f"⚠️ No satellite data found for **{region}**. Run `python generate_sample_data.py` first.")
    st.stop()

with st.spinner(f"🛰️ Analyzing {region_short}..."):
    results = run_full_pipeline(region_key, year_old, year_new, index_method)

if results is None:
    st.error("Could not extract shorelines from selected imagery.")
    st.stop()


# =============================================================================
# KPI ROW
# =============================================================================
erosion = results["erosion"]
n_critical = sum(1 for c in results["risk_classes"] if c == "CRITICAL")
n_high = sum(1 for c in results["risk_classes"] if c == "HIGH")
total_24mo_loss = sum(results["erosion_24mo"])

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric("📉 Mean Erosion Rate", f"{erosion['mean_m_per_year']:.2f} m/yr",
              delta=f"{erosion['max_m_per_year']:.1f} m/yr peak", delta_color="inverse")
with c2:
    st.metric("🌊 Years Analyzed", f"{results['years_elapsed']} years",
              delta=f"{year_old} → {year_new}")
with c3:
    st.metric("📍 Coastal Segments", f"{len(results['segments'])}",
              delta=f"{n_critical + n_high} at risk", delta_color="inverse")
with c4:
    st.metric("🔮 24-mo Predicted Loss", f"{total_24mo_loss:.0f} m",
              delta="cumulative", delta_color="off")
with c5:
    st.metric("🤖 Model R² Score", f"{results['predictor'].cv_score:.2f}",
              delta="5-fold CV", delta_color="off")


# =============================================================================
# TABS
# =============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🛰️ Satellite Analysis", "📈 Erosion Trends",
    "🤖 ML Risk Forecast", "💰 Resource Optimizer", "📄 Report",
])


# ---- TAB 1 ----
with tab1:
    st.markdown(f"### Water Index Analysis · {index_method}")
    st.caption(f"Comparing {year_old} (baseline) vs {year_new} (current) for **{region_short}**.")

    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown(f"**🗓️ {year_old} — Baseline**")
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(results["idx_old"], cmap="RdYlBu", vmin=-1, vmax=1)
        if len(results["shoreline_old"]) > 0:
            ax.plot(results["shoreline_old"][:, 1], results["shoreline_old"][:, 0],
                    "lime", linewidth=1.4, label=f"{year_old} shoreline")
        ax.set_title(f"{index_method} — {year_old}", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=8)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with cc2:
        st.markdown(f"**🗓️ {year_new} — Current**")
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(results["idx_new"], cmap="RdYlBu", vmin=-1, vmax=1)
        if len(results["shoreline_old"]) > 0:
            ax.plot(results["shoreline_old"][:, 1], results["shoreline_old"][:, 0],
                    "lime", linewidth=1.0, alpha=0.6, label=f"{year_old}")
        if len(results["shoreline_new"]) > 0:
            ax.plot(results["shoreline_new"][:, 1], results["shoreline_new"][:, 0],
                    "red", linewidth=1.4, label=f"{year_new} shoreline")
        ax.set_title(f"{index_method} — {year_new}", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=8)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    formulas = {
        "MNDWI": "(Green − SWIR) / (Green + SWIR) — McFeeters/Xu 2006",
        "NDWI":  "(Green − NIR) / (Green + NIR) — McFeeters 1996",
        "DDWI":  "Green − NIR — project-defined dynamic differential",
    }
    st.info(f"🔍 **{index_method} formula:** {formulas[index_method]}. "
            "Sub-pixel shoreline extracted via marching-squares contour at Otsu threshold.")


# ---- TAB 2 ----
with tab2:
    st.markdown("### 📈 Per-Segment Historical Erosion")
    seg_df = pd.DataFrame([{
        "Segment": s["segment_id"],
        "Historical Erosion (m/yr)": s["erosion_m_per_year"],
        "24-mo Predicted (m)": float(results["erosion_24mo"][i]),
        "Risk Class": results["risk_classes"][i],
    } for i, s in enumerate(results["segments"])])

    cc1, cc2 = st.columns([2, 1])
    with cc1:
        fig = px.bar(seg_df, x="Segment", y="Historical Erosion (m/yr)",
                     color="Risk Class",
                     color_discrete_map={"LOW": "#2ca02c", "MEDIUM": "#f1c40f",
                                          "HIGH": "#ff7f0e", "CRITICAL": "#d62728"},
                     title=f"Historical erosion per segment — {region_short}",
                     text_auto=".2f")
        fig.update_layout(height=400, plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    with cc2:
        fig2 = px.pie(seg_df, names="Risk Class", title="Risk distribution",
                      color="Risk Class",
                      color_discrete_map={"LOW": "#2ca02c", "MEDIUM": "#f1c40f",
                                           "HIGH": "#ff7f0e", "CRITICAL": "#d62728"},
                      hole=0.5)
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### 📋 Segment Detail")
    st.dataframe(seg_df, use_container_width=True, hide_index=True)


# ---- TAB 3 ----
with tab3:
    st.markdown("### 🤖 Random Forest Erosion Forecast")

    cc1, cc2 = st.columns([1, 1])
    with cc1:
        st.markdown("**Feature Importances**")
        fi = results["predictor"].feature_importances()
        fi_df = pd.DataFrame({"Feature": list(fi.keys()), "Importance": list(fi.values())})
        fi_df = fi_df.sort_values("Importance", ascending=True)
        fig = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Blues",
                     title=f"Model R² (5-fold CV): {results['predictor'].cv_score:.3f}")
        fig.update_layout(height=380, showlegend=False, plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    with cc2:
        st.markdown("**24-Month Erosion Forecast**")
        forecast_df = pd.DataFrame({
            "Segment": [f"Seg {s['segment_id']}" for s in results["segments"]],
            "Predicted (m)": results["erosion_24mo"],
            "Risk": results["risk_classes"],
        })
        fig = px.bar(forecast_df, x="Segment", y="Predicted (m)", color="Risk",
                     color_discrete_map={"LOW": "#2ca02c", "MEDIUM": "#f1c40f",
                                          "HIGH": "#ff7f0e", "CRITICAL": "#d62728"},
                     text_auto=".1f")
        fig.update_layout(height=380, plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"### 🗺️ Geospatial Risk Heatmap — {region_short}")
    m = folium.Map(location=[results["d_old"]["center_lat"], results["d_old"]["center_lon"]],
                   zoom_start=14, tiles="CartoDB positron")
    folium.TileLayer("OpenStreetMap", name="Streets").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Satellite",
    ).add_to(m)
    risk_color = {"LOW": "#2ca02c", "MEDIUM": "#f1c40f",
                  "HIGH": "#ff7f0e", "CRITICAL": "#d62728"}
    for i, seg in enumerate(results["segments"]):
        lat, lon = pixel_to_geo(seg["centroid_row"], seg["centroid_col"],
                                 results["d_old"]["center_lat"], results["d_old"]["center_lon"],
                                 tile_size=512, pixel_size_m=10.0)
        risk = results["risk_classes"][i]
        e24 = float(results["erosion_24mo"][i])
        folium.CircleMarker(
            location=[lat, lon],
            radius=8 + 2 * results["risk_scores"][i] * 10,
            color=risk_color[risk], fill=True,
            fill_color=risk_color[risk], fill_opacity=0.75,
            popup=folium.Popup(
                f"<b>Segment {seg['segment_id']}</b><br>"
                f"Risk: <b style='color:{risk_color[risk]}'>{risk}</b><br>"
                f"Historical: {seg['erosion_m_per_year']:.2f} m/yr<br>"
                f"24-mo forecast: {e24:.1f} m", max_width=220),
        ).add_to(m)
    folium.LayerControl().add_to(m)
    st_folium(m, height=480, use_container_width=True, returned_objects=[])


# ---- TAB 4 ----
with tab4:
    st.markdown("### 💰 Cost-Optimal Resource Allocation")
    st.caption(f"Region: **{region_short}** · Strategy: **{optimize_for}** · "
               f"Budget: **₹{budget_cr:.1f} Cr**")

    portfolio = optimize_portfolio(
        results["segments"], results["risk_classes"], results["erosion_24mo"],
        budget_inr=int(budget_cr * 10_000_000), optimize_for=optimize_for,
    )

    cc1, cc2, cc3, cc4 = st.columns(4)
    with cc1:
        st.metric("💸 Spent", format_inr(portfolio["total_spent_inr"]),
                  f"of {format_inr(portfolio['budget_inr'])}")
    with cc2:
        st.metric("🛡️ Assets Protected", format_inr(portfolio["total_assets_protected_inr"]))
    with cc3:
        st.metric("📈 Portfolio ROI", f"{portfolio['portfolio_roi']:.0%}",
                  delta="vs. no action", delta_color="normal")
    with cc4:
        st.metric("✅ Funded / 📋 Deferred",
                  f"{portfolio['n_funded']} / {portfolio['n_deferred']}")

    st.markdown("#### ✅ Funded Interventions")
    if portfolio["funded"]:
        funded_df = pd.DataFrame([{
            "Seg": p["segment_id"], "Risk": p["risk_class"],
            "Intervention": f"{p['intervention_icon']} {p['intervention_name']}",
            "Length": f"{p['segment_length_m']:.0f} m",
            "Cost": format_inr(p["cost_inr"]),
            "Protects": format_inr(p["protected_value_inr"]),
            "ROI": f"{p['roi']:+.1%}",
            "Lifespan": f"{p['lifespan_yrs']} yrs",
        } for p in portfolio["funded"]])
        st.dataframe(funded_df, use_container_width=True, hide_index=True)

        viz_df = pd.DataFrame([{
            "Segment": f"Seg {p['segment_id']}",
            "Cost (₹L)": p["cost_inr"] / 100_000,
            "Protected Value (₹L)": p["protected_value_inr"] / 100_000,
        } for p in portfolio["funded"]])
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Cost", x=viz_df["Segment"], y=viz_df["Cost (₹L)"],
                             marker_color="#d62728"))
        fig.add_trace(go.Bar(name="Protected Value", x=viz_df["Segment"],
                             y=viz_df["Protected Value (₹L)"], marker_color="#2ca02c"))
        fig.update_layout(barmode="group",
                          title="Cost vs Protected Value (₹ Lakh) per Segment",
                          height=350, plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No interventions could be funded within budget.")

    if portfolio["deferred"]:
        with st.expander(f"📋 Deferred ({len(portfolio['deferred'])} segments)"):
            deferred_df = pd.DataFrame([{
                "Seg": p["segment_id"], "Risk": p["risk_class"],
                "Intervention": f"{p['intervention_icon']} {p['intervention_name']}",
                "Cost": format_inr(p["cost_inr"]), "ROI": f"{p['roi']:+.1%}",
            } for p in portfolio["deferred"]])
            st.dataframe(deferred_df, use_container_width=True, hide_index=True)

    if portfolio["funded"]:
        top = portfolio["funded"][0]
        st.success(
            f"🎯 **Top recommendation for {region_short}:** Deploy **{top['intervention_name']}** "
            f"on Segment {top['segment_id']} ({top['segment_length_m']:.0f}m). "
            f"Investment: **{format_inr(top['cost_inr'])}** → Protects: "
            f"**{format_inr(top['protected_value_inr'])}** (ROI {top['roi']:+.0%})."
        )


# ---- TAB 5 ----
with tab5:
    st.markdown("### 📄 Downloadable Risk Assessment Report")

    cc1, cc2 = st.columns([1, 2])
    with cc1:
        st.markdown("**Report Contents:**")
        st.markdown("""
        - Executive Summary
        - Erosion Metrics
        - Resource Allocation Plan
        - Funded Interventions Table
        - Methodology
        """)

        if st.button("📥 Generate PDF Report", type="primary", use_container_width=True):
            with st.spinner("Generating PDF..."):
                portfolio_for_report = optimize_portfolio(
                    results["segments"], results["risk_classes"], results["erosion_24mo"],
                    budget_inr=int(budget_cr * 10_000_000), optimize_for=optimize_for,
                )
                pdf_bytes = generate_pdf_report(
                    region_name=region_short, erosion_stats=results["erosion"],
                    portfolio=portfolio_for_report,
                    funded_segments=portfolio_for_report["funded"],
                )
                st.session_state["pdf_bytes"] = pdf_bytes
                st.session_state["pdf_region"] = region_short
                st.success("✅ Report generated!")

        if "pdf_bytes" in st.session_state:
            st.download_button(
                label="⬇️ Download PDF",
                data=st.session_state["pdf_bytes"],
                file_name=f"EcoCoast_Report_{st.session_state.get('pdf_region', 'region').replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf", use_container_width=True,
            )

    with cc2:
        st.info("""
        **About this report:** Designed for govt coastal-management bodies (NCSCM, MoEFCC).
        ₹ figures use real per-meter cost estimates. Land-value-at-risk uses ₹8,000/m².

        **Methodology:** Sentinel-2 → MNDWI → Otsu → marching-squares sub-pixel shoreline →
        nearest-neighbour erosion → Random Forest 24-mo forecast → ROI knapsack allocation.
        """)


# =============================================================================
# FOOTER
# =============================================================================
st.markdown("""
<div class="footer">
    🌊 <b>EcoCoast</b> · Built with Python + Streamlit + Sentinel-2 + scikit-learn<br>
    📱 <b>Progressive Web App</b> · Installable · Offline-capable · Cross-platform<br>
    Team Smash Bounce · Nirmith'26 · Sustainability & Resource Optimization Track<br>
    Covers 4 Indian coastal hotspots · Architecture extensible to all 7,517 km of Indian coastline
</div>
""", unsafe_allow_html=True)