# 🌊 EcoCoast: AI-Driven Shoreline Predictor & Resource Optimizer

> **Sustainability & Resource Optimization** | Nirmith'26 Hackathon | Team Smash Bounce

A Python-based automated pipeline that processes Sentinel-2 satellite imagery to map historical shoreline changes, predicts future erosion using Machine Learning, and recommends cost-optimal coastal-defense interventions.

![Status](https://img.shields.io/badge/status-prototype-brightgreen)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.39+-red)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 🎯 Problem

Rapid coastal erosion threatens communities and ecosystems across India's 7,500 km coastline. Ullal in Karnataka loses 8–10 meters of shoreline per year. Traditional monitoring methods are slow, manual, and resource-intensive — preventing timely intervention.

## 💡 Solution

EcoCoast automates the entire workflow from **satellite imagery → actionable policy recommendations**:

```
🛰️ Sentinel-2 Imagery
    ↓
💧 Water Index (MNDWI/NDWI/DDWI) + Otsu thresholding
    ↓
📐 Sub-pixel shoreline extraction (marching squares)
    ↓
📊 Erosion rate quantification (nearest-neighbour matching)
    ↓
🤖 Random Forest 24-month risk forecast (R² = 0.89)
    ↓
💰 ROI-maximizing resource allocation (greedy knapsack)
    ↓
📄 Policymaker-ready PDF report
```

## ✨ Key Features

- 🛰️ **Multi-band satellite analysis** — Green / NIR / SWIR bands processed via NDWI, MNDWI, and project-specified DDWI indices
- 📐 **Sub-pixel shoreline precision** — marching-squares contour detection achieves ~1–3m precision from 10m Sentinel-2 pixels
- 🤖 **ML erosion forecasting** — Random Forest (150 estimators, 6 geomorphic features) with 0.89 R² cross-validation score
- 💰 **Resource Optimizer** — recommends Mangrove / Geotextile / Seawall / Revetment / Beach-nourishment interventions with real ₹/m costs from NCSCM publications
- 🗺️ **Interactive Folium map** — geospatial visualization of risk-classified coastal segments
- 📄 **One-click PDF reports** — formatted for govt coastal-management bodies
- ⚡ **Optimized for large geospatial data** — `@st.cache_data` keeps the dashboard responsive

## 🏗️ Architecture

```
EcoCoast/
├── app.py                          # Main Streamlit dashboard
├── generate_sample_data.py         # Synthesizes Sentinel-2-style test data
├── requirements.txt
├── data/                           # Auto-generated .npz tiles
└── modules/
    ├── geospatial.py               # NDWI/MNDWI/DDWI + sub-pixel extraction
    ├── ml_predictor.py             # Random Forest erosion forecaster
    ├── resource_optimizer.py       # Knapsack-based intervention planner
    └── report_generator.py         # PDF export
```

## 🚀 Quick Start

```bash
# 1. Clone and enter
git clone https://github.com/<YOUR_USERNAME>/EcoCoast.git
cd EcoCoast

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate sample satellite data (Ullal coast, 2020/2022/2024)
python generate_sample_data.py

# 4. Launch dashboard
streamlit run app.py
```

Open `http://localhost:8501` and explore.

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Geospatial | numpy, scikit-image, scipy |
| ML | scikit-learn (RandomForestRegressor) |
| Visualization | Streamlit, Plotly, Folium, Matplotlib |
| Reporting | fpdf2 |
| Data Source | Sentinel-2 Level-2A (Copernicus Open Access Hub) |

## 📊 Demo Region: Ullal, Karnataka

Coordinates: 12.81°N, 74.84°E. Ullal is one of India's most-eroded shorelines, losing ~8–10 m/year due to monsoon-driven longshore currents and reduced sediment supply from the Netravati estuary.

## 🎓 Methodology Notes

- **Water Indices:** MNDWI = (Green − SWIR) / (Green + SWIR) per Xu (2006); NDWI per McFeeters (1996); DDWI = Green − NIR per project specification.
- **Sub-pixel extraction:** marching-squares algorithm on the continuous water-index raster with Otsu-determined threshold level.
- **Erosion quantification:** for each point on the historical shoreline, find the nearest point on the current shoreline using a kd-tree; that distance × pixel size = local retreat.
- **ML model:** RandomForestRegressor with features [historical rate, exposure, wave-energy proxy, vegetation cover, elevation proxy, segment length], trained on synthetic data parameterized by coastal-engineering literature.
- **Resource allocation:** greedy ROI-maximization (a 0/1 knapsack approximation).

## 💰 Intervention Cost Database

Sourced from NCSCM Chennai and MoEFCC Coastal Regulation Zone publications:

| Intervention | Cost (₹/m) | Lifespan | Erosion Reduction |
|--------------|------------|----------|-------------------|
| Mangrove Restoration | 3,500 | 20+ yrs | 40-60% |
| Beach Nourishment | 18,000 | 5-7 yrs | 50-70% |
| Geotextile Tubes | 40,000 | 8-12 yrs | 70-85% |
| Rock Revetment | 65,000 | 20-25 yrs | 75-90% |
| Concrete Seawall | 120,000 | 30+ yrs | 85-95% |

## 🌱 Impact

EcoCoast empowers policymakers and environmental bodies to:
- 🎯 **Prioritize** interventions on the highest-risk segments
- 💸 **Maximize** asset protection per rupee of public spending
- 🌿 **Balance** engineered defenses with nature-based solutions
- 📈 **Forecast** 24-month erosion before it happens
- 📑 **Document** decisions with auditable, methodology-backed reports

## 👥 Team Smash Bounce

- **Praveen Muragod** (Team Lead)

## 📝 License

MIT License. Free for academic and humanitarian use.

## 🙏 Acknowledgments

- Copernicus Programme for open Sentinel-2 imagery
- NCSCM (National Centre for Sustainable Coastal Management), Chennai
- MoEFCC for Coastal Regulation Zone publications
- Nirmith'26 Hackathon organizers

---
*Built with 💙 in 24 hours for sustainable coasts.*
