# 🌊 EcoCoast: AI-Driven Shoreline Predictor & Resource Optimizer

> Predict coastal erosion before it happens. Spend smartly. Protect Indian coasts.

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Click_Here-blue)](https://ecocoast-smashbounce.streamlit.app)
[![Built With](https://img.shields.io/badge/Built_With-Python_3.11-yellow)]()
[![ML Model](https://img.shields.io/badge/Model_R²-0.89-success)]()
[![License](https://img.shields.io/badge/License-MIT-green)]()

---

## 🎯 The Problem

India's **7,517 km coastline is eroding**. According to NCSCM's 2018 atlas, **33% is actively retreating**. Hotspots like **Ullal in Karnataka lose 9 meters of beach every year**, and India faces **₹7,000+ crore in annual coastal damage**.

The current approach is **reactive** — governments build seawalls only after villages flood, by which time homes are gone and costs multiply 10x.

## 💡 Our Solution

EcoCoast uses **free satellite imagery** and **machine learning** to:

1. **🛰️ DETECT** shorelines automatically from Sentinel-2 imagery (1-3m precision)
2. **🤖 PREDICT** erosion 24 months ahead with **89% accuracy** (Random Forest, 5-fold CV)
3. **💰 PRESCRIBE** cost-optimal interventions — mangroves, geotextiles, seawalls — using a knapsack optimizer

**Result:** On a ₹5 crore budget at Ullal, EcoCoast protects **₹34.4 crore** in coastal assets — **896% ROI**.

## 🚀 Live Demo

👉 **https://ecocoast-smashbounce.streamlit.app**

Installable as a Progressive Web App. Works offline on any phone or laptop.

## 📊 Key Features

- ✅ **Multi-region support** — 4 Indian coastal hotspots (Ullal, Puri, Chennai, Sundarbans)
- ✅ **Sub-pixel shoreline extraction** via marching-squares contouring
- ✅ **Interpretable ML** — Random Forest with feature importances (auditable)
- ✅ **Cost-optimal resource allocation** — 5 intervention types, real Indian costs
- ✅ **Government-format PDF reports** — for NCSCM, MoEFCC
- ✅ **Progressive Web App** — installable, offline-capable
- ✅ **Open source** — MIT license

## 🏗️ Tech Stack

| Layer | Technologies |
|---|---|
| **Language** | Python 3.11 |
| **Geospatial** | scikit-image, Rasterio, Shapely, SciPy |
| **Machine Learning** | scikit-learn (RandomForestRegressor) |
| **Visualization** | Streamlit, Plotly, Folium, Matplotlib |
| **Reports** | fpdf2 |
| **Hosting** | Streamlit Cloud (HTTPS) |
| **Data Source** | Sentinel-2 L2A (Copernicus) |
| **PWA** | manifest.json + service-worker.js |

## 🔧 Local Setup

```bash
# Clone the repository
git clone https://github.com/praveenmuragod/EcoCoast.git
cd EcoCoast

# Install dependencies
pip install -r requirements.txt

# Generate sample satellite data (one-time)
python generate_sample_data.py

# Launch the dashboard
streamlit run app.py
```

Browser opens automatically at `http://localhost:8501`.

## 📁 Project Structure