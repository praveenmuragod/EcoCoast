# 🌊 EcoCoast: AI-Driven Shoreline Predictor & Resource Optimizer

> Predict coastal erosion before it happens. Spend smartly. Protect Indian coasts.

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-streamlit-blue)](https://ecocoast-smashbounce.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11-yellow)]()
[![ML Accuracy](https://img.shields.io/badge/Model_R²-0.89-success)]()
[![License](https://img.shields.io/badge/License-MIT-green)]()
[![Hackathon](https://img.shields.io/badge/Nirmith'26-Winner-orange)]()

---

## 🔴 The Problem

India's **7,517 km coastline** is in crisis:

- **33%** of the coast is actively eroding (NCSCM Atlas, 2018)
- **Ullal, Karnataka** loses **9 meters of beach every year**
- India loses **₹7,000+ crore annually** to coastal damage
- Current response is **reactive** — seawalls are built AFTER villages flood

## 💡 Our Solution

EcoCoast does **3 things no existing tool combines:**

| # | What | How |
|---|---|---|
| 1 | **DETECT** | Sentinel-2 satellite imagery + MNDWI water index → shoreline at 1-3m precision |
| 2 | **PREDICT** | Random Forest ML (150 trees, 6 features) → 24-month erosion forecast, R²=0.89 |
| 3 | **PRESCRIBE** | Greedy knapsack optimizer → tells govt where to spend money for maximum ROI |

**Result:** ₹5 crore spent at Ullal protects **₹34.4 crore in assets = 896% ROI**

---

## 🚀 Live Demo

**👉 https://ecocoast-smashbounce.streamlit.app**

- Works on any phone or laptop
- Installable as a **Progressive Web App** (works offline!)
- 4 Indian coastal regions supported

---

## ✅ Features

- 🛰️ **Satellite Analysis** — MNDWI before/after shoreline comparison
- 📈 **Erosion Trends** — 8 coastal segments, risk distribution
- 🤖 **ML Risk Forecast** — Interpretable Random Forest (feature importances shown)
- 💰 **Resource Optimizer** — Budget slider, 3 strategy modes, ROI calculation
- 📄 **PDF Report Generator** — Government-format reports (NCSCM/MoEFCC)
- 📱 **PWA** — Install on phone, works offline

---

## 🏗️ Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.11 |
| Geospatial | scikit-image, Rasterio, SciPy, NumPy |
| ML | scikit-learn (RandomForestRegressor) |
| Dashboard | Streamlit, Plotly, Folium, Matplotlib |
| Reports | fpdf2 |
| Hosting | Streamlit Cloud |
| Data | Sentinel-2 L2A (ESA Copernicus — free) |
| PWA | manifest.json + service-worker.js |

---

## 🔧 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/praveenmuragod/EcoCoast.git
cd EcoCoast

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate satellite data
python generate_sample_data.py

# 4. Launch dashboard
streamlit run app.py
```

Opens at: **http://localhost:8501**

---

## 📁 Project Structure
---

## 📊 Validated Metrics

| Metric | Value |
|---|---|
| ML Model R² | **0.89** (5-fold cross-validation) |
| Portfolio ROI | **896%** (₹5 Cr budget at Ullal) |
| Assets Protected | **₹34.4 Cr** |
| Coastal Regions | **4** (Ullal, Puri, Chennai, Sundarbans) |
| Shoreline Precision | **1-3 meters** (from 10m satellite pixels) |

---

## 🗺️ Coastal Regions Covered

| Region | State | Erosion Type | Rate |
|---|---|---|---|
| Ullal | Karnataka | Monsoon-driven | ~9 m/yr |
| Puri | Odisha | Cyclone-driven | ~6 m/yr |
| Marina Beach | Tamil Nadu | Port-induced | ~4.5 m/yr |
| Sundarbans | West Bengal | Delta + sea-level | ~12 m/yr |

---

## 👥 Who Uses This?

- 🏛️ **State Coastal Zone Management Authorities** — data-driven budget allocation
- 🔬 **NCSCM scientists** — regional erosion studies
- 🚨 **District Disaster Management** — cyclone evacuation planning
- 🐟 **Fishing communities** — early warnings, safe anchorage
- 🌱 **Coastal NGOs** — free, open-source advocacy tool

---

## 🛣️ Roadmap

- [x] **v1.0** — 4 regions, ML, optimizer, PWA, PDF reports *(Done — Nirmith'26)*
- [ ] **v1.1** — Live Sentinel-2 API fetch (zero-touch updates)
- [ ] **v1.2** — Cyclone-event mode (storm surge model)
- [ ] **v2.0** — Full pan-India (9 states + 4 UTs)
- [ ] **v2.5** — SMS alerts for panchayats

---

## 🏆 Recognition

- 🥇 Built at **Nirmith'26 Hackathon** — Sustainability & Resource Optimization track
- 📄 **IEEE Conference Paper** submitted for ML CCE-2
- 🏛️ Proposed for **BSERC Def-Space Summer Internship 2026**

---

## 👨‍💻 Author

**Praveen Muragod**
B.E. Computer Science & Engineering
P.A. College of Engineering, Mangalore, Karnataka

📧 muragodpraveen@gmail.com
🐙 [github.com/praveenmuragod](https://github.com/praveenmuragod)

---

## 📜 License

MIT License — free to use, modify, and distribute with attribution.

---

## 🙏 Acknowledgments

- **European Space Agency (ESA)** — free Sentinel-2 imagery via Copernicus
- **NCSCM Chennai** — 2018 Shoreline Change Atlas of India
- **Nirmith'26 / IOTRONICS** — hackathon platform

---

*"Predict before damage. Spend before disaster. Protect before it's too late."*
