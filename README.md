# KSP Crime Analytics & Visualization Platform

An AI-driven crime analytics and visualization platform prototype for
**Karnataka State Police (KSP)** data.

## Features
- Synthetic KSP-style crime data generator (cases, accused, victims, arrests).
- SQLite database built from a normalized ER schema.
- Descriptive analytics (trends, seasonality, hotspots via DBSCAN).
- Criminological **network & link analysis** (NetworkX + Louvain communities).
- **Predictive risk modeling** with XGBoost (case-solvability / re-offense risk).
- **AI Briefing** module powered by the Anthropic Claude API.
- Interactive **Streamlit** dashboard with 4 pages:
  1. Hotspot Map (Folium)
  2. Network Analysis (PyVis)
  3. Predictive Risk (Plotly)
  4. AI Briefing (Claude)

## Project Structure
```
ksp-crime-analytics/
├── data/
│   ├── raw/                    # generated raw CSVs
│   ├── processed/              # cleaned CSVs
│   └── ksp_crime.db            # SQLite database
├── src/
│   ├── generate_data.py
│   ├── db_schema.sql
│   ├── etl_pipeline.py
│   ├── analytics_descriptive.py
│   ├── analytics_network.py
│   ├── model_predictive.py
│   └── ai_briefing.py
├── dashboard/
│   ├── app.py
│   └── pages/
│       ├── 1_hotspot_map.py
│       ├── 2_network_analysis.py
│       ├── 3_predictive_risk.py
│       └── 4_ai_briefing.py
├── notebooks/
│   └── exploration.ipynb
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Create venv & install deps
python -m venv .venv
source .venv/bin/activate            # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt

# 2. Generate synthetic data + build DB
python src/generate_data.py
python src/etl_pipeline.py

# 3. Train the predictive model
python src/model_predictive.py

# 4. Set your Claude API key (for AI Briefing tab)
export ANTHROPIC_API_KEY="sk-ant-..."

# 5. Launch the dashboard
streamlit run dashboard/app.py
```

## Notes
- All data is **synthetic** and generated with Faker + NumPy. It is a demo.
- District coordinates use approximate lat/long of Karnataka districts.
- Model artifacts are saved to `data/processed/`.
