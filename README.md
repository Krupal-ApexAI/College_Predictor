# TG EAPCET / TS EAMCET College Predictor 2026

A premium, interactive web dashboard for predicting engineering college admissions in Telangana based on historical TG EAPCET (MPC stream) counseling data (2021–2025).

## Features

- **Predictor Engine**: Utilizes 5 years of historical cutoff ranks.
- **Monte Carlo Simulation**: Simulates 10,000 counseling cycles per option to calculate entry probabilities.
- **Quality Index**: Sorts matches by a global College-Branch Desirability Index (computed using Open Category cutoff ranks).
- **Hyderabad Region Focus**: Automatically prioritizes and highlights institutions in the Hyderabad Metro region (HYD, RR, MDL).
- **Interactive UI**: Sleek dark mode, search filters, and trend analytics using Streamlit & Plotly.

## Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone <repository-url>
   cd College_Predictor
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application**:
   ```bash
   streamlit run streamlit_app.py
   ```

## Repository Structure

- `streamlit_app.py`: Streamlit frontend dashboard.
- `scripts/`:
  - `predictor_engine.py`: Prediction logic and Monte Carlo simulator.
  - `data_pipeline.py`: Parses and normalizes PDFs/JSONP raw data.
- `data/`:
  - `raw/`: Contains raw PDFs and JSONP documents (2022-2025).
  - `processed/`: Contains the generated unified CSV (`eapcet_cutoffs_master.csv`).

## Data Pipeline

If you need to rebuild the master dataset, run:
```bash
python scripts/data_pipeline.py
```
This script downloads EAPCET cutoff ranks, parses PDFs, normalizes college and branch names, removes duplicate entries, and outputs the master CSV.
