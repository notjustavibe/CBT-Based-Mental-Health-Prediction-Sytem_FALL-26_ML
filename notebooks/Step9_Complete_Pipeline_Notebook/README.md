# ★ Final Combined Notebook

**Notebook:** [`MindCheck_Full_Pipeline.ipynb`](MindCheck_Full_Pipeline.ipynb)

Steps 1–8 of MindCheck (all eight step notebooks) in one file, from installing libraries to viewing saved reports. It contains the same code as the separate step notebooks, without the hand-off save/load cells, since variables stay in memory.

## Pipeline order
1. Setup and auto-installer
2. Load and sample data
3. Feature engineering
4A. Linear and Logistic Regression baselines
4B. Random Forest
5. Prediction engine (writes `src/prediction_engine.py`)
6. SQLite database
7. Interactive control panel
8. Saved report history

## Needs
`data/raw/survey.csv` and `data/raw/Mental_Health_Dataset.csv`.

## Produces
Both model files in `models/`, `src/prediction_engine.py`, `mindcheck.db`, and live report cards.

## How to run
Open the notebook and choose **Run All**. It finds the project folders by itself and runs start to finish once the two CSVs are in `data/raw/`.
