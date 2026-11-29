# Step 3 — Feature Engineering

**Notebook:** [`03_feature_engineering.ipynb`](03_feature_engineering.ipynb) · **Part 3 of 9** of the MindCheck pipeline

## What this step does
Turns text answers ("Never", "Sometimes", "Yes") into numbers, builds extra combined features, creates the 4-level `risk_level` answer key, and merges both surveys into one master table.

## Inputs → Outputs
| | |
|---|---|
| **Needs** | `data/raw/survey.csv` and `data/interim/global_survey_sample.csv` (from Step 2). |
| **Produces** | `data/processed/complete_survey_table.csv` — 19 clue columns plus `risk_level`. |

## How it works
- **Part A/B:** each survey's answers are mapped to numbers (e.g. Never=0.0 … Often=1.0).
- **15 basic clues + 4 combo clues = 19 features.** Combo clues multiply two clues, e.g. `indoor_stress = days_indoors × growing_stress`.
- **`risk_level`** is built from a points formula and cut into 0 Normal, 1 Mild, 2 Moderate, 3 Severe.
- **Part D:** the small tech survey is repeated 8 times, then joined to the global sample (1,259 × 8 + 30,000 = 40,072 rows).

## Key ideas to explain
- Encoding categorical answers as numbers.
- Interaction features.
- How the target label is defined (it is calculated from the answers, not a clinical diagnosis).

## How to run
Open the notebook in Jupyter or VS Code and run all cells top to bottom. It finds the project's `data/`, `models/` and `src/` folders by itself, so it works from this folder.
