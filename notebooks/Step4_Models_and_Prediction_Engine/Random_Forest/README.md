# Step 4B — Random Forest

**Notebook:** [`04b_random_forest.ipynb`](04b_random_forest.ipynb) · **Part 5 of 9** of the MindCheck pipeline

## What this step does
Trains a Random Forest of 100 decision trees on the same split, compares it with the baselines, and saves it.

## Inputs → Outputs
| | |
|---|---|
| **Needs** | The train/test split, baseline scores and logistic model from Step 4A. |
| **Produces** | `models/random_forest_model.pkl` and `models/model.pkl` (same model, second name for a web app). |

## How it works
- Settings: `n_estimators=100`, `max_depth=20`, `max_features='sqrt'`, `random_state=42`, `n_jobs=-1`.
- Each tree votes and the majority wins.
- Three charts: accuracy comparison, logistic confusion matrix, forest confusion matrix.
- A classification report shows precision, recall and F1 per risk level.

## Key ideas to explain
- How a forest of trees can capture non-linear patterns.
- Reading a confusion matrix.
- Compare the three accuracy scores printed in your own run.

## How to run
Open the notebook in Jupyter or VS Code and run all cells top to bottom. It finds the project's `data/`, `models/` and `src/` folders by itself, so it works from this folder.
