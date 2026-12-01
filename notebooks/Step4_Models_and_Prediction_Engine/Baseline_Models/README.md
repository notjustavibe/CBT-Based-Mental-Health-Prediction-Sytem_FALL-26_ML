# Step 4A — Baseline Models

**Notebook:** [`04a_baseline_models.ipynb`](04a_baseline_models.ipynb) · **Part 4 of 9** of the MindCheck pipeline

## What this step does
Splits the data into study and exam sets, then trains two simple models as a baseline: Linear Regression (rounded to whole numbers) and Logistic Regression.

## Inputs → Outputs
| | |
|---|---|
| **Needs** | `data/processed/complete_survey_table.csv` (from Step 3). |
| **Produces** | `models/logistic_regression_model.pkl`, `data/processed/train_test_split.npz`, `data/processed/baseline_metrics.json`. |

## How it works
- `train_test_split`: 80% train / 20% test, `stratify` keeps class balance, `random_state=42`. With 40,072 rows that is 32,057 train and 8,015 test.
- Linear Regression predicts a decimal, which is rounded and clipped to 0–3.
- Logistic Regression is a proper classifier (`max_iter=1000`).
- Accuracy is measured on the hidden test set and the logistic model is saved with `joblib`.
- The split is saved so Step 4B is graded on exactly the same exam questions.

## Key ideas to explain
- Why start with simple baselines.
- Why the test set stays hidden during training.
- Why regression is a weaker fit for a category problem.

## How to run
Open the notebook in Jupyter or VS Code and run all cells top to bottom. It finds the project's `data/`, `models/` and `src/` folders by itself, so it works from this folder.
