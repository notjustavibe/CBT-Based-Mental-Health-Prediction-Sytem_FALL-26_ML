# Step 4C — Prediction Engine

**Notebook:** [`05_prediction_engine.ipynb`](05_prediction_engine.ipynb) · **Part 6 of 9** of the MindCheck pipeline

## What this step does
Builds the code that turns a person's simple 1–5 slider answers into a full report: model predictions, four wellbeing domain scores, advice, and country helplines (including Pakistan).

## Inputs → Outputs
| | |
|---|---|
| **Needs** | Both trained models (`models/*.pkl`). |
| **Produces** | `src/prediction_engine.py` (written by the notebook with `%%writefile`). |

## How it works
- `turn_user_answers_into_19_clues()` converts slider answers into the same 19 features the models trained on.
- `create_full_patient_report()` asks both models for a risk level, computes class probabilities as the Random Forest's confidence, and an overall severity score out of 10.
- Four domain scores: Emotional Health, Social Wellbeing, Stress Resilience, Future Outlook.
- Advice text and helpline lists are stored in dictionaries at the top of the module.
- A test-drive cell runs the engine on an example person.

## Key ideas to explain
- Why the app must create the same 19 features as training.
- Separating reusable code (`src/`) from the notebook.
- Reports are informational only, not a diagnosis.

## How to run
Open the notebook in Jupyter or VS Code and run all cells top to bottom. It finds the project's `data/`, `models/` and `src/` folders by itself, so it works from this folder.
